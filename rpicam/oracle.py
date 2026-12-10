"""Claude'a "bu ne?" diye sorma: istemci + hız/günlük sınırlı arka plan işçisi."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .config import OracleConfig

CONFIDENCE = ("dusuk", "orta", "yuksek")

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "is_object": {"type": "boolean"},
        "ad": {"type": "string"},
        "tur": {"type": "string"},
        "aciklama": {"type": "string"},
        "guven": {"type": "string", "enum": list(CONFIDENCE)},
    },
    "required": ["is_object", "ad", "tur", "aciklama", "guven"],
    "additionalProperties": False,
}

PROMPT = (
    "Bu görüntü, hareket eden bir robotun kamerasından kırpılmış bir bölge. "
    "Yalnızca görüntünün ortasındaki ana nesneyi adlandır. "
    "ad: kısa ve ayırt edici Türkçe ad (örneğin \"kırmızı termos\"). "
    "tur: genel tür, tek ya da iki kelime (örneğin \"termos\"). "
    "aciklama: tek cümle. guven: dusuk, orta ya da yuksek. "
    "Bölge gerçek bir nesne değilse (duvar ya da zemin dokusu, gölge, ışık yansıması, boşluk, "
    "bulanık bir parça) is_object=false yap ve diğer metin alanlarını boş bırak."
)

FALLBACK_PREFIXES = ("claude-opus-", "claude-sonnet-")


class OracleError(Exception):
    pass


class OracleNotBilled(OracleError):
    """İstek sunucuya ulaşmadan başarısız oldu (ağ, kimlik): günlük kotadan düşülmez."""


# anthropic SDK hata sınıfları; ad ile eşlenir ki SDK yalnızca gerektiğinde import edilsin.
# APITimeoutError bilerek yok: sunucu isteği işlemiş olabilir.
NOT_BILLED_ERRORS = {"APIConnectionError", "AuthenticationError", "PermissionDeniedError"}


@dataclass
class Answer:
    is_object: bool
    ad: str
    tur: str
    aciklama: str
    guven: str


def parse_answer(text: str) -> Answer:
    try:
        d = json.loads(text)
        a = Answer(bool(d["is_object"]), str(d["ad"]), str(d["tur"]), str(d["aciklama"]), str(d["guven"]))
    except (ValueError, KeyError, TypeError) as e:
        raise OracleError(f"geçersiz cevap: {e}") from e
    if not isinstance(d["is_object"], bool) or a.guven not in CONFIDENCE:
        raise OracleError("geçersiz cevap alanı")
    return a


def encode_jpeg(crop_bgr: np.ndarray, max_side_px: int) -> bytes:
    h, w = crop_bgr.shape[:2]
    if max(h, w) > max_side_px:
        s = max_side_px / max(h, w)
        crop_bgr = cv2.resize(crop_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise OracleError("JPEG kodlanamadı")
    return buf.tobytes()


class ClaudeIdentifier:
    def __init__(self, cfg: OracleConfig, client=None):
        if client is None:
            import anthropic

            # Kısa zaman aşımı, SDK yeniden denemesi yok: işçinin kendi bekleme mantığı var.
            client = anthropic.Anthropic(timeout=30.0, max_retries=0)
        self.cfg = cfg
        self.client = client

    def identify(self, jpeg: bytes) -> Answer:
        kw = dict(
            model=self.cfg.model,
            max_tokens=2048,
            output_config={
                "effort": self.cfg.effort,
                "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
            },
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/jpeg",
                        "data": base64.standard_b64encode(jpeg).decode("ascii"),
                    }},
                    {"type": "text", "text": PROMPT},
                ],
            }],
        )
        try:
            if self.cfg.model.startswith(FALLBACK_PREFIXES):
                resp = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
            else:
                resp = self.client.messages.create(**kw)
        except Exception as e:  # ağ, kimlik, kota... hepsi "?" olarak kalır ve yeniden denenir
            kind = OracleNotBilled if type(e).__name__ in NOT_BILLED_ERRORS else OracleError
            raise kind(f"{type(e).__name__}: {e}") from e
        if resp.stop_reason == "refusal":
            raise OracleError("istek reddedildi")
        text = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), None)
        if text is None:
            raise OracleError(f"metin cevabı yok (stop_reason={resp.stop_reason})")
        return parse_answer(text)


def make_identifier(cfg: OracleConfig) -> Callable[[bytes], Answer]:
    """İstemci kurulamazsa (bozuk profil vb.) uygulama çökmesin: her soru "?" olarak kalır."""
    try:
        return ClaudeIdentifier(cfg).identify
    except ImportError:
        raise
    except Exception as e:
        message = f"Claude istemcisi kurulamadı: {type(e).__name__}: {e}"

        def unavailable(_jpeg: bytes) -> Answer:
            raise OracleNotBilled(message)
        return unavailable


Result = tuple[int, Answer | None, str | None]


class OracleWorker:
    def __init__(self, identify: Callable[[bytes], Answer], cfg: OracleConfig, counter_path: Path,
                 clock: Callable[[], float] = time.monotonic,
                 today: Callable[[], str] = lambda: date.today().isoformat()):
        self.identify = identify
        self.cfg = cfg
        self.counter_path = Path(counter_path)
        self.clock = clock
        self.today = today
        self._lock = threading.Lock()
        self._queue: deque[tuple[int, bytes]] = deque()
        self._results: list[Result] = []
        self._next_allowed = float("-inf")
        self._failures = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._date, self._count = self._load_counter()

    # --- günlük sayaç ---
    def _load_counter(self) -> tuple[str, int]:
        try:
            d = json.loads(self.counter_path.read_text(encoding="utf-8"))
            return str(d["date"]), int(d["count"])
        except (OSError, ValueError, KeyError, TypeError):
            return self.today(), 0

    def _count_today(self) -> int:
        today = self.today()
        if self._date != today:
            self._date, self._count = today, 0
        return self._count

    def _save_counter(self) -> None:
        try:
            self.counter_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.counter_path.with_name(self.counter_path.name + ".tmp")
            tmp.write_text(json.dumps({"date": self._date, "count": self._count}), encoding="utf-8")
            os.replace(tmp, self.counter_path)
        except OSError as e:  # dolu ya da salt okunur SD kart işçiyi durdurmamalı
            print(f"UYARI: soru sayacı yazılamadı: {e}", flush=True)

    # --- genel arayüz ---
    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._queue)

    def submit(self, job_id: int, jpeg: bytes) -> bool:
        with self._lock:
            if self._count_today() + len(self._queue) >= self.cfg.daily_limit:
                return False
            if len(self._queue) >= self.cfg.max_queue:
                dropped_id, _ = self._queue.popleft()
                self._results.append((dropped_id, None, "kuyruk dolu"))
            self._queue.append((job_id, jpeg))
            return True

    def run_once(self) -> bool:
        with self._lock:
            if not self._queue or self.clock() < self._next_allowed:
                return False
            job_id, jpeg = self._queue.popleft()
            self._count_today()
            self._count += 1
            self._save_counter()
        try:
            result: Result = (job_id, self.identify(jpeg), None)
            failed = False
        except Exception as e:
            result = (job_id, None, str(e))
            failed = True
            if isinstance(e, OracleNotBilled):
                with self._lock:
                    self._count = max(self._count - 1, 0)
                    self._save_counter()
        with self._lock:
            now = self.clock()
            if failed:
                self._failures += 1
                backoff = min(5.0 * 2 ** (self._failures - 1), 300.0)
                self._next_allowed = now + max(self.cfg.min_interval_s, backoff)
            else:
                self._failures = 0
                self._next_allowed = now + self.cfg.min_interval_s
            self._results.append(result)
        return True

    def poll(self) -> list[Result]:
        with self._lock:
            out, self._results = self._results, []
            return out

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="oracle", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                busy = self.run_once()
            except Exception as e:  # işçi iş parçacığı asla sessizce ölmemeli
                print(f"UYARI: soru işçisinde hata: {type(e).__name__}: {e}", flush=True)
                busy = False
            if not busy:
                self._stop.wait(0.1)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
