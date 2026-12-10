"""Karar mantığı: tespitler + adaylar -> takip -> hafıza / Claude -> ekranda gösterilecekler.

Donanımdan bağımsızdır; gömme, hafıza ve soru işçisi dışarıdan verilir.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

from .config import Config
from .geometry import Box, Detection, crop_with_pad
from .memory import Memory, classify
from .oracle import encode_jpeg
from .proposals import filter_known, find_candidates
from .tracker import Track, Tracker

ASKING = "soruluyor…"
REJECT_RETRY_S = 5.0


@dataclass
class Shown:
    box: Box
    text: str
    kind: Literal["coco", "memory", "pending"]


@dataclass
class _State:
    status: Literal["asking", "known", "hidden", "retry"]
    text: str
    vec: np.ndarray
    jpeg: bytes
    guess: str = ""
    retry_at: float = 0.0
    errors: int = 0


class Pipeline:
    def __init__(self, cfg: Config, embed: Callable[[np.ndarray], np.ndarray], memory: Memory, oracle,
                 clock: Callable[[], float] = time.monotonic):
        self.cfg = cfg
        self.embed = embed
        self.memory = memory
        self.oracle = oracle
        self.clock = clock
        self.tracker = Tracker(cfg.tracker)
        self._states: dict[int, _State] = {}
        self._jobs: dict[int, tuple[set[int], np.ndarray, bytes]] = {}
        self._next_job = 1

    def process(self, frame_bgr: np.ndarray, coco: list[Detection]) -> tuple[list[Shown], list[str]]:
        events: list[str] = []
        self._handle_results(events)

        cands = filter_known(find_candidates(frame_bgr, self.cfg.proposal), [d.box for d in coco])
        tracks = self.tracker.update(list(coco) + [Detection(b, "proposal") for b in cands])
        for tid in self.tracker.removed_ids:
            self._states.pop(tid, None)

        shown: list[Shown] = []
        for t in tracks:
            if t.source == "coco":
                shown.append(Shown(t.box, t.label or "?", "coco"))
                continue
            if not t.stable:
                continue
            st = self._states.get(t.id)
            if st is None:
                st = self._decide(frame_bgr, t, events)
                if st is None:
                    continue
                self._states[t.id] = st
            elif st.status == "retry" and self.clock() >= st.retry_at:
                self._ask(t.id, st)
            if st.status == "hidden":
                continue
            shown.append(Shown(t.box, st.text, "memory" if st.status == "known" else "pending"))
        return shown, events

    # --- iç adımlar ---
    def _decide(self, frame: np.ndarray, t: Track, events: list[str]) -> _State | None:
        crop = crop_with_pad(frame, t.box, self.cfg.oracle.crop_pad_frac)
        if crop is None:
            return None
        vec = self.embed(crop)
        jpeg = encode_jpeg(crop, self.cfg.oracle.max_side_px)
        m = self.memory.match(vec)
        kind = classify(m.similarity, self.cfg.memory) if m else "new"
        if kind == "same":
            self.memory.mark_seen(m.object_id)
            if m.similarity < self.cfg.memory.add_view_below:
                self.memory.add_view(m.object_id, vec)
            events.append(f"HAFIZADAN: {m.name}" if m.is_object else "HAFIZADAN: nesne değil")
            return _State("known" if m.is_object else "hidden", m.name, vec, jpeg)
        st = _State("retry", "?", vec, jpeg)
        if kind == "type" and m.is_object:
            st.guess = f"muhtemelen {m.category}?"
        if not self._attach_to_pending(t.id, st):
            self._ask(t.id, st)
        return st

    def _attach_to_pending(self, track_id: int, st: _State) -> bool:
        """Aynı nesne için cevap beklenen bir soru varsa yeniden sorma, o soruya bağlan."""
        for track_ids, vec, _ in self._jobs.values():
            if float(np.dot(vec, st.vec)) >= self.cfg.memory.t_same:
                track_ids.add(track_id)
                st.status = "asking"
                st.text = f"{st.guess} {ASKING}" if st.guess else ASKING
                return True
        return False

    def _ask(self, track_id: int, st: _State) -> None:
        job = self._next_job
        self._next_job += 1
        if self.oracle.submit(job, st.jpeg):
            self._jobs[job] = ({track_id}, st.vec, st.jpeg)
            st.status = "asking"
            st.text = f"{st.guess} {ASKING}" if st.guess else ASKING
        else:
            st.status, st.text = "retry", "?"
            st.retry_at = self.clock() + REJECT_RETRY_S

    def _handle_results(self, events: list[str]) -> None:
        for job, ans, err in self.oracle.poll():
            info = self._jobs.pop(job, None)
            if info is None:
                continue
            track_ids, vec, jpeg = info
            states = [self._states[tid] for tid in track_ids if tid in self._states]
            if ans is not None:
                self.memory.add_object(ans.ad, ans.tur, ans.is_object, ans.aciklama, vec, jpeg)
                events.append(f"YENİ ÖĞRENİLDİ: {ans.ad} ({ans.tur})" if ans.is_object else "NESNE DEĞİL")
                for st in states:
                    st.status, st.text = ("known", ans.ad) if ans.is_object else ("hidden", "")
            else:
                events.append(f"HATA: {err}")
                for st in states:
                    st.errors += 1
                    st.status, st.text = "retry", "?"
                    st.retry_at = self.clock() + min(5.0 * 2 ** (st.errors - 1), 300.0)
