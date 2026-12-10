from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from rpicam.config import OracleConfig
from rpicam.oracle import (
    Answer, ClaudeIdentifier, OracleError, OracleWorker, encode_jpeg, parse_answer,
)

OK_JSON = '{"is_object":true,"ad":"termos","tur":"termos","aciklama":"x","guven":"orta"}'


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def ok_identify(_jpeg):
    return parse_answer(OK_JSON)


def raising(exc):
    def f(_jpeg):
        raise exc
    return f


def worker(tmp_path, clk=None, identify=ok_identify, today=lambda: "2026-12-10", **cfg):
    return OracleWorker(identify, OracleConfig(**cfg), tmp_path / "counter.json",
                        clock=clk or FakeClock(), today=today)


def drain(w):
    for _ in range(100):
        if not w.pending:
            return
        w.clock.t += 300
        w.run_once()


class FakeClient:
    def __init__(self, text=OK_JSON, stop_reason="end_turn", exc=None):
        self.text, self.stop_reason, self.exc = text, stop_reason, exc
        self.last_kwargs = None
        self.last_endpoint = None
        self.messages = SimpleNamespace(create=lambda **kw: self._create("messages", kw))
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: self._create("beta", kw)))

    def _create(self, endpoint, kw):
        self.last_endpoint, self.last_kwargs = endpoint, kw
        if self.exc:
            raise self.exc
        return SimpleNamespace(stop_reason=self.stop_reason,
                               content=[SimpleNamespace(type="text", text=self.text)])


# --- cevap ayrıştırma ---------------------------------------------------------

def test_parse_answer_ok_and_bad():
    a = parse_answer(OK_JSON)
    assert a == Answer(True, "termos", "termos", "x", "orta")
    with pytest.raises(OracleError):
        parse_answer('{"ad":1}')
    with pytest.raises(OracleError):
        parse_answer("json değil")


def test_parse_answer_rejects_unknown_confidence():
    with pytest.raises(OracleError):
        parse_answer(OK_JSON.replace('"orta"', '"cok"'))


def test_encode_jpeg_limits_longest_side():
    img = np.zeros((300, 1200, 3), np.uint8)
    out = cv2.imdecode(np.frombuffer(encode_jpeg(img, 512), np.uint8), cv2.IMREAD_COLOR)
    assert out.shape[:2] == (128, 512)


def test_encode_jpeg_keeps_small_image():
    out = cv2.imdecode(np.frombuffer(encode_jpeg(np.zeros((40, 60, 3), np.uint8), 512), np.uint8), 1)
    assert out.shape[:2] == (40, 60)


# --- işçi: kuyruk, hız, günlük sınır, hata -----------------------------------------

def test_answer_reported_by_poll(tmp_path):
    w = worker(tmp_path)
    w.submit(7, b"x")
    assert w.run_once()
    assert w.poll() == [(7, parse_answer(OK_JSON), None)]
    assert w.poll() == []


def test_min_interval_respected(tmp_path):
    clk = FakeClock()
    w = worker(tmp_path, clk)
    w.submit(1, b"a")
    w.submit(2, b"b")
    assert w.run_once() and not w.run_once()
    clk.t += 2.0
    assert w.run_once()


def test_run_once_false_when_empty(tmp_path):
    assert worker(tmp_path).run_once() is False


def test_queue_drops_oldest(tmp_path):
    w = worker(tmp_path)
    for i in range(6):
        assert w.submit(i, b"x")
    drain(w)
    results = w.poll()
    assert [j for j, a, _ in results if a is not None] == [1, 2, 3, 4, 5]
    assert [(j, e) for j, a, e in results if a is None] == [(0, "kuyruk dolu")]


def test_daily_limit_and_midnight_reset(tmp_path):
    day = ["2026-12-10"]
    w = worker(tmp_path, daily_limit=1, today=lambda: day[0])
    assert w.submit(1, b"x")
    drain(w)
    assert not w.submit(2, b"x")
    day[0] = "2026-12-11"
    assert w.submit(3, b"x")


def test_queued_jobs_count_toward_limit(tmp_path):
    w = worker(tmp_path, daily_limit=2)
    assert w.submit(1, b"x") and w.submit(2, b"x")
    assert not w.submit(3, b"x")


def test_counter_persists(tmp_path):
    w = worker(tmp_path, daily_limit=1)
    w.submit(1, b"x")
    drain(w)
    assert not worker(tmp_path, daily_limit=1).submit(2, b"x")


def test_error_reported_and_backoff(tmp_path):
    clk = FakeClock()
    w = worker(tmp_path, clk, identify=raising(OracleError("ağ yok")))
    w.submit(1, b"x")
    w.run_once()
    assert w.poll()[0][2] == "ağ yok"
    w.submit(2, b"x")
    clk.t += 2.0
    assert not w.run_once()
    clk.t += 5.0
    assert w.run_once()


def test_backoff_grows_and_caps(tmp_path):
    clk = FakeClock()
    w = worker(tmp_path, clk, identify=raising(OracleError("x")))
    waits = []
    for i in range(8):
        w.submit(i, b"x")
        start = clk.t
        while not w.run_once():
            clk.t += 1
        waits.append(clk.t - start)
    assert waits[1:] == [5, 10, 20, 40, 80, 160, 300]


def test_unexpected_exception_does_not_kill_worker(tmp_path):
    w = worker(tmp_path, identify=raising(RuntimeError("beklenmedik")))
    w.submit(1, b"x")
    w.run_once()
    assert w.poll()[0][2] == "beklenmedik"


def test_thread_start_stop(tmp_path):
    import time
    w = OracleWorker(ok_identify, OracleConfig(min_interval_s=0.0), tmp_path / "c.json")
    w.start()
    w.submit(1, b"x")
    for _ in range(50):
        res = w.poll()
        if res:
            break
        time.sleep(0.05)
    w.stop()
    assert res and res[0][0] == 1


# --- Claude istemcisi ------------------------------------------------------------

def test_identifier_handles_refusal():
    with pytest.raises(OracleError):
        ClaudeIdentifier(OracleConfig(), client=FakeClient(stop_reason="refusal")).identify(b"j")


def test_identifier_wraps_client_errors():
    with pytest.raises(OracleError):
        ClaudeIdentifier(OracleConfig(), client=FakeClient(exc=ConnectionError("ağ yok"))).identify(b"j")


def test_identifier_sends_expected_request():
    fc = FakeClient(text='{"is_object":false,"ad":"","tur":"","aciklama":"","guven":"dusuk"}')
    a = ClaudeIdentifier(OracleConfig(), client=fc).identify(b"j")
    kw = fc.last_kwargs
    assert a.is_object is False and fc.last_endpoint == "messages"
    assert kw["model"] == "claude-haiku-5-5" and "fallbacks" not in kw
    assert kw["output_config"]["effort"] == "low"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    image = kw["messages"][0]["content"][0]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/jpeg"
    assert image["source"]["data"] == "ag=="  # base64(b"j")


def test_identifier_uses_fallback_for_opus():
    fc = FakeClient()
    ClaudeIdentifier(OracleConfig(model="claude-opus-5-5"), client=fc).identify(b"j")
    assert fc.last_endpoint == "beta" and fc.last_kwargs["fallbacks"] == "default"
    assert fc.last_kwargs["betas"] == ["server-side-fallback-2026-07-01"]


# --- son inceleme düzeltmeleri -------------------------------------------------

def _counter(tmp_path):
    import json
    return json.loads((tmp_path / "counter.json").read_text())["count"]


def test_not_billed_error_does_not_use_quota(tmp_path):
    from rpicam.oracle import OracleNotBilled
    w = worker(tmp_path, identify=raising(OracleNotBilled("ağ yok")))
    w.submit(1, b"x")
    w.run_once()
    assert w.poll()[0][2] == "ağ yok" and _counter(tmp_path) == 0


def test_billed_error_uses_quota(tmp_path):
    w = worker(tmp_path, identify=raising(OracleError("geçersiz cevap")))
    w.submit(1, b"x")
    w.run_once()
    assert _counter(tmp_path) == 1


class APIConnectionError(Exception):  # anthropic'teki sınıfla aynı ad
    pass


class InternalServerError(Exception):
    pass


def test_identifier_marks_connection_errors_not_billed():
    from rpicam.oracle import OracleNotBilled
    with pytest.raises(OracleNotBilled):
        ClaudeIdentifier(OracleConfig(), client=FakeClient(exc=APIConnectionError("x"))).identify(b"j")


def test_identifier_server_error_is_billed_kind():
    from rpicam.oracle import OracleNotBilled
    with pytest.raises(OracleError) as e:
        ClaudeIdentifier(OracleConfig(), client=FakeClient(exc=InternalServerError("x"))).identify(b"j")
    assert not isinstance(e.value, OracleNotBilled)


def test_counter_write_failure_does_not_lose_job(tmp_path):
    w = OracleWorker(ok_identify, OracleConfig(), tmp_path, clock=FakeClock())  # klasöre yazılamaz
    w.submit(1, b"x")
    assert w.run_once()
    assert w.poll()[0][0] == 1


def test_default_client_has_short_timeout_and_no_sdk_retries(monkeypatch):
    import sys
    calls = {}
    fake = SimpleNamespace(Anthropic=lambda **kw: calls.update(kw) or object())
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    ClaudeIdentifier(OracleConfig())
    assert calls == {"timeout": 30.0, "max_retries": 0}


def test_make_identifier_survives_client_construction_error(monkeypatch):
    import sys
    from rpicam.oracle import OracleNotBilled, make_identifier

    def boom(**kw):
        raise ValueError("bozuk profil")
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=boom))
    identify = make_identifier(OracleConfig())
    with pytest.raises(OracleNotBilled):
        identify(b"j")
