import cv2
import numpy as np
import pytest

from rpicam.config import Config, MemoryConfig
from rpicam.memory import Memory
from rpicam.oracle import Answer
from rpicam.pipeline import Pipeline, Shown
from rpicam.tracker import Detection

V = np.zeros(8, np.float32)
V[0] = 1.0


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakeOracle:
    def __init__(self, accept=True):
        self.accept = accept
        self.submitted: list[int] = []
        self.results = []

    def submit(self, job_id, jpeg):
        assert isinstance(jpeg, bytes) and jpeg[:2] == b"\xff\xd8"
        if self.accept:
            self.submitted.append(job_id)
        return self.accept

    def poll(self):
        out, self.results = self.results, []
        return out

    def answer(self, ans=None, err=None, job=None):
        self.results.append((self.submitted[-1] if job is None else job, ans, err))


def frame_with_object():
    f = np.full((480, 640, 3), 40, np.uint8)
    cv2.rectangle(f, (200, 150), (330, 300), (220, 220, 220), -1)
    return f


def blank():
    return np.full((480, 640, 3), 40, np.uint8)


@pytest.fixture
def memory(tmp_path):
    m = Memory(MemoryConfig(db_path=tmp_path / "m" / "memory.sqlite"))
    yield m
    m.close()


def make(memory, oracle=None, clock=None, vec=V):
    return Pipeline(Config(), lambda crop: vec, memory, oracle or FakeOracle(), clock=clock or FakeClock())


def run(p, n, frame=None, coco=()):
    for _ in range(n):
        shown, events = p.process(frame_with_object() if frame is None else frame, list(coco))
    return shown, events


def unknowns(shown):
    return [s for s in shown if s.kind != "coco"]


def test_coco_shown_immediately(memory):
    shown, _ = make(memory).process(blank(), [Detection((10, 10, 50, 50), "coco", "cup")])
    assert shown == [Shown((10, 10, 50, 50), "cup", "coco")]


def test_proposal_inside_coco_box_is_not_unknown(memory):
    p = make(memory)
    shown, _ = run(p, 6, coco=[Detection((190, 140, 150, 170), "coco", "chair")])
    assert [s.kind for s in shown] == ["coco"]


def test_unknown_hidden_until_stable(memory):
    p = make(memory)
    assert unknowns(run(p, 4)[0]) == []
    (s,) = unknowns(run(p, 1)[0])
    assert s.kind == "pending"


def test_new_object_asked_once(memory):
    o = FakeOracle()
    p = make(memory, o)
    shown, _ = run(p, 10)
    assert len(o.submitted) == 1 and unknowns(shown)[0].text == "soruluyor…"


def test_answer_learned_then_recognized_without_asking(memory):
    o = FakeOracle()
    p = make(memory, o)
    run(p, 5)
    o.answer(Answer(True, "termos", "termos", "", "orta"))
    shown, events = run(p, 1)
    assert unknowns(shown)[0] == Shown(unknowns(shown)[0].box, "termos", "memory")
    assert "YENİ ÖĞRENİLDİ: termos (termos)" in events

    o2 = FakeOracle()
    p2 = make(memory, o2)
    run(p2, 4)
    shown, events = run(p2, 1)
    assert unknowns(shown)[0].kind == "memory" and unknowns(shown)[0].text == "termos"
    assert o2.submitted == [] and "HAFIZADAN: termos" in events


def test_not_object_hidden_and_not_reasked(memory):
    o = FakeOracle()
    p = make(memory, o)
    run(p, 5)
    o.answer(Answer(False, "", "", "", "dusuk"))
    shown, events = run(p, 1)
    assert unknowns(shown) == [] and "NESNE DEĞİL" in events

    o2 = FakeOracle()
    shown, _ = run(make(memory, o2), 6)
    assert unknowns(shown) == [] and o2.submitted == []


def test_type_guess_shown_while_asking(memory):
    u = np.zeros(8, np.float32)
    u[0], u[1] = 0.75, np.sqrt(1 - 0.75 ** 2)
    memory.add_object("mavi termos", "termos", True, "", u, None)
    o = FakeOracle()
    shown, _ = run(make(memory, o), 5)
    assert unknowns(shown)[0].text == "muhtemelen termos? soruluyor…" and len(o.submitted) == 1


def test_same_object_adds_view_when_not_identical(memory):
    u = np.zeros(8, np.float32)
    u[0], u[1] = 0.9, np.sqrt(1 - 0.81)
    oid = memory.add_object("termos", "termos", True, "", u, None)
    run(make(memory), 5)
    assert memory.match(V).similarity > 0.99 and memory.seen_count(oid) == 2


def test_answer_after_track_lost_still_stored(memory):
    o = FakeOracle()
    p = make(memory, o)
    run(p, 5)
    run(p, 11, frame=blank())
    o.answer(Answer(True, "zımba", "zımba", "", "yuksek"))
    _, events = p.process(blank(), [])
    assert memory.match(V).name == "zımba" and "YENİ ÖĞRENİLDİ: zımba (zımba)" in events


def test_error_retries_with_backoff(memory):
    clk, o = FakeClock(), FakeOracle()
    p = make(memory, o, clk)
    run(p, 5)
    o.answer(err="ağ yok")
    shown, events = run(p, 1)
    assert unknowns(shown)[0].text == "?" and unknowns(shown)[0].kind == "pending"
    assert "HATA: ağ yok" in events
    clk.t = 4.9
    run(p, 1)
    assert len(o.submitted) == 1
    clk.t = 5.0
    run(p, 1)
    assert len(o.submitted) == 2


def test_second_error_doubles_wait(memory):
    clk, o = FakeClock(), FakeOracle()
    p = make(memory, o, clk)
    run(p, 5)
    o.answer(err="x")
    run(p, 1)
    clk.t = 5.0
    run(p, 1)
    o.answer(err="x")
    run(p, 1)
    clk.t = 14.9
    run(p, 1)
    assert len(o.submitted) == 2
    clk.t = 15.0
    run(p, 1)
    assert len(o.submitted) == 3


def test_rejected_submit_retries_later(memory):
    clk, o = FakeClock(), FakeOracle(accept=False)
    p = make(memory, o, clk)
    shown, _ = run(p, 5)
    assert unknowns(shown)[0].text == "?"
    o.accept = True
    clk.t = 4.9
    run(p, 1)
    assert o.submitted == []
    clk.t = 5.0
    shown, _ = run(p, 1)
    assert len(o.submitted) == 1 and unknowns(shown)[0].text == "soruluyor…"


def test_reappearing_object_not_reasked_while_pending(memory):
    o = FakeOracle()
    p = make(memory, o)
    run(p, 5)
    run(p, 11, frame=blank())  # takip silinir, cevap henüz yok
    shown, _ = run(p, 5)
    assert len(o.submitted) == 1 and unknowns(shown)[0].text == "soruluyor…"
    o.answer(Answer(True, "termos", "termos", "", "orta"))
    shown, events = run(p, 1)
    assert unknowns(shown)[0].text == "termos" and events.count("YENİ ÖĞRENİLDİ: termos (termos)") == 1
    assert memory.db.execute("SELECT COUNT(*) FROM objects").fetchone()[0] == 1
