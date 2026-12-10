import numpy as np

from rpicam.config import MemoryConfig
from rpicam.memory import Memory, classify


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def mem(tmp_path, **kw):
    return Memory(MemoryConfig(db_path=tmp_path / "m" / "memory.sqlite", **kw))


def test_empty_returns_none(tmp_path):
    assert mem(tmp_path).match(unit([1, 0, 0])) is None


def test_add_then_match_same(tmp_path):
    m = mem(tmp_path)
    oid = m.add_object("kırmızı termos", "termos", True, "", unit([1, 0, 0]), None)
    r = m.match(unit([1, 0.1, 0]))
    assert r.object_id == oid and r.name == "kırmızı termos" and r.similarity > 0.99


def test_match_picks_nearest_object(tmp_path):
    m = mem(tmp_path)
    m.add_object("a", "a", True, "", unit([1, 0, 0]), None)
    b = m.add_object("b", "b", True, "", unit([0, 1, 0]), None)
    assert m.match(unit([0.1, 1, 0])).object_id == b


def test_classify_thresholds():
    c = MemoryConfig()
    assert [classify(s, c) for s in (0.9, 0.85, 0.75, 0.70, 0.5)] == ["same", "same", "type", "type", "new"]


def test_view_cap(tmp_path):
    m = mem(tmp_path, max_views=2)
    oid = m.add_object("a", "a", True, "", unit([1, 0]), None)
    assert m.add_view(oid, unit([1, 0.1])) is True
    assert m.add_view(oid, unit([1, 0.2])) is False


def test_added_view_is_matched(tmp_path):
    m = mem(tmp_path)
    oid = m.add_object("a", "a", True, "", unit([1, 0, 0]), None)
    m.add_view(oid, unit([0, 0, 1]))
    assert m.match(unit([0, 0, 1])).similarity > 0.99


def test_mark_seen_counts(tmp_path):
    m = mem(tmp_path)
    oid = m.add_object("a", "a", True, "", unit([1, 0]), None)
    m.mark_seen(oid)
    m.mark_seen(oid)
    assert m.seen_count(oid) == 3


def test_persists_across_reopen(tmp_path):
    m = mem(tmp_path)
    oid = m.add_object("nesne değil", "", False, "", unit([0, 1]), b"\xff\xd8x")
    m.close()
    m2 = mem(tmp_path)
    r = m2.match(unit([0, 1]))
    assert r.name == "nesne değil" and r.is_object is False
    assert (tmp_path / "m" / "thumbs" / f"{oid}.jpg").read_bytes() == b"\xff\xd8x"
