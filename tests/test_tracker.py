from rpicam.config import TrackerConfig
from rpicam.tracker import Detection, Tracker


def test_track_becomes_stable_after_min_hits():
    t = Tracker(TrackerConfig())
    for i in range(4):
        tracks = t.update([Detection((10 + i, 10, 50, 50), "proposal")])
    assert not tracks[0].stable
    tracks = t.update([Detection((14, 10, 50, 50), "proposal")])
    assert len(tracks) == 1 and tracks[0].stable


def test_same_id_across_small_motion():
    t = Tracker(TrackerConfig())
    a = t.update([Detection((10, 10, 50, 50), "proposal")])[0].id
    assert t.update([Detection((15, 12, 50, 50), "proposal")])[0].id == a


def test_new_id_for_far_box():
    t = Tracker(TrackerConfig())
    a = t.update([Detection((10, 10, 50, 50), "proposal")])[0].id
    assert t.update([Detection((400, 300, 50, 50), "proposal")])[0].id != a


def test_sources_never_merge():
    t = Tracker(TrackerConfig())
    tracks = t.update([Detection((0, 0, 50, 50), "coco", "cup"), Detection((0, 0, 50, 50), "proposal")])
    assert len(tracks) == 2


def test_label_updates_from_detection():
    t = Tracker(TrackerConfig())
    t.update([Detection((0, 0, 50, 50), "coco", "cup")])
    assert t.update([Detection((2, 0, 50, 50), "coco", "bowl")])[0].label == "bowl"


def test_only_seen_tracks_returned():
    t = Tracker(TrackerConfig())
    t.update([Detection((0, 0, 50, 50), "proposal")])
    assert t.update([]) == []


def test_removed_after_max_missed():
    t = Tracker(TrackerConfig())
    tid = t.update([Detection((0, 0, 50, 50), "proposal")])[0].id
    for _ in range(10):
        t.update([])
        assert tid not in t.removed_ids
    t.update([])
    assert tid in t.removed_ids  # missed > max_missed oldugu karede silinir
