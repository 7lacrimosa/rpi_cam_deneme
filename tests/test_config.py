from pathlib import Path

from rpicam.config import load_config


def test_defaults_match_spec():
    c = load_config(None)
    assert (c.tracker.iou_threshold, c.tracker.min_hits, c.tracker.max_missed) == (0.3, 5, 10)
    assert (c.proposal.min_area_frac, c.proposal.max_area_frac, c.proposal.work_width) == (0.005, 0.40, 320)
    assert (c.memory.t_same, c.memory.t_type, c.memory.add_view_below, c.memory.max_views) == (0.85, 0.70, 0.95, 20)
    assert c.memory.db_path == Path("data/memory/memory.sqlite")
    assert (c.oracle.model, c.oracle.effort) == ("claude-haiku-5-5", "low")
    assert (c.oracle.max_queue, c.oracle.min_interval_s, c.oracle.daily_limit) == (5, 2.0, 200)
    assert (c.oracle.crop_pad_frac, c.oracle.max_side_px) == (0.15, 512)
    assert c.camera.main_size == (640, 480)


def test_toml_overrides_one_field(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[oracle]\nmodel = "claude-opus-5-5"\n')
    c = load_config(p)
    assert c.oracle.model == "claude-opus-5-5" and c.oracle.daily_limit == 200


def test_missing_file_gives_defaults(tmp_path):
    assert load_config(tmp_path / "yok.toml").oracle.model == "claude-haiku-5-5"
