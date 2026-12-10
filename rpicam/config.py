"""Ayarlar: varsayılanlar tasarım belgesinden gelir, TOML dosyası istenen alanları ezer."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass
class ProposalConfig:
    work_width: int = 320
    min_area_frac: float = 0.005
    max_area_frac: float = 0.40
    max_aspect: float = 6.0
    blur_ksize: int = 5
    canny_low: int = 50
    canny_high: int = 150
    morph_ksize: int = 5
    merge_iou: float = 0.5


@dataclass
class TrackerConfig:
    iou_threshold: float = 0.3
    min_hits: int = 5
    max_missed: int = 10


@dataclass
class MemoryConfig:
    db_path: Path = Path("data/memory/memory.sqlite")
    t_same: float = 0.85
    t_type: float = 0.70
    add_view_below: float = 0.95
    max_views: int = 20


@dataclass
class OracleConfig:
    model: str = "claude-haiku-5-5"
    effort: str = "low"
    max_queue: int = 5
    min_interval_s: float = 2.0
    daily_limit: int = 200
    crop_pad_frac: float = 0.15
    max_side_px: int = 512
    counter_path: Path = Path("data/oracle_counter.json")


@dataclass
class CameraConfig:
    main_size: tuple[int, int] = (640, 480)
    model: str = "/usr/share/imx500-models/imx500_network_ssd_mobilenetv2_fpnlite_320x320_pp.rpk"
    labels_path: Path = Path("assets/coco_labels.txt")
    threshold: float = 0.55
    embedder_path: Path = Path("models/embedder.onnx")


@dataclass
class Config:
    proposal: ProposalConfig = field(default_factory=ProposalConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    oracle: OracleConfig = field(default_factory=OracleConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)


def _apply(section, values: dict) -> None:
    for f in fields(section):
        if f.name not in values:
            continue
        current = getattr(section, f.name)
        v = values[f.name]
        if isinstance(current, Path):
            v = Path(v)
        elif isinstance(current, tuple):
            v = tuple(v)
        setattr(section, f.name, v)


def load_config(path: Path | None) -> Config:
    cfg = Config()
    if path is None or not Path(path).exists():
        return cfg
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    for f in fields(cfg):
        if f.name in data:
            _apply(getattr(cfg, f.name), data[f.name])
    return cfg
