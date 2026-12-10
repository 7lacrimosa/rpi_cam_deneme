"""Kutu yardımcıları. Kutular her yerde (x, y, w, h) biçiminde, int pikseldir."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Box = tuple[int, int, int, int]


@dataclass
class Detection:
    box: Box
    source: Literal["coco", "proposal"]
    label: str | None = None
    score: float = 1.0


def _intersection(a: Box, b: Box) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = min(ax + aw, bx + bw) - max(ax, bx)
    h = min(ay + ah, by + bh) - max(ay, by)
    return max(w, 0) * max(h, 0)


def iou(a: Box, b: Box) -> float:
    inter = _intersection(a, b)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def containment(inner: Box, outer: Box) -> float:
    area = inner[2] * inner[3]
    return _intersection(inner, outer) / area if area > 0 else 0.0


def crop_with_pad(frame: np.ndarray, box: Box, pad_frac: float) -> np.ndarray | None:
    x, y, w, h = box
    px, py = round(w * pad_frac), round(h * pad_frac)
    fh, fw = frame.shape[:2]
    x0, y0 = max(x - px, 0), max(y - py, 0)
    x1, y1 = min(x + w + px, fw), min(y + h + py, fh)
    if x1 <= x0 or y1 <= y0:
        return None
    return frame[y0:y1, x0:x1]
