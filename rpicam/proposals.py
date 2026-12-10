"""Bilinmeyen nesne adayları (yol A): kenar + kontur ile "nesneye benzeyen" bölgeler.

Arayüz `find_candidates(kare) -> kutular` sabit tutulur; ileride kamerada çalışan
sınıf ayırt etmeyen bir modele (yol C) geçilirse yalnızca bu dosya değişir.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import ProposalConfig
from .geometry import Box, containment, iou


def _merge(boxes: list[Box], thr: float) -> list[Box]:
    boxes = list(boxes)
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if iou(a, b) > thr or containment(a, b) > 0.9 or containment(b, a) > 0.9:
                    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                    boxes[i] = (x0, y0, x1 - x0, y1 - y0)
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return boxes


def find_candidates(frame_bgr: np.ndarray, cfg: ProposalConfig) -> list[Box]:
    fh, fw = frame_bgr.shape[:2]
    scale = cfg.work_width / fw
    small = cv2.resize(frame_bgr, (cfg.work_width, max(1, round(fh * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (cfg.blur_ksize, cfg.blur_ksize), 0)
    edges = cv2.Canny(gray, cfg.canny_low, cfg.canny_high)
    kernel = np.ones((cfg.morph_ksize, cfg.morph_ksize), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    edges = cv2.dilate(edges, kernel)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    sh, sw = edges.shape[:2]
    frame_area = sw * sh
    boxes: list[Box] = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        frac = (w * h) / frame_area
        if not (cfg.min_area_frac <= frac <= cfg.max_area_frac):
            continue
        if max(w / h, h / w) > cfg.max_aspect:
            continue
        boxes.append((x, y, w, h))

    out: list[Box] = []
    for x, y, w, h in _merge(boxes, cfg.merge_iou):
        x0, y0 = int(round(x / scale)), int(round(y / scale))
        x1, y1 = min(int(round((x + w) / scale)), fw), min(int(round((y + h) / scale)), fh)
        out.append((x0, y0, x1 - x0, y1 - y0))
    return out


def filter_known(cands: list[Box], known: list[Box], iou_thr: float = 0.3, contain_thr: float = 0.6) -> list[Box]:
    return [
        c for c in cands
        if not any(iou(c, k) > iou_thr or containment(c, k) > contain_thr for k in known)
    ]
