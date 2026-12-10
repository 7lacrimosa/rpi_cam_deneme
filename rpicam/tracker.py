"""Basit IoU takipçisi: her kaynak (coco / proposal) kendi içinde eşleştirilir."""

from __future__ import annotations

from dataclasses import dataclass

from .config import TrackerConfig
from .geometry import Box, Detection, iou

__all__ = ["Detection", "Track", "Tracker"]


@dataclass
class Track:
    id: int
    box: Box
    source: str
    label: str | None
    hits: int
    missed: int
    min_hits: int = 5

    @property
    def stable(self) -> bool:
        return self.hits >= self.min_hits


class Tracker:
    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self._tracks: dict[int, Track] = {}
        self._next_id = 1
        self.removed_ids: list[int] = []

    def update(self, dets: list[Detection]) -> list[Track]:
        self.removed_ids = []
        seen: list[Track] = []
        for source in {d.source for d in dets} | {t.source for t in self._tracks.values()}:
            seen += self._update_source(source, [d for d in dets if d.source == source])
        for tid in [tid for tid, t in self._tracks.items() if t.missed > self.cfg.max_missed]:
            del self._tracks[tid]
            self.removed_ids.append(tid)
        return sorted(seen, key=lambda t: t.id)

    def _update_source(self, source: str, dets: list[Detection]) -> list[Track]:
        tracks = [t for t in self._tracks.values() if t.source == source]
        pairs = sorted(
            ((iou(t.box, d.box), ti, di) for ti, t in enumerate(tracks) for di, d in enumerate(dets)),
            reverse=True,
        )
        used_t: set[int] = set()
        used_d: set[int] = set()
        seen: list[Track] = []
        for score, ti, di in pairs:
            if score < self.cfg.iou_threshold:
                break
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t, d = tracks[ti], dets[di]
            t.box, t.label, t.hits, t.missed = d.box, d.label, t.hits + 1, 0
            seen.append(t)
        for ti, t in enumerate(tracks):
            if ti not in used_t:
                t.missed += 1
        for di, d in enumerate(dets):
            if di not in used_d:
                t = Track(self._next_id, d.box, source, d.label, 1, 0, self.cfg.min_hits)
                self._tracks[t.id] = t
                self._next_id += 1
                seen.append(t)
        return seen
