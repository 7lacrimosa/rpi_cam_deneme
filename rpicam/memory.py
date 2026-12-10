"""Kalıcı nesne hafızası: SQLite + bellekteki vektör matrisi ile kosinüs eşleştirme."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .config import MemoryConfig

_SCHEMA = """
CREATE TABLE IF NOT EXISTS objects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    is_object INTEGER NOT NULL,
    description TEXT NOT NULL,
    first_seen REAL NOT NULL,
    last_seen REAL NOT NULL,
    seen_count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS views (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    object_id INTEGER NOT NULL REFERENCES objects(id),
    vec BLOB NOT NULL,
    created REAL NOT NULL
);
"""


@dataclass
class Match:
    object_id: int
    name: str
    category: str
    is_object: bool
    similarity: float


def classify(sim: float, cfg: MemoryConfig) -> Literal["same", "type", "new"]:
    if sim >= cfg.t_same:
        return "same"
    if sim >= cfg.t_type:
        return "type"
    return "new"


def _norm(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, np.float32).ravel()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class Memory:
    def __init__(self, cfg: MemoryConfig):
        self.cfg = cfg
        self.dir = cfg.db_path.parent
        (self.dir / "thumbs").mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cfg.db_path)
        self.db.executescript(_SCHEMA)
        self._objects: dict[int, tuple[str, str, bool]] = {
            oid: (name, cat, bool(io))
            for oid, name, cat, io in self.db.execute("SELECT id, name, category, is_object FROM objects")
        }
        rows = self.db.execute("SELECT object_id, vec FROM views ORDER BY id").fetchall()
        self._view_ids = [oid for oid, _ in rows]
        self._vecs = np.stack([np.frombuffer(b, np.float32) for _, b in rows]) if rows else None

    def _append_vec(self, oid: int, v: np.ndarray, now: float) -> None:
        self.db.execute("INSERT INTO views (object_id, vec, created) VALUES (?, ?, ?)", (oid, v.tobytes(), now))
        self._view_ids.append(oid)
        self._vecs = v[None, :] if self._vecs is None else np.vstack([self._vecs, v])

    def match(self, vec: np.ndarray) -> Match | None:
        if self._vecs is None:
            return None
        sims = self._vecs @ _norm(vec)
        i = int(np.argmax(sims))
        oid = self._view_ids[i]
        name, cat, is_obj = self._objects[oid]
        return Match(oid, name, cat, is_obj, float(sims[i]))

    def add_object(self, name: str, category: str, is_object: bool, description: str,
                   vec: np.ndarray, thumb_jpeg: bytes | None) -> int:
        now = time.time()
        cur = self.db.execute(
            "INSERT INTO objects (name, category, is_object, description, first_seen, last_seen, seen_count)"
            " VALUES (?, ?, ?, ?, ?, ?, 1)",
            (name, category, int(is_object), description, now, now),
        )
        oid = int(cur.lastrowid)
        self._objects[oid] = (name, category, is_object)
        self._append_vec(oid, _norm(vec), now)
        self.db.commit()
        if thumb_jpeg:
            (self.dir / "thumbs" / f"{oid}.jpg").write_bytes(thumb_jpeg)
        return oid

    def add_view(self, object_id: int, vec: np.ndarray) -> bool:
        if self._view_ids.count(object_id) >= self.cfg.max_views:
            return False
        self._append_vec(object_id, _norm(vec), time.time())
        self.db.commit()
        return True

    def mark_seen(self, object_id: int) -> None:
        self.db.execute(
            "UPDATE objects SET last_seen = ?, seen_count = seen_count + 1 WHERE id = ?",
            (time.time(), object_id),
        )
        self.db.commit()

    def seen_count(self, object_id: int) -> int:
        row = self.db.execute("SELECT seen_count FROM objects WHERE id = ?", (object_id,)).fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        self.db.close()
