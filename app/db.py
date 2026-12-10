"""Lưu trữ SQLite: người, template, frame đăng ký, log các lần nhận diện."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .matcher import ScoreEntry

UNSET = object()

SCHEMA = """
CREATE TABLE IF NOT EXISTS persons(
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS templates(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
  model_version TEXT NOT NULL, embedding BLOB NOT NULL, n_frames INTEGER NOT NULL,
  created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS enroll_frames(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
  path TEXT NOT NULL, accepted INTEGER NOT NULL, reject_reason TEXT,
  norm REAL, det_score REAL, created_at TEXT NOT NULL);
-- true_person_id cố ý không có FK: xoá người vẫn giữ attempt (đánh excluded) để xem lại.
CREATE TABLE IF NOT EXISTS attempts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, model_version TEXT NOT NULL,
  true_person_id INTEGER, status TEXT NOT NULL CHECK(status IN ('scored','rejected')),
  reject_reason TEXT, query_embedding BLOB, query_norm REAL,
  top1_person_id INTEGER, top1_score REAL, scores_json TEXT,
  threshold_at_time REAL NOT NULL, image_path TEXT, excluded INTEGER NOT NULL DEFAULT 0,
  label_template_id INTEGER, labeled INTEGER NOT NULL DEFAULT 1, templates_json TEXT);
CREATE INDEX IF NOT EXISTS idx_templates_pm ON templates(person_id, model_version);
CREATE INDEX IF NOT EXISTS idx_attempts_mv ON attempts(model_version);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _blob(v: np.ndarray | None) -> bytes | None:
    return None if v is None else np.asarray(v, np.float32).tobytes()


class Repo:
    def __init__(self, db_path: Path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(attempts)")}
            if "label_template_id" not in cols:  # DB tạo trước khi có cột này
                self._conn.execute("ALTER TABLE attempts ADD COLUMN label_template_id INTEGER")
            if "labeled" not in cols:  # dòng cũ đều đã được gắn nhãn lúc quét
                self._conn.execute("ALTER TABLE attempts ADD COLUMN labeled INTEGER NOT NULL DEFAULT 1")
            if "templates_json" not in cols:
                self._conn.execute("ALTER TABLE attempts ADD COLUMN templates_json TEXT")
            self._conn.commit()

    def _exec(self, sql: str, params=()) -> sqlite3.Cursor:
        with self._lock, self._conn:
            return self._conn.execute(sql, params)

    def _all(self, sql: str, params=()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    # --- persons ---
    def create_person(self, name: str) -> int:
        return self._exec("INSERT INTO persons(name, created_at) VALUES(?, ?)", (name.strip(), _now())).lastrowid

    def list_persons(self, model_version: str) -> list[dict]:
        rows = self._all(
            "SELECT p.id, p.name, p.created_at, t.id AS template_id FROM persons p "
            "LEFT JOIN templates t ON t.person_id = p.id AND t.model_version = ? ORDER BY p.id",
            (model_version,))
        return [dict(r) for r in rows]

    def get_person(self, person_id: int) -> dict | None:
        rows = self._all("SELECT id, name, created_at FROM persons WHERE id = ?", (person_id,))
        return dict(rows[0]) if rows else None

    def delete_person(self, person_id: int) -> list[str]:
        with self._lock, self._conn:
            c = self._conn
            paths = [r[0] for r in c.execute("SELECT path FROM enroll_frames WHERE person_id = ?", (person_id,))]
            c.execute("UPDATE attempts SET excluded = 1 WHERE true_person_id = ?", (person_id,))
            c.execute("DELETE FROM persons WHERE id = ?", (person_id,))  # cascade templates + enroll_frames
        return paths

    # --- templates ---
    def save_template(self, person_id: int, model_version: str, vector: np.ndarray, n_frames: int) -> int:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM templates WHERE person_id = ? AND model_version = ?",
                               (person_id, model_version))
            return self._conn.execute(
                "INSERT INTO templates(person_id, model_version, embedding, n_frames, created_at) "
                "VALUES(?, ?, ?, ?, ?)", (person_id, model_version, _blob(vector), n_frames, _now())).lastrowid

    def current_templates(self, model_version: str) -> dict[int, tuple[int, np.ndarray]]:
        rows = self._all("SELECT id, person_id, embedding FROM templates WHERE model_version = ?", (model_version,))
        return {r["person_id"]: (r["id"], np.frombuffer(r["embedding"], np.float32).copy()) for r in rows}

    # --- enroll frames ---
    def add_enroll_frame(self, person_id: int, path: str, accepted: bool, reject_reason: str | None,
                         norm: float | None, det_score: float | None) -> int:
        return self._exec(
            "INSERT INTO enroll_frames(person_id, path, accepted, reject_reason, norm, det_score, created_at) "
            "VALUES(?, ?, ?, ?, ?, ?, ?)",
            (person_id, path, int(accepted), reject_reason, norm, det_score, _now())).lastrowid

    # --- attempts ---
    def add_attempt(self, *, model_version: str, true_person_id: int | None, status: str,
                    reject_reason: str | None, query_embedding: np.ndarray | None, query_norm: float | None,
                    top1_person_id: int | None, top1_score: float | None, scores: list[ScoreEntry],
                    threshold_at_time: float, image_path: str | None,
                    label_template_id: int | None = None, labeled: bool = True,
                    templates: dict[int, int] | None = None) -> int:
        """templates: ảnh chụp {person_id: template_id} hiện hành lúc quét (để gắn nhãn về sau)."""
        templates_json = None if templates is None else json.dumps({str(k): int(v) for k, v in templates.items()})
        scores_json = json.dumps([{"person_id": e.person_id, "template_id": e.template_id, "score": e.score}
                                  for e in scores])
        return self._exec(
            "INSERT INTO attempts(created_at, model_version, true_person_id, status, reject_reason, "
            "query_embedding, query_norm, top1_person_id, top1_score, scores_json, threshold_at_time, image_path, "
            "label_template_id, labeled, templates_json) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (_now(), model_version, true_person_id, status, reject_reason, _blob(query_embedding), query_norm,
             top1_person_id, top1_score, scores_json, threshold_at_time, image_path, label_template_id,
             int(bool(labeled)), templates_json)).lastrowid

    @staticmethod
    def _attempt_dict(r: sqlite3.Row) -> dict:
        d = dict(r)
        d.pop("query_embedding", None)
        d["scores"] = [ScoreEntry(int(s["person_id"]), int(s["template_id"]), float(s["score"]))
                       for s in json.loads(d.pop("scores_json") or "[]")]
        d["excluded"] = bool(d["excluded"])
        d["labeled"] = bool(d["labeled"])
        tj = d.pop("templates_json")
        d["templates"] = None if tj is None else {int(k): int(v) for k, v in json.loads(tj).items()}
        return d

    def list_attempts(self, model_version: str) -> list[dict]:
        rows = self._all("SELECT * FROM attempts WHERE model_version = ? ORDER BY id DESC", (model_version,))
        return [self._attempt_dict(r) for r in rows]

    def get_attempt(self, attempt_id: int) -> dict | None:
        rows = self._all("SELECT * FROM attempts WHERE id = ?", (attempt_id,))
        return self._attempt_dict(rows[0]) if rows else None

    def update_attempt(self, attempt_id: int, *, true_person_id=UNSET, excluded=UNSET, labeled=UNSET,
                       label_template_id=UNSET) -> None:
        sets, params = [], []
        if labeled is not UNSET:
            sets.append("labeled = ?"); params.append(int(bool(labeled)))
        if label_template_id is not UNSET:
            sets.append("label_template_id = ?"); params.append(label_template_id)
        if true_person_id is not UNSET:
            sets.append("true_person_id = ?"); params.append(true_person_id)
        if excluded is not UNSET:
            sets.append("excluded = ?"); params.append(int(bool(excluded)))
        if sets:
            self._exec(f"UPDATE attempts SET {', '.join(sets)} WHERE id = ?", (*params, attempt_id))
