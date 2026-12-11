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
CREATE TABLE IF NOT EXISTS users(
  user_id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS templates(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
  model_version TEXT NOT NULL, embedding BLOB NOT NULL, n_frames INTEGER NOT NULL,
  created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS enroll_frames(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
  path TEXT NOT NULL, accepted INTEGER NOT NULL, reject_reason TEXT,
  norm REAL, det_score REAL, created_at TEXT NOT NULL);
-- true_user_id cố ý không có FK: xoá user vẫn giữ attempt (đánh excluded) để xem lại.
CREATE TABLE IF NOT EXISTS attempts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, model_version TEXT NOT NULL,
  true_user_id TEXT, status TEXT NOT NULL CHECK(status IN ('scored','rejected')),
  reject_reason TEXT, query_embedding BLOB, query_norm REAL,
  top1_user_id TEXT, top1_score REAL, scores_json TEXT,
  threshold_at_time REAL NOT NULL, image_path TEXT, excluded INTEGER NOT NULL DEFAULT 0,
  label_template_id INTEGER, labeled INTEGER NOT NULL DEFAULT 1, templates_json TEXT);
CREATE INDEX IF NOT EXISTS idx_templates_um ON templates(user_id, model_version);
CREATE INDEX IF NOT EXISTS idx_attempts_mv ON attempts(model_version);
"""

ATTEMPT_COLS = ("id", "created_at", "model_version", "true_user_id", "status", "reject_reason", "query_embedding",
                "query_norm", "top1_user_id", "top1_score", "scores_json", "threshold_at_time", "image_path",
                "excluded", "label_template_id", "labeled", "templates_json")


def _str_id(v) -> str | None:
    return None if v is None else str(v)


def _migrate_legacy(c: sqlite3.Connection) -> None:
    """DB kiểu cũ (bảng persons, id số nguyên) → bảng users với user_id = str(id cũ). Một transaction."""
    c.execute("BEGIN")
    try:
        cols = {r[1] for r in c.execute("PRAGMA table_info(attempts)")}
        for t in ("templates", "enroll_frames", "attempts", "persons"):
            c.execute(f"ALTER TABLE {t} RENAME TO _legacy_{t}")
        c.execute("DROP INDEX IF EXISTS idx_templates_pm")
        c.execute("DROP INDEX IF EXISTS idx_attempts_mv")
        for stmt in SCHEMA.split(";"):
            if stmt.strip():
                c.execute(stmt)
        c.execute("INSERT INTO users(user_id, name, created_at) "
                  "SELECT CAST(id AS TEXT), name, created_at FROM _legacy_persons")
        c.execute("INSERT INTO templates(id, user_id, model_version, embedding, n_frames, created_at) "
                  "SELECT id, CAST(person_id AS TEXT), model_version, embedding, n_frames, created_at "
                  "FROM _legacy_templates")
        c.execute("INSERT INTO enroll_frames(id, user_id, path, accepted, reject_reason, norm, det_score, created_at) "
                  "SELECT id, CAST(person_id AS TEXT), path, accepted, reject_reason, norm, det_score, created_at "
                  "FROM _legacy_enroll_frames")
        c.row_factory = sqlite3.Row
        for r in c.execute("SELECT * FROM _legacy_attempts ORDER BY id").fetchall():
            scores = [{"user_id": str(s["person_id"]), "template_id": s["template_id"], "score": s["score"]}
                      for s in json.loads(r["scores_json"] or "[]")]
            row = {
                **{k: r[k] for k in ("id", "created_at", "model_version", "status", "reject_reason",
                                     "query_embedding", "query_norm", "top1_score", "threshold_at_time",
                                     "image_path", "excluded")},
                "true_user_id": _str_id(r["true_person_id"]), "top1_user_id": _str_id(r["top1_person_id"]),
                "scores_json": json.dumps(scores),
                "label_template_id": r["label_template_id"] if "label_template_id" in cols else None,
                "labeled": r["labeled"] if "labeled" in cols else 1,  # dòng cũ đều đã gắn nhãn lúc quét
                "templates_json": r["templates_json"] if "templates_json" in cols else None,
            }
            c.execute(f"INSERT INTO attempts({', '.join(ATTEMPT_COLS)}) VALUES({', '.join('?' * len(ATTEMPT_COLS))})",
                      [row[k] for k in ATTEMPT_COLS])
        for t in ("attempts", "enroll_frames", "templates", "persons"):
            c.execute(f"DROP TABLE _legacy_{t}")
        c.execute("COMMIT")
    except Exception:
        c.execute("ROLLBACK")
        raise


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
            c = self._conn
            c.isolation_level = None  # tự quản lý transaction khi migrate
            if c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='persons'").fetchone():
                _migrate_legacy(c)
            c.row_factory = sqlite3.Row
            c.isolation_level = ""
            c.execute("PRAGMA foreign_keys=ON")
            c.executescript(SCHEMA)
            c.commit()

    def _exec(self, sql: str, params=()) -> sqlite3.Cursor:
        with self._lock, self._conn:
            return self._conn.execute(sql, params)

    def _all(self, sql: str, params=()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    # --- users ---
    def create_user(self, user_id: str, name: str) -> None:
        """IntegrityError nếu user_id đã tồn tại."""
        self._exec("INSERT INTO users(user_id, name, created_at) VALUES(?, ?, ?)", (user_id, name.strip(), _now()))

    def list_users(self, model_version: str) -> list[dict]:
        rows = self._all(
            "SELECT u.user_id, u.name, u.created_at, t.id AS template_id FROM users u "
            "LEFT JOIN templates t ON t.user_id = u.user_id AND t.model_version = ? ORDER BY u.created_at, u.rowid",
            (model_version,))
        return [dict(r) for r in rows]

    def get_user(self, user_id: str) -> dict | None:
        rows = self._all("SELECT user_id, name, created_at FROM users WHERE user_id = ?", (user_id,))
        return dict(rows[0]) if rows else None

    def delete_user(self, user_id: str) -> list[str]:
        with self._lock, self._conn:
            c = self._conn
            paths = [r[0] for r in c.execute("SELECT path FROM enroll_frames WHERE user_id = ?", (user_id,))]
            c.execute("UPDATE attempts SET excluded = 1 WHERE true_user_id = ?", (user_id,))
            c.execute("DELETE FROM users WHERE user_id = ?", (user_id,))  # cascade templates + enroll_frames
        return paths

    # --- templates ---
    def save_template(self, user_id: str, model_version: str, vector: np.ndarray, n_frames: int) -> int:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM templates WHERE user_id = ? AND model_version = ?",
                               (user_id, model_version))
            return self._conn.execute(
                "INSERT INTO templates(user_id, model_version, embedding, n_frames, created_at) "
                "VALUES(?, ?, ?, ?, ?)", (user_id, model_version, _blob(vector), n_frames, _now())).lastrowid

    def current_templates(self, model_version: str) -> dict[str, tuple[int, np.ndarray]]:
        rows = self._all("SELECT id, user_id, embedding FROM templates WHERE model_version = ?", (model_version,))
        return {r["user_id"]: (r["id"], np.frombuffer(r["embedding"], np.float32).copy()) for r in rows}

    # --- enroll frames ---
    def add_enroll_frame(self, user_id: str, path: str, accepted: bool, reject_reason: str | None,
                         norm: float | None, det_score: float | None) -> int:
        return self._exec(
            "INSERT INTO enroll_frames(user_id, path, accepted, reject_reason, norm, det_score, created_at) "
            "VALUES(?, ?, ?, ?, ?, ?, ?)",
            (user_id, path, int(accepted), reject_reason, norm, det_score, _now())).lastrowid

    # --- attempts ---
    def add_attempt(self, *, model_version: str, true_user_id: str | None, status: str,
                    reject_reason: str | None, query_embedding: np.ndarray | None, query_norm: float | None,
                    top1_user_id: str | None, top1_score: float | None, scores: list[ScoreEntry],
                    threshold_at_time: float, image_path: str | None,
                    label_template_id: int | None = None, labeled: bool = True,
                    templates: dict[str, int] | None = None) -> int:
        """templates: ảnh chụp {user_id: template_id} hiện hành lúc quét (để gắn nhãn về sau)."""
        templates_json = None if templates is None else json.dumps({str(k): int(v) for k, v in templates.items()})
        scores_json = json.dumps([{"user_id": e.user_id, "template_id": e.template_id, "score": e.score}
                                  for e in scores])
        return self._exec(
            "INSERT INTO attempts(created_at, model_version, true_user_id, status, reject_reason, "
            "query_embedding, query_norm, top1_user_id, top1_score, scores_json, threshold_at_time, image_path, "
            "label_template_id, labeled, templates_json) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (_now(), model_version, true_user_id, status, reject_reason, _blob(query_embedding), query_norm,
             top1_user_id, top1_score, scores_json, threshold_at_time, image_path, label_template_id,
             int(bool(labeled)), templates_json)).lastrowid

    @staticmethod
    def _attempt_dict(r: sqlite3.Row) -> dict:
        d = dict(r)
        d.pop("query_embedding", None)
        d["scores"] = [ScoreEntry(str(s["user_id"]), int(s["template_id"]), float(s["score"]))
                       for s in json.loads(d.pop("scores_json") or "[]")]
        d["excluded"] = bool(d["excluded"])
        d["labeled"] = bool(d["labeled"])
        tj = d.pop("templates_json")
        d["templates"] = None if tj is None else {str(k): int(v) for k, v in json.loads(tj).items()}
        return d

    def list_attempts(self, model_version: str) -> list[dict]:
        rows = self._all("SELECT * FROM attempts WHERE model_version = ? ORDER BY id DESC", (model_version,))
        return [self._attempt_dict(r) for r in rows]

    def get_attempt(self, attempt_id: int) -> dict | None:
        rows = self._all("SELECT * FROM attempts WHERE id = ?", (attempt_id,))
        return self._attempt_dict(rows[0]) if rows else None

    def update_attempt(self, attempt_id: int, *, true_user_id=UNSET, excluded=UNSET, labeled=UNSET,
                       label_template_id=UNSET) -> None:
        sets, params = [], []
        if labeled is not UNSET:
            sets.append("labeled = ?"); params.append(int(bool(labeled)))
        if label_template_id is not UNSET:
            sets.append("label_template_id = ?"); params.append(label_template_id)
        if true_user_id is not UNSET:
            sets.append("true_user_id = ?"); params.append(true_user_id)
        if excluded is not UNSET:
            sets.append("excluded = ?"); params.append(int(bool(excluded)))
        if sets:
            self._exec(f"UPDATE attempts SET {', '.join(sets)} WHERE id = ?", (*params, attempt_id))
