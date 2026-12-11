"""FaceService: biến vector đã thu thập thành kết quả enroll / search (spec §6) và ghi log attempt."""
from __future__ import annotations

import hashlib
import threading
import uuid
from pathlib import Path

from .config import Settings
from .db import Repo
from .matcher import score_all
from .pipeline.batch import Collected
from .pipeline.types import FrameCode, RejectCode

Save = tuple[bytes, bool, "str | None", "float | None", "float | None"]   # (jpeg, accepted, reason, norm, det_score)


class FaceExists(Exception):
    pass


def user_dir(user_id: str) -> str:
    """Thư mục ảnh đăng ký: không bao giờ dùng user_id trong đường dẫn (spec §3.1)."""
    return "enroll/" + hashlib.sha256(user_id.encode()).hexdigest()[:16]


class FaceService:
    def __init__(self, s: Settings, repo: Repo, images_root: Path):
        self.s, self.repo, self.images_root = s, repo, images_root
        self.mv = s.model_version
        self._lock = threading.Lock()

    # ---- helpers
    def _save_image(self, rel: str, data: bytes) -> str:
        p = self.images_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return rel

    def _names(self) -> dict[str, str]:
        return {u["user_id"]: u["name"] for u in self.repo.list_users(self.mv)}

    def _has_template(self, user_id: str) -> bool:
        return user_id in self.repo.current_templates(self.mv)

    @staticmethod
    def _quality(c: Collected) -> dict:
        return {"frames_used": len(c.used), "norm": round(float(c.norm), 2)}

    # ---- enroll
    def enroll_conflict(self, user_id: str, overwrite: bool) -> RejectCode | None:
        if not overwrite and self._has_template(user_id):
            return RejectCode.FACE_EXISTS
        return None

    def enroll(self, user_id: str, name: str, overwrite: bool, c: Collected, saves: list[Save]) -> dict:
        with self._lock:
            if self.enroll_conflict(user_id, overwrite):
                raise FaceExists(user_id)
            user = self.repo.get_user(user_id)
            created = user is None
            if created:
                self.repo.create_user(user_id, name or user_id)
                user = self.repo.get_user(user_id)
            tid = self.repo.save_template(user_id, self.mv, c.vector, len(c.used))
        batch = uuid.uuid4().hex
        base = user_dir(user_id)
        for i, (jpeg, accepted, reason, norm, det_score) in enumerate(saves):
            rel = self._save_image(f"{base}/{batch}_{i}.jpg", jpeg)
            self.repo.add_enroll_frame(user_id, rel, accepted, reason, norm, det_score)
        return {"mode": "enroll", "status": "enrolled", "user_id": user_id, "name": user["name"],
                "created": created, "template_id": tid, "quality": self._quality(c)}

    # ---- search
    def _snapshot(self) -> tuple[dict, dict[str, int]]:
        cur = self.repo.current_templates(self.mv)
        return cur, {pid: tid for pid, (tid, _) in cur.items()}

    def search(self, c: Collected, best_jpeg: bytes | None, top_k: int, user_ids: list[str] | None) -> dict:
        cur, snap = self._snapshot()
        scores = score_all(c.vector, cur)
        top = scores[0] if scores else None
        image_path = self._save_image(f"attempts/{uuid.uuid4().hex}.jpg", best_jpeg) if best_jpeg else None
        aid = self.repo.add_attempt(
            model_version=self.mv, true_user_id=None, status="scored", reject_reason=None,
            query_embedding=c.vector, query_norm=c.norm, top1_user_id=top.user_id if top else None,
            top1_score=top.score if top else None, scores=scores, threshold_at_time=self.s.threshold,
            image_path=image_path, label_template_id=None, labeled=False, templates=snap)
        if user_ids is not None:
            allowed = set(user_ids)
            scores = [e for e in scores if e.user_id in allowed]
        name_of = self._names()
        results = [{"user_id": e.user_id, "name": name_of.get(e.user_id), "score": round(e.score, 4)}
                   for e in scores[:top_k]]
        matched = results[0] if results and results[0]["score"] >= self.s.threshold else None
        return {"mode": "search", "search_id": aid, "status": "matched" if matched else "no_match",
                "matched": matched, "threshold": self.s.threshold, "results": results,
                "quality": self._quality(c)}

    def log_rejected_search(self, main_reason: FrameCode, norm: float | None, best_jpeg: bytes | None) -> int:
        _, snap = self._snapshot()
        image_path = self._save_image(f"attempts/{uuid.uuid4().hex}.jpg", best_jpeg) if best_jpeg else None
        return self.repo.add_attempt(
            model_version=self.mv, true_user_id=None, status="rejected", reject_reason=main_reason.value,
            query_embedding=None, query_norm=norm, top1_user_id=None, top1_score=None, scores=[],
            threshold_at_time=self.s.threshold, image_path=image_path, label_template_id=None,
            labeled=False, templates=snap)

    # ---- list / delete
    def list_faces(self) -> list[dict]:
        return [{"user_id": u["user_id"], "name": u["name"], "created_at": u["created_at"],
                 "template_id": u["template_id"]}
                for u in self.repo.list_users(self.mv) if u["template_id"] is not None]

    def delete(self, user_id: str) -> bool:
        if self.repo.get_user(user_id) is None:
            return False
        for rel in self.repo.delete_user(user_id):
            p = (self.images_root / rel).resolve()
            if p.is_relative_to(self.images_root):
                p.unlink(missing_ok=True)
        d = self.images_root / user_dir(user_id)
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
        return True
