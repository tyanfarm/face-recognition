"""REST API + phục vụ trang tĩnh."""
from __future__ import annotations

import re
import sqlite3
import uuid
from pathlib import Path

from fastapi import Body, FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .config import Settings
from .db import Repo
from .matcher import ScoreEntry, score_all
from .metrics import AttemptForStats, compute_stats
from .pipeline.quality import main_reject_reason
from .pipeline.types import MESSAGES, ProcessResult, RejectCode


USER_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@-]{0,63}")


def parse_user_id(v) -> str | None:
    """user_id do hệ thống bên ngoài cấp: chuỗi an toàn cho đường dẫn, hoặc số nguyên (đổi sang chuỗi)."""
    if isinstance(v, int) and not isinstance(v, bool):
        v = str(v)
    if isinstance(v, str) and USER_ID_RE.fullmatch(v):
        return v
    return None


def err(status: int, code: RejectCode, **extra) -> JSONResponse:
    return JSONResponse({"code": code.value, "message": MESSAGES[code], **extra}, status_code=status)


def create_app(settings: Settings, pipeline=None, repo=None) -> FastAPI:
    if pipeline is None:
        from .pipeline.service import FacePipeline
        pipeline = FacePipeline(settings)
    if repo is None:
        repo = Repo(settings.data_dir / "app.db")
    images_root = (settings.data_dir / "images").resolve()
    images_root.mkdir(parents=True, exist_ok=True)
    mv = settings.model_version

    app = FastAPI(title="Face recognition eval")
    app.state.pipeline, app.state.repo = pipeline, repo

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        return JSONResponse({"code": "INVALID_REQUEST", "message": "Yêu cầu không hợp lệ",
                             "detail": exc.errors()}, status_code=422)

    # ---------- helpers ----------
    def save_image(rel: str, data: bytes) -> str:
        p = images_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return rel

    async def read_images(images: list[UploadFile] | None) -> list[bytes] | JSONResponse:
        images = images or []
        if not images:
            return err(422, RejectCode.NOT_ENOUGH_GOOD_FRAMES)
        if len(images) > settings.max_images:
            return err(422, RejectCode.TOO_MANY_IMAGES)
        return [await f.read() for f in images]

    def names() -> dict[str, str]:
        return {u["user_id"]: u["name"] for u in repo.list_users(mv)}

    def top5(scores: list[ScoreEntry], name_of: dict[str, str]) -> list[dict]:
        return [{"user_id": e.user_id, "name": name_of.get(e.user_id), "score": e.score} for e in scores[:5]]

    def is_stale(a: dict, cur: dict[str, int]) -> bool:
        pid = a["true_user_id"]
        if pid is None:
            return False
        if a["status"] == "rejected":
            return a.get("label_template_id") is None or cur.get(pid) != a["label_template_id"]
        return not any(e.user_id == pid and cur.get(pid) == e.template_id for e in a["scores"])

    def candidate_ids(a: dict) -> list[str]:
        """Người có thể gắn nhãn: ảnh chụp template lúc quét; dòng cũ không có ảnh chụp → người trong scores."""
        if a.get("templates") is not None:
            return sorted(a["templates"])
        return [e.user_id for e in a["scores"]]

    def label_template(a: dict, pid: str | None) -> int | None:
        """Template của người được gắn nhãn tại thời điểm quét (không phải hiện tại)."""
        if pid is None:
            return None
        if a.get("templates") is not None:
            return a["templates"].get(pid)
        return next((e.template_id for e in a["scores"] if e.user_id == pid), a.get("label_template_id"))

    def public_frames(r: ProcessResult) -> list[dict]:
        return [f.to_public() for f in r.frames]

    # ---------- routes ----------
    @app.get("/api/health")
    def health():
        return {**pipeline.info(), "threshold": settings.threshold}

    @app.get("/api/users")
    def list_users():
        return [{**p, "enrolled": p["template_id"] is not None} for p in repo.list_users(mv)]

    @app.post("/api/users", status_code=201)
    def create_user(body: dict = Body(...)):
        user_id = parse_user_id(body.get("user_id"))
        if user_id is None:
            return err(422, RejectCode.INVALID_USER_ID)
        name = body.get("name", user_id)
        if name is None:
            name = user_id
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 100:
            return err(422, RejectCode.INVALID_NAME)
        try:
            repo.create_user(user_id, name)
        except sqlite3.IntegrityError:
            return err(409, RejectCode.USER_ID_TAKEN)
        return {"user_id": user_id, "name": name.strip()}

    @app.delete("/api/users/{user_id}", status_code=204)
    def delete_user(user_id: str):
        if repo.get_user(user_id) is None:
            return err(404, RejectCode.USER_NOT_FOUND)
        for rel in repo.delete_user(user_id):
            (images_root / rel).unlink(missing_ok=True)
        return Response(status_code=204)

    @app.post("/api/users/{user_id}/enroll")
    async def enroll(user_id: str, images: list[UploadFile] | None = File(None)):
        if repo.get_user(user_id) is None:
            return err(404, RejectCode.USER_NOT_FOUND)
        data = await read_images(images)
        if isinstance(data, JSONResponse):
            return data
        result: ProcessResult = await run_in_threadpool(pipeline.process, data, "enroll")
        batch = uuid.uuid4().hex
        for f, raw in zip(result.frames, data):
            rel = save_image(f"enroll/{user_id}/{batch}_{f.index}.jpg", raw)
            repo.add_enroll_frame(user_id, rel, f.ok, f.reason.value if f.reason else None, f.norm, f.det_score)
        agg = result.aggregate
        if not agg.ok:
            return err(422, agg.reason, frames=public_frames(result))
        tid = repo.save_template(user_id, mv, agg.vector, len(agg.used_indices))
        return {"saved": True, "template_id": tid, "frames": public_frames(result)}

    @app.post("/api/identify")
    async def identify(images: list[UploadFile] | None = File(None)):
        """Lưu lần quét chưa gắn nhãn; nhãn đúng được gắn sau ở trang Thống kê."""
        cur = repo.current_templates(mv)
        data = await read_images(images)
        if isinstance(data, JSONResponse):
            return data
        result: ProcessResult = await run_in_threadpool(pipeline.process, data, "identify")
        agg = result.aggregate
        best = agg.best_index if agg.best_index is not None and agg.best_index < len(data) else 0
        image_path = save_image(f"attempts/{uuid.uuid4().hex}.jpg", data[best])
        common = dict(model_version=mv, true_user_id=None, threshold_at_time=settings.threshold,
                      image_path=image_path, label_template_id=None, labeled=False,
                      templates={pid: tid for pid, (tid, _) in cur.items()})
        if not agg.ok:
            # Lưu lý do chính theo từng frame (NO_FACE, LOW_QUALITY…) để thống kê FTA theo lý do có ý nghĩa.
            main = main_reject_reason(result.frames, agg.reason)
            aid = repo.add_attempt(**common, status="rejected", reject_reason=main.value,
                                   query_embedding=None, query_norm=agg.norm, top1_user_id=None,
                                   top1_score=None, scores=[])
            return {"attempt_id": aid, "status": "rejected", "code": agg.reason.value,
                    "message": f"{MESSAGES[agg.reason]} ({MESSAGES[main]})" if main != agg.reason else MESSAGES[agg.reason],
                    "main_reason": main.value, "frames": public_frames(result)}
        scores = score_all(agg.vector, cur)
        top = scores[0] if scores else None
        aid = repo.add_attempt(**common, status="scored", reject_reason=None, query_embedding=agg.vector,
                               query_norm=agg.norm, top1_user_id=top.user_id if top else None,
                               top1_score=top.score if top else None, scores=scores)
        matched = top.user_id if top and top.score >= settings.threshold else None
        name_of = names()
        return {"attempt_id": aid, "status": "scored", "query_norm": agg.norm, "threshold": settings.threshold,
                "top5": top5(scores, name_of), "matched_user_id": matched,
                "matched_name": name_of.get(matched) if matched is not None else None,
                "frames": public_frames(result)}

    @app.get("/api/attempts")
    def list_attempts():
        cur = {pid: tid for pid, (tid, _) in repo.current_templates(mv).items()}
        name_of = names()
        out = []
        for a in repo.list_attempts(mv):
            scores = a.pop("scores")
            out.append({**a, "true_user_name": name_of.get(a["true_user_id"]),
                        "top5": top5(scores, name_of),
                        "candidate_ids": candidate_ids({**a, "scores": scores}),
                        "stale": is_stale({**a, "scores": scores}, cur)})
        return out

    @app.patch("/api/attempts/{attempt_id}")
    def patch_attempt(attempt_id: int, body: dict = Body(...)):
        a = repo.get_attempt(attempt_id)
        if a is None:
            return JSONResponse({"code": "NOT_FOUND", "message": "Không tìm thấy lần quét"}, status_code=404)
        kw = {}
        if "true_user_id" in body:
            pid = body["true_user_id"]
            if pid is not None and (not isinstance(pid, str) or pid not in candidate_ids(a)):
                return err(400, RejectCode.INVALID_LABEL)
            kw.update(true_user_id=pid, labeled=True, label_template_id=label_template(a, pid))
        elif body.get("labeled") is False:
            kw.update(true_user_id=None, labeled=False, label_template_id=None)
        if "excluded" in body:
            kw["excluded"] = bool(body["excluded"])
        repo.update_attempt(attempt_id, **kw)
        a = repo.get_attempt(attempt_id)
        return {"id": a["id"], "true_user_id": a["true_user_id"], "excluded": a["excluded"],
                "labeled": a["labeled"]}

    @app.get("/api/stats")
    def stats(target_far: float = 0.01, threshold: float | None = None):
        cur = {pid: tid for pid, (tid, _) in repo.current_templates(mv).items()}
        atts = [AttemptForStats(a["true_user_id"], a["status"], a["reject_reason"], a["scores"],
                                a["label_template_id"], a["labeled"])
                for a in repo.list_attempts(mv) if not a["excluded"]]
        return compute_stats(atts, cur, settings.threshold if threshold is None else threshold, target_far)

    @app.get("/api/images/{path:path}")
    def image(path: str):
        p = (images_root / path).resolve()
        if not p.is_relative_to(images_root) or not p.is_file():
            return JSONResponse({"code": "NOT_FOUND", "message": "Không tìm thấy ảnh"}, status_code=404)
        return FileResponse(p)

    static_dir = settings.root / "static"
    if static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
    return app
