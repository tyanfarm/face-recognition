"""REST API + phục vụ trang tĩnh."""
from __future__ import annotations

from fastapi import Body, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from .auth import Unauthorized, login_ok, require_key, unauthorized_body
from .config import Settings
from .db import Repo
from .faces import FaceExists, FaceService
from .matcher import ScoreEntry
from .metrics import AttemptForStats, compute_stats
from .params import missing, present, read_bool, read_name, read_top_k
from .pipeline.batch import UploadEval, evaluate_upload
from .pipeline.types import FRAME_MESSAGES, MESSAGES, FrameCode, RejectCode
from .stream.ws import register_stream


def err(status: int, code: RejectCode, **extra) -> JSONResponse:
    return JSONResponse({"code": code.value, "message": MESSAGES[code], **extra}, status_code=status)


def not_enough(ev: UploadEval) -> JSONResponse:
    reason = ev.main_reason or FrameCode.NO_FACE
    code = RejectCode.NOT_ENOUGH_GOOD_FRAMES
    return JSONResponse({"status": "failed", "code": code.value, "main_reason": reason.value,
                         "message": f"{MESSAGES[code]} ({FRAME_MESSAGES[reason]})",
                         "frames": [f.to_public() for f in ev.frames]}, status_code=422)


def first_image(ev: UploadEval) -> bytes | None:
    return next((b for b in ev.normalized if b is not None), None)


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
    faces = FaceService(settings, repo, images_root)
    app.state.pipeline, app.state.repo, app.state.settings, app.state.faces = pipeline, repo, settings, faces
    auth = [Depends(require_key)]

    @app.exception_handler(Unauthorized)
    async def _unauthorized(_: Request, __: Unauthorized):
        return JSONResponse(unauthorized_body(), status_code=401)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        return JSONResponse({"code": "INVALID_REQUEST", "message": "Yêu cầu không hợp lệ",
                             "detail": exc.errors()}, status_code=422)

    # ---------- helpers ----------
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

    # ---------- routes ----------
    @app.get("/api/health")
    def health():
        return {**pipeline.info(), "threshold": settings.threshold}

    @app.post("/auth/login")
    def login(username: str = Body(""), password: str = Body("")):
        if not (settings.admin_user and settings.admin_password and settings.api_keys):
            return err(503, RejectCode.LOGIN_DISABLED)
        if not login_ok(settings, username, password):
            return err(401, RejectCode.INVALID_LOGIN)
        return {"api_key": settings.api_keys[0]}

    async def read_form(request: Request, required_user: bool):
        form = await request.form()
        images = [f for f in form.getlist("images") if isinstance(f, UploadFile)]
        if required_user and not present(form.get("user_id")):
            return missing("user_id")
        if not images:
            return missing("images")
        if len(images) > settings.max_images:
            return err(422, RejectCode.TOO_MANY_IMAGES)
        return form, [await f.read() for f in images]

    @app.post("/faces", dependencies=auth)
    async def enroll(request: Request):
        r = await read_form(request, required_user=True)
        if isinstance(r, JSONResponse):
            return r
        form, data = r
        user_id = str(form.get("user_id"))
        overwrite = read_bool(form.get("overwrite"))
        if faces.enroll_conflict(user_id, overwrite):
            return err(409, RejectCode.FACE_EXISTS)
        ev: UploadEval = await run_in_threadpool(evaluate_upload, pipeline, data, "enroll", settings)
        if ev.collected is None:
            return not_enough(ev)
        saves = [(jpeg, f.code == FrameCode.OK, None if f.code == FrameCode.OK else f.code.value, f.norm, f.det_score)
                 for f, jpeg in zip(ev.frames, ev.normalized) if jpeg is not None]
        try:
            return await run_in_threadpool(faces.enroll, user_id, read_name(form.get("name"), user_id),
                                           overwrite, ev.collected, saves)
        except FaceExists:
            return err(409, RejectCode.FACE_EXISTS)

    @app.post("/faces/search", dependencies=auth)
    async def search(request: Request):
        r = await read_form(request, required_user=False)
        if isinstance(r, JSONResponse):
            return r
        form, data = r
        user_ids = [str(u) for u in form.getlist("user_ids") if isinstance(u, str) and present(u)] or None
        ev: UploadEval = await run_in_threadpool(evaluate_upload, pipeline, data, "search", settings)
        if ev.collected is None:
            best = max((f for f in ev.frames if f.norm is not None), key=lambda f: f.norm, default=None)
            await run_in_threadpool(faces.log_rejected_search, ev.main_reason or FrameCode.NO_FACE,
                                    best.norm if best else None, first_image(ev))
            return not_enough(ev)
        c = ev.collected
        return await run_in_threadpool(faces.search, c, ev.normalized[c.best_index],
                                       read_top_k(form.get("top_k")), user_ids)

    @app.get("/faces", dependencies=auth)
    def list_faces():
        return faces.list_faces()

    @app.delete("/faces/{user_id:path}", dependencies=auth)
    def delete_face(user_id: str):
        if not faces.delete(user_id):
            return err(404, RejectCode.USER_NOT_FOUND)
        return Response(status_code=204)

    @app.get("/api/attempts", dependencies=auth)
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

    @app.patch("/api/attempts/{attempt_id}", dependencies=auth)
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

    @app.get("/api/stats", dependencies=auth)
    def stats(target_far: float = 0.01, threshold: float | None = None):
        cur = {pid: tid for pid, (tid, _) in repo.current_templates(mv).items()}
        atts = [AttemptForStats(a["true_user_id"], a["status"], a["reject_reason"], a["scores"],
                                a["label_template_id"], a["labeled"])
                for a in repo.list_attempts(mv) if not a["excluded"]]
        return compute_stats(atts, cur, settings.threshold if threshold is None else threshold, target_far)

    @app.get("/api/images/{path:path}", dependencies=auth)
    def image(path: str):
        p = (images_root / path).resolve()
        if not p.is_relative_to(images_root) or not p.is_file():
            return JSONResponse({"code": "NOT_FOUND", "message": "Không tìm thấy ảnh"}, status_code=404)
        return FileResponse(p)

    register_stream(app, settings, pipeline, faces)

    static_dir = settings.root / "static"
    if static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
    return app
