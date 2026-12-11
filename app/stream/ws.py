"""WS /faces/stream (spec §4): kiểm tra lúc handshake, vòng frame giữ ảnh mới nhất, enroll / search."""
from __future__ import annotations

import asyncio
from collections import defaultdict

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.websockets import WebSocketDisconnect

from ..auth import principal, unauthorized_body, ws_key
from ..config import Settings
from ..faces import FaceExists, FaceService
from ..params import missing, present, read_bool, read_mode, read_name, read_top_k
from ..pipeline.assess import assess
from ..pipeline.batch import Collected
from ..pipeline.frame import FrameError, read_frame
from ..pipeline.quality import combine
from ..pipeline.types import MESSAGES, FrameCode, RejectCode
from .session import FrameEval, StreamSession

CLOSE_OK, CLOSE_BAD_FRAMES, CLOSE_TIME, CLOSE_EXISTS = 1000, 4400, 4408, 4409


def _err_body(code: RejectCode, **extra) -> dict:
    return {"code": code.value, "message": MESSAGES[code], **extra}


def register_stream(app: FastAPI, s: Settings, pipeline, faces: FaceService) -> None:
    app.state.ws_slots = defaultdict(int)

    def process(data: bytes, mode: str, phase: str) -> tuple[FrameEval, np.ndarray | None]:
        """Một frame, chạy trong threadpool. Trả (FrameEval, ảnh đã chuẩn hoá hoặc None)."""
        f = read_frame(data, max_bytes=s.max_frame_bytes, max_side=s.max_frame_side, long_side=s.collect_long_side)
        if isinstance(f, FrameError):
            return FrameEval(f.code, None, f.detail), None
        prof = s.profile(mode)
        a = assess(f.img, pipeline.detect(f.img), prof, s, phase="collect" if phase == "collect" else "guide")
        ev = FrameEval(a.code, a.box, a.detail or f.detail)
        if phase == "collect" and a.code == FrameCode.OK:
            [(v, norm)] = pipeline.embed([a.aligned])
            ev.norm = norm
            if norm < s.min_norm or norm == 0.0:
                ev.code = FrameCode.LOW_QUALITY
            else:
                ev.embedding = v
                ev.image = cv2.imencode(".jpg", f.img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        return ev, f.img

    def finish(mode: str, done: list[FrameEval], q: dict) -> dict:
        embs, norms = [f.embedding for f in done], [f.norm for f in done]
        v, best, used = combine(embs, norms, list(range(len(done))), s.top_k_frames)
        c = Collected(v, best, used, used[0])
        if mode == "enroll":
            saves = [(done[i].image, True, None, done[i].norm, None) for i in used]
            return faces.enroll(q["user_id"], q["name"], q["overwrite"], c, saves)
        return faces.search(c, done[used[0]].image, q["top_k"], q["user_ids"])

    @app.websocket("/faces/stream")
    async def stream(ws: WebSocket):
        h = ws.headers
        key, via_protocol = ws_key(h)
        who = principal(s, key)
        if who is None:
            return await ws.send_denial_response(JSONResponse(unauthorized_body(), status_code=401))
        slots = app.state.ws_slots
        if slots[who] >= s.max_connections_per_key:
            return await ws.send_denial_response(
                JSONResponse(_err_body(RejectCode.TOO_MANY_CONNECTIONS), status_code=429))
        qp = ws.query_params
        mode = read_mode(qp.get("mode"))
        if mode is None:
            return await ws.send_denial_response(missing("mode"))
        q: dict = {"hints": read_bool(qp.get("hints"))}
        if mode == "enroll":
            if not present(qp.get("user_id")):
                return await ws.send_denial_response(missing("user_id"))
            q["user_id"] = qp.get("user_id")
            q["name"] = read_name(qp.get("name"), q["user_id"])
            q["overwrite"] = read_bool(qp.get("overwrite"))
            if faces.enroll_conflict(q["user_id"], q["overwrite"]):
                return await ws.send_denial_response(
                    JSONResponse(_err_body(RejectCode.FACE_EXISTS), status_code=409))
        else:
            q["top_k"] = read_top_k(qp.get("top_k"))
            q["user_ids"] = [u for u in qp.getlist("user_ids") if present(u)] or None

        slots[who] += 1          # no await between the limit check and here
        try:
            await ws.accept(subprotocol="bearer" if via_protocol else None)
            await _run(ws, mode, q)
        except (WebSocketDisconnect, RuntimeError):
            pass                 # client went away: end quietly
        finally:
            slots[who] -= 1
            if slots[who] <= 0:
                slots.pop(who, None)

    async def _run(ws: WebSocket, mode: str, q: dict) -> None:
        loop = asyncio.get_running_loop()
        now_ms = lambda: loop.time() * 1000.0
        session = StreamSession(mode, s.profile(mode), s, hints=q["hints"], now_ms=now_ms())
        await ws.send_json(session.ready())

        box: dict = {"data": None, "closed": False}
        arrived = asyncio.Event()

        async def read_loop():
            try:
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        break
                    if msg.get("bytes") is not None:
                        box["data"] = msg["bytes"]      # keep only the newest frame
                        arrived.set()
            except (WebSocketDisconnect, RuntimeError):
                pass
            box["closed"] = True
            arrived.set()

        reader = asyncio.create_task(read_loop())

        async def fail(code: RejectCode, close: int, **extra):
            await ws.send_json({"type": "error", **_err_body(code, **extra)})
            await ws.close(close)

        try:
            deadline = loop.time() + s.stream_timeout_s
            bad = 0
            last_img = None
            while True:
                remaining = deadline - loop.time()
                if remaining > 0:
                    try:
                        await asyncio.wait_for(arrived.wait(), min(s.stream_idle_s, remaining))
                    except asyncio.TimeoutError:
                        pass
                if box["closed"]:
                    return
                if loop.time() >= deadline:
                    reason = session.main_reason()
                    if mode == "search":
                        jpeg = None if last_img is None else \
                            cv2.imencode(".jpg", last_img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
                        await run_in_threadpool(faces.log_rejected_search, reason, None, jpeg)
                    return await fail(RejectCode.TIMEOUT, CLOSE_TIME, main_reason=reason.value)
                if not arrived.is_set():
                    return await fail(RejectCode.IDLE, CLOSE_TIME)
                data, box["data"] = box["data"], None
                arrived.clear()
                if data is None:
                    continue

                ev, img = await run_in_threadpool(process, data, mode, session.phase)
                if img is None:
                    bad += 1
                    if bad >= s.max_bad_frames:
                        return await fail(RejectCode(ev.code.value), CLOSE_BAD_FRAMES, detail=ev.detail)
                else:
                    bad = 0
                    last_img = img
                for m in session.on_frame(now_ms(), ev):
                    await ws.send_json(m)
                if session.done is not None:
                    await ws.send_json({"type": "processing"})
                    try:
                        result = await run_in_threadpool(finish, mode, session.done, q)
                    except FaceExists:
                        return await fail(RejectCode.FACE_EXISTS, CLOSE_EXISTS)
                    await ws.send_json({"type": "result", **result})
                    return await ws.close(CLOSE_OK)
        finally:
            reader.cancel()
