"""Máy trạng thái WAIT / COLLECT của một kết nối stream (spec §5.2). Không I/O, thời gian do caller truyền vào."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from ..config import Settings, StreamProfile
from ..pipeline.batch import most_frequent
from ..pipeline.quality import consistency_failed, consistency_filter
from ..pipeline.types import FRAME_MESSAGES, FrameCode


@dataclass
class FrameEval:
    code: FrameCode
    box: list[float] | None
    detail: str | None = None
    embedding: np.ndarray | None = None
    norm: float | None = None
    image: bytes | None = None


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class StreamSession:
    def __init__(self, mode: Literal["enroll", "search"], prof: StreamProfile, s: Settings, *,
                 hints: bool, now_ms: float):
        self.mode, self.prof, self.s, self.hints = mode, prof, s, hints
        self.phase: Literal["wait", "collect"] = "wait"
        self.done: list[FrameEval] | None = None
        self._ok_since: float | None = None     # WAIT: start of the current OK run
        self._kept: list[FrameEval] = []
        self._collect_start = 0.0
        self._lost_since: float | None = None   # COLLECT: start of the current non-OK run
        self._collect_codes: list[FrameCode] = []
        self._codes: list[FrameCode] = []

    # ---- messages
    def _guide_hint(self) -> dict:
        return {"long_side": self.s.guide_long_side, "quality": self.s.guide_quality}

    def _collect_hint(self) -> dict:
        return {"long_side": self.s.collect_long_side, "quality": self.s.collect_quality}

    def ready(self) -> dict:
        m: dict = {"type": "ready", "mode": self.mode}
        if self.mode == "enroll" and self.prof.target is not None:
            m["target"] = asdict(self.prof.target)
        if self.hints:
            m["resolution"] = self._guide_hint()
        return m

    def _guide(self, code: FrameCode, ev: FrameEval, detail: str | None) -> dict:
        m: dict = {"type": "guide", "state": self.phase, "code": code.value, "message": FRAME_MESSAGES[code]}
        if ev.box is not None:
            m["box"] = ev.box
        if self.phase == "collect":
            m["progress"] = round(min(1.0, len(self._kept) / self.prof.min_frames), 2)
        if detail:
            m["detail"] = detail
        return m

    def _abort(self, code: FrameCode, ev: FrameEval, detail: str | None) -> list[dict]:
        self._kept = []
        self._lost_since = None
        self._ok_since = None
        self._collect_codes = []
        self.phase = "wait"
        msgs = [self._guide(code, ev, detail)]
        if self.hints:
            msgs.append({"type": "resolution", "resolution": self._guide_hint()})
        return msgs

    def main_reason(self) -> FrameCode:
        return most_frequent([c for c in self._codes if c != FrameCode.OK])

    # ---- frames
    def on_frame(self, now_ms: float, ev: FrameEval) -> list[dict]:
        if self.phase == "wait":
            return self._on_wait(now_ms, ev)
        return self._on_collect(now_ms, ev)

    def _on_wait(self, now: float, ev: FrameEval) -> list[dict]:
        self._codes.append(ev.code)
        if ev.code != FrameCode.OK:
            self._ok_since = None
            return [self._guide(ev.code, ev, ev.detail)]
        if self._ok_since is None:
            self._ok_since = now
        if now - self._ok_since < self.prof.settle_ms:
            return [self._guide(ev.code, ev, ev.detail)]
        self.phase = "collect"
        self._collect_start = now
        # the frame that triggers COLLECT was assessed with guide thresholds; keep it only if it was embedded
        self._kept = [ev] if ev.embedding is not None else []
        self._lost_since = None
        self._collect_codes = []
        collect: dict = {"type": "collect"}
        if self.hints:
            collect["resolution"] = self._collect_hint()
        return [self._guide(ev.code, ev, ev.detail), collect]

    def _on_collect(self, now: float, ev: FrameEval) -> list[dict]:
        code, detail = ev.code, ev.detail
        if code == FrameCode.OK and self._kept and ev.box is not None and self._kept[-1].box is not None:
            v = iou(ev.box, self._kept[-1].box)
            if v < self.s.iou_min:
                code, detail = FrameCode.MULTI, f"face jumped (IoU {v:.2f} < {self.s.iou_min:.2f})"
        self._codes.append(code)

        if code == FrameCode.OK:
            self._kept.append(ev)
            self._lost_since = None
            if len(self._kept) >= self.prof.min_frames and now - self._collect_start >= self.prof.collect_ms:
                embs = [f.embedding for f in self._kept]
                norms = [f.norm for f in self._kept]
                kept_idx, rejected = consistency_filter(embs, norms, self.s.consistency_min)
                if consistency_failed(rejected, len(self._kept)):
                    return self._abort(FrameCode.MULTI, ev, "frames are not the same person")
                self._kept = [self._kept[i] for i in kept_idx]
                if len(self._kept) >= self.prof.min_frames:
                    self.done = list(self._kept)
                    return [self._guide(code, ev, detail)]
        else:
            self._collect_codes.append(code)
            if ev.code == FrameCode.MULTI:          # MULTI from detection: abort now
                return self._abort(code, ev, detail)
            if self._lost_since is None:
                self._lost_since = now
            elif now - self._lost_since > self.prof.lose_ms:
                return self._abort(code, ev, detail)

        if now - self._collect_start > self.prof.collect_max_ms:
            cause = most_frequent(self._collect_codes, FrameCode.BLUR)
            return self._abort(cause, ev, f"collect exceeded {self.prof.collect_max_ms} ms")
        return [self._guide(code, ev, detail)]
