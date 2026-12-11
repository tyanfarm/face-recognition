"""Kiểm tra một frame (spec §5.1 bước 2–6, §4.4). AdaFace / LOW_QUALITY nằm ngoài hàm này."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from ..config import Settings, StreamProfile
from .detector import Detection
from .photometry import masked_brightness_sharpness
from .pose import estimate_pose
from .preprocess import align_face, similarity_matrix
from .types import FrameCode


@dataclass
class Assessment:
    code: FrameCode
    box: list[float] | None
    det: Detection | None
    aligned: np.ndarray | None
    detail: str | None


def _width(d: Detection) -> float:
    return float(d.bbox[2] - d.bbox[0])


def _main_face(dets: list[Detection], s: Settings) -> tuple[FrameCode | None, Detection | None]:
    counted = [d for d in dets if d.score >= s.det_count_thresh]
    if counted:
        widest = max(_width(d) for d in counted)
        counted = [d for d in counted if _width(d) >= s.background_ratio * widest]
    if not counted:
        return FrameCode.NO_FACE, None
    if len(counted) > 1:
        return FrameCode.MULTI, None
    d = counted[0]
    if d.score < s.det_score_min:
        return FrameCode.NO_FACE, None
    return None, d


def _oval_code(x1: float, y1: float, x2: float, y2: float, w: int, h: int, prof: StreamProfile) -> FrameCode | None:
    t = prof.target
    mx1, mx2 = 1.0 - x2 / w, 1.0 - x1 / w          # x đã lật gương
    dx = (mx1 + mx2) / 2 - t.cx
    dy = (y1 + y2) / 2 / h - t.cy
    if abs(dx) > prof.max_offset or abs(dy) > prof.max_offset:
        if abs(dx) >= abs(dy):
            return FrameCode.MOVE_LEFT if dx > 0 else FrameCode.MOVE_RIGHT
        return FrameCode.MOVE_UP if dy > 0 else FrameCode.MOVE_DOWN
    ratio = (mx2 - mx1) / t.w
    if ratio < prof.min_ratio:
        return FrameCode.FAR
    if ratio > prof.max_ratio:
        return FrameCode.NEAR
    return None


def assess(img: np.ndarray, dets: list[Detection], prof: StreamProfile, s: Settings, *,
           phase: Literal["guide", "collect"], use_target: bool = True) -> Assessment:
    h, w = img.shape[:2]
    code, d = _main_face(dets, s)
    if d is None:
        return Assessment(code, None, None, None, None)
    x1, y1, x2, y2 = (float(v) for v in d.bbox)
    box = [round(x1 / w, 3), round(y1 / h, 3), round(x2 / w, 3), round(y2 / h, 3)]

    def out(c: FrameCode, aligned=None, detail=None) -> Assessment:
        return Assessment(c, box, d, aligned, detail)

    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return out(FrameCode.EDGE)
    if use_target and prof.target is not None:
        c = _oval_code(x1, y1, x2, y2, w, h, prof)
        if c is not None:
            return out(c)
    long_side = max(w, h)
    min_px = prof.min_face_px
    if phase == "guide":
        min_px = prof.min_face_px * min(1.0, long_side / s.collect_long_side)
    px = x2 - x1
    if px < min_px:
        detail = None
        if long_side < s.collect_long_side:
            detail = f"frame {w}x{h}: face {round(px)}px < min_face_px {prof.min_face_px}"
        return out(FrameCode.FAR, detail=detail)
    pose = estimate_pose(d.kps, w, h)
    if (abs(pose.yaw) > prof.max_yaw or abs(pose.pitch - s.pitch_offset) > prof.max_pitch
            or abs(pose.roll) > prof.max_roll):
        return out(FrameCode.POSE, detail=f"yaw {pose.yaw:.1f} pitch {pose.pitch - s.pitch_offset:.1f} roll {pose.roll:.1f}")
    aligned = align_face(img, d.kps)
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    # pixels of the crop that come from the image (the embedding crop keeps its black border)
    valid = cv2.warpAffine(np.full((h, w), 255, np.uint8), similarity_matrix(d.kps), (112, 112),
                           flags=cv2.INTER_NEAREST, borderValue=0)
    b, sharp = masked_brightness_sharpness(gray, valid)
    if b < prof.min_brightness:
        return out(FrameCode.DARK, aligned)
    if b > prof.max_brightness:
        return out(FrameCode.BRIGHT, aligned)
    if sharp < prof.min_sharpness:
        return out(FrameCode.BLUR, aligned)
    return out(FrameCode.OK, aligned)
