"""Đánh giá ảnh upload REST (spec §7): read_frame → assess → embed → cùng người → gộp."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..config import Settings
from .assess import assess
from .frame import FrameError, read_frame
from .quality import combine, consistency_failed, consistency_filter
from .types import FRAME_MESSAGES, FrameCode


@dataclass
class FrameOutcome:
    index: int
    code: FrameCode
    detail: str | None = None
    det_score: float | None = None
    norm: float | None = None
    embedding: np.ndarray | None = None

    def to_public(self) -> dict:
        return {"index": self.index, "accepted": self.code == FrameCode.OK,
                "code": self.code.value, "message": FRAME_MESSAGES[self.code]}


@dataclass
class Collected:
    vector: np.ndarray
    norm: float
    used: list[int]
    best_index: int


@dataclass
class UploadEval:
    frames: list[FrameOutcome]
    collected: Collected | None
    main_reason: FrameCode | None
    normalized: list[bytes | None]


def most_frequent(codes: list[FrameCode], fallback: FrameCode = FrameCode.NO_FACE) -> FrameCode:
    """Mã phổ biến nhất (hoà → mã xuất hiện trước); rỗng → fallback."""
    if not codes:
        return fallback
    return max(dict.fromkeys(codes), key=codes.count)


def evaluate_upload(pipeline, images: list[bytes], mode: str, s: Settings) -> UploadEval:
    prof = s.profile("enroll" if mode == "enroll" else "search")
    frames: list[FrameOutcome] = []
    normalized: list[bytes | None] = []
    pending: list[tuple[FrameOutcome, np.ndarray]] = []
    for i, data in enumerate(images):
        f = read_frame(data, max_bytes=s.max_upload_bytes, max_side=s.max_upload_side, long_side=s.collect_long_side)
        if isinstance(f, FrameError):
            frames.append(FrameOutcome(i, f.code, f.detail))
            normalized.append(None)
            continue
        normalized.append(cv2.imencode(".jpg", f.img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
        a = assess(f.img, pipeline.detect(f.img), prof, s, phase="collect", use_target=False)
        fo = FrameOutcome(i, a.code, a.detail or f.detail, None if a.det is None else float(a.det.score))
        frames.append(fo)
        if a.code == FrameCode.OK:
            pending.append((fo, a.aligned))

    if pending:
        for (fo, _), (v, norm) in zip(pending, pipeline.embed([al for _, al in pending])):
            fo.norm = norm
            if norm < s.min_norm or norm == 0.0:
                fo.code = FrameCode.LOW_QUALITY
            else:
                fo.embedding = v

    good = [fo for fo in frames if fo.code == FrameCode.OK]
    embs, norms = [fo.embedding for fo in good], [fo.norm for fo in good]
    kept, rejected = consistency_filter(embs, norms, s.consistency_min)
    if consistency_failed(rejected, len(good)):
        return UploadEval(frames, None, FrameCode.MULTI, normalized)
    if len(kept) < s.min_good_frames:
        reason = most_frequent([fo.code for fo in frames if fo.code != FrameCode.OK])
        return UploadEval(frames, None, reason, normalized)
    v, best, used = combine(embs, norms, kept, s.top_k_frames)
    used_idx = [good[k].index for k in used]
    return UploadEval(frames, Collected(v, best, used_idx, used_idx[0]), None, normalized)
