"""Cổng chất lượng từng frame và gộp nhiều frame thành một vector."""
from __future__ import annotations

import numpy as np

from ..config import Settings
from .detector import Detection
from .types import AggregateResult, FrameResult, RejectCode


def _width(d: Detection) -> float:
    return float(d.bbox[2] - d.bbox[0])


def check_detections(dets: list[Detection], s: Settings, min_face_px: int | None = None,
                     background_ratio: float | None = None) -> tuple[RejectCode | None, Detection | None]:
    """dets: kết quả detector gọi với thresh = det_count_thresh (mọi mặt ≥ ngưỡng này đều được đếm).

    min_face_px: None → s.min_face_px (đăng ký); nhận diện truyền s.identify_min_face_px.
    background_ratio: None → mọi mặt đều đếm. Pipeline truyền s.background_ratio: mặt hẹp hơn ratio × mặt
    lớn nhất được coi là người phía sau và bỏ qua; mặt chính là mặt lớn nhất.
    """
    counted = [d for d in dets if d.score >= s.det_count_thresh]
    if counted and background_ratio is not None:
        widest = max(_width(d) for d in counted)
        counted = sorted((d for d in counted if _width(d) >= background_ratio * widest), key=_width, reverse=True)
    if not counted:
        return RejectCode.NO_FACE, None
    if len(counted) > 1:
        return RejectCode.MULTIPLE_FACES, None
    d = counted[0]
    if d.score < s.det_score_min:
        return RejectCode.NO_FACE, None
    if _width(d) < (s.min_face_px if min_face_px is None else min_face_px):
        return RejectCode.FACE_TOO_SMALL, None
    return None, d


def aggregate(frames: list[FrameResult], top_k: int, min_good: int) -> AggregateResult:
    good = sorted((f for f in frames if f.ok), key=lambda f: f.norm, reverse=True)
    best = good[0] if good else None
    best_index = best.index if best else 0
    if len(good) < min_good:
        return AggregateResult(False, RejectCode.NOT_ENOUGH_GOOD_FRAMES, None, [], best_index,
                               None if best is None else float(best.norm))
    used = good[:top_k]
    v = np.mean([f.embedding for f in used], axis=0)
    v = (v / np.linalg.norm(v)).astype(np.float32)
    return AggregateResult(True, None, v, [f.index for f in used], best_index, float(best.norm))


def main_reject_reason(frames: list[FrameResult], fallback: RejectCode) -> RejectCode:
    """Lý do bị loại phổ biến nhất trong các frame (hoà → lý do xuất hiện trước); không có → fallback."""
    reasons = [f.reason for f in frames if not f.ok and f.reason is not None]
    if not reasons:
        return fallback
    return max(dict.fromkeys(reasons), key=reasons.count)
