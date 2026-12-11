"""Kiểm tra cùng một người và gộp nhiều frame thành một vector."""
from __future__ import annotations

import numpy as np

from .types import FrameResult, RejectCode


def consistency_filter(embs: list[np.ndarray], norms: list[float], min_cos: float) -> tuple[list[int], int]:
    """Kiểm tra cùng một người (spec §5.2): anchor = frame norm cao nhất; bỏ frame có cosine < min_cos.

    Trả (chỉ số giữ lại theo thứ tự đầu vào, số frame bị loại).
    """
    if not embs:
        return [], 0
    anchor = embs[int(np.argmax(norms))]
    kept = [i for i, e in enumerate(embs) if float(np.dot(e, anchor)) >= min_cos]
    return kept, len(embs) - len(kept)


def consistency_failed(rejected: int, total: int) -> bool:
    return rejected >= 2 or (rejected > 0 and 3 * rejected >= total)


def combine(embs: list[np.ndarray], norms: list[float], idxs: list[int], top_k: int) -> tuple[np.ndarray, float, list[int]]:
    """top_k frame norm cao nhất trong idxs → (vector trung bình đã normalize, norm tốt nhất, chỉ số dùng)."""
    used = sorted(idxs, key=lambda i: norms[i], reverse=True)[:top_k]
    v = np.mean([embs[i] for i in used], axis=0)
    v = (v / np.linalg.norm(v)).astype(np.float32)
    return v, float(norms[used[0]]), used


def main_reject_reason(frames: list[FrameResult], fallback: RejectCode) -> RejectCode:
    """Lý do bị loại phổ biến nhất trong các frame (hoà → lý do xuất hiện trước); không có → fallback."""
    reasons = [f.reason for f in frames if not f.ok and f.reason is not None]
    if not reasons:
        return fallback
    return max(dict.fromkeys(reasons), key=reasons.count)
