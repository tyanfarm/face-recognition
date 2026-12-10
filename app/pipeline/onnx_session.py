"""Tạo onnxruntime session với fallback CUDA → CPU."""
from __future__ import annotations

import logging
from pathlib import Path

import onnxruntime as ort

log = logging.getLogger(__name__)


def create_session(model_path: Path, providers: list[str]) -> ort.InferenceSession:
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Không thấy model: {model_path}")
    try:
        sess = ort.InferenceSession(str(model_path), providers=providers)
    except Exception as exc:  # CUDA thiếu thư viện / lỗi driver
        log.warning("Không tạo được session với %s (%s); chuyển sang CPU", providers, exc)
        return ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    if "CUDAExecutionProvider" in providers and sess.get_providers()[0] != "CUDAExecutionProvider":
        log.warning("CUDAExecutionProvider không khả dụng cho %s; đang chạy CPU", Path(model_path).name)
    return sess
