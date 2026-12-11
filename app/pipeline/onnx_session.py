"""Tạo onnxruntime session với fallback CUDA → CPU."""
from __future__ import annotations

import logging
from pathlib import Path

import onnxruntime as ort

log = logging.getLogger(__name__)


_preloaded = False


def _preload_cuda_libs() -> None:
    """Nạp CUDA/cuDNN từ các gói pip nvidia-* (extra [cuda,cudnn]), để máy không cài CUDA hệ thống vẫn chạy GPU."""
    global _preloaded
    if _preloaded:
        return
    _preloaded = True
    try:
        ort.preload_dlls()
    except Exception as exc:
        log.warning("Không preload được thư viện CUDA/cuDNN từ pip (%s)", exc)


def create_session(model_path: Path, providers: list[str]) -> ort.InferenceSession:
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Không thấy model: {model_path}")
    if "CUDAExecutionProvider" in providers:
        _preload_cuda_libs()
    try:
        sess = ort.InferenceSession(str(model_path), providers=providers)
    except Exception as exc:  # CUDA thiếu thư viện / lỗi driver
        log.warning("Không tạo được session với %s (%s); chuyển sang CPU", providers, exc)
        return ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    if "CUDAExecutionProvider" in providers and sess.get_providers()[0] != "CUDAExecutionProvider":
        log.warning("CUDAExecutionProvider không khả dụng cho %s; đang chạy CPU", Path(model_path).name)
    return sess
