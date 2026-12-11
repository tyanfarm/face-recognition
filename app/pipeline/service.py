"""FacePipeline: hai bước detect (SCRFD) và embed (AdaFace, 1 batch)."""
from __future__ import annotations

import numpy as np

from ..config import Settings
from .detector import Detection, ScrfdDetector
from .embedder import AdaFaceEmbedder
from .preprocess import to_model_input


class FacePipeline:
    def __init__(self, settings: Settings):
        detector = ScrfdDetector(settings.det_model_path, settings.providers, settings.det_size)
        embedder = AdaFaceEmbedder(settings.model_path, settings.providers)
        self._init(settings, detector, embedder)

    @classmethod
    def from_parts(cls, settings: Settings, detector, embedder) -> "FacePipeline":
        obj = cls.__new__(cls)
        obj._init(settings, detector, embedder)
        return obj

    def _init(self, settings, detector, embedder) -> None:
        self.settings = settings
        self.detector = detector
        self.embedder = embedder

    def info(self) -> dict:
        return {"model_version": self.settings.model_version, "provider": self.embedder.provider}

    def detect(self, img: np.ndarray) -> list[Detection]:
        return self.detector.detect(img, self.settings.det_count_thresh)

    def embed(self, aligned: list[np.ndarray]) -> list[tuple[np.ndarray, float]]:
        """Crop 112×112 BGR → [(vector L2-normalize float32, norm thô)], một batch ONNX mỗi lần gọi."""
        if not aligned:
            return []
        raw = self.embedder.embed(np.stack([to_model_input(a) for a in aligned]))
        out = []
        for e in raw:
            norm = float(np.linalg.norm(e))
            v = (e / norm).astype(np.float32) if norm > 0 else np.zeros_like(e, dtype=np.float32)
            out.append((v, norm))
        return out
