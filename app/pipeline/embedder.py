"""AdaFace IR-101 (ONNX) → embedding 512 chiều thô (chưa L2-normalize)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .onnx_session import create_session


class AdaFaceEmbedder:
    def __init__(self, model_path: Path, providers: list[str]):
        self.session = create_session(model_path, providers)
        self.input_name = self.session.get_inputs()[0].name
        self.provider: str = self.session.get_providers()[0]

    def embed(self, batch: np.ndarray) -> np.ndarray:
        """[N,3,112,112] float32 → [N,512] float32, chưa normalize (norm = chỉ số chất lượng)."""
        if len(batch) == 0:
            return np.zeros((0, 512), np.float32)
        out = self.session.run(None, {self.input_name: np.ascontiguousarray(batch, np.float32)})[0]
        return out.astype(np.float32, copy=False)
