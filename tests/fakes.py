"""Test doubles shared by assess / batch / API / stream tests."""
from __future__ import annotations

import cv2
import numpy as np

from app.config import Settings
from app.pipeline.detector import Detection
from app.pipeline.preprocess import ARCFACE_TEMPLATE
from tests.conftest import unit

_TARGET = Settings().stream_enroll.target


def face_det(img_w, img_h, cx=0.5, cy=0.45, width=None, score=0.9) -> Detection:
    """Frontal face; cx is in mirrored coordinates, like `target`."""
    if width is None:
        width = 0.85 * _TARGET.w * img_w
    height = 1.25 * width
    ux = (1.0 - cx) * img_w            # un-mirror
    uy = cy * img_h
    bbox = np.array([ux - width / 2, uy - height / 2, ux + width / 2, uy + height / 2], np.float32)
    scale = width / 112 * 1.4
    kps = (ARCFACE_TEMPLATE - 56.0) * scale + np.array([ux, uy], np.float32)   # template centre at box centre
    return Detection(bbox=bbox, kps=kps.astype(np.float32), score=score)


def noise_jpeg(w=640, h=480, mean=128, seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    a = rng.integers(mean - 20, mean + 21, (h, w, 3))
    a = np.clip(a, 0, 255).astype(np.uint8)
    return cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


class FakePipeline:
    def __init__(self):
        self.dets = None
        self.vectors: list[tuple[np.ndarray, float]] = []
        self.detect_calls = 0
        self.embed_calls = 0

    def detect(self, img):
        self.detect_calls += 1
        if self.dets is not None:
            return self.dets(img)
        h, w = img.shape[:2]
        return [face_det(w, h)]

    def embed(self, aligned_list):
        self.embed_calls += 1
        out = []
        for _ in aligned_list:
            out.append(self.vectors.pop(0) if self.vectors else (unit(0), 30.0))
        return out

    def info(self):
        return {"model_version": "test-v1", "provider": "FakeProvider"}
