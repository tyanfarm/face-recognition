import cv2
import numpy as np
import pytest

from app.config import Settings, load_settings
from app.pipeline.detector import Detection
from app.pipeline.preprocess import ARCFACE_TEMPLATE, align_face
from app.pipeline.service import FacePipeline


class FakeDetector:
    def __init__(self):
        self.threshes = []

    def detect(self, img, thresh):
        self.threshes.append(thresh)
        kps = ARCFACE_TEMPLATE * 2 + np.array([200, 100], np.float32)
        return [Detection(np.array([180, 80, 440, 360], np.float32), kps, 0.9)]


class FakeEmbedder:
    """Mỗi lần gọi trả vector có norm định trước (theo thứ tự frame được embed)."""

    provider = "FakeProvider"

    def __init__(self, norms):
        self.norms = list(norms)
        self.calls: list[int] = []
        self._next = 0

    def embed(self, batch):
        self.calls.append(len(batch))
        out = np.zeros((len(batch), 512), np.float32)
        for i in range(len(batch)):
            out[i, self._next] = self.norms[self._next]
            self._next += 1
        return out


def make_pipeline(norms):
    return FacePipeline.from_parts(Settings(), FakeDetector(), FakeEmbedder(norms))


def test_detect_uses_count_threshold():
    p = make_pipeline([])
    dets = p.detect(np.zeros((480, 640, 3), np.uint8))
    assert len(dets) == 1 and p.detector.threshes == [Settings().det_count_thresh]


def test_embed_one_batch_unit_vectors_and_zero_norm():
    p = make_pipeline([30, 0, 12])
    crops = [np.zeros((112, 112, 3), np.uint8)] * 3
    out = p.embed(crops)
    assert p.embedder.calls == [3]
    (v0, n0), (v1, n1), (v2, n2) = out
    assert n0 == 30 and np.isclose(np.linalg.norm(v0), 1.0) and v0.dtype == np.float32
    assert n1 == 0.0 and not v1.any()
    assert n2 == 12
    assert p.embed([]) == []


def test_info():
    assert make_pipeline([]).info() == {"model_version": "adaface_ir101_wf12m@onnx-v1", "provider": "FakeProvider"}


@pytest.mark.models
def test_real_detect_and_embed(assets_dir):
    p = FacePipeline(load_settings())
    img = cv2.imread(str(assets_dir / "t1.jpg"))
    faces = p.detect(img)
    assert len(faces) >= 1
    [(v, norm)] = p.embed([align_face(img, faces[0].kps)])
    assert norm > 0 and np.isclose(np.linalg.norm(v), 1.0, atol=1e-5)
