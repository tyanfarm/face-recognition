import cv2
import numpy as np
import pytest

from app.config import Settings, load_settings
from app.pipeline.detector import Detection
from app.pipeline.preprocess import ARCFACE_TEMPLATE
from app.pipeline.service import FacePipeline
from app.pipeline.types import RejectCode


def jpeg_bytes() -> bytes:
    img = np.full((480, 640, 3), 120, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


class FakeDetector:
    """Trả về đúng một mặt rõ cho mọi ảnh; face_w = chiều rộng bbox (mặc định đủ lớn)."""

    def __init__(self, face_w: float = 260):
        self.face_w = face_w

    def detect(self, img, thresh):
        kps = ARCFACE_TEMPLATE * 2 + np.array([200, 100], np.float32)
        return [Detection(np.array([180, 80, 180 + self.face_w, 360], np.float32), kps, 0.9)]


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


def make_pipeline(norms, face_w: float = 260):
    return FacePipeline.from_parts(Settings(), FakeDetector(face_w), FakeEmbedder(norms))


def test_identify_profile_accepts_smaller_face():
    p = make_pipeline(norms=[30] * 10, face_w=50)
    assert not p.process([jpeg_bytes()] * 5).aggregate.ok
    assert p.process([jpeg_bytes()] * 5, profile="identify").aggregate.ok


class TwoFaceDetector(FakeDetector):
    """Mặt chính 260 px + một mặt nền nhỏ (60 px) điểm cao hơn."""

    def detect(self, img, thresh):
        main = super().detect(img, thresh)[0]
        bg = Detection(np.array([10, 10, 70, 70], np.float32), main.kps.copy(), 0.95)
        return [bg, main]


def test_identify_profile_ignores_background_face():
    p = FacePipeline.from_parts(Settings(), TwoFaceDetector(), FakeEmbedder([30] * 10))
    assert p.process([jpeg_bytes()] * 5).aggregate.ok is False
    assert p.process([jpeg_bytes()] * 5, profile="identify").aggregate.ok


def test_unknown_profile_raises():
    with pytest.raises(ValueError):
        make_pipeline(norms=[30]).process([jpeg_bytes()], profile="x")


def test_corrupt_image_rejected_others_processed():
    p = make_pipeline(norms=[30, 30, 30, 30, 30])
    r = p.process([b"not a jpeg"] + [jpeg_bytes()] * 4)
    assert r.frames[0].reason == RejectCode.INVALID_IMAGE and not r.frames[0].ok
    assert all(f.ok for f in r.frames[1:]) and r.aggregate.ok


def test_low_norm_rejected():
    r = make_pipeline(norms=[5, 30, 30, 30, 30]).process([jpeg_bytes()] * 5)
    assert r.frames[0].reason == RejectCode.LOW_QUALITY and r.frames[0].norm == 5
    assert r.aggregate.ok and 0 not in r.aggregate.used_indices


def test_frames_embedded_in_one_batch():
    p = make_pipeline(norms=[30] * 5)
    p.process([jpeg_bytes()] * 5)
    assert p.embedder.calls == [5]


def test_embeddings_are_unit_norm_and_info():
    p = make_pipeline(norms=[30] * 5)
    r = p.process([jpeg_bytes()] * 5)
    assert all(np.isclose(np.linalg.norm(f.embedding), 1.0) for f in r.frames)
    assert p.info() == {"model_version": "adaface_ir101_wf12m@onnx-v1", "provider": "FakeProvider"}


def crop_with_margin(img, det, pad=0.5):
    x1, y1, x2, y2 = det.bbox
    w, h = x2 - x1, y2 - y1
    X1, Y1 = int(max(0, x1 - pad * w)), int(max(0, y1 - pad * h))
    X2, Y2 = int(min(img.shape[1], x2 + pad * w)), int(min(img.shape[0], y2 + pad * h))
    return np.ascontiguousarray(img[Y1:Y2, X1:X2])


@pytest.mark.models
def test_real_same_face_scores_higher_than_other(assets_dir):
    from dataclasses import replace
    settings = replace(load_settings(), min_face_px=20, min_norm=0.0)  # ảnh nhóm có mặt nhỏ
    p = FacePipeline(settings)
    img = cv2.imread(str(assets_dir / "t1.jpg"))
    faces = p.detector.detect(img, 0.5)
    a, b = crop_with_margin(img, faces[0]), crop_with_margin(img, faces[1])
    enc = lambda im: cv2.imencode(".jpg", im)[1].tobytes()
    ra = p.process([enc(a), enc(cv2.flip(a, 1))])
    rb = p.process([enc(b), enc(cv2.flip(b, 1))])
    assert all(f.ok for f in ra.frames + rb.frames), [f.to_public() for f in ra.frames + rb.frames]
    fa, fa_flip, fb = ra.frames[0].embedding, ra.frames[1].embedding, rb.frames[0].embedding
    print("same(flip) =", float(fa @ fa_flip), "other =", float(fa @ fb), "norms:", ra.frames[0].norm, rb.frames[0].norm)
    assert float(fa @ fa_flip) > 0.6 and float(fa @ fb) < 0.4
