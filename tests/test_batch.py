import cv2
import numpy as np

from app.config import Settings
from app.pipeline.batch import evaluate_upload
from app.pipeline.types import FrameCode
from tests.conftest import unit
from tests.fakes import FakePipeline, face_det, noise_jpeg


def test_upload_success_and_failure_reasons():
    p = FakePipeline()
    r = evaluate_upload(p, [noise_jpeg()] * 3, "enroll", Settings())
    assert r.collected is not None and [f.code for f in r.frames] == [FrameCode.OK] * 3 and p.embed_calls == 1
    assert all(b is not None for b in r.normalized)
    p.dets = lambda img: []
    r = evaluate_upload(p, [noise_jpeg()] * 3, "enroll", Settings())
    assert r.collected is None and r.main_reason == FrameCode.NO_FACE


def test_upload_off_center_face_accepted():
    p = FakePipeline(); p.dets = lambda img: [face_det(img.shape[1], img.shape[0], cx=0.2, width=150)]
    assert evaluate_upload(p, [noise_jpeg()] * 2, "enroll", Settings()).collected is not None


def test_upload_consistency_failure_is_multi():
    p = FakePipeline(); p.vectors = [(unit(0), 30.0), (unit(1), 29.0), (unit(2), 28.0)]
    r = evaluate_upload(p, [noise_jpeg()] * 3, "search", Settings())
    assert r.collected is None and r.main_reason == FrameCode.MULTI


def test_upload_accepts_phone_sized_photo():
    # coarse texture, so it stays sharp after the 4000→640 downscale
    small = cv2.imdecode(np.frombuffer(noise_jpeg(), np.uint8), cv2.IMREAD_COLOR)
    big = cv2.imencode(".jpg", cv2.resize(small, (4000, 3000), interpolation=cv2.INTER_NEAREST),
                       [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    assert len(big) < Settings().max_upload_bytes
    p = FakePipeline()
    assert evaluate_upload(p, [big] * 2, "search", Settings()).frames[0].code == FrameCode.OK


def test_upload_low_norm_and_invalid_frame():
    p = FakePipeline(); p.vectors = [(unit(0), 5.0), (unit(0), 30.0), (unit(0), 30.0)]
    r = evaluate_upload(p, [b"junk"] + [noise_jpeg()] * 3, "search", Settings())
    assert [f.code for f in r.frames] == [FrameCode.INVALID_IMAGE, FrameCode.LOW_QUALITY, FrameCode.OK, FrameCode.OK]
    assert r.collected is not None and r.collected.used == [2, 3]
    assert r.frames[0].to_public() == {"index": 0, "accepted": False, "code": "INVALID_IMAGE", "message": "Ảnh không hợp lệ"}
