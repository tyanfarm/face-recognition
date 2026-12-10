import cv2
import numpy as np
import pytest

from app.pipeline.detector import ScrfdDetector

pytestmark = pytest.mark.models


def test_detects_group_photo(settings, assets_dir):
    det = ScrfdDetector(settings.det_model_path, ["CPUExecutionProvider"])
    faces = det.detect(cv2.imread(str(assets_dir / "t1.jpg")), thresh=0.5)
    assert len(faces) == 6
    assert [f.score for f in faces] == sorted((f.score for f in faces), reverse=True)
    for f in faces:
        x1, y1, x2, y2 = f.bbox
        assert x1 < f.kps[:, 0].min() and f.kps[:, 0].max() < x2  # landmark nằm trong bbox
        assert y1 < f.kps[:, 1].min() and f.kps[:, 1].max() < y2
        assert f.kps[0, 0] < f.kps[1, 0]  # mắt trái-ảnh trước mắt phải-ảnh


def test_blank_image_has_no_face(settings):
    det = ScrfdDetector(settings.det_model_path, ["CPUExecutionProvider"])
    assert det.detect(np.full((480, 640, 3), 127, np.uint8), thresh=0.5) == []
