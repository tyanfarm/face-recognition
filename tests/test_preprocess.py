import cv2
import numpy as np

from app.pipeline.preprocess import ARCFACE_TEMPLATE, align_face, to_model_input


def test_to_model_input_shape_range_and_rgb():
    img = np.zeros((112, 112, 3), np.uint8)
    img[..., 2] = 255  # BGR: kênh đỏ
    x = to_model_input(img)
    assert x.shape == (3, 112, 112) and x.dtype == np.float32
    assert np.allclose(x[0], 1.0) and np.allclose(x[1], -1.0) and np.allclose(x[2], -1.0)  # R ở kênh 0


def test_align_maps_keypoints_onto_template():
    xs, ys = np.meshgrid(np.arange(640), np.arange(480))
    img = np.dstack([xs * 255 // 639, ys * 255 // 479, (xs + ys) * 255 // 1118]).astype(np.uint8)
    kps = ARCFACE_TEMPLATE * 2.0 + np.array([200, 100], np.float32)  # mặt phóng to 2×, dịch
    out = align_face(img, kps)
    assert out.shape == (112, 112, 3) and out.dtype == np.uint8
    expected = cv2.resize(img[100:324, 200:424], (112, 112), interpolation=cv2.INTER_AREA)
    assert np.abs(out.astype(int) - expected.astype(int)).mean() < 3
