import cv2
import numpy as np

from app.pipeline.preprocess import ARCFACE_TEMPLATE, align_face, similarity_matrix, to_model_input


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


def _lstsq_similarity(src, dst):
    """Tham chiếu độc lập: giải bình phương tối thiểu tuyến tính cho [a -b tx; b a ty]."""
    A, y = [], []
    for (x0, y0), (u, v) in zip(src, dst):
        A.append([x0, -y0, 1, 0]); y.append(u)
        A.append([y0, x0, 0, 1]); y.append(v)
    a, b, tx, ty = np.linalg.lstsq(np.array(A, float), np.array(y, float), rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty]])


def test_similarity_is_least_squares_over_all_points():
    """Giống norm_crop (Umeyama): mọi điểm đều tham gia, không loại điểm 'ngoại lai' như LMEDS."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        kps = ARCFACE_TEMPLATE * rng.uniform(1.5, 3) + rng.uniform(50, 300, 2)
        kps = kps + rng.normal(0, 2, kps.shape)
        kps[2] += rng.uniform(-8, 8, 2)  # mũi lệch như khi hơi quay đầu
        M = similarity_matrix(kps.astype(np.float32))
        assert np.allclose(M, _lstsq_similarity(kps, ARCFACE_TEMPLATE), atol=1e-3)
