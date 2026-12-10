import numpy as np

from app.config import Settings
from app.pipeline.detector import Detection
from app.pipeline.quality import aggregate, check_detections
from app.pipeline.types import FrameResult, RejectCode
from tests.conftest import normalize, unit

S = Settings()


def D(score: float, w: float) -> Detection:
    return Detection(np.array([100, 100, 100 + w, 100 + w], np.float32), np.zeros((5, 2), np.float32), score)


def F(i, ok, norm=None, emb=None, reason=None):
    return FrameResult(index=i, ok=ok, reason=reason, det_score=0.9 if ok else None, norm=norm, embedding=emb)


def test_no_face():
    assert check_detections([], S)[0] == RejectCode.NO_FACE


def test_background_face_counts_as_multiple():
    assert check_detections([D(0.9, 200), D(0.55, 60)], S)[0] == RejectCode.MULTIPLE_FACES


def test_low_score_single_face():
    assert check_detections([D(0.55, 200)], S)[0] == RejectCode.NO_FACE


def test_too_small():
    assert check_detections([D(0.9, 70)], S)[0] == RejectCode.FACE_TOO_SMALL


def test_ok():
    code, d = check_detections([D(0.9, 200)], S)
    assert code is None and d is not None


def test_aggregate_takes_top3_by_norm_and_renormalizes():
    frames = [F(i, ok=True, norm=n, emb=unit(i)) for i, n in enumerate([20, 30, 25, 10, 28])]
    r = aggregate(frames, top_k=3, min_good=2)
    assert r.ok and sorted(r.used_indices) == [1, 2, 4] and r.best_index == 1 and r.norm == 30
    assert np.isclose(np.linalg.norm(r.vector), 1.0)
    assert np.allclose(r.vector, normalize(unit(1) + unit(2) + unit(4)))


def test_aggregate_needs_two_good_frames():
    frames = [F(0, ok=True, norm=20, emb=unit(0))] + [F(i, ok=False, reason=RejectCode.NO_FACE) for i in (1, 2, 3, 4)]
    r = aggregate(frames, 3, 2)
    assert not r.ok and r.reason == RejectCode.NOT_ENOUGH_GOOD_FRAMES and r.best_index == 0


def test_aggregate_no_valid_frame_best_index_zero():
    frames = [F(i, ok=False, reason=RejectCode.NO_FACE) for i in range(3)]
    r = aggregate(frames, 3, 2)
    assert not r.ok and r.best_index == 0 and r.vector is None


def test_frame_to_public_has_no_embedding():
    p = F(2, ok=False, reason=RejectCode.LOW_QUALITY, norm=5.0).to_public()
    assert p == {"index": 2, "accepted": False, "code": "LOW_QUALITY",
                 "message": "Ảnh chất lượng thấp (mờ/tối/nghiêng)", "det_score": None, "norm": 5.0}


def test_identify_min_face_px_override():
    assert check_detections([D(0.9, 50)], S)[0] == RejectCode.FACE_TOO_SMALL
    code, d = check_detections([D(0.9, 50)], S, min_face_px=S.identify_min_face_px)
    assert code is None and d is not None
    assert check_detections([D(0.9, 35)], S, min_face_px=40)[0] == RejectCode.FACE_TOO_SMALL


def test_identify_ignores_much_smaller_background_face():
    # người ngồi trước camera 151 px, đồng nghiệp phía sau 56 px nhưng điểm detector cao hơn
    code, d = check_detections([D(0.86, 56), D(0.73, 151)], S, min_face_px=40,
                               background_ratio=S.identify_background_ratio)
    assert code is None and float(d.bbox[2] - d.bbox[0]) == 151


def test_identify_comparable_second_face_is_multiple():
    assert check_detections([D(0.9, 150), D(0.8, 100)], S, min_face_px=40,
                            background_ratio=S.identify_background_ratio)[0] == RejectCode.MULTIPLE_FACES


def test_identify_side_desk_colleague_at_52_percent_is_background():
    # ca thực tế: người 109 px, đồng nghiệp bàn bên 57 px
    code, d = check_detections([D(0.85, 109), D(0.84, 57)], S, min_face_px=40,
                               background_ratio=S.identify_background_ratio)
    assert code is None and float(d.bbox[2] - d.bbox[0]) == 109


def test_enroll_still_rejects_background_face():
    assert S.identify_background_ratio == 0.6
    assert check_detections([D(0.86, 56), D(0.73, 151)], S)[0] == RejectCode.MULTIPLE_FACES
