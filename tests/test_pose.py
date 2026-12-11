import cv2
import numpy as np
import pytest

from app.pipeline.pose import MODEL_5PT, estimate_pose


def project(yaw, pitch, roll, w=640, h=480):
    rx, ry, rz = np.radians([pitch, yaw, roll])
    R = cv2.Rodrigues(np.array([0, 0, rz]))[0] @ cv2.Rodrigues(np.array([0, ry, 0]))[0] @ cv2.Rodrigues(np.array([rx, 0, 0]))[0]
    K = np.array([[max(w, h), 0, w / 2], [0, max(w, h), h / 2], [0, 0, 1]], float)
    pts, _ = cv2.projectPoints(MODEL_5PT * 3.0, cv2.Rodrigues(R)[0], np.array([0, 0, 600.0]), K, None)
    return pts.reshape(5, 2).astype(np.float32)


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (20, 0, 0), (-25, 0, 0), (0, 15, 0), (0, -15, 0), (0, 0, 10), (15, 10, 5)])
def test_pose_round_trip(yaw, pitch, roll):
    p = estimate_pose(project(yaw, pitch, roll), 640, 480)
    assert abs(abs(p.yaw) - abs(yaw)) < 3 and abs(abs(p.pitch) - abs(pitch)) < 3 and abs(abs(p.roll) - abs(roll)) < 3


def test_off_centre_frontal_face_reads_as_frontal():
    from app.pipeline.preprocess import ARCFACE_TEMPLATE
    kps = (ARCFACE_TEMPLATE - 56.0) * 3.0 + np.array([520.0, 240.0], np.float32)   # far right of a 640x480 frame
    p = estimate_pose(kps, 640, 480)
    assert abs(p.yaw) < 5 and abs(p.pitch) < 8


def _template_kps(nose_dy=0.0, scale=3.0, centre=(320.0, 240.0)):
    from app.pipeline.preprocess import ARCFACE_TEMPLATE
    k = (ARCFACE_TEMPLATE - 56.0).astype(np.float64)
    k[2, 1] += nose_dy
    return (k * scale + np.array(centre)).astype(np.float32)


def test_pitch_is_monotonic_and_signed_in_nose_position():
    # nose moving down (toward the mouth) = head tilted down; pitch must move one way, never back
    pitches = [estimate_pose(_template_kps(dy), 640, 480).pitch for dy in (-6, -4, -2, 0, 2, 4, 6)]
    diffs = np.diff(pitches)
    assert (diffs > 0).all() or (diffs < 0).all(), pitches
    assert np.sign(pitches[0]) != np.sign(pitches[-1])


def test_noisy_frontal_template_stays_inside_enroll_gate():
    from app.config import Settings
    e = Settings().profile("enroll")
    rng = np.random.default_rng(0)
    base = estimate_pose(_template_kps(), 640, 480)
    for _ in range(200):
        p = estimate_pose(_template_kps() + rng.normal(0, 1.5, (5, 2)).astype(np.float32), 640, 480)
        assert abs(p.yaw - base.yaw) < 8 and abs(p.pitch - base.pitch) < 8, (p, base)
        assert abs(p.yaw) < e.max_yaw and abs(p.roll) < e.max_roll
