from dataclasses import replace

import cv2
import numpy as np
import pytest

from app.config import Settings
from app.pipeline.assess import assess
from app.pipeline.types import FrameCode
from tests.fakes import face_det, noise_jpeg

S = Settings(); E = S.profile("enroll"); Q = S.profile("search")


def img(w=640, h=480): return cv2.imdecode(np.frombuffer(noise_jpeg(w, h), np.uint8), cv2.IMREAD_COLOR)


def test_ok_frontal_in_oval():
    i = img(); a = assess(i, [face_det(640, 480)], E, S, phase="collect")
    assert a.code == FrameCode.OK and a.aligned.shape == (112, 112, 3)


@pytest.mark.parametrize("cx,cy,code", [(0.65, 0.45, "MOVE_LEFT"), (0.35, 0.45, "MOVE_RIGHT"),
                                        (0.5, 0.60, "MOVE_UP"), (0.5, 0.33, "MOVE_DOWN")])
def test_directions_are_in_mirrored_view(cx, cy, code):
    assert assess(img(), [face_det(640, 480, cx=cx, cy=cy)], E, S, phase="guide").code == code


def test_portrait_frame_ok():
    assert assess(img(480, 640), [face_det(480, 640)], E, S, phase="collect").code == FrameCode.OK


def test_far_near_by_oval_ratio():
    assert assess(img(), [face_det(640, 480, width=0.5 * 0.45 * 640)], E, S, phase="guide").code == FrameCode.FAR
    assert assess(img(), [face_det(640, 480, width=1.2 * 0.45 * 640)], E, S, phase="guide").code == FrameCode.NEAR


def test_search_ignores_position_and_rest_skips_target():
    d = face_det(640, 480, cx=0.2, cy=0.6, width=60)
    assert assess(img(), [d], Q, S, phase="collect").code == FrameCode.OK
    assert assess(img(), [face_det(640, 480, cx=0.2)], E, S, phase="collect", use_target=False).code == FrameCode.OK


def test_min_face_px_scaled_in_guide_only():
    small, d = img(320, 240), face_det(320, 240, width=60)
    p = replace(E, target=None)
    assert assess(small, [d], p, S, phase="guide").code == FrameCode.OK      # 60 ≥ 80*0.5
    a = assess(small, [d], p, S, phase="collect")
    assert a.code == FrameCode.FAR and a.detail == "frame 320x240: face 60px < min_face_px 80"


def test_multi_background_edge_lowscore():
    main, bg = face_det(640, 480), face_det(640, 480, cx=0.9, width=50)
    assert assess(img(), [main, bg], E, S, phase="guide").code == FrameCode.OK
    assert assess(img(), [main, face_det(640, 480, cx=0.2)], E, S, phase="guide").code == FrameCode.MULTI
    assert assess(img(), [], E, S, phase="guide").code == FrameCode.NO_FACE
    edge = face_det(640, 480, cx=0.5, cy=0.05)
    assert assess(img(), [edge], Q, S, phase="guide").code == FrameCode.EDGE


def test_dark_and_blur():
    dark = cv2.imdecode(np.frombuffer(noise_jpeg(mean=20), np.uint8), cv2.IMREAD_COLOR)
    assert assess(dark, [face_det(640, 480)], E, S, phase="guide").code == FrameCode.DARK
    flat = np.full((480, 640, 3), 128, np.uint8)
    assert assess(flat, [face_det(640, 480)], E, S, phase="guide").code == FrameCode.BLUR


def test_blurred_face_at_frame_edge_is_still_blur():
    # the aligned crop overhangs the box; its black border must not count as sharp detail
    blurred = cv2.GaussianBlur(img(), (0, 0), 6)
    w = 0.85 * 0.45 * 640
    d = face_det(640, 480, cx=1 - (w / 2 + 2) / 640, cy=0.5)    # box 2 px from the left edge
    assert d.bbox[0] >= 0
    a = assess(blurred, [d], Q, S, phase="collect")
    assert a.code == FrameCode.BLUR, a
    centred = assess(blurred, [face_det(640, 480)], Q, S, phase="collect")
    assert centred.code == FrameCode.BLUR
