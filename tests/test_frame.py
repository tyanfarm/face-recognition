import cv2
import numpy as np
import pytest

from app.pipeline.frame import aspect_detail, image_size, read_frame
from app.pipeline.types import FrameCode


def jpg(w, h): return cv2.imencode(".jpg", np.full((h, w, 3), 128, np.uint8))[1].tobytes()
KW = dict(max_bytes=300_000, max_side=1920, long_side=640)


@pytest.mark.parametrize("w,h,out", [(640, 480, (640, 480)), (480, 640, (480, 640)),
                                     (1280, 720, (640, 360)), (320, 240, (320, 240))])
def test_normalizes_keeping_orientation(w, h, out):
    f = read_frame(jpg(w, h), **KW)
    assert (f.img.shape[1], f.img.shape[0]) == out and (f.src_w, f.src_h) == (w, h)


def test_header_size_png_and_garbage():
    assert image_size(jpg(33, 17)) == (33, 17)
    assert image_size(cv2.imencode(".png", np.zeros((5, 7, 3), np.uint8))[1].tobytes()) == (7, 5)
    assert image_size(b"\xff\xd8garbage") is None


def test_too_large_by_bytes_or_side():
    assert read_frame(b"\xff\xd8" + b"0" * 300_001, **KW).code == FrameCode.FRAME_TOO_LARGE
    assert read_frame(jpg(2000, 100), **KW).code == FrameCode.FRAME_TOO_LARGE


def test_header_bomb_rejected_without_decode(monkeypatch):
    data = bytearray(jpg(64, 64))
    i = data.index(b"\xff\xc0")                       # SOF0: len(2) precision(1) height(2) width(2)
    data[i + 5:i + 9] = (20000).to_bytes(2, "big") * 2
    monkeypatch.setattr(cv2, "imdecode", lambda *a: pytest.fail("decoded a bomb"))
    assert read_frame(bytes(data), **KW).code == FrameCode.FRAME_TOO_LARGE


def test_invalid_image():
    assert read_frame(b"not an image", **KW).code == FrameCode.INVALID_IMAGE


def test_aspect_detail():
    assert aspect_detail(640, 480) is None and aspect_detail(480, 640) is None and aspect_detail(1280, 720) is None
    assert aspect_detail(640, 600) == "unusual aspect ratio 1.07, image may be stretched"
