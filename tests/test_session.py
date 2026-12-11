from dataclasses import replace

from app.config import Settings
from app.pipeline.types import FrameCode
from app.stream.session import FrameEval, StreamSession
from tests.conftest import unit

OKF = lambda: FrameEval(FrameCode.OK, [0.4, 0.3, 0.6, 0.6], embedding=unit(0), norm=30.0, image=b"j")
BAD = lambda c=FrameCode.POSE: FrameEval(c, [0.4, 0.3, 0.6, 0.6])
P = replace(Settings().profile("search"))   # settle 300, collect 1000, max 2500, lose 300, min 3


def run(session, frames):
    out = []
    for t, ev in frames:
        msgs = session.on_frame(t, ev)
        assert msgs[0]["type"] == "guide" and sum(m["type"] == "guide" for m in msgs) == 1
        out += msgs
    return out


def collecting_session(hints=False):
    s = StreamSession("search", P, Settings(), hints=hints, now_ms=0)
    run(s, [(0, OKF()), (200, OKF()), (300, OKF())])
    assert s.phase == "collect"
    return s


def test_settle_then_collect_then_done():
    s = StreamSession("search", P, Settings(), hints=False, now_ms=0)
    msgs = run(s, [(0, OKF()), (200, OKF()), (300, OKF())])
    assert [m["type"] for m in msgs[-2:]] == ["guide", "collect"] and "resolution" not in msgs[-1]
    assert msgs[-2]["state"] == "collect" and msgs[-2]["progress"] == 0.33 and msgs[-2]["box"] == [0.4, 0.3, 0.6, 0.6]
    run(s, [(600, OKF()), (900, OKF()), (1300, OKF())])
    assert s.done is not None and len(s.done) >= 3


def test_settle_resets_on_bad_frame():
    s = StreamSession("search", P, Settings(), hints=False, now_ms=0)
    run(s, [(0, OKF()), (200, BAD()), (400, OKF()), (650, OKF())])
    assert s.phase == "wait"


def test_short_loss_tolerated_long_loss_aborts():
    s = collecting_session()                      # reaches COLLECT at t=300
    run(s, [(400, BAD()), (500, OKF())]); assert s.phase == "collect"
    msgs = run(s, [(600, BAD(FrameCode.DARK)), (950, BAD(FrameCode.DARK))])
    assert s.phase == "wait" and msgs[-1]["code"] == "DARK" and msgs[-1]["state"] == "wait"


def test_multi_aborts_immediately_and_hints_resolution():
    s = collecting_session(hints=True)
    msgs = run(s, [(400, BAD(FrameCode.MULTI))])
    assert s.phase == "wait" and msgs[-1] == {"type": "resolution", "resolution": {"long_side": 320, "quality": 0.6}}


def test_iou_jump_counts_as_multi():
    s = collecting_session()
    far = FrameEval(FrameCode.OK, [0.0, 0.0, 0.1, 0.1], embedding=unit(0), norm=30.0)
    msgs = run(s, [(400, far)])
    assert msgs[0]["code"] == "MULTI" and msgs[0]["detail"].startswith("face jumped")


def test_collect_max_aborts_and_consistency_aborts():
    s = collecting_session()
    run(s, [(2900, OKF())]); assert s.phase == "wait"
    s = collecting_session()
    odd = lambda i: FrameEval(FrameCode.OK, [0.4, 0.3, 0.6, 0.6], embedding=unit(i), norm=30.0 - i)
    msgs = run(s, [(600, odd(1)), (900, odd(2)), (1300, odd(3))])
    assert s.phase == "wait" and msgs[-1]["code"] == "MULTI"


def test_ready_payloads():
    e = StreamSession("enroll", Settings().profile("enroll"), Settings(), hints=True, now_ms=0).ready()
    assert e["target"] == {"cx": 0.5, "cy": 0.45, "w": 0.45, "aspect": 1.3} and e["resolution"]["long_side"] == 320
    assert StreamSession("search", P, Settings(), hints=False, now_ms=0).ready() == {"type": "ready", "mode": "search"}


def test_collect_hint_with_hints():
    s = StreamSession("search", P, Settings(), hints=True, now_ms=0)
    msgs = run(s, [(0, OKF()), (300, OKF())])
    assert msgs[-1] == {"type": "collect", "resolution": {"long_side": 640, "quality": 0.85}}


def test_main_reason_most_frequent():
    s = StreamSession("search", P, Settings(), hints=False, now_ms=0)
    run(s, [(0, BAD(FrameCode.DARK)), (100, BAD(FrameCode.POSE)), (200, BAD(FrameCode.DARK))])
    assert s.main_reason() == FrameCode.DARK
    assert StreamSession("search", P, Settings(), hints=False, now_ms=0).main_reason() == FrameCode.NO_FACE


def test_transition_frame_without_embedding_is_not_kept():
    # the WS embeds only in collect, so the frame that triggers COLLECT has no embedding
    s = StreamSession("search", P, Settings(), hints=False, now_ms=0)
    plain = lambda: FrameEval(FrameCode.OK, [0.4, 0.3, 0.6, 0.6])
    msgs = run(s, [(0, plain()), (300, plain())])
    assert s.phase == "collect" and msgs[-2]["progress"] == 0.0
    run(s, [(600, OKF()), (900, OKF()), (1300, OKF())])
    assert s.done is not None and all(f.embedding is not None for f in s.done)
