import time
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse

from app.api import create_app
from app.config import Settings
from app.db import Repo
from tests.conftest import unit
from tests.fakes import FakePipeline, noise_jpeg

FAST = dict(settle_ms=0, collect_ms=0, min_frames=3)


def make_settings(tmp_path, **kw):
    s = Settings()
    return replace(s, data_dir=tmp_path / "data", model_version="test-v1", api_keys=["k"],
                   stream_enroll=replace(s.stream_enroll, **FAST),
                   stream_search=replace(s.stream_search, **FAST), **kw)


@pytest.fixture
def fake():
    return FakePipeline()


def build(tmp_path, fake, **kw):
    return create_app(make_settings(tmp_path, **kw), pipeline=fake, repo=Repo(tmp_path / "t.db"))


@pytest.fixture
def app(tmp_path, fake):
    return build(tmp_path, fake)


@pytest.fixture
def client(app):
    return TestClient(app, headers={"Authorization": "Bearer k"})


@pytest.fixture
def client_limit_1(tmp_path, fake):
    return TestClient(build(tmp_path, fake, max_connections_per_key=1), headers={"Authorization": "Bearer k"})


@pytest.fixture
def client_fast_timeouts(tmp_path, fake):
    return TestClient(build(tmp_path, fake, stream_idle_s=0.2, stream_timeout_s=0.5), headers={"Authorization": "Bearer k"})


def jpegs(n):
    return [("images", (f"f{i}.jpg", noise_jpeg(), "image/jpeg")) for i in range(n)]


def enrolled(client, fake, uid, vec):
    fake.vectors = [(vec, 30.0)] * 3
    assert client.post("/faces", data={"user_id": uid}, files=jpegs(3)).status_code == 200


def connect(c, q="mode=search", key="k"):
    return c.websocket_connect(f"/faces/stream?{q}", headers={"Authorization": f"Bearer {key}"} if key else {"Authorization": ""})


def drive(ws, frame=noise_jpeg, limit=50) -> list[dict]:
    """Send a frame after each guide; collect every message until result/error."""
    out = []
    for _ in range(limit):
        ws.send_bytes(frame())
        while True:
            m = ws.receive_json(); out.append(m)
            if m["type"] in ("result", "error"): return out
            if m["type"] == "guide": break
    raise AssertionError("no result")


def denied(c, q, key="k") -> WebSocketDenialResponse:
    with pytest.raises(WebSocketDenialResponse) as e:
        with connect(c, q, key): pass
    return e.value


def test_search_happy_path_message_order(client, fake):
    enrolled(client, fake, "a", unit(0)); fake.vectors = [(unit(0), 30.0)] * 10
    with connect(client) as ws:
        assert ws.receive_json() == {"type": "ready", "mode": "search"}
        msgs = drive(ws)
    types = [m["type"] for m in msgs]
    assert types.index("collect") < types.index("processing") < types.index("result") == len(types) - 1
    r = msgs[-1]
    assert set(r) == {"type", "mode", "search_id", "status", "matched", "threshold", "results", "quality"}
    assert r["status"] == "matched" and r["matched"]["user_id"] == "a"
    assert all("resolution" not in m for m in msgs)
    att = client.get("/api/attempts").json()
    assert len(att) == 1 and att[0]["id"] == r["search_id"] and att[0]["image_path"]


def test_enroll_over_stream(client, fake):
    with connect(client, "mode=enroll&user_id=u1&name=An") as ws:
        ws.receive_json()
        r = drive(ws)[-1]
    assert r["type"] == "result" and r["status"] == "enrolled" and r["name"] == "An" and r["created"] is True
    assert [f["user_id"] for f in client.get("/faces").json()] == ["u1"]


def test_enroll_ready_has_target_and_hints_opt_in(client):
    with connect(client, "mode=enroll&user_id=u1&hints=true") as ws:
        m = ws.receive_json()
        assert m["target"]["cy"] == 0.45 and m["resolution"] == {"long_side": 320, "quality": 0.6}


def test_hints_collect_message(client, fake):
    with connect(client, "mode=search&hints=true") as ws:
        ws.receive_json()
        msgs = drive(ws)
    assert {"type": "collect", "resolution": {"long_side": 640, "quality": 0.85}} in msgs


def test_handshake_rejections_are_http(client, fake):
    r = denied(client, "mode=search", key="bad")
    assert r.status_code == 401 and r.json()["code"] == "UNAUTHORIZED"
    r = denied(client, "top_k=5")
    assert r.status_code == 422 and r.json()["detail"] == "missing mode"
    r = denied(client, "mode=enroll")
    assert r.status_code == 422 and r.json()["detail"] == "missing user_id"
    enrolled(client, fake, "a", unit(0))
    r = denied(client, "mode=enroll&user_id=a")
    assert r.status_code == 409 and r.json()["code"] == "FACE_EXISTS"


def test_lenient_query_values_connect(client):
    for q in ["mode=serach&top_k=abc&foo=1", "mode=enroll&user_id=a b&overwrite=maybe&hints=nope"]:
        with connect(client, q) as ws:
            m = ws.receive_json()
            assert m["type"] == "ready" and "resolution" not in m


def test_connection_limit_is_http_429(client_limit_1):        # max_connections_per_key=1
    with connect(client_limit_1) as ws:
        ws.receive_json()
        assert denied(client_limit_1, "mode=search").status_code == 429


def test_too_large_frames_close_after_five(client):
    from starlette.websockets import WebSocketDisconnect
    with connect(client) as ws:
        ws.receive_json()
        for _ in range(5):
            ws.send_bytes(b"\xff\xd8" + b"0" * 300_001); m = ws.receive_json()
        assert m["type"] == "error" and m["code"] == "FRAME_TOO_LARGE"
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_json()
        assert e.value.code == 4400


def test_connection_slots_released_on_disconnect(client, app, fake):
    for _ in range(25):                           # limit is 20: leaking slots would give a 429 here
        with connect(client) as ws:
            ws.receive_json()
    with connect(client) as ws:                    # mid-processing drop
        ws.receive_json(); ws.send_bytes(noise_jpeg())
    time.sleep(0.1)
    assert all(v == 0 for v in app.state.ws_slots.values())


def test_idle_and_timeout(client_fast_timeouts, fake):   # stream_idle_s=0.2, stream_timeout_s=0.5
    from starlette.websockets import WebSocketDisconnect
    with connect(client_fast_timeouts) as ws:
        ws.receive_json(); m = ws.receive_json()
        assert m["code"] == "IDLE"
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_json()
        assert e.value.code == 4408
    fake.dets = lambda img: []
    with connect(client_fast_timeouts) as ws:
        ws.receive_json()
        m = {}
        while m.get("type") != "error":
            ws.send_bytes(noise_jpeg()); m = ws.receive_json()
        assert m["code"] == "TIMEOUT" and m["main_reason"] == "NO_FACE"
    att = client_fast_timeouts.get("/api/attempts").json()
    assert len(att) == 1 and att[0]["status"] == "rejected" and att[0]["reject_reason"] == "NO_FACE"


def test_ws_subprotocol_auth(app):
    c = TestClient(app)                                  # no default Authorization header
    with c.websocket_connect("/faces/stream?mode=search", subprotocols=["bearer", "k"]) as ws:
        assert ws.accepted_subprotocol == "bearer"
        assert ws.receive_json()["type"] == "ready"
    for protos in (["bearer", "bad"], ["bearer"], ["other", "k"]):
        with pytest.raises(WebSocketDenialResponse) as e:
            with c.websocket_connect("/faces/stream?mode=search", subprotocols=protos): pass
        assert e.value.status_code == 401


def test_ws_x_api_key_rejected(app):
    c = TestClient(app)
    with pytest.raises(WebSocketDenialResponse) as e:
        with c.websocket_connect("/faces/stream?mode=search", headers={"x-api-key": "k"}): pass
    assert e.value.status_code == 401


def test_ws_header_and_subprotocol_share_key_slots(tmp_path, fake):
    c = TestClient(build(tmp_path, fake, max_connections_per_key=1))
    with c.websocket_connect("/faces/stream?mode=search", headers={"Authorization": "Bearer k"}) as ws:
        ws.receive_json()
        with pytest.raises(WebSocketDenialResponse) as e:
            with c.websocket_connect("/faces/stream?mode=search", subprotocols=["bearer", "k"]): pass
        assert e.value.status_code == 429
