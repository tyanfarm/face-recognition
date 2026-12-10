from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.db import Repo
from app.pipeline.types import AggregateResult, FrameResult, ProcessResult, RejectCode
from app.matcher import ScoreEntry
from tests.conftest import unit


class FakePipeline:
    def __init__(self):
        self._queue: list[ProcessResult] = []
        self.received: list[int] = []
        self.profiles: list[str] = []

    def queue(self, r: ProcessResult) -> None:
        self._queue.append(r)

    def process(self, images, profile="enroll"):
        self.received.append(len(images))
        self.profiles.append(profile)
        return self._queue.pop(0)

    def info(self):
        return {"model_version": "test-v1", "provider": "FakeProvider"}


def ok_result(vector, n=5):
    frames = [FrameResult(i, True, None, 0.9, 30.0, vector) for i in range(n)]
    return ProcessResult(frames, AggregateResult(True, None, vector, [0, 1, 2], 0, 30.0))


def fail_result(n=5):
    frames = [FrameResult(0, True, None, 0.9, 30.0, unit(0))] + \
             [FrameResult(i, False, RejectCode.NO_FACE) for i in range(1, n)]
    return ProcessResult(frames, AggregateResult(False, RejectCode.NOT_ENOUGH_GOOD_FRAMES, None, [], 0, 30.0))


def jpegs(n):
    return [("images", (f"f{i}.jpg", b"\xff\xd8fakejpeg", "image/jpeg")) for i in range(n)]


@pytest.fixture
def fake():
    return FakePipeline()


@pytest.fixture
def settings(tmp_path):
    return replace(Settings(), data_dir=tmp_path / "data", model_version="test-v1")


@pytest.fixture
def client(settings, fake, tmp_path):
    return TestClient(create_app(settings, pipeline=fake, repo=Repo(tmp_path / "t.db")))


UIDS = {"An": "an", "Bình": "binh"}


def enrolled(client, fake, name, vec):
    pid = client.post("/api/users", json={"user_id": UIDS[name], "name": name}).json()["user_id"]
    fake.queue(ok_result(vector=vec))
    assert client.post(f"/api/users/{pid}/enroll", files=jpegs(5)).status_code == 200
    return pid


def identify(client, fake, result) -> int:
    fake.queue(result)
    return client.post("/api/identify", files=jpegs(5)).json()["attempt_id"]


def label(client, aid, pid):
    r = client.patch(f"/api/attempts/{aid}", json={"true_user_id": pid})
    assert r.status_code == 200, r.json()
    return r.json()


def test_health(client):
    r = client.get("/api/health").json()
    assert r == {"model_version": "test-v1", "provider": "FakeProvider", "threshold": 0.4}


def test_create_user_validation(client):
    for bad in [{}, {"name": "An"}, {"user_id": ""}, {"user_id": "a b"}, {"user_id": "../x"},
                {"user_id": ".hidden"}, {"user_id": "x" * 65}, {"user_id": True}, {"user_id": 1.5}]:
        r = client.post("/api/users", json=bad)
        assert r.status_code == 422 and r.json()["code"] == "INVALID_USER_ID" and r.json()["message"], bad
    r = client.post("/api/users", json={"user_id": "an", "name": "  "})
    assert r.status_code == 422 and r.json()["code"] == "INVALID_NAME"
    r = client.post("/api/users", json={"user_id": "an", "name": " An "})
    assert r.status_code == 201 and r.json() == {"user_id": "an", "name": "An"}
    r = client.post("/api/users", json={"user_id": "an", "name": "Khác"})
    assert r.status_code == 409 and r.json()["code"] == "USER_ID_TAKEN"
    assert client.post("/api/users", json={"user_id": "an2", "name": "An"}).status_code == 201  # trùng tên vẫn được
    assert len(client.get("/api/users").json()) == 2


def test_create_user_defaults_and_numeric_id(client):
    r = client.post("/api/users", json={"user_id": "user_123@corp.vn"})
    assert r.status_code == 201 and r.json() == {"user_id": "user_123@corp.vn", "name": "user_123@corp.vn"}
    r = client.post("/api/users", json={"user_id": 42, "name": "Số"})
    assert r.status_code == 201 and r.json()["user_id"] == "42"
    users = {u["user_id"]: u for u in client.get("/api/users").json()}
    assert set(users) == {"user_123@corp.vn", "42"} and users["42"]["enrolled"] is False


def test_enroll_success_then_identify_correct(client, fake):
    r = client.post("/api/users", json={"user_id": "an", "name": "An"})
    assert r.status_code == 201
    pid = "an"
    u = client.get("/api/users").json()[0]
    assert (u["user_id"], u["name"], u["enrolled"]) == ("an", "An", False) and "id" not in u
    fake.queue(ok_result(vector=unit(0)))
    r = client.post(f"/api/users/{pid}/enroll", files=jpegs(5)).json()
    assert r["saved"] and len(r["frames"]) == 5 and "embedding" not in r["frames"][0]
    assert client.get("/api/users").json()[0]["enrolled"] is True
    fake.queue(ok_result(vector=unit(0)))
    r = client.post("/api/identify", files=jpegs(5)).json()
    assert r["status"] == "scored" and r["matched_user_id"] == pid and r["matched_name"] == "An"
    assert r["top5"][0] == {"user_id": pid, "name": "An", "score": pytest.approx(1.0)}
    att = client.get("/api/attempts").json()
    assert len(att) == 1 and att[0]["stale"] is False and att[0]["image_path"]
    assert client.get(f"/api/images/{att[0]['image_path']}").status_code == 200


def test_identify_stranger(client, fake):
    enrolled(client, fake, "An", unit(0))
    fake.queue(ok_result(vector=unit(1)))
    r = client.post("/api/identify", files=jpegs(5)).json()
    assert r["matched_user_id"] is None and r["matched_name"] is None


def test_enroll_failure_returns_frames(client, fake):
    pid = client.post("/api/users", json={"user_id": "an", "name": "An"}).json()["user_id"]
    fake.queue(fail_result())
    r = client.post(f"/api/users/{pid}/enroll", files=jpegs(5))
    assert r.status_code == 422 and r.json()["code"] == "NOT_ENOUGH_GOOD_FRAMES" and len(r.json()["frames"]) == 5
    assert client.get("/api/users").json()[0]["enrolled"] is False


def test_enroll_unknown_user(client):
    r = client.post("/api/users/999/enroll", files=jpegs(5))
    assert r.status_code == 404 and r.json()["code"] == "USER_NOT_FOUND"


def test_identify_rejected_is_logged(client, fake):
    pid = enrolled(client, fake, "An", unit(0))
    fake.queue(fail_result())
    r = client.post("/api/identify", files=jpegs(5)).json()
    assert r["status"] == "rejected" and r["code"] == "NOT_ENOUGH_GOOD_FRAMES" and len(r["frames"]) == 5
    label(client, r["attempt_id"], pid)
    s = client.get("/api/stats").json()
    assert s["n_rejected"] == 1 and s["fta"] == 1.0


def test_patch_label_validation(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    aid = identify(client, fake, ok_result(vector=unit(0)))
    label(client, aid, a)
    r = client.patch(f"/api/attempts/{aid}", json={"true_user_id": 12345})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_LABEL"
    assert client.patch(f"/api/attempts/{aid}", json={"true_user_id": None}).status_code == 200
    assert client.get("/api/attempts").json()[0]["true_user_id"] is None
    assert client.patch(f"/api/attempts/{aid}", json={"excluded": True}).status_code == 200
    assert client.get("/api/stats").json()["n_attempts"] == 0
    assert client.patch("/api/attempts/999", json={"excluded": True}).status_code == 404


def test_stats_uses_current_templates(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    enrolled(client, fake, "Bình", unit(1))
    label(client, identify(client, fake, ok_result(vector=unit(0))), a)
    s = client.get("/api/stats?target_far=0.05").json()
    assert s["n_genuine"] == 1 and s["n_impostor"] == 1 and s["target_far"] == 0.05
    fake.queue(ok_result(vector=unit(0)))  # đăng ký lại An → attempt cũ thành stale
    client.post(f"/api/users/{a}/enroll", files=jpegs(5))
    s = client.get("/api/stats").json()
    assert s["n_genuine"] == 0 and s["stale_attempts"] == 1
    assert client.get("/api/attempts").json()[0]["stale"] is True


def test_delete_user(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    assert client.delete(f"/api/users/{a}").status_code == 204
    assert client.get("/api/users").json() == []
    assert client.delete(f"/api/users/{a}").status_code == 404


def test_image_path_traversal(client):
    assert client.get("/api/images/../../config.toml").status_code == 404
    assert client.get("/api/images/%2e%2e/%2e%2e/config.toml").status_code == 404
    assert client.get("/api/images/..%2F..%2Fconfig.toml").status_code == 404
    assert client.get("/api/images/nope.jpg").status_code == 404


def test_too_many_images(client, fake):
    pid = client.post("/api/users", json={"user_id": "an", "name": "An"}).json()["user_id"]
    r = client.post(f"/api/users/{pid}/enroll", files=jpegs(9))
    assert r.status_code == 422 and r.json()["code"] == "TOO_MANY_IMAGES"
    r = client.post("/api/identify", files=jpegs(9))
    assert r.status_code == 422 and r.json()["code"] == "TOO_MANY_IMAGES"
    r = client.post(f"/api/users/{pid}/enroll", data={"x": "1"})
    assert r.status_code == 422 and r.json()["code"] == "NOT_ENOUGH_GOOD_FRAMES"
    assert fake.received == []


def test_rejection_before_reenroll_becomes_stale(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    label(client, identify(client, fake, fail_result()), a)
    assert client.get("/api/stats").json()["fta_genuine"] == 1.0
    assert client.get("/api/attempts").json()[0]["stale"] is False
    fake.queue(ok_result(vector=unit(0)))
    client.post(f"/api/users/{a}/enroll", files=jpegs(5))  # đăng ký lại
    s = client.get("/api/stats").json()
    assert s["fta_genuine"] is None and s["stale_attempts"] == 1
    assert client.get("/api/attempts").json()[0]["stale"] is True


def test_fta_breakdown_uses_frame_reasons(client, fake):
    frames = [FrameResult(0, False, RejectCode.LOW_QUALITY, 0.9, 8.0)] + \
             [FrameResult(i, False, RejectCode.NO_FACE) for i in (1, 2)] + \
             [FrameResult(i, False, RejectCode.LOW_QUALITY, 0.9, 9.0) for i in (3, 4)]
    fake.queue(ProcessResult(frames, AggregateResult(False, RejectCode.NOT_ENOUGH_GOOD_FRAMES, None, [], 0, None)))
    r = client.post("/api/identify", files=jpegs(5)).json()
    label(client, r["attempt_id"], None)
    assert r["code"] == "NOT_ENOUGH_GOOD_FRAMES" and r["main_reason"] == "LOW_QUALITY"
    assert client.get("/api/stats").json()["fta_by_reason"] == {"LOW_QUALITY": 1}
    assert client.get("/api/attempts").json()[0]["reject_reason"] == "LOW_QUALITY"


def test_identify_is_unlabeled_and_uses_identify_profile(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    fake.queue(ok_result(unit(0)))
    r = client.post("/api/identify", files=jpegs(5), data={"true_user_id": str(a)}).json()
    assert fake.profiles == ["enroll", "identify"]
    assert r["matched_user_id"] == a and r["matched_name"] == "An" and "correct" not in r
    att = client.get("/api/attempts").json()[0]
    assert att["labeled"] is False and att["true_user_id"] is None and att["candidate_ids"] == [a]
    s = client.get("/api/stats").json()
    assert s["n_unlabeled"] == 1 and s["n_attempts"] == 0


def test_label_rejected_attempt_as_user(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    aid = identify(client, fake, fail_result())
    assert client.get("/api/attempts").json()[0]["candidate_ids"] == [a]
    r = label(client, aid, a)
    assert r["labeled"] is True and r["true_user_id"] == a
    s = client.get("/api/stats").json()
    assert s["n_unlabeled"] == 0 and s["fta_genuine"] == 1.0


def test_label_after_reenroll_is_stale(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    aid = identify(client, fake, ok_result(unit(0)))
    rid = identify(client, fake, fail_result())
    fake.queue(ok_result(unit(1)))
    client.post(f"/api/users/{a}/enroll", files=jpegs(5))  # đăng ký lại trước khi gắn nhãn
    label(client, aid, a)
    label(client, rid, a)
    atts = {x["id"]: x for x in client.get("/api/attempts").json()}
    assert atts[aid]["stale"] is True and atts[rid]["stale"] is True
    s = client.get("/api/stats").json()
    assert s["stale_attempts"] == 2 and s["n_genuine"] == 0 and s["fta_genuine"] is None


def test_unlabel_and_stranger_label(client, fake):
    enrolled(client, fake, "An", unit(0))
    aid = identify(client, fake, ok_result(unit(0)))
    r = client.patch(f"/api/attempts/{aid}", json={"true_user_id": 999})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_LABEL"
    assert client.get("/api/stats").json()["n_unlabeled"] == 1
    label(client, aid, None)
    assert client.get("/api/stats").json()["n_unlabeled"] == 0
    r = client.patch(f"/api/attempts/{aid}", json={"labeled": False}).json()
    assert r["labeled"] is False and r["true_user_id"] is None
    assert client.get("/api/stats").json()["n_unlabeled"] == 1


def test_old_labeled_row_still_relabelable(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    tid = client.app.state.repo.current_templates("test-v1")[a][0]
    repo = client.app.state.repo
    aid = repo.add_attempt(model_version="test-v1", true_user_id=None, status="scored", reject_reason=None,
                           query_embedding=unit(0), query_norm=30.0, top1_user_id=a, top1_score=0.9,
                           scores=[ScoreEntry(a, tid, 0.9)], threshold_at_time=0.4, image_path=None)
    att = client.get("/api/attempts").json()[0]
    assert att["labeled"] is True and att["candidate_ids"] == [a]
    label(client, aid, a)
    assert repo.get_attempt(aid)["label_template_id"] == tid
    assert client.get("/api/stats").json()["n_genuine"] == 1


def test_enroll_and_identify_with_external_style_id(client, fake):
    uid = "user_123@corp.vn"
    assert client.post("/api/users", json={"user_id": uid, "name": "An"}).status_code == 201
    fake.queue(ok_result(vector=unit(0)))
    assert client.post(f"/api/users/{uid}/enroll", files=jpegs(5)).status_code == 200
    fake.queue(ok_result(vector=unit(0)))
    r = client.post("/api/identify", files=jpegs(5)).json()
    assert r["matched_user_id"] == uid and r["top5"][0]["user_id"] == uid
    assert client.post("/api/users/khong-co/enroll", files=jpegs(5)).json()["code"] == "USER_NOT_FOUND"
    assert client.delete(f"/api/users/{uid}").status_code == 204
