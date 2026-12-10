from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.db import Repo
from app.pipeline.types import AggregateResult, FrameResult, ProcessResult, RejectCode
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


def enrolled(client, fake, name, vec):
    pid = client.post("/api/persons", json={"name": name}).json()["id"]
    fake.queue(ok_result(vector=vec))
    assert client.post(f"/api/persons/{pid}/enroll", files=jpegs(5)).status_code == 200
    return pid


def test_health(client):
    r = client.get("/api/health").json()
    assert r == {"model_version": "test-v1", "provider": "FakeProvider", "threshold": 0.4}


def test_person_name_validation(client):
    r = client.post("/api/persons", json={"name": "  "})
    assert r.status_code == 422 and r.json()["code"] == "INVALID_NAME" and r.json()["message"]
    assert client.post("/api/persons", json={"name": "An"}).status_code == 201
    r = client.post("/api/persons", json={"name": " An "})
    assert r.status_code == 409 and r.json()["code"] == "NAME_TAKEN"
    assert len(client.get("/api/persons").json()) == 1


def test_enroll_success_then_identify_correct(client, fake):
    pid = client.post("/api/persons", json={"name": "An"}).json()["id"]
    assert client.get("/api/persons").json()[0]["enrolled"] is False
    fake.queue(ok_result(vector=unit(0)))
    r = client.post(f"/api/persons/{pid}/enroll", files=jpegs(5)).json()
    assert r["saved"] and len(r["frames"]) == 5 and "embedding" not in r["frames"][0]
    assert client.get("/api/persons").json()[0]["enrolled"] is True
    fake.queue(ok_result(vector=unit(0)))
    r = client.post("/api/identify", files=jpegs(5), data={"true_person_id": str(pid)}).json()
    assert r["status"] == "scored" and r["matched_person_id"] == pid and r["correct"]
    assert r["top5"][0] == {"person_id": pid, "name": "An", "score": pytest.approx(1.0)}
    att = client.get("/api/attempts").json()
    assert len(att) == 1 and att[0]["stale"] is False and att[0]["image_path"]
    assert client.get(f"/api/images/{att[0]['image_path']}").status_code == 200


def test_identify_stranger(client, fake):
    enrolled(client, fake, "An", unit(0))
    fake.queue(ok_result(vector=unit(1)))
    r = client.post("/api/identify", files=jpegs(5), data={"true_person_id": ""}).json()
    assert r["matched_person_id"] is None and r["correct"] is True


def test_enroll_failure_returns_frames(client, fake):
    pid = client.post("/api/persons", json={"name": "An"}).json()["id"]
    fake.queue(fail_result())
    r = client.post(f"/api/persons/{pid}/enroll", files=jpegs(5))
    assert r.status_code == 422 and r.json()["code"] == "NOT_ENOUGH_GOOD_FRAMES" and len(r.json()["frames"]) == 5
    assert client.get("/api/persons").json()[0]["enrolled"] is False


def test_enroll_unknown_person(client):
    r = client.post("/api/persons/999/enroll", files=jpegs(5))
    assert r.status_code == 404 and r.json()["code"] == "PERSON_NOT_FOUND"


def test_identify_rejected_is_logged(client, fake):
    pid = enrolled(client, fake, "An", unit(0))
    fake.queue(fail_result())
    r = client.post("/api/identify", files=jpegs(5), data={"true_person_id": str(pid)}).json()
    assert r["status"] == "rejected" and r["code"] == "NOT_ENOUGH_GOOD_FRAMES" and len(r["frames"]) == 5
    s = client.get("/api/stats").json()
    assert s["n_rejected"] == 1 and s["fta"] == 1.0


def test_identify_label_must_be_enrolled(client, fake):
    pid = client.post("/api/persons", json={"name": "An"}).json()["id"]
    r = client.post("/api/identify", files=jpegs(5), data={"true_person_id": str(pid)})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_LABEL"
    r = client.post("/api/identify", files=jpegs(5), data={"true_person_id": "abc"})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_LABEL"
    assert fake.received == []


def test_patch_label_validation(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    fake.queue(ok_result(vector=unit(0)))
    aid = client.post("/api/identify", files=jpegs(5), data={"true_person_id": str(a)}).json()["attempt_id"]
    r = client.patch(f"/api/attempts/{aid}", json={"true_person_id": 12345})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_LABEL"
    assert client.patch(f"/api/attempts/{aid}", json={"true_person_id": None}).status_code == 200
    assert client.get("/api/attempts").json()[0]["true_person_id"] is None
    assert client.patch(f"/api/attempts/{aid}", json={"excluded": True}).status_code == 200
    assert client.get("/api/stats").json()["n_attempts"] == 0
    assert client.patch("/api/attempts/999", json={"excluded": True}).status_code == 404


def test_stats_uses_current_templates(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    enrolled(client, fake, "Bình", unit(1))
    fake.queue(ok_result(vector=unit(0)))
    client.post("/api/identify", files=jpegs(5), data={"true_person_id": str(a)})
    s = client.get("/api/stats?target_far=0.05").json()
    assert s["n_genuine"] == 1 and s["n_impostor"] == 1 and s["target_far"] == 0.05
    fake.queue(ok_result(vector=unit(0)))  # đăng ký lại An → attempt cũ thành stale
    client.post(f"/api/persons/{a}/enroll", files=jpegs(5))
    s = client.get("/api/stats").json()
    assert s["n_genuine"] == 0 and s["stale_attempts"] == 1
    assert client.get("/api/attempts").json()[0]["stale"] is True


def test_delete_person(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    assert client.delete(f"/api/persons/{a}").status_code == 204
    assert client.get("/api/persons").json() == []
    assert client.delete(f"/api/persons/{a}").status_code == 404


def test_image_path_traversal(client):
    assert client.get("/api/images/../../config.toml").status_code == 404
    assert client.get("/api/images/%2e%2e/%2e%2e/config.toml").status_code == 404
    assert client.get("/api/images/..%2F..%2Fconfig.toml").status_code == 404
    assert client.get("/api/images/nope.jpg").status_code == 404


def test_too_many_images(client, fake):
    pid = client.post("/api/persons", json={"name": "An"}).json()["id"]
    r = client.post(f"/api/persons/{pid}/enroll", files=jpegs(9))
    assert r.status_code == 422 and r.json()["code"] == "TOO_MANY_IMAGES"
    r = client.post("/api/identify", files=jpegs(9), data={"true_person_id": ""})
    assert r.status_code == 422 and r.json()["code"] == "TOO_MANY_IMAGES"
    r = client.post(f"/api/persons/{pid}/enroll", data={"x": "1"})
    assert r.status_code == 422 and r.json()["code"] == "NOT_ENOUGH_GOOD_FRAMES"
    assert fake.received == []


def test_rejection_before_reenroll_becomes_stale(client, fake):
    a = enrolled(client, fake, "An", unit(0))
    fake.queue(fail_result())
    client.post("/api/identify", files=jpegs(5), data={"true_person_id": str(a)})
    assert client.get("/api/stats").json()["fta_genuine"] == 1.0
    assert client.get("/api/attempts").json()[0]["stale"] is False
    fake.queue(ok_result(vector=unit(0)))
    client.post(f"/api/persons/{a}/enroll", files=jpegs(5))  # đăng ký lại
    s = client.get("/api/stats").json()
    assert s["fta_genuine"] is None and s["stale_attempts"] == 1
    assert client.get("/api/attempts").json()[0]["stale"] is True


def test_fta_breakdown_uses_frame_reasons(client, fake):
    frames = [FrameResult(0, False, RejectCode.LOW_QUALITY, 0.9, 8.0)] + \
             [FrameResult(i, False, RejectCode.NO_FACE) for i in (1, 2)] + \
             [FrameResult(i, False, RejectCode.LOW_QUALITY, 0.9, 9.0) for i in (3, 4)]
    fake.queue(ProcessResult(frames, AggregateResult(False, RejectCode.NOT_ENOUGH_GOOD_FRAMES, None, [], 0, None)))
    r = client.post("/api/identify", files=jpegs(5), data={"true_person_id": ""}).json()
    assert r["code"] == "NOT_ENOUGH_GOOD_FRAMES" and r["main_reason"] == "LOW_QUALITY"
    assert client.get("/api/stats").json()["fta_by_reason"] == {"LOW_QUALITY": 1}
    assert client.get("/api/attempts").json()[0]["reject_reason"] == "LOW_QUALITY"
