import uuid
from dataclasses import replace
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.db import Repo
from app.matcher import ScoreEntry
from tests.conftest import unit
from tests.fakes import FakePipeline, noise_jpeg

JPEG = noise_jpeg()


def jpegs(n):
    return [("images", (f"f{i}.jpg", JPEG, "image/jpeg")) for i in range(n)]


@pytest.fixture
def fake():
    return FakePipeline()


@pytest.fixture
def settings(tmp_path):
    return replace(Settings(), data_dir=tmp_path / "data", model_version="test-v1", api_keys=["k"])


@pytest.fixture
def client(settings, fake, tmp_path):
    return TestClient(create_app(settings, pipeline=fake, repo=Repo(tmp_path / "t.db")),
                      headers={"Authorization": "Bearer k"})


def make_client(tmp_path, **kw):
    d = tmp_path / uuid.uuid4().hex
    s = replace(Settings(), data_dir=d / "data", model_version="test-v1", **kw)
    return TestClient(create_app(s, pipeline=FakePipeline(), repo=Repo(d / "t.db")))


def enroll_req(client, uid, name=None, overwrite=None, extra=None):
    data = {"user_id": uid, **(extra or {})}
    if name is not None:
        data["name"] = name
    if overwrite is not None:
        data["overwrite"] = overwrite
    return client.post("/faces", data=data, files=jpegs(3))


def enrolled(client, fake, uid, vec, name=None, overwrite=None):
    fake.vectors = [(vec, 30.0)] * 3
    r = enroll_req(client, uid, name=name, overwrite=overwrite)
    assert r.status_code == 200, r.json()
    return uid


def identify(client, fake, vec) -> int:
    fake.vectors = [(vec, 30.0)] * 3
    r = client.post("/faces/search", files=jpegs(3))
    assert r.status_code == 200, r.json()
    return r.json()["search_id"]


def identify_rejected(client, fake) -> int:
    fake.dets = lambda img: []
    r = client.post("/faces/search", files=jpegs(3))
    fake.dets = None
    assert r.status_code == 422
    return max(a["id"] for a in client.get("/api/attempts").json())


def label(client, aid, pid):
    r = client.patch(f"/api/attempts/{aid}", json={"true_user_id": pid})
    assert r.status_code == 200, r.json()
    return r.json()


# ---------- auth ----------
def test_health(client):
    r = client.get("/api/health").json()
    assert r == {"model_version": "test-v1", "provider": "FakeProvider", "threshold": 0.4}


def test_auth_required_except_health(client):
    assert client.get("/api/health", headers={"Authorization": ""}).status_code == 200
    for m, u in [("get", "/faces"), ("get", "/api/stats"), ("get", "/api/attempts")]:
        r = getattr(client, m)(u, headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 401 and r.json()["code"] == "UNAUTHORIZED"


def test_x_api_key_rejected(tmp_path):
    c = make_client(tmp_path, api_keys=["k"])
    assert c.get("/faces", headers={"x-api-key": "k"}).status_code == 401
    assert c.get("/faces", headers={"Authorization": "Bearer k"}).status_code == 200


def test_login_ok(tmp_path):
    c = make_client(tmp_path, api_keys=["k", "k2"], admin_user="admin", admin_password="pw")
    r = c.post("/auth/login", json={"username": "admin", "password": "pw"})
    assert r.status_code == 200 and r.json() == {"api_key": "k"}


def test_login_wrong(tmp_path):
    c = make_client(tmp_path, api_keys=["k"], admin_user="admin", admin_password="pw")
    for u, pw in [("admin", "nope"), ("root", "pw"), ("", "")]:
        r = c.post("/auth/login", json={"username": u, "password": pw})
        assert r.status_code == 401 and r.json()["code"] == "INVALID_LOGIN"


def test_login_disabled(tmp_path):
    for kw in [dict(api_keys=["k"]), dict(api_keys=["k"], admin_user="admin"),
               dict(api_keys=[], admin_user="admin", admin_password="pw")]:
        r = make_client(tmp_path, **kw).post("/auth/login", json={"username": "admin", "password": "pw"})
        assert r.status_code == 503 and r.json()["code"] == "LOGIN_DISABLED"


# ---------- /faces ----------
def test_enroll_create_and_face_exists(client, fake):
    r = enroll_req(client, "u1", name="An")
    j = r.json()
    assert r.status_code == 200 and set(j) == {"mode", "status", "user_id", "name", "created", "template_id", "quality"}
    assert (j["status"], j["user_id"], j["name"], j["created"]) == ("enrolled", "u1", "An", True)
    assert j["quality"]["frames_used"] == 3
    assert enroll_req(client, "u1").status_code == 409 and enroll_req(client, "u1").json()["code"] == "FACE_EXISTS"
    r = enroll_req(client, "u1", overwrite="true", name="ignored")
    assert r.json()["created"] is False and r.json()["name"] == "An"


def test_enroll_race_is_rechecked_at_save(client, fake):
    faces = client.app.state.faces
    from app.faces import FaceExists
    from app.pipeline.batch import Collected
    c = Collected(unit(0), 30.0, [0], 0)
    faces.enroll("r", "R", False, c, [])
    with pytest.raises(FaceExists):
        faces.enroll("r", "R", False, c, [])


def test_enroll_failure_returns_frames(client, fake):
    fake.dets = lambda img: []
    r = client.post("/faces", data={"user_id": "an"}, files=jpegs(3))
    j = r.json()
    assert r.status_code == 422 and j["code"] == "NOT_ENOUGH_GOOD_FRAMES" and j["status"] == "failed"
    assert j["main_reason"] == "NO_FACE" and len(j["frames"]) == 3
    assert j["message"] == "Not enough good images, please scan again (main reason: NO_FACE)"
    assert client.get("/faces").json() == []


def test_search_filters_and_logs_all_scores(client, fake):
    enrolled(client, fake, "a", unit(0)); enrolled(client, fake, "b", unit(1))
    fake.vectors = [(unit(1), 30.0)] * 3
    r = client.post("/faces/search", data={"user_ids": ["a", "ghost"], "top_k": "5"}, files=jpegs(3)).json()
    assert r["status"] == "no_match" and r["matched"] is None and [e["user_id"] for e in r["results"]] == ["a"]
    att = next(a for a in client.get("/api/attempts").json() if a["id"] == r["search_id"])
    assert {e["user_id"] for e in att["top5"]} == {"a", "b"}


def test_search_all_unknown_filter_is_no_match(client, fake):
    enrolled(client, fake, "a", unit(0))
    fake.vectors = [(unit(0), 30.0)] * 3
    r = client.post("/faces/search", data={"user_ids": ["ghost"]}, files=jpegs(3)).json()
    assert r["status"] == "no_match" and r["results"] == []


def test_search_matched_shape(client, fake):
    enrolled(client, fake, "a", unit(0), name="An")
    fake.vectors = [(unit(0), 30.0)] * 3
    r = client.post("/faces/search", files=jpegs(3)).json()
    assert r["status"] == "matched" and r["matched"]["user_id"] == "a" and r["threshold"] == 0.4
    assert r["matched"]["name"] == "An" and r["results"][0]["score"] == pytest.approx(1.0)
    assert set(r) == {"mode", "search_id", "status", "matched", "threshold", "results", "quality"}


def test_search_top_k_cuts_results(client, fake):
    for i in range(4):
        enrolled(client, fake, f"u{i}", unit(i))
    fake.vectors = [(unit(0), 30.0)] * 3
    r = client.post("/faces/search", data={"top_k": "2"}, files=jpegs(3)).json()
    assert len(r["results"]) == 2


def test_search_rejected_logs_fta(client, fake):
    fake.dets = lambda img: []
    r = client.post("/faces/search", files=jpegs(3))
    assert r.status_code == 422 and r.json()["main_reason"] == "NO_FACE"
    att = client.get("/api/attempts").json()
    assert len(att) == 1 and att[0]["status"] == "rejected" and att[0]["labeled"] is False
    label(client, att[0]["id"], None)               # stats count labeled attempts only
    assert client.get("/api/stats").json()["fta_by_reason"] == {"NO_FACE": 1}


def test_list_delete_and_old_routes_gone(client, fake):
    enrolled(client, fake, "a", unit(0))
    faces = client.get("/faces").json()
    assert [f["user_id"] for f in faces] == ["a"] and set(faces[0]) == {"user_id", "name", "created_at", "template_id"}
    assert client.delete("/faces/a").status_code == 204 and client.delete("/faces/a").status_code == 404
    assert client.delete("/faces/a").json()["code"] == "USER_NOT_FOUND"
    assert client.post("/api/identify").status_code in (404, 405)
    assert client.get("/api/users").status_code in (404, 405)


def test_missing_fields_only(client, fake):
    r = client.post("/faces", files=jpegs(3))
    assert r.status_code == 422 and r.json()["code"] == "INVALID_REQUEST" and r.json()["detail"] == "missing user_id"
    assert client.post("/faces", data={"user_id": "  "}, files=jpegs(3)).json()["detail"] == "missing user_id"
    assert client.post("/faces", data={"user_id": "u"}).json()["detail"] == "missing images"
    assert client.post("/faces/search").json()["detail"] == "missing images"
    assert client.post("/faces", data={"user_id": "u"}, files=jpegs(9)).json()["code"] == "TOO_MANY_IMAGES"
    assert client.post("/faces/search", files=jpegs(9)).json()["code"] == "TOO_MANY_IMAGES"
    assert fake.detect_calls == 0


def test_values_are_lenient_and_extras_ignored(client, fake):
    r = enroll_req(client, "u2", overwrite="maybe", extra={"foo": "bar", "top_k": "x"})
    assert r.status_code == 200                                   # overwrite=maybe → false; foo/top_k ignored
    r = client.post("/faces/search", data={"top_k": "abc", "mode": "x"}, files=jpegs(3))
    assert r.status_code == 200 and len(r.json()["results"]) <= 5


@pytest.mark.parametrize("uid", ["a b", "../../etc", "x/y", "Nguyễn Văn A", "9" * 200])
def test_odd_user_ids_round_trip_and_stay_inside_images_root(client, fake, settings, uid):
    assert enroll_req(client, uid).status_code == 200
    assert uid in [f["user_id"] for f in client.get("/faces").json()]
    root = (settings.data_dir / "images").resolve()
    assert all(p.resolve().is_relative_to(root) for p in root.rglob("*"))
    assert client.delete(f"/faces/{quote(uid, safe='')}").status_code == 204
    assert uid not in [f["user_id"] for f in client.get("/faces").json()]


# ---------- attempts / labeling / stats (unchanged behaviour) ----------
def test_enroll_then_search_logs_attempt_with_image(client, fake):
    enrolled(client, fake, "an", unit(0), name="An")
    identify(client, fake, unit(0))
    att = client.get("/api/attempts").json()
    assert len(att) == 1 and att[0]["stale"] is False and att[0]["image_path"]
    assert att[0]["labeled"] is False and att[0]["candidate_ids"] == ["an"]
    assert client.get(f"/api/images/{att[0]['image_path']}").status_code == 200


def test_search_stranger(client, fake):
    enrolled(client, fake, "an", unit(0))
    fake.vectors = [(unit(1), 30.0)] * 3
    r = client.post("/faces/search", files=jpegs(3)).json()
    assert r["status"] == "no_match" and r["matched"] is None


def test_search_rejected_is_logged(client, fake):
    pid = enrolled(client, fake, "an", unit(0))
    label(client, identify_rejected(client, fake), pid)
    s = client.get("/api/stats").json()
    assert s["n_rejected"] == 1 and s["fta"] == 1.0


def test_patch_label_validation(client, fake):
    a = enrolled(client, fake, "an", unit(0))
    aid = identify(client, fake, unit(0))
    label(client, aid, a)
    r = client.patch(f"/api/attempts/{aid}", json={"true_user_id": 12345})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_LABEL"
    assert client.patch(f"/api/attempts/{aid}", json={"true_user_id": None}).status_code == 200
    assert client.get("/api/attempts").json()[0]["true_user_id"] is None
    assert client.patch(f"/api/attempts/{aid}", json={"excluded": True}).status_code == 200
    assert client.get("/api/stats").json()["n_attempts"] == 0
    assert client.patch("/api/attempts/999", json={"excluded": True}).status_code == 404


def test_stats_uses_current_templates(client, fake):
    a = enrolled(client, fake, "an", unit(0))
    enrolled(client, fake, "binh", unit(1))
    label(client, identify(client, fake, unit(0)), a)
    s = client.get("/api/stats?target_far=0.05").json()
    assert s["n_genuine"] == 1 and s["n_impostor"] == 1 and s["target_far"] == 0.05
    enrolled(client, fake, a, unit(0), overwrite="true")   # re-enroll → old attempt is stale
    s = client.get("/api/stats").json()
    assert s["n_genuine"] == 0 and s["stale_attempts"] == 1
    assert client.get("/api/attempts").json()[0]["stale"] is True


def test_image_path_traversal(client):
    assert client.get("/api/images/../../config.toml").status_code == 404
    assert client.get("/api/images/%2e%2e/%2e%2e/config.toml").status_code == 404
    assert client.get("/api/images/..%2F..%2Fconfig.toml").status_code == 404
    assert client.get("/api/images/nope.jpg").status_code == 404


def test_rejection_before_reenroll_becomes_stale(client, fake):
    a = enrolled(client, fake, "an", unit(0))
    label(client, identify_rejected(client, fake), a)
    assert client.get("/api/stats").json()["fta_genuine"] == 1.0
    assert client.get("/api/attempts").json()[0]["stale"] is False
    enrolled(client, fake, a, unit(0), overwrite="true")
    s = client.get("/api/stats").json()
    assert s["fta_genuine"] is None and s["stale_attempts"] == 1
    assert client.get("/api/attempts").json()[0]["stale"] is True


def test_fta_breakdown_uses_frame_reasons(client, fake):
    fake.vectors = [(unit(0), 8.0), (unit(0), 9.0), (unit(0), 9.0)]
    r = client.post("/faces/search", files=jpegs(3)).json()
    assert r["code"] == "NOT_ENOUGH_GOOD_FRAMES" and r["main_reason"] == "LOW_QUALITY"
    aid = client.get("/api/attempts").json()[0]["id"]
    label(client, aid, None)
    assert client.get("/api/stats").json()["fta_by_reason"] == {"LOW_QUALITY": 1}
    assert client.get("/api/attempts").json()[0]["reject_reason"] == "LOW_QUALITY"


def test_search_is_unlabeled_even_with_true_user_id_field(client, fake):
    a = enrolled(client, fake, "an", unit(0), name="An")
    fake.vectors = [(unit(0), 30.0)] * 3
    r = client.post("/faces/search", files=jpegs(3), data={"true_user_id": a}).json()
    assert r["matched"]["user_id"] == a and "correct" not in r
    att = client.get("/api/attempts").json()[0]
    assert att["labeled"] is False and att["true_user_id"] is None and att["candidate_ids"] == [a]
    s = client.get("/api/stats").json()
    assert s["n_unlabeled"] == 1 and s["n_attempts"] == 0


def test_label_rejected_attempt_as_user(client, fake):
    a = enrolled(client, fake, "an", unit(0))
    aid = identify_rejected(client, fake)
    assert client.get("/api/attempts").json()[0]["candidate_ids"] == [a]
    r = label(client, aid, a)
    assert r["labeled"] is True and r["true_user_id"] == a
    s = client.get("/api/stats").json()
    assert s["n_unlabeled"] == 0 and s["fta_genuine"] == 1.0


def test_label_after_reenroll_is_stale(client, fake):
    a = enrolled(client, fake, "an", unit(0))
    aid = identify(client, fake, unit(0))
    rid = identify_rejected(client, fake)
    enrolled(client, fake, a, unit(1), overwrite="true")   # re-enroll before labeling
    label(client, aid, a)
    label(client, rid, a)
    atts = {x["id"]: x for x in client.get("/api/attempts").json()}
    assert atts[aid]["stale"] is True and atts[rid]["stale"] is True
    s = client.get("/api/stats").json()
    assert s["stale_attempts"] == 2 and s["n_genuine"] == 0 and s["fta_genuine"] is None


def test_unlabel_and_stranger_label(client, fake):
    enrolled(client, fake, "an", unit(0))
    aid = identify(client, fake, unit(0))
    r = client.patch(f"/api/attempts/{aid}", json={"true_user_id": 999})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_LABEL"
    assert client.get("/api/stats").json()["n_unlabeled"] == 1
    label(client, aid, None)
    assert client.get("/api/stats").json()["n_unlabeled"] == 0
    r = client.patch(f"/api/attempts/{aid}", json={"labeled": False}).json()
    assert r["labeled"] is False and r["true_user_id"] is None
    assert client.get("/api/stats").json()["n_unlabeled"] == 1


def test_old_labeled_row_still_relabelable(client, fake):
    a = enrolled(client, fake, "an", unit(0))
    repo = client.app.state.repo
    tid = repo.current_templates("test-v1")[a][0]
    aid = repo.add_attempt(model_version="test-v1", true_user_id=None, status="scored", reject_reason=None,
                           query_embedding=unit(0), query_norm=30.0, top1_user_id=a, top1_score=0.9,
                           scores=[ScoreEntry(a, tid, 0.9)], threshold_at_time=0.4, image_path=None)
    att = client.get("/api/attempts").json()[0]
    assert att["labeled"] is True and att["candidate_ids"] == [a]
    label(client, aid, a)
    assert repo.get_attempt(aid)["label_template_id"] == tid
    assert client.get("/api/stats").json()["n_genuine"] == 1


def test_enroll_saves_normalized_frames_under_hashed_dir(client, fake, settings):
    enrolled(client, fake, "user_123@corp.vn", unit(0))
    files = list((settings.data_dir / "images" / "enroll").rglob("*.jpg"))
    assert len(files) == 3 and all("user_123" not in str(p) for p in files)


def test_enroll_conflict_is_a_user_id_lookup(client, fake, monkeypatch):
    enrolled(client, fake, "a", unit(0))
    faces = client.app.state.faces
    monkeypatch.setattr(faces.repo, "current_templates", lambda *a: pytest.fail("loaded template vectors"))
    assert faces.enroll_conflict("a", overwrite=False) is not None
    assert faces.enroll_conflict("b", overwrite=False) is None
    assert faces.enroll_conflict("a", overwrite=True) is None
