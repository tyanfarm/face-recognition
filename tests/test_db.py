import json
import sqlite3

import numpy as np
import pytest

from app.db import Repo
from app.matcher import ScoreEntry
from tests.conftest import unit


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path / "t.db")


def _attempt(repo, uid, **kw):
    args = dict(model_version="v1", true_user_id=uid, status="scored", reject_reason=None,
                query_embedding=unit(0), query_norm=30.0, top1_user_id=uid, top1_score=0.9,
                scores=[ScoreEntry(uid, 1, 0.9)], threshold_at_time=0.4, image_path="x.jpg")
    args.update(kw)
    return repo.add_attempt(**args)


def test_reenroll_replaces_template(repo):
    repo.create_user("u1", "An")
    t1 = repo.save_template("u1", "v1", unit(0), 3)
    t2 = repo.save_template("u1", "v1", unit(1), 3)
    cur = repo.current_templates("v1")
    assert cur["u1"][0] == t2 != t1 and np.allclose(cur["u1"][1], unit(1))
    assert repo.current_templates("v2") == {}


def test_duplicate_user_id_rejected_but_name_may_repeat(repo):
    repo.create_user("u1", "An")
    repo.create_user("u2", "An")
    with pytest.raises(sqlite3.IntegrityError):
        repo.create_user("u1", "Bình")


def test_list_users_shows_template(repo):
    repo.create_user("a", "An")
    repo.create_user("b", "Bình")
    tid = repo.save_template("a", "v1", unit(0), 3)
    rows = {r["user_id"]: r for r in repo.list_users("v1")}
    assert rows["a"]["template_id"] == tid and rows["b"]["template_id"] is None and rows["a"]["name"] == "An"
    assert repo.get_user("a")["name"] == "An" and repo.get_user("zzz") is None


def test_delete_user_excludes_attempts(repo):
    repo.create_user("u1", "An")
    repo.save_template("u1", "v1", unit(0), 3)
    repo.add_enroll_frame("u1", "enroll/u1/a.jpg", True, None, 25.0, 0.9)
    aid = _attempt(repo, "u1")
    paths = repo.delete_user("u1")
    assert paths == ["enroll/u1/a.jpg"]
    assert repo.get_attempt(aid)["excluded"] and repo.current_templates("v1") == {}
    assert repo.get_user("u1") is None


def test_recreated_user_gets_new_template_id(repo):
    repo.create_user("u1", "An")
    t1 = repo.save_template("u1", "v1", unit(0), 3)
    repo.delete_user("u1")
    repo.create_user("u1", "An")
    assert repo.save_template("u1", "v1", unit(0), 3) != t1


def test_attempt_roundtrip_and_order(repo):
    repo.create_user("u1", "An")
    a1 = _attempt(repo, "u1")
    a2 = _attempt(repo, None, status="rejected", reject_reason="NO_FACE", query_embedding=None,
                  query_norm=None, top1_user_id=None, top1_score=None, scores=[])
    rows = repo.list_attempts("v1")
    assert [r["id"] for r in rows] == [a2, a1]
    assert rows[1]["scores"] == [ScoreEntry("u1", 1, 0.9)] and rows[0]["scores"] == []
    assert rows[1]["true_user_id"] == "u1" and rows[1]["top1_user_id"] == "u1"
    assert not rows[1]["excluded"] and rows[0]["reject_reason"] == "NO_FACE"


def test_update_attempt_label_to_unknown(repo):
    aid = _attempt(repo, "u1")
    repo.update_attempt(aid, excluded=True)
    assert repo.get_attempt(aid)["true_user_id"] == "u1" and repo.get_attempt(aid)["excluded"]
    repo.update_attempt(aid, true_user_id=None)
    assert repo.get_attempt(aid)["true_user_id"] is None


def test_unlabeled_attempt_with_snapshot_roundtrip(repo):
    aid = _attempt(repo, None, labeled=False, templates={"a": 7, "b": 9}, scores=[ScoreEntry("a", 7, 0.5)])
    a = repo.get_attempt(aid)
    assert a["labeled"] is False and a["templates"] == {"a": 7, "b": 9}
    repo.update_attempt(aid, true_user_id="b", labeled=True, label_template_id=9)
    a = repo.get_attempt(aid)
    assert (a["labeled"], a["true_user_id"], a["label_template_id"]) == (True, "b", 9)


def test_attempt_defaults_labeled_without_snapshot(repo):
    a = repo.get_attempt(_attempt(repo, "u1"))
    assert a["labeled"] is True and a["templates"] is None


def _legacy_db(path, with_new_cols: bool):
    """DB kiểu cũ: bảng persons, id số nguyên; tuỳ chọn thiếu các cột attempts thêm về sau."""
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE persons(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL);
    CREATE TABLE templates(id INTEGER PRIMARY KEY AUTOINCREMENT, person_id INTEGER NOT NULL,
      model_version TEXT NOT NULL, embedding BLOB NOT NULL, n_frames INTEGER NOT NULL, created_at TEXT NOT NULL);
    CREATE TABLE enroll_frames(id INTEGER PRIMARY KEY AUTOINCREMENT, person_id INTEGER NOT NULL,
      path TEXT NOT NULL, accepted INTEGER NOT NULL, reject_reason TEXT, norm REAL, det_score REAL,
      created_at TEXT NOT NULL);
    """)
    extra = ", label_template_id INTEGER, labeled INTEGER NOT NULL DEFAULT 1, templates_json TEXT" \
        if with_new_cols else ""
    con.execute("CREATE TABLE attempts(id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, "
                "model_version TEXT NOT NULL, true_person_id INTEGER, status TEXT NOT NULL, reject_reason TEXT, "
                "query_embedding BLOB, query_norm REAL, top1_person_id INTEGER, top1_score REAL, scores_json TEXT, "
                "threshold_at_time REAL NOT NULL, image_path TEXT, excluded INTEGER NOT NULL DEFAULT 0" + extra + ")")
    con.execute("INSERT INTO persons(id, name, created_at) VALUES(3, 'An', '2026-01-01')")
    con.execute("INSERT INTO templates(id, person_id, model_version, embedding, n_frames, created_at) "
                "VALUES(5, 3, 'v1', ?, 3, '2026-01-01')", (unit(0).tobytes(),))
    con.execute("INSERT INTO enroll_frames(person_id, path, accepted, created_at) "
                "VALUES(3, 'enroll/3/a.jpg', 1, '2026-01-01')")
    scores = json.dumps([{"person_id": 3, "template_id": 5, "score": 0.9}])
    if with_new_cols:
        con.execute("INSERT INTO attempts(created_at, model_version, true_person_id, status, top1_person_id, "
                    "scores_json, threshold_at_time, label_template_id, labeled, templates_json) "
                    "VALUES('2026-01-02', 'v1', 3, 'scored', 3, ?, 0.4, 5, 0, ?)", (scores, json.dumps({"3": 5})))
    else:
        con.execute("INSERT INTO attempts(created_at, model_version, true_person_id, status, top1_person_id, "
                    "scores_json, threshold_at_time) VALUES('2026-01-02', 'v1', 3, 'scored', 3, ?, 0.4)", (scores,))
    con.commit()
    con.close()


def test_migrates_legacy_persons_db(tmp_path):
    db = tmp_path / "old.db"
    _legacy_db(db, with_new_cols=True)
    repo = Repo(db)
    assert [(u["user_id"], u["name"], u["template_id"]) for u in repo.list_users("v1")] == [("3", "An", 5)]
    assert list(repo.current_templates("v1")) == ["3"]
    a = repo.list_attempts("v1")[0]
    assert (a["true_user_id"], a["top1_user_id"], a["label_template_id"], a["labeled"]) == ("3", "3", 5, False)
    assert a["scores"] == [ScoreEntry("3", 5, 0.9)] and a["templates"] == {"3": 5}
    assert repo.delete_user("3") == ["enroll/3/a.jpg"]
    tables = {r[0] for r in sqlite3.connect(db).execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "persons" not in tables
    repo.create_user("an", "An")
    assert repo.save_template("an", "v1", unit(0), 3) > 5  # id template không bị dùng lại


def test_migrates_legacy_db_without_newer_columns(tmp_path):
    db = tmp_path / "old.db"
    _legacy_db(db, with_new_cols=False)
    a = Repo(db).list_attempts("v1")[0]
    assert a["labeled"] is True and a["templates"] is None and a["label_template_id"] is None
    assert a["true_user_id"] == "3"
    Repo(db)  # mở lại không lỗi, không migrate lần hai
