import sqlite3

import numpy as np
import pytest

from app.db import Repo
from app.matcher import ScoreEntry
from tests.conftest import unit


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path / "t.db")


def _attempt(repo, pid, **kw):
    args = dict(model_version="v1", true_person_id=pid, status="scored", reject_reason=None,
                query_embedding=unit(0), query_norm=30.0, top1_person_id=pid, top1_score=0.9,
                scores=[ScoreEntry(pid, 1, 0.9)], threshold_at_time=0.4, image_path="x.jpg")
    args.update(kw)
    return repo.add_attempt(**args)


def test_reenroll_replaces_template(repo):
    pid = repo.create_person("An")
    t1 = repo.save_template(pid, "v1", unit(0), 3)
    t2 = repo.save_template(pid, "v1", unit(1), 3)
    cur = repo.current_templates("v1")
    assert cur[pid][0] == t2 != t1 and np.allclose(cur[pid][1], unit(1))
    assert repo.current_templates("v2") == {}


def test_duplicate_name_rejected(repo):
    repo.create_person("An")
    with pytest.raises(sqlite3.IntegrityError):
        repo.create_person(" An ")


def test_list_persons_shows_template(repo):
    a, b = repo.create_person("An"), repo.create_person("Bình")
    tid = repo.save_template(a, "v1", unit(0), 3)
    rows = {r["id"]: r for r in repo.list_persons("v1")}
    assert rows[a]["template_id"] == tid and rows[b]["template_id"] is None and rows[a]["name"] == "An"
    assert repo.get_person(a)["name"] == "An" and repo.get_person(999) is None


def test_delete_person_excludes_attempts(repo):
    pid = repo.create_person("An")
    repo.save_template(pid, "v1", unit(0), 3)
    repo.add_enroll_frame(pid, "enroll/1/a.jpg", True, None, 25.0, 0.9)
    aid = _attempt(repo, pid)
    paths = repo.delete_person(pid)
    assert paths == ["enroll/1/a.jpg"]
    assert repo.get_attempt(aid)["excluded"] and repo.current_templates("v1") == {}
    assert repo.get_person(pid) is None


def test_attempt_roundtrip_and_order(repo):
    pid = repo.create_person("An")
    a1 = _attempt(repo, pid)
    a2 = _attempt(repo, None, status="rejected", reject_reason="NO_FACE", query_embedding=None,
                  query_norm=None, top1_person_id=None, top1_score=None, scores=[])
    rows = repo.list_attempts("v1")
    assert [r["id"] for r in rows] == [a2, a1]
    assert rows[1]["scores"] == [ScoreEntry(pid, 1, 0.9)] and rows[0]["scores"] == []
    assert not rows[1]["excluded"] and rows[0]["reject_reason"] == "NO_FACE"


def test_update_attempt_label_to_unknown(repo):
    pid = repo.create_person("An")
    aid = _attempt(repo, pid)
    repo.update_attempt(aid, excluded=True)
    assert repo.get_attempt(aid)["true_person_id"] == pid and repo.get_attempt(aid)["excluded"]
    repo.update_attempt(aid, true_person_id=None)
    assert repo.get_attempt(aid)["true_person_id"] is None


def test_person_ids_not_reused_after_delete(repo):
    a = repo.create_person("An")
    repo.delete_person(a)
    assert repo.create_person("Bình") != a


def test_attempt_stores_label_template_and_migrates_old_db(tmp_path):
    import sqlite3 as sq
    db = tmp_path / "old.db"
    con = sq.connect(db)
    con.execute("CREATE TABLE attempts(id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, "
                "model_version TEXT NOT NULL, true_person_id INTEGER, status TEXT NOT NULL, reject_reason TEXT, "
                "query_embedding BLOB, query_norm REAL, top1_person_id INTEGER, top1_score REAL, scores_json TEXT, "
                "threshold_at_time REAL NOT NULL, image_path TEXT, excluded INTEGER NOT NULL DEFAULT 0)")
    con.commit(); con.close()
    repo = Repo(db)
    aid = _attempt(repo, 1, label_template_id=7)
    assert repo.get_attempt(aid)["label_template_id"] == 7


def test_unlabeled_attempt_with_snapshot_roundtrip(repo):
    aid = _attempt(repo, None, labeled=False, templates={1: 7, 2: 9}, scores=[ScoreEntry(1, 7, 0.5)])
    a = repo.get_attempt(aid)
    assert a["labeled"] is False and a["templates"] == {1: 7, 2: 9}
    repo.update_attempt(aid, true_person_id=2, labeled=True, label_template_id=9)
    a = repo.get_attempt(aid)
    assert (a["labeled"], a["true_person_id"], a["label_template_id"]) == (True, 2, 9)


def test_attempt_defaults_labeled_without_snapshot(repo):
    a = repo.get_attempt(_attempt(repo, 1))
    assert a["labeled"] is True and a["templates"] is None


def test_migration_adds_labeled_and_templates(tmp_path):
    import sqlite3 as sq
    db = tmp_path / "old.db"
    con = sq.connect(db)
    con.execute("CREATE TABLE attempts(id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, "
                "model_version TEXT NOT NULL, true_person_id INTEGER, status TEXT NOT NULL, reject_reason TEXT, "
                "query_embedding BLOB, query_norm REAL, top1_person_id INTEGER, top1_score REAL, scores_json TEXT, "
                "threshold_at_time REAL NOT NULL, image_path TEXT, excluded INTEGER NOT NULL DEFAULT 0, "
                "label_template_id INTEGER)")
    con.execute("INSERT INTO attempts(created_at, model_version, true_person_id, status, threshold_at_time) "
                "VALUES('2026-01-01', 'v1', 3, 'scored', 0.4)")
    con.commit(); con.close()
    a = Repo(db).list_attempts("v1")[0]
    assert a["labeled"] is True and a["templates"] is None and a["true_person_id"] == 3
