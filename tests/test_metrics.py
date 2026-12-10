import json

from app.matcher import ScoreEntry
from app.metrics import AttemptForStats, compute_stats


def A(true, scores, status="scored", reason=None, label_tid=None):  # scores: [(pid, tid, score)]
    return AttemptForStats(true, status, reason, [ScoreEntry(*s) for s in scores], label_template_id=label_tid)


CUR = {1: 10, 2: 20}


def test_far_frr_and_eer_on_known_data():
    atts = [A(1, [(1, 10, 0.8), (2, 20, 0.1)]), A(2, [(1, 10, 0.3), (2, 20, 0.7)]),
            A(None, [(1, 10, 0.2), (2, 20, 0.5)])]
    s = compute_stats(atts, CUR, threshold=0.4, target_far=0.25)
    assert s["n_genuine"] == 2 and s["n_impostor"] == 4
    i = s["thresholds"].index(0.4)
    assert s["far"][i] == 0.25 and s["frr"][i] == 0.0
    assert s["threshold_at_target"] == 0.31  # nhỏ nhất có FAR ≤ 0.25 (imp: 0.1,0.3,0.2,0.5)
    assert s["ident"]["rank1_accuracy"] == 1.0 and s["ident"]["unknown_false_accept_rate"] == 1.0
    assert s["ident"]["n_known"] == 2 and s["ident"]["n_unknown"] == 1 and s["ident"]["misident_rate"] == 0.0
    assert s["eer"] == 0.0 and 0.51 <= s["eer_threshold"] <= 0.7
    assert s["min_measurable_far"] == 0.25
    assert len(s["hist"]["bins"]) == 61 and sum(s["hist"]["genuine"]) == 2 and sum(s["hist"]["impostor"]) == 4


def test_stale_template_scores_excluded():
    s = compute_stats([A(1, [(1, 9, 0.9), (2, 20, 0.1)])], CUR, 0.4, 0.01)
    assert s["n_genuine"] == 0 and s["n_impostor"] == 0 and s["stale_attempts"] == 1
    assert s["ident"]["n_known"] == 0


def test_rejected_counts_in_fta_and_e2e():
    atts = [A(1, [(1, 10, 0.8), (2, 20, 0.1)]), A(1, [], status="rejected", reason="NO_FACE", label_tid=10)]
    s = compute_stats(atts, CUR, 0.4, 0.01)
    assert s["fta"] == 0.5 and s["fta_genuine"] == 0.5 and s["fta_by_reason"] == {"NO_FACE": 1}
    i = s["thresholds"].index(0.4)
    assert s["frr"][i] == 0.0 and s["frr_e2e"][i] == 0.5


def test_empty_and_one_sided_inputs_do_not_crash():
    for atts in ([], [A(None, [(1, 10, 0.2)])], [A(1, [(1, 10, 0.9)])]):
        s = compute_stats(atts, CUR, 0.4, 0.01)
        assert s["eer"] is None and s["eer_threshold"] is None
        json.dumps(s)
    s = compute_stats([], CUR, 0.4, 0.01)
    assert s["fta"] is None and s["far"][0] is None and s["threshold_at_target"] is None
    assert s["min_measurable_far"] is None and s["ident"]["rank1_accuracy"] is None


def test_rejections_before_reenroll_are_stale():
    """Từ chối với template cũ không được tính vào FTA genuine của template hiện hành."""
    def R(tid):
        return AttemptForStats(1, "rejected", "NO_FACE", [], label_template_id=tid)
    atts = [R(9), R(9), A(1, [(1, 9, 0.8), (2, 20, 0.1)]), A(1, [(1, 10, 0.8), (2, 20, 0.1)])]
    s = compute_stats(atts, CUR, 0.4, 0.01)
    assert s["fta_genuine"] == 0.0 and s["stale_attempts"] == 3
    i = s["thresholds"].index(0.4)
    assert s["frr_e2e"][i] == 0.0
    s = compute_stats([R(10)], CUR, 0.4, 0.01)
    assert s["fta_genuine"] == 1.0


def test_unlabeled_attempts_ignored():
    cur = {1: 10}
    lab = AttemptForStats(1, "scored", None, [ScoreEntry(1, 10, 0.8)], 10)
    unl = [AttemptForStats(None, "scored", None, [ScoreEntry(1, 10, 0.9)], None, labeled=False),
           AttemptForStats(None, "rejected", "NO_FACE", [], None, labeled=False)]
    a, b = compute_stats([lab], cur, 0.4, 0.01), compute_stats([lab, *unl], cur, 0.4, 0.01)
    assert b["n_unlabeled"] == 2 and a["n_unlabeled"] == 0
    assert {k: v for k, v in a.items() if k != "n_unlabeled"} == {k: v for k, v in b.items() if k != "n_unlabeled"}
