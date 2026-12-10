"""FAR / FRR / EER / FTA / nhận diện 1:N từ log attempt. Thuần, không I/O."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .matcher import ScoreEntry

HIST_EDGES = np.round(np.linspace(-0.2, 1.0, 61), 2)


@dataclass
class AttemptForStats:
    true_person_id: int | None
    status: str  # "scored" | "rejected"
    reject_reason: str | None
    scores: list[ScoreEntry]
    label_template_id: int | None = None  # template hiện hành của người được gắn nhãn lúc quét
    labeled: bool = True  # False: chưa gắn nhãn → không tính vào thống kê


def _rate(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def compute_stats(attempts: list[AttemptForStats], current_templates: dict[int, int],
                  threshold: float, target_far: float) -> dict:
    """current_templates: person_id → template_id hiện hành. Lần quét chưa gắn nhãn bị bỏ qua."""
    n_unlabeled = sum(1 for a in attempts if not a.labeled)
    attempts = [a for a in attempts if a.labeled]
    genuine: list[float] = []
    impostor: list[float] = []
    stale = 0
    n_rejected = 0
    reasons: Counter[str] = Counter()
    gen_attempts = gen_rejected = 0
    n_known = known_correct = known_mis = 0
    n_unknown = unknown_fa = 0

    for a in attempts:
        if a.status == "rejected":
            n_rejected += 1
            reasons[a.reject_reason or "UNKNOWN"] += 1
            if a.true_person_id is not None:
                # chỉ tính vào FTA genuine nếu lần quét thuộc template hiện hành của người đó
                if a.label_template_id is not None and current_templates.get(a.true_person_id) == a.label_template_id:
                    gen_attempts += 1
                    gen_rejected += 1
                else:
                    stale += 1
            continue
        valid = [e for e in a.scores if current_templates.get(e.person_id) == e.template_id]
        if a.true_person_id is not None:
            if not any(e.person_id == a.true_person_id for e in valid):
                stale += 1
                continue
            gen_attempts += 1
        for e in valid:
            (genuine if e.person_id == a.true_person_id else impostor).append(e.score)
        top = max(valid, key=lambda e: e.score) if valid else None
        accepted = top is not None and top.score >= threshold
        if a.true_person_id is None:
            n_unknown += 1
            unknown_fa += int(accepted)
        else:
            n_known += 1
            if accepted and top.person_id == a.true_person_id:
                known_correct += 1
            elif accepted:
                known_mis += 1

    thresholds = [float(t) for t in np.round(np.arange(-0.2, 1.0 + 1e-9, 0.01), 2)]
    g, im = np.asarray(genuine), np.asarray(impostor)
    far = [float(np.mean(im >= t)) if im.size else None for t in thresholds]
    frr = [float(np.mean(g < t)) if g.size else None for t in thresholds]
    fta_genuine = _rate(gen_rejected, gen_attempts)
    frr_e2e = [None if (r is None or fta_genuine is None) else r * (1 - fta_genuine) + fta_genuine for r in frr]

    eer = eer_threshold = None
    if g.size and im.size:
        diffs = np.abs(np.asarray(far) - np.asarray(frr))
        i = int(np.argmin(diffs))
        eer, eer_threshold = (far[i] + frr[i]) / 2, thresholds[i]

    threshold_at_target = None
    if im.size:
        threshold_at_target = next((t for t, f in zip(thresholds, far) if f <= target_far), None)

    return {
        "n_attempts": len(attempts),
        "n_scored": len(attempts) - n_rejected,
        "n_rejected": n_rejected,
        "n_genuine": int(g.size),
        "n_impostor": int(im.size),
        "fta": _rate(n_rejected, len(attempts)),
        "fta_by_reason": dict(reasons),
        "fta_genuine": fta_genuine,
        "thresholds": thresholds,
        "far": far,
        "frr": frr,
        "frr_e2e": frr_e2e,
        "eer": eer,
        "eer_threshold": eer_threshold,
        "target_far": target_far,
        "threshold_at_target": threshold_at_target,
        "min_measurable_far": _rate(1, int(im.size)),
        "hist": {
            "bins": [float(b) for b in HIST_EDGES],
            "genuine": [int(c) for c in np.histogram(g, bins=HIST_EDGES)[0]],
            "impostor": [int(c) for c in np.histogram(im, bins=HIST_EDGES)[0]],
        },
        "ident": {
            "threshold": threshold,
            "n_known": n_known,
            "n_unknown": n_unknown,
            "rank1_accuracy": _rate(known_correct, n_known),
            "misident_rate": _rate(known_mis, n_known),
            "unknown_false_accept_rate": _rate(unknown_fa, n_unknown),
        },
        "stale_attempts": stale,
        "n_unlabeled": n_unlabeled,
    }
