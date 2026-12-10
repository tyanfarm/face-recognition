"""So khớp cosine query với các template hiện hành."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ScoreEntry:
    person_id: int
    template_id: int
    score: float


def score_all(query: np.ndarray, templates: dict[int, tuple[int, np.ndarray]]) -> list[ScoreEntry]:
    """templates: person_id → (template_id, vector đã normalize). Trả danh sách giảm dần theo điểm."""
    if not templates:
        return []
    pids = list(templates)
    mat = np.stack([templates[p][1] for p in pids]).astype(np.float32)
    scores = mat @ np.asarray(query, np.float32)
    out = [ScoreEntry(int(p), int(templates[p][0]), float(s)) for p, s in zip(pids, scores)]
    out.sort(key=lambda e: e.score, reverse=True)
    return out
