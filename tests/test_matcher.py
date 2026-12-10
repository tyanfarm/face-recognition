import numpy as np

from app.matcher import score_all
from tests.conftest import normalize, unit


def test_score_all_sorted():
    t = {1: (10, unit(0)), 2: (20, normalize(unit(0) + unit(1)))}
    r = score_all(unit(0), t)
    assert [e.person_id for e in r] == [1, 2] and [e.template_id for e in r] == [10, 20]
    assert np.isclose(r[0].score, 1.0) and isinstance(r[0].score, float)


def test_score_all_empty():
    assert score_all(unit(0), {}) == []
