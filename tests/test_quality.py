import numpy as np

from app.pipeline.quality import combine, consistency_failed, consistency_filter
from tests.conftest import normalize, unit


def test_consistency_filter_and_failed():
    a, b = unit(0), normalize(unit(0) + 0.1 * unit(1))
    kept, rej = consistency_filter([a, b, unit(5)], [30, 25, 20], 0.5)
    assert kept == [0, 1] and rej == 1
    assert consistency_failed(1, 3) and consistency_failed(2, 9) and not consistency_failed(1, 4) and not consistency_failed(0, 3)


def test_combine_uses_top_norms():
    v, best, used = combine([unit(0), unit(1), unit(2)], [10, 30, 20], [0, 1, 2], 2)
    assert used == [1, 2] and best == 30 and np.isclose(np.linalg.norm(v), 1)
    assert np.allclose(v, normalize(unit(1) + unit(2)))
