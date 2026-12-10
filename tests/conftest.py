from pathlib import Path

import numpy as np
import pytest

from app.config import load_settings

ASSETS = Path(__file__).parent / "assets"


@pytest.fixture
def assets_dir() -> Path:
    return ASSETS


@pytest.fixture
def settings():
    return load_settings()


def pytest_collection_modifyitems(config, items):
    s = load_settings()
    missing = [p for p in (s.model_path, s.det_model_path, ASSETS / "t1.jpg") if not Path(p).exists()]
    if not missing:
        return
    skip = pytest.mark.skip(reason=f"thiếu file model/asset: {[str(m) for m in missing]}")
    for item in items:
        if "models" in item.keywords:
            item.add_marker(skip)


def unit(i: int, dim: int = 512) -> np.ndarray:
    v = np.zeros(dim, np.float32)
    v[i] = 1.0
    return v


def normalize(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)
