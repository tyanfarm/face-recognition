import numpy as np

from app.pipeline.photometry import brightness, sharpness


def test_photometry():
    flat = np.full((112, 112), 90, np.uint8)
    noise = np.random.default_rng(0).integers(0, 256, (112, 112), dtype=np.uint8)
    assert brightness(flat) == 90 and sharpness(flat) == 0
    assert sharpness(noise) > 1000
