import numpy as np
import pytest

from app.pipeline.embedder import AdaFaceEmbedder

pytestmark = pytest.mark.models


def test_embed_shape_and_unnormalized(settings):
    e = AdaFaceEmbedder(settings.model_path, ["CPUExecutionProvider"])
    out = e.embed(np.random.randn(2, 3, 112, 112).astype(np.float32))
    assert out.shape == (2, 512) and out.dtype == np.float32
    assert not np.allclose(np.linalg.norm(out, axis=1), 1.0)


def test_provider_reported(settings):
    e = AdaFaceEmbedder(settings.model_path, settings.providers)
    print("provider:", e.provider)
    assert e.provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
