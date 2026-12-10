import pytest

from app.config import load_settings


def test_defaults_when_file_missing(tmp_path):
    s = load_settings(tmp_path / "nope.toml")
    assert s.threshold == 0.4 and s.min_norm == 15.0 and s.top_k_frames == 3
    assert s.providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert s.model_version == "adaface_ir101_wf12m@onnx-v1"


def test_override_and_relative_paths(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('threshold = 0.35\ndata_dir = "d"\n')
    s = load_settings(p)
    assert s.threshold == 0.35 and s.data_dir == s.root / "d"
    assert s.root == tmp_path


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("thresold = 0.3\n")
    with pytest.raises(ValueError):
        load_settings(p)


def test_identify_defaults(tmp_path):
    s = load_settings(tmp_path / "missing.toml")
    assert (s.identify_min_face_px, s.identify_min_good_frames) == (40, 2)
