import os

import pytest

from app.config import Settings, Target, load_settings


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


def test_stream_profiles_defaults():
    s = Settings()
    e, q = s.profile("enroll"), s.profile("search")
    assert (e.settle_ms, e.collect_ms, e.collect_max_ms, e.lose_ms, e.min_frames) == (1000, 1500, 3000, 200, 3)
    assert (q.settle_ms, q.collect_ms, q.collect_max_ms, q.lose_ms, q.min_frames) == (300, 1000, 2500, 300, 3)
    assert e.target == Target(0.5, 0.45, 0.45, 1.3) and q.target is None
    assert (e.min_face_px, q.min_face_px) == (80, 40)


def test_stream_table_overrides_and_rejects_unknown(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[stream.enroll]\nsettle_ms = 5\ntarget = { cx = 0.5, cy = 0.4, w = 0.5, aspect = 1.2 }\n')
    s = load_settings(p)
    assert s.stream_enroll.settle_ms == 5 and s.stream_enroll.target.cy == 0.4
    assert s.stream_enroll.collect_ms == 1500          # untouched keys keep defaults
    p.write_text('[stream.enroll]\nbogus = 1\n')
    with pytest.raises(ValueError):
        load_settings(p)


def test_api_keys_env_overrides(tmp_path, monkeypatch):
    p = tmp_path / "c.toml"; p.write_text('api_keys = ["a"]\n')
    assert load_settings(p).api_keys == ["a"]
    monkeypatch.setenv("FACE_API_KEY", " k1, ,k2 ")
    assert load_settings(p).api_keys == ["k1", "k2"]


def test_repo_config_loads():
    s = load_settings()               # the committed config.toml must parse
    assert s.profile("enroll").target is not None


def test_admin_credentials_from_env_only(tmp_path, monkeypatch):
    p = tmp_path / "c.toml"; p.write_text("")
    monkeypatch.delenv("FACE_ADMIN_USER", raising=False); monkeypatch.delenv("FACE_ADMIN_PASSWORD", raising=False)
    s = load_settings(p)
    assert (s.admin_user, s.admin_password) == ("", "")
    monkeypatch.setenv("FACE_ADMIN_USER", "admin"); monkeypatch.setenv("FACE_ADMIN_PASSWORD", "pw")
    s = load_settings(p)
    assert (s.admin_user, s.admin_password) == ("admin", "pw")
    for key in ("admin_user", "admin_password", "demo_mode"):
        p.write_text(f'{key} = "x"\n')
        with pytest.raises(ValueError):
            load_settings(p)


def test_api_keys_must_be_ws_subprotocol_tokens(tmp_path, monkeypatch):
    p = tmp_path / "c.toml"; p.write_text('api_keys = ["ok_KEY-1.2~3"]\n')
    assert load_settings(p).api_keys == ["ok_KEY-1.2~3"]
    for bad in ("abc/def", "abc=", "a b", "a,b;c", 'a"b'):
        monkeypatch.setenv("FACE_API_KEY", bad)
        with pytest.raises(ValueError):
            load_settings(p)
    monkeypatch.delenv("FACE_API_KEY")
    p.write_text('api_keys = ["x/y"]\n')
    with pytest.raises(ValueError):
        load_settings(p)


def test_dotenv_next_to_config_is_read(tmp_path, monkeypatch):
    for v in ("FACE_API_KEY", "FACE_ADMIN_USER", "FACE_ADMIN_PASSWORD"):
        monkeypatch.delenv(v, raising=False)
    p = tmp_path / "c.toml"; p.write_text('api_keys = ["toml"]\n')
    (tmp_path / ".env").write_text('FACE_API_KEY=k1\nFACE_ADMIN_USER=admin\nFACE_ADMIN_PASSWORD="pw"\n')
    s = load_settings(p)
    assert (s.api_keys, s.admin_user, s.admin_password) == (["k1"], "admin", "pw")
    assert "FACE_API_KEY" not in os.environ                 # read, not exported into the process
    monkeypatch.setenv("FACE_ADMIN_USER", "real")            # the real environment wins over .env
    assert load_settings(p).admin_user == "real"


def test_old_env_name_is_ignored(tmp_path, monkeypatch):
    monkeypatch.delenv("FACE_API_KEY", raising=False)
    p = tmp_path / "c.toml"; p.write_text('api_keys = ["toml"]\n')
    monkeypatch.setenv("FACE_API_KEYS", "old")
    assert load_settings(p).api_keys == ["toml"]
