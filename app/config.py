"""Cấu hình ứng dụng, đọc từ config.toml."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Literal

import tomli
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PATH_FIELDS = ("data_dir", "model_path", "det_model_path")
_TOKEN = re.compile(r"[A-Za-z0-9!#$%&'*+\-.^_`|~]+")   # RFC 7230 token: hợp lệ làm Sec-WebSocket-Protocol
_ENV_ONLY = {"admin_user": "FACE_ADMIN_USER", "admin_password": "FACE_ADMIN_PASSWORD"}  # bí mật: không đọc từ TOML


@dataclass(frozen=True)
class Target:
    """Oval đăng ký, toạ độ chuẩn hoá trên khung đã lật gương (spec §4.4)."""
    cx: float
    cy: float
    w: float
    aspect: float


@dataclass(frozen=True)
class StreamProfile:
    settle_ms: int
    collect_ms: int
    collect_max_ms: int
    lose_ms: int
    min_frames: int
    min_face_px: int
    max_yaw: float
    max_pitch: float
    max_roll: float
    min_brightness: float
    max_brightness: float
    min_sharpness: float
    target: Target | None
    max_offset: float = 0.08
    min_ratio: float = 0.70
    max_ratio: float = 1.05


ENROLL_PROFILE = StreamProfile(
    settle_ms=1000, collect_ms=1500, collect_max_ms=3000, lose_ms=200, min_frames=3,
    min_face_px=80, max_yaw=15, max_pitch=15, max_roll=10,
    min_brightness=70, max_brightness=200, min_sharpness=40.0,
    target=Target(0.5, 0.45, 0.45, 1.3),
)
SEARCH_PROFILE = StreamProfile(
    settle_ms=300, collect_ms=1000, collect_max_ms=2500, lose_ms=300, min_frames=3,
    min_face_px=40, max_yaw=30, max_pitch=25, max_roll=25,
    min_brightness=50, max_brightness=220, min_sharpness=20.0,
    target=None,
)


@dataclass(frozen=True)
class Settings:
    threshold: float = 0.4
    min_norm: float = 15.0
    det_score_min: float = 0.6
    det_count_thresh: float = 0.5
    top_k_frames: int = 3
    min_good_frames: int = 2
    background_ratio: float = 0.6  # cả đăng ký và nhận diện: mặt hẹp hơn ratio × mặt lớn nhất = người phía sau
    max_images: int = 8
    det_size: int = 640
    providers: list[str] = field(
        default_factory=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    data_dir: Path = Path("data")
    model_path: Path = Path("models/adaface_ir101_wf12m.onnx")
    det_model_path: Path = Path("models/det_10g.onnx")
    model_version: str = "adaface_ir101_wf12m@onnx-v1"
    # auth
    api_keys: list[str] = field(default_factory=list)
    admin_user: str = ""          # chỉ từ env FACE_ADMIN_USER
    admin_password: str = ""      # chỉ từ env FACE_ADMIN_PASSWORD
    # matching
    consistency_min: float = 0.5
    iou_min: float = 0.3
    pitch_offset: float = 0.0
    # stream frame limits
    max_frame_bytes: int = 300000
    max_frame_side: int = 1920
    max_bad_frames: int = 5
    # upload limits
    max_upload_bytes: int = 8_000_000
    max_upload_side: int = 4096
    # resolution
    collect_long_side: int = 640
    collect_quality: float = 0.85
    guide_long_side: int = 320
    guide_quality: float = 0.6
    # stream limits
    stream_timeout_s: float = 60
    stream_idle_s: float = 10
    max_connections_per_key: int = 20
    # profiles
    stream_enroll: StreamProfile = ENROLL_PROFILE
    stream_search: StreamProfile = SEARCH_PROFILE
    root: Path = PROJECT_ROOT

    def profile(self, mode: Literal["enroll", "search"]) -> StreamProfile:
        return self.stream_enroll if mode == "enroll" else self.stream_search


def _merge_profile(base: StreamProfile, name: str, table: dict) -> StreamProfile:
    known = {f.name for f in fields(StreamProfile)}
    unknown = set(table) - known
    if unknown:
        raise ValueError(f"Key cấu hình không hợp lệ trong [stream.{name}]: {sorted(unknown)}")
    table = dict(table)
    if "target" in table and table["target"] is not None:
        table["target"] = Target(**table["target"])
    return replace(base, **table)


def load_settings(path: Path | None = None) -> Settings:
    """Đọc TOML; key thiếu dùng mặc định, key lạ → ValueError.

    `root` = thư mục chứa file config; đường dẫn tương đối được resolve theo root.
    """
    path = Path(path) if path is not None else PROJECT_ROOT / "config.toml"
    root = path.resolve().parent
    data: dict = {}
    if path.exists():
        with open(path, "rb") as f:
            data = tomli.load(f)
    stream = data.pop("stream", {})
    extra = set(stream) - {"enroll", "search"}
    if extra:
        raise ValueError(f"Bảng [stream] không hợp lệ: {sorted(extra)}")
    profiles = {}
    if "enroll" in stream:
        profiles["stream_enroll"] = _merge_profile(ENROLL_PROFILE, "enroll", stream["enroll"])
    if "search" in stream:
        profiles["stream_search"] = _merge_profile(SEARCH_PROFILE, "search", stream["search"])
    known = {f.name for f in fields(Settings)} - {"root", "stream_enroll", "stream_search", *_ENV_ONLY}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Key cấu hình không hợp lệ: {sorted(unknown)}")
    dotenv = {k: v for k, v in dotenv_values(root / ".env").items() if v is not None}   # không ghi vào os.environ

    def env(var: str) -> str | None:
        """Biến môi trường thật trước, rồi tới .env cạnh file config."""
        return os.environ[var] if var in os.environ else dotenv.get(var)

    env_keys = env("FACE_API_KEY")
    if env_keys is not None and env_keys.strip():
        data["api_keys"] = [k.strip() for k in env_keys.split(",") if k.strip()]
    bad = [k for k in data.get("api_keys", []) if not _TOKEN.fullmatch(k)]
    if bad:
        raise ValueError("API key chỉ được chứa chữ, số và !#$%&'*+-.^_`|~ (để gửi được qua WebSocket subprotocol); "
                         "tạo bằng: python -c 'import secrets; print(secrets.token_urlsafe(32))'")
    for name, var in _ENV_ONLY.items():
        data[name] = (env(var) or "").strip()
    s = Settings(**data, **profiles, root=root)
    resolved = {}
    for name in _PATH_FIELDS:
        p = Path(getattr(s, name))
        resolved[name] = p if p.is_absolute() else root / p
    return replace(s, **resolved)
