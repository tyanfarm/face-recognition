"""Cấu hình ứng dụng, đọc từ config.toml."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import tomli

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PATH_FIELDS = ("data_dir", "model_path", "det_model_path")


@dataclass(frozen=True)
class Settings:
    threshold: float = 0.4
    min_norm: float = 15.0
    det_score_min: float = 0.6
    det_count_thresh: float = 0.5
    min_face_px: int = 80
    top_k_frames: int = 3
    min_good_frames: int = 2
    identify_min_face_px: int = 40
    identify_min_good_frames: int = 2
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
    root: Path = PROJECT_ROOT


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
    known = {f.name for f in fields(Settings)} - {"root"}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Key cấu hình không hợp lệ: {sorted(unknown)}")
    s = Settings(**data, root=root)
    resolved = {}
    for name in _PATH_FIELDS:
        p = Path(getattr(s, name))
        resolved[name] = p if p.is_absolute() else root / p
    return replace(s, **resolved)
