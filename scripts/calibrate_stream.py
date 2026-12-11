"""Calibrate the SCRFD-based stream thresholds on collected images (read-only, never touches the DB).

Usage: uv run python scripts/calibrate_stream.py [--data data/images]

The enroll images were captured only when the old MediaPipe oval check said OK, so their distribution
is the reference for what "inside the oval" looks like in SCRFD terms.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402
from app.pipeline.assess import _main_face, assess  # noqa: E402
from app.pipeline.frame import FrameError, read_frame  # noqa: E402
from app.pipeline.photometry import brightness, sharpness  # noqa: E402
from app.pipeline.pose import estimate_pose  # noqa: E402
from app.pipeline.preprocess import align_face  # noqa: E402
from app.pipeline.service import FacePipeline  # noqa: E402
from app.pipeline.types import FrameCode  # noqa: E402

PCTS = (1, 5, 50, 95, 99)


def measure(pipe, s, files, with_oval: bool):
    t = s.stream_enroll.target
    rows: dict[str, list[float]] = {k: [] for k in ("yaw", "pitch", "roll", "brightness", "sharpness")}
    if with_oval:
        rows.update(ratio=[], dx=[], dy=[])
    skipped, gate_pass, gate_codes, n = 0, 0, {}, 0
    for p in files:
        f = read_frame(p.read_bytes(), max_bytes=s.max_upload_bytes, max_side=s.max_upload_side,
                       long_side=s.collect_long_side)
        if isinstance(f, FrameError):
            skipped += 1
            continue
        img = f.img
        h, w = img.shape[:2]
        dets = pipe.detect(img)
        code, d = _main_face(dets, s)
        if d is None:
            skipped += 1
            continue
        n += 1
        pose = estimate_pose(d.kps, w, h)
        gray = cv2.cvtColor(align_face(img, d.kps), cv2.COLOR_BGR2GRAY)
        rows["yaw"].append(pose.yaw); rows["pitch"].append(pose.pitch); rows["roll"].append(pose.roll)
        rows["brightness"].append(brightness(gray)); rows["sharpness"].append(sharpness(gray))
        if with_oval:
            x1, y1, x2, y2 = (float(v) for v in d.bbox)
            mx1, mx2 = 1 - x2 / w, 1 - x1 / w
            rows["ratio"].append((mx2 - mx1) / t.w)
            rows["dx"].append((mx1 + mx2) / 2 - t.cx)
            rows["dy"].append((y1 + y2) / 2 / h - t.cy)
            a = assess(img, dets, s.stream_enroll, s, phase="collect")
            if a.code == FrameCode.OK:
                gate_pass += 1
            else:
                gate_codes[a.code.value] = gate_codes.get(a.code.value, 0) + 1
    return rows, n, skipped, gate_pass, gate_codes


def table(title, rows, n, skipped):
    print(f"\n== {title}: {n} measured, {skipped} skipped (no single face / unreadable)")
    print(f"{'metric':<11}" + "".join(f"{'p' + str(q):>9}" for q in PCTS) + f"{'min':>9}{'max':>9}")
    for k, v in rows.items():
        if not v:
            continue
        a = np.array(v)
        print(f"{k:<11}" + "".join(f"{np.percentile(a, q):9.2f}" for q in PCTS) + f"{a.min():9.2f}{a.max():9.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/images")
    args = ap.parse_args()
    s = load_settings()
    root = Path(args.data)
    pipe = FacePipeline(s)
    enroll = sorted((root / "enroll").rglob("*.jpg"))
    attempts = sorted((root / "attempts").glob("*.jpg"))
    rows, n, sk, gp, gc = measure(pipe, s, enroll, with_oval=True)
    table("enroll", rows, n, sk)
    print(f"enroll gate pass: {gp}/{n}  failures: {gc}")
    rows, n, sk, _, _ = measure(pipe, s, attempts, with_oval=False)
    table("attempts", rows, n, sk)


if __name__ == "__main__":
    main()
