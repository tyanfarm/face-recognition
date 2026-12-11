"""Headless browser smoke test of the WS demo pages with a fake camera.

Usage: uv run --no-project --with playwright python scripts/smoke_stream.py

1. Builds a y4m clip of one still image. By default it is the first landscape frame saved under
   data/images/enroll/ (those were captured inside the oval, so they pass the enroll gate). Without one it
   falls back to tests/assets/t1.jpg with one face cropped and padded to 640x480 — but every face in that
   group photo is turned (pitch ~40° or yaw > 15°), so enroll then ends in TIMEOUT/POSE. `--image` overrides.
2. Starts the app on port 8099 with a scratch data_dir, a throwaway API key and admin login (PID kept in a file; stopped with
   `pkill -P $PID; kill $PID`).
3. Runs Chrome headless with a fake camera, logs in as admin, enrolls `smoke1` on enroll.html, then identifies on identify.html.
Prints `enroll: enrolled`, `search: matched smoke1`, `js errors: N`; exits non-zero on failure.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
PORT = 8099
BASE = f"http://localhost:{PORT}"
# face 0 of t1.jpg is at x 466–574, y 269–416 (centre 520, 342); crop a face-only square around it
CROP = "crop=240:240:400:234,scale=480:480:flags=lanczos,pad=640:480:80:0"

LAUNCHER = """
import os, sys
sys.path.insert(0, os.getcwd())
from dataclasses import replace
from pathlib import Path
import uvicorn
from app.api import create_app
from app.config import load_settings
s = replace(load_settings(), data_dir=Path(sys.argv[1]),
            api_keys=["smoke-key"], admin_user="admin", admin_password="smoke-pw")
uvicorn.run(create_app(s), host="127.0.0.1", port=int(sys.argv[2]), log_level="warning")
"""


def image_size(path: Path) -> tuple[int, int]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    w, h = out.strip().split(",")[:2]
    return int(w), int(h)


def pick_source() -> tuple[Path, str]:
    for p in sorted((ROOT / "data/images/enroll").rglob("*.jpg")):
        w, h = image_size(p)
        if w > h:
            return p, "scale=640:480"
    return ROOT / "tests/assets/t1.jpg", CROP


def build_y4m(src: Path, vf: str, out: Path) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-loop", "1", "-i", str(src),
                    "-vf", vf, "-t", "4", "-r", "15", "-pix_fmt", "yuv420p", str(out)], check=True)


def wait_health(timeout=120) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{BASE}/api/health", timeout=2) as r:
                print("server:", json.load(r))
                return
        except OSError:
            time.sleep(1)
    raise SystemExit("server did not start")


def run_page(page, ws_results: list, url: str, start, timeout_s=60) -> dict:
    ws_results.clear()
    page.goto(url)
    start()
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        page.wait_for_timeout(250)
        for m in ws_results:
            if m.get("type") in ("result", "error"):
                return m
    raise SystemExit(f"no result on {url}; last guide: {page.text_content('#guide')!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, help="640x480 frame with one frontal face inside the enroll oval")
    args = ap.parse_args()
    src, vf = (args.image, "scale=640:480") if args.image else pick_source()
    print("camera source:", src.relative_to(ROOT) if src.is_relative_to(ROOT) else src)
    tmp = Path(tempfile.mkdtemp(prefix="smoke_stream_"))
    pidfile = tmp / "server.pid"
    try:
        y4m = tmp / "cam.y4m"
        build_y4m(src, vf, y4m)
        (tmp / "launch.py").write_text(LAUNCHER)
        log = open(tmp / "server.log", "w")
        proc = subprocess.Popen(["uv", "run", "python", str(tmp / "launch.py"), str(tmp / "data"), str(PORT)],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        pidfile.write_text(str(proc.pid))
        wait_health()

        errors: list[str] = []
        ws_msgs: list[dict] = []
        with sync_playwright() as p:
            args = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                    f"--use-file-for-fake-video-capture={y4m}"]
            try:
                browser = p.chromium.launch(channel="chrome", headless=True, args=args)
            except Exception:
                browser = p.chromium.launch(headless=True, args=args)
            page = browser.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: m.type == "error" and errors.append(m.text))
            page.on("websocket", lambda ws: ws.on(
                "framereceived", lambda f: ws_msgs.append(json.loads(f if isinstance(f, str) else f.decode()))))

            page.goto(f"{BASE}/enroll.html")
            page.fill("#login-user", "admin")
            page.fill("#login-pass", "smoke-pw")
            page.click("#login-btn")
            page.wait_for_selector("#user-id")
            print("login: ok")

            def start_enroll():
                page.fill("#user-id", "smoke1")
                page.fill("#name", "Smoke One")
                page.click("#start")

            r = run_page(page, ws_msgs, f"{BASE}/enroll.html", start_enroll)
            codes = [m.get("code") for m in ws_msgs if m.get("type") == "guide"]
            print("enroll guide codes:", sorted(set(codes)))
            print("enroll:", r.get("status") or f"error {r.get('code')}: {r.get('message')}")
            if r.get("status") != "enrolled":
                return 1

            r = run_page(page, ws_msgs, f"{BASE}/identify.html", lambda: page.click("#start"))
            top = (r.get("matched") or {}).get("user_id")
            print("search:", f"{r.get('status')} {top}" if r.get("type") == "result" else f"error {r.get('code')}")
            ok = r.get("status") == "matched" and top == "smoke1"

            page.goto(f"{BASE}/stats.html")
            page.wait_for_selector("img.thumb", timeout=10000)
            page.wait_for_function("[...document.querySelectorAll('img.thumb')].every(i => i.complete)", timeout=10000)
            loaded = page.evaluate("[...document.querySelectorAll('img.thumb')].map(i => i.naturalWidth > 0)")
            print("stats thumbnails loaded:", f"{sum(loaded)}/{len(loaded)}")
            ok = ok and bool(loaded) and all(loaded)

            page.evaluate("sessionStorage.setItem('faceApiKey', 'stale-key')")
            page.goto(f"{BASE}/identify.html")
            try:
                page.wait_for_selector("#login-form", timeout=10000)
                print("stale key -> login form: yes")
            except Exception:
                print("stale key -> login form: no")
                ok = False
            errors[:] = [e for e in errors if "401" not in e]     # the 401 that triggers the re-login is expected
            print("js errors:", len(errors))
            for e in errors:
                print("  ", e)
            browser.close()
            return 0 if (ok and not errors) else 1
    finally:
        if pidfile.exists():
            pid = pidfile.read_text().strip()
            subprocess.run(f"pkill -P {pid}; kill {pid}", shell=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
