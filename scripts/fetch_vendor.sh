#!/usr/bin/env bash
# Tải thư viện frontend về static/vendor (tự host, không phụ thuộc CDN lúc chạy). Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
V=static/vendor
mkdir -p "$V/tasks-vision"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

if [ ! -f "$V/tasks-vision/vision_bundle.mjs" ]; then
  (cd "$tmp" && npm pack --silent @mediapipe/tasks-vision@1.3.0 >/dev/null && mkdir tv && tar -xzf mediapipe-tasks-vision-1.3.0.tgz -C tv)
  cp "$tmp/tv/package/vision_bundle.mjs" "$V/tasks-vision/"
  cp -r "$tmp/tv/package/wasm" "$V/tasks-vision/"
  echo "OK tasks-vision"
fi

if [ ! -f "$V/chart.umd.min.js" ]; then
  (cd "$tmp" && npm pack --silent chart.js@4.6.3 >/dev/null && mkdir cj && tar -xzf chart.js-4.6.3.tgz -C cj)
  cp "$tmp/cj/package/dist/chart.umd.min.js" "$V/"
  echo "OK chart.js"
fi

if [ ! -f "$V/face_landmarker.task" ]; then
  curl -fsSL --retry 3 -o "$V/face_landmarker.task" \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
  echo "OK face_landmarker.task"
fi
