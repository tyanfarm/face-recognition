#!/usr/bin/env bash
# Tải detector SCRFD-10G (từ buffalo_l của insightface) và ảnh test t1.jpg. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models tests/assets

if [ ! -f models/det_10g.onnx ]; then
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  echo "Tải buffalo_l.zip..."
  curl -fL --retry 3 -o "$tmp/buffalo_l.zip" \
    https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
  python3 - "$tmp/buffalo_l.zip" models/det_10g.onnx <<'PY'
import sys, zipfile
src, dst = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(src) as z:
    name = next(n for n in z.namelist() if n.endswith("det_10g.onnx"))
    with z.open(name) as f, open(dst, "wb") as out:
        out.write(f.read())
PY
  echo "OK models/det_10g.onnx"
else
  echo "Đã có models/det_10g.onnx"
fi

if [ ! -f tests/assets/t1.jpg ]; then
  curl -fL --retry 3 -o tests/assets/t1.jpg \
    https://raw.githubusercontent.com/deepinsight/insightface/master/python-package/insightface/data/images/t1.jpg
  echo "OK tests/assets/t1.jpg"
else
  echo "Đã có tests/assets/t1.jpg"
fi
