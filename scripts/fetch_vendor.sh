#!/usr/bin/env bash
# Tải thư viện frontend về static/vendor (tự host, không phụ thuộc CDN lúc chạy). Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
V=static/vendor
mkdir -p "$V"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

if [ ! -f "$V/chart.umd.min.js" ]; then
  (cd "$tmp" && npm pack --silent chart.js@4.6.3 >/dev/null && mkdir cj && tar -xzf chart.js-4.6.3.tgz -C cj)
  cp "$tmp/cj/package/dist/chart.umd.min.js" "$V/"
  echo "OK chart.js"
fi
