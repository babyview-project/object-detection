#!/usr/bin/env bash
# Pack index.html + the private payload (symlink dereferenced) for the lab web server. See DEPLOY.md.
set -e
cd "$(dirname "$0")/.."
OUT=/data2/j7yang/object-detection-offload/qwen_explorer_bundle.tar
tar -chf "$OUT" --exclude='data/*.log' index.html data/points.json data/features.json data/crops data/frames
chmod 600 "$OUT"; ls -lh "$OUT"
echo "next: see deploy/DEPLOY.md (upload with no sudo needed)"
