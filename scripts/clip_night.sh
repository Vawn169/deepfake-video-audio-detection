#!/bin/bash
# CLIP (protocol 2026-12-04): doi trich dac trung (guard clip_feats) xong roi chay clip_probe (CPU). Log reports/clip_night.log
cd /home/van/deepfake-video
while pgrep -f '^/bin/bash scripts/guard\.sh clip_feats' > /dev/null || pgrep -f '^bash scripts/guard\.sh clip_feats' > /dev/null; do sleep 60; done
grep -q '^XONG' reports/clip_feats.log || { echo "$(date +%T) clip_feats chua xong, khong chay clip_probe"; exit 1; }
echo "$(date +%T) bat dau clip_probe"
.venv/bin/python src/clip_probe.py && echo "$(date +%T) XONG clip_probe" || echo "$(date +%T) LOI clip_probe"
