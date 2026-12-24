#!/bin/bash
# M1 v2 (protocol 2026-12-01): train 3 seed qua guard nhiet (chay tiep duoc bang --resume), roi cham va ap dung 4 dieu kien.
# Khong cham test, khong doi API. Log reports/m1v2_night.log; log tung seed reports/m1v2_s<seed>.log
cd /home/van/deepfake-video
for s in 42 43 44; do
  [ -f checkpoints_m1v2_s$s/DONE ] && { echo "$(date +%T) s$s da xong"; continue; }
  bash scripts/guard.sh m1v2_s$s .venv/bin/python -W ignore src/train_m1v2.py --seed $s --out_dir checkpoints_m1v2_s$s --resume || exit 1
done
bash scripts/guard.sh m1v2_score .venv/bin/python -W ignore src/compare_m1v2.py score || exit 1
.venv/bin/python -W ignore src/compare_m1v2.py decide && echo "$(date +%T) XONG M1 v2" || echo "$(date +%T) LOI decide"
