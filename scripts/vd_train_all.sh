#!/bin/bash
# V-D: train 3 seed lien tiep, moi seed qua guard.sh (protocol muc 2026-11-21 V-D)
cd /home/van/deepfake-video
for s in 42 43 44; do
  [ -f checkpoints_video_vd_s$s/DONE ] && continue
  scripts/guard.sh train_vd_s$s .venv/bin/python src/train_vd.py --seed $s --out_dir checkpoints_video_vd_s$s || exit 1
  touch checkpoints_video_vd_s$s/DONE
done
echo "xong train V-D $(date +%H:%M)"
