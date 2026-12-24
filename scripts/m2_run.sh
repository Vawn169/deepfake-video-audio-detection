#!/bin/bash
# M2: 3 seed lan luot qua guard.sh (bo qua seed da xong, seed dang do chay tiep tu last.pt).
# Chay lai: nohup scripts/m2_run.sh > reports/m2_run.log 2>&1 &
cd /home/van/deepfake-video
for s in 42 43 44; do
  [ -f checkpoints_ds_m2_s$s/DONE ] && continue
  scripts/guard.sh train_ds_m2_s$s .venv/bin/python src/train_ds_m2.py --seed $s --out_dir checkpoints_ds_m2_s$s --resume || exit 1
done
echo "$(date +%T) HET"
