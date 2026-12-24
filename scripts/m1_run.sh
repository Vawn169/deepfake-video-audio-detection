#!/bin/bash
# Cho ds_feats xong (dong HET), roi train M1 3 seed lan luot (bo qua seed da xong; seed dang do thi chay tiep tu last.pt).
# Chay lai sau khi bat may: nohup scripts/m1_run.sh > reports/m1_run.log 2>&1 &
cd /home/van/deepfake-video
until grep -q "HET\|DA DUNG" reports/ds_feats.log; do sleep 30; done
for s in 42 43 44; do
  [ -f checkpoints_ds_m1_s$s/DONE ] && continue
  scripts/guard.sh train_ds_m1_s$s .venv/bin/python src/train_ds_m1.py --seed $s --out_dir checkpoints_ds_m1_s$s --resume || exit 1
done
echo "$(date +%T) HET"
