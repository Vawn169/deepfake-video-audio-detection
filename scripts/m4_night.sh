#!/bin/bash
# M4 "ca mat theo thoi gian" (protocol 2026-12-12): train 3 seed (chay tiep duoc), cham val 5 mien, chon giai doan 2.
# Log reports/m4_night.log (ghi tiep). Seed co DONE thi bo qua; seed dang do chay tiep tu last.pt.
cd /home/van/deepfake-video
echo "$(date '+%F %T') bat dau/chay tiep M4 (m4_night.sh)"
for s in 42 43 44; do
  [ -f checkpoints_ds_m4_s$s/DONE ] && { echo "$(date +%T) s$s da xong"; continue; }
  bash scripts/guard.sh m4_s$s .venv/bin/python -W ignore src/train_ds_m4.py --seed $s --out_dir checkpoints_ds_m4_s$s --resume || exit 1
  tail -3 reports/m4_s$s.log
done
bash scripts/guard.sh m4_score .venv/bin/python -W ignore scripts/score_m4_val.py || exit 1
tail -8 reports/m4_score.log
.venv/bin/python -W ignore src/select_fusion.py --stage 2 > reports/fusion_stage2.log 2>&1 && { tail -6 reports/fusion_stage2.log; echo "$(date +%T) XONG M4 + chon giai doan 2"; } || echo "$(date +%T) LOI chon giai doan 2"
