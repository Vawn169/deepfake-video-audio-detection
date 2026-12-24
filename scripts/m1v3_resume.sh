#!/bin/bash
# Chay tiep M1 v3 sau khi tat may giua chung (protocol 2026-12-06). Bo qua cat mat / kiem tra loi tat / chay thu
# (da xong 7/12: cat mat 5104/5108, loi tat AUC max 0,6974 DAT; zip Celeb-DF++ da xoa nen khong cat lai duoc).
# Seed da co DONE thi bo qua; seed dang do thi chay tiep tu last.pt (epoch da luu gan nhat).
# Log reports/m1v3_night.log (ghi tiep).
cd /home/van/deepfake-video
echo "$(date '+%F %T') chay tiep M1 v3 (m1v3_resume.sh)"
for s in 42 43 44; do
  [ -f checkpoints_m1v3_s$s/DONE ] && { echo "$(date +%T) s$s da xong"; continue; }
  bash scripts/guard.sh m1v3_s$s .venv/bin/python -W ignore src/train_m1v3.py --seed $s --out_dir checkpoints_m1v3_s$s --resume || exit 1
done
bash scripts/guard.sh m1v3_score .venv/bin/python -W ignore src/compare_m1v3.py score || exit 1
.venv/bin/python -W ignore src/compare_m1v3.py decide > reports/m1v3_decide.log 2>&1 && { tail -4 reports/m1v3_decide.log; echo "$(date +%T) XONG M1 v3"; } || echo "$(date +%T) LOI decide"
