#!/bin/bash
# M1 v3 (protocol 2026-12-06): cho cat mat Celeb-DF++ xong -> cat ban that cat sat + chay lai video loi -> kiem tra loi tat
# -> chay thu code -> train 3 seed qua guard (--resume) -> cham va ap dung 3 dieu kien. Khong cham test, khong doi API.
# Log reports/m1v3_night.log; log tung buoc reports/<ten>.log
cd /home/van/deepfake-video
while pgrep -f "src/cdfpp.py extract" > /dev/null; do sleep 60; done
echo "$(date +%T) cat mat lan 1 xong: $(tail -3 reports/cdfpp_extract.log | tr '\n' ' ')"
.venv/bin/python -W ignore src/cdfpp.py extract --workers 3 >> reports/cdfpp_extract.log 2>&1 || { echo "$(date +%T) DUNG: cat mat lan 2 loi"; tail -3 reports/cdfpp_extract.log; exit 1; }
echo "$(date +%T) cat mat xong: $(grep -E '^\{|loi theo kieu' reports/cdfpp_extract.log | tail -2 | tr '\n' ' ')"
.venv/bin/python -W ignore src/cdfpp.py shortcut > reports/cdfpp_shortcut.log 2>&1; rc=$?
tail -2 reports/cdfpp_shortcut.log
[ $rc -ne 0 ] && { echo "$(date +%T) DUNG: kiem tra loi tat khong dat hoac loi (ma $rc), khong train"; exit 1; }
.venv/bin/python -W ignore src/train_m1v3.py --seed 42 --out_dir /tmp/m1v3_try --max_batches 5 > reports/m1v3_try.log 2>&1 || { echo "$(date +%T) DUNG: chay thu loi"; tail -5 reports/m1v3_try.log; exit 1; }
rm -rf /tmp/m1v3_try; grep -E "Train frame|Chay thu" reports/m1v3_try.log
for s in 42 43 44; do
  [ -f checkpoints_m1v3_s$s/DONE ] && { echo "$(date +%T) s$s da xong"; continue; }
  bash scripts/guard.sh m1v3_s$s .venv/bin/python -W ignore src/train_m1v3.py --seed $s --out_dir checkpoints_m1v3_s$s --resume || exit 1
done
bash scripts/guard.sh m1v3_score .venv/bin/python -W ignore src/compare_m1v3.py score || exit 1
.venv/bin/python -W ignore src/compare_m1v3.py decide > reports/m1v3_decide.log 2>&1 && { tail -4 reports/m1v3_decide.log; echo "$(date +%T) XONG M1 v3"; } || echo "$(date +%T) LOI decide"
