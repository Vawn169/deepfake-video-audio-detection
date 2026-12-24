#!/bin/bash
# V-B 448 px (protocol 2026-12-09): cho tai DS val xong -> cham V-B 224/448 tren 5 tap val (qua guard) -> ap dieu kien.
# Khong train, khong cham test, khong doi API. Log reports/vb448_night.log
cd /home/van/deepfake-video
while pgrep -f "src/ds_val_fetch[.]py" > /dev/null; do sleep 60; done
echo "$(date +%T) tai lan 1: $(tail -1 reports/ds_val_fetch.log)"
.venv/bin/python -W ignore src/ds_val_fetch.py --workers 4 >> reports/ds_val_fetch.log 2>&1 || { echo "$(date +%T) DUNG: tai DS val chua du"; tail -3 reports/ds_val_fetch.log; exit 1; }
echo "$(date +%T) tai xong: $(tail -1 reports/ds_val_fetch.log)"
bash scripts/guard.sh vb448_score .venv/bin/python -W ignore src/vb448_check.py score --workers 2 || exit 1
.venv/bin/python -W ignore src/vb448_check.py decide > reports/vb448_decide.log 2>&1; rc=$?
tail -4 reports/vb448_decide.log
[ $rc -eq 0 ] && echo "$(date +%T) XONG V-B 448" || echo "$(date +%T) DUNG: decide ma $rc, xem reports/vb448_decide.log"
