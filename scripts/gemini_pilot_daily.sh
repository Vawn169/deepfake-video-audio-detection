#!/bin/bash
# Chay gemini_pilot.py moi ngay khi luot mien phi mo lai (khoang 15:00 gio VN = 0:00 gio Thai Binh Duong), den khi du 161 video.
cd /home/van/deepfake-video
LOG=reports/gemini_pilot_run.log
if [ "$1" = "cho" ]; then next=$(date -d "tomorrow 15:10" +%s); [ $(date +%s) -lt $(date -d "today 15:10" +%s) ] && next=$(date -d "today 15:10" +%s); echo "$(date "+%F %T") cho den $(date -d @$next "+%F %T")" >> $LOG; sleep $((next-$(date +%s))); fi
while true; do
  n=$(($(wc -l < reports/improve/gemini_pilot_gemini.csv)-1))
  if [ "$n" -ge 161 ]; then echo "$(date '+%F %T') XONG du 161 video" >> $LOG; break; fi
  echo "$(date '+%F %T') bat dau luot (da co $n)" >> $LOG
  .venv_gemini/bin/python scripts/gemini_pilot.py --gia_truoc >> $LOG 2>&1
  rc=$?
  n=$(($(wc -l < reports/improve/gemini_pilot_gemini.csv)-1))
  if [ "$n" -ge 161 ]; then echo "$(date '+%F %T') XONG du 161 video" >> $LOG; break; fi
  if [ $rc -ne 2 ]; then echo "$(date '+%F %T') script thoat ma $rc, cho 10 phut roi thu lai" >> $LOG; sleep 600; continue; fi
  next=$(date -d 'today 15:10' +%s); now=$(date +%s); [ $now -ge $next ] && next=$(date -d 'tomorrow 15:10' +%s)
  echo "$(date '+%F %T') het luot ngay, ngu den $(date -d @$next '+%F %T')" >> $LOG
  sleep $((next-now))
done
