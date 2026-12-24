#!/bin/bash
# Audio v4 (docs/protocol.md muc 2026-11-30 "Audio v4"): tai tung phan ASVspoof 5 train + dev (Zenodo 14498691, ODC-By; KHONG tai eval), kiem MD5,
# trich dac trung roi xoa tar, kiem tra loi tat, chi train khi dat, so voi v3. Chay lai thi tiep tuc. Khong cham test.
cd /home/van/deepfake-video; PY=".venv/bin/python -I -u"; D=/mnt/d/datasets/asvspoof5
rm -f $D/flac_*.tar.fail; $PY src/audio_v4_dl.py >> reports/audio_v4_dl.log 2>&1 &
echo "$(date +%T) cho M3 xong va reports/audio_v4_READY"
while pgrep -f '^/bin/bash scripts/m3_combo\.sh' > /dev/null || [ ! -f reports/audio_v4_READY ]; do sleep 30; done
scripts/guard.sh audio_v4_feats $PY src/audio_v4.py feats || exit 1
$PY src/audio_v4.py shortcut > reports/audio_v4_shortcut.log 2>&1; rc=$?; tail -3 reports/audio_v4_shortcut.log
[ $rc -eq 0 ] || { echo "$(date +%T) DUNG truoc khi train (ma $rc: 3 = khong dat kiem tra loi tat, khac = loi)"; exit 1; }
scripts/guard.sh audio_v4_train $PY src/audio_v4.py train || exit 1
$PY src/audio_v4.py compare > reports/audio_v4_compare.log 2>&1 || { tail -5 reports/audio_v4_compare.log; echo "LOI compare"; exit 1; }
echo "$(date +%T) AUDIO_V4 XONG"
