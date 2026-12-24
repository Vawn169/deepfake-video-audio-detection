#!/bin/bash
# Kiem tra codec M3 roi chon ket hop tren kiem dinh (docs/protocol.md muc 2026-11-30). Chay lai thi tiep tuc tu ban luu tam. Khong cham test.
cd /home/van/deepfake-video; PY=.venv/bin/python
scripts/guard.sh sync_feats_rc $PY -u src/sync_feats_rc.py --sets val train mavos_val lavdf_dev || exit 1
$PY -W ignore src/m3_codec_check.py > reports/m3_codec_check.log 2>&1 || { tail -5 reports/m3_codec_check.log; echo "LOI m3_codec_check"; exit 1; }
$PY -W ignore src/select_combo.py > reports/select_combo.log 2>&1 || { tail -5 reports/select_combo.log; echo "LOI select_combo"; exit 1; }
echo "$(date +%T) M3_COMBO XONG"
