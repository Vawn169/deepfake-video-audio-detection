#!/bin/bash
# Cham diem kiem dinh da mien cho buoc ket hop (docs/protocol.md muc 2026-11-28). Cho M2 xong 3 seed, roi cat mat 4 tap kiem dinh
# va cham V-B, M1, M2, M3. Moi buoc qua guard.sh; loi thi dung. Khong cham test.
cd /home/van/deepfake-video; PY=.venv/bin/python
echo "$(date +%T) cho M2 xong 3 seed"
until [ -f checkpoints_ds_m2_s42/DONE ] && [ -f checkpoints_ds_m2_s43/DONE ] && [ -f checkpoints_ds_m2_s44/DONE ]; do sleep 120; done
while pgrep -f "train_ds_m2.py" > /dev/null; do sleep 30; done
echo "$(date +%T) M2 xong"
scripts/guard.sh prep_val_tracks $PY -u src/prep_val_tracks.py --sets ffpp_val vb_val mavos_val lavdf_dev || exit 1
scripts/guard.sh combo_val $PY -u src/score_combo_val.py || exit 1
echo "$(date +%T) AFTER_M2 XONG"
