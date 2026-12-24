#!/bin/bash
# Cho ds_pipeline.sh xong (dong HET), roi: xu ly not HelloMeme lech ten, kiem tra loi tat, dac trung SyncNet + audio train/val,
# buoc 0 (API hien tai tren DeepSpeak test, chay mot lan). Log reports/ds_after.log
cd /home/van/deepfake-video
until grep -q "HET" reports/ds_pipeline.log; do sleep 60; done
echo "$(date +%T) bat dau"
.venv/bin/python src/preprocess_ds.py --raw /mnt/d/datasets/deepspeak_v2/raw --workers 6 --delete-train 2>&1 | grep -E "^Xong|^Khong co"
echo "$(date +%T) kiem tra loi tat"; .venv/bin/python src/check_shortcut_ds.py 2>&1 | grep -v -E "WARN|^W0000|^I0000"
echo "$(date +%T) buoc 0: diem API tren ds_test"
scripts/guard.sh seg_ds_test .venv/bin/python src/segment_scores.py --sets ds_test || exit 1
scripts/guard.sh sync_ds_test .venv/bin/python src/sync_scores.py --sets ds_test || exit 1
.venv/bin/python src/eval_ds.py 2>&1 | grep -v -E "WARN|^W0000|^I0000"
echo "$(date +%T) dac trung SyncNet + audio train/val"
scripts/guard.sh ds_sync_feats .venv/bin/python src/sync_feats_ds.py --roles train val || exit 1
scripts/guard.sh ds_audio_feats .venv/bin/python src/audio_v3.py feats || exit 1
echo "$(date +%T) HET"
