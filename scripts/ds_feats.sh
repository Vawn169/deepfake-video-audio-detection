#!/bin/bash
# Chay lai dac trung SyncNet + audio cho train/val (lan truoc bi tat 25/11 04:22 do het RAM). Log reports/ds_feats.log
cd /home/van/deepfake-video
echo "$(date +%T) bat dau"
scripts/guard.sh ds_sync_feats .venv/bin/python src/sync_feats_ds.py --roles train val || exit 1
scripts/guard.sh ds_audio_feats .venv/bin/python src/audio_v3.py feats --roles train val || exit 1
echo "$(date +%T) HET"
