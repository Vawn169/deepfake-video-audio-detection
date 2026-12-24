#!/bin/bash
# Audio v3: dac trung ma hoa lai (train, val) -> kiem tra loi tat. Train chi chay tay sau khi xem ket qua kiem tra (protocol 26/11).
cd /home/van/deepfake-video
scripts/guard.sh ds_rc_feats .venv/bin/python src/audio_v3_rc.py feats --roles train val || exit 1
.venv/bin/python src/audio_v3_rc.py shortcut
echo "$(date +%T) HET"
