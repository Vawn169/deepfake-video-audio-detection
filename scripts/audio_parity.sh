#!/bin/bash
# Audio v4 vao API (protocol 2026-12-11): GPU cham lai clip val -> CPU 40 clip -> pytest API. Log reports/audio_parity_night.log
cd /home/van/deepfake-video
bash scripts/guard.sh audio_parity_gpu .venv/bin/python -W ignore scripts/audio_parity.py gpu || exit 1
sed -n '/^{/,$p' reports/audio_parity_gpu.log
bash scripts/guard.sh audio_parity_cpu .venv/bin/python -W ignore scripts/audio_parity.py cpu || exit 1
grep "CPU vs GPU" reports/audio_parity_cpu.log
.venv/bin/python -m pytest -q tests/test_api.py > reports/audio_pytest.log 2>&1; echo "pytest ma $?: $(tail -1 reports/audio_pytest.log)"
echo "$(date +%T) XONG kiem tra khop audio"
