#!/bin/bash
# Kiem tra khop API ket hop tren val (protocol 2026-12-09 "Tich hop"): GPU 4.535 video -> CPU 40 video -> pytest API. Log reports/combo_parity_night.log
cd /home/van/deepfake-video
bash scripts/guard.sh combo_parity_gpu .venv/bin/python -W ignore scripts/combo_parity.py gpu --workers 2 || exit 1
tail -30 reports/combo_parity_gpu.log | grep -v -E "^W0000|InitGoogle|INFO:"
bash scripts/guard.sh combo_parity_cpu .venv/bin/python -W ignore scripts/combo_parity.py cpu --workers 2 || exit 1
grep -E "CPU vs GPU|co trung" reports/combo_parity_cpu.log
.venv/bin/python -m pytest -q tests/test_api.py > reports/combo_pytest.log 2>&1; echo "pytest ma $?: $(tail -1 reports/combo_pytest.log)"
echo "$(date +%T) XONG kiem tra khop"
