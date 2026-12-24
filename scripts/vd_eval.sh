#!/bin/bash
# V-D: cham diem (chi 16 frame) va danh gia (docs/protocol.md 2026-11-22). Moi buoc qua guard.sh; loi thi dung.
cd /home/van/deepfake-video; PY=.venv/bin/python
for s in 42 43 44; do [ -f checkpoints_video_vd_s$s/DONE ] || { echo "thieu checkpoint s$s"; exit 1; }; done
VD_SETS="ffpp_val vb_val mavos_val lavdf_dev ffpp_test vb_test vb_call_test celebdf R1 R2 thb_test ood_SocialDF ood_LAV-DF ood_AV-Deepfake1M ood_MAVOS-DD commons12"
for n in vb_call_test commons12; do
  [ -f /mnt/d/seg_scores/${n}_meta.csv ] || scripts/guard.sh seg_api_$n $PY -u src/segment_scores.py --family vb --sets $n || exit 1
done
for n in $VD_SETS; do
  [ -f /mnt/d/seg_scores_vd/${n}_meta.csv ] || scripts/guard.sh seg_vd_$n $PY -u src/segment_scores.py --family vd --sets $n || exit 1
done
$PY -u src/eval_vd.py > reports/eval_vd.log 2>&1 || { tail reports/eval_vd.log; exit 1; }
echo "$(date +%T) DANH GIA V-D XONG"
