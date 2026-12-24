#!/bin/bash
# V-D phan du lieu (protocol 21/11): tao GFPGAN train+val -> cho tai TalkingHeadBench -> manifest -> cat mat.
# Dung cung luc HAN (mac dinh 09:40) de tra may cho nguoi dung; moi buoc chay tiep duoc tu cho dung.
cd ~/deepfake-video
HAN=$(date -d "${1:-09:40}" +%s); [ "$HAN" -lt "$(date +%s)" ] && HAN=$(date -d "tomorrow ${1:-09:40}" +%s)
con() { echo $(( HAN - $(date +%s) )); }
FFPY=~/faceswap/facefusion/.venv-ff/bin/python
for sp in train val; do
  [ "$(con)" -le 60 ] && { echo "HET GIO truoc GFPGAN $sp"; exit 0; }
  bash scripts/guard.sh vd_gfpgan_$sp timeout "$(con)" $FFPY scripts/faceswap_gen.py --model inswapper_128 --split $sp --enhance --clip16 --out /mnt/d/faceswap/vd
  echo "GFPGAN $sp ket thuc ma $? luc $(date +%H:%M)"
done
while ! grep -q "^xong" reports/thb_download_trainval.log 2>/dev/null; do [ "$(con)" -le 60 ] && { echo "HET GIO khi cho tai"; exit 0; }; sleep 30; done
.venv/bin/python scripts/make_manifest_vd.py
[ "$(con)" -le 60 ] && { echo "HET GIO truoc cat mat"; exit 0; }
bash scripts/guard.sh vd_preprocess timeout "$(con)" .venv/bin/python src/preprocess_ffpp.py --root /mnt/d --manifest configs/manifest_vd.csv --out data/processed/vd --log reports/preprocess_vd.csv
echo "CAT MAT ket thuc ma $? luc $(date +%H:%M)"
