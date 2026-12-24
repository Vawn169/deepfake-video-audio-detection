#!/bin/bash
# Tai + xu ly DeepSpeak v2 tung zip (1..24). Tai zip k+1 song song voi xu ly zip k. Log reports/ds_pipeline.log
set -u
cd /home/van/deepfake-video
DS=/mnt/d/datasets/deepspeak_v2
dl() { .venv/bin/python -c "from huggingface_hub import hf_hub_download as h; h('faridlab/deepspeak_v2','deepspeak-v2-$1.zip',repo_type='dataset',local_dir='$DS/zips')" ; }
dl ${1:-1}
for k in $(seq ${1:-1} 24); do
  echo "$(date +%T) zip $k: giai nen"; free=$(df --output=avail -BG /mnt/d | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 12 ]; then echo "DUNG: o D con ${free}G"; exit 1; fi
  [ $k -lt 24 ] && { dl $((k+1)) > /dev/null 2>&1 & DLP=$!; }
  unzip -q -n $DS/zips/deepspeak-v2-$k.zip -d $DS/raw && rm $DS/zips/deepspeak-v2-$k.zip
  .venv/bin/python src/preprocess_ds.py --raw $DS/raw --workers 6 --delete-train 2>&1 | grep -E "^Xong|^Khong co"
  [ $k -lt 24 ] && wait $DLP
  echo "$(date +%T) zip $k xong; o D con $(df -h --output=avail /mnt/d | tail -1)"
done
echo "$(date +%T) HET"
