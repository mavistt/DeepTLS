#!/usr/bin/env bash
set -euo pipefail
cd /data2/lyt/TLS_Detection_Starter
export PYTHONPATH=src:experiments
GPU=7

mkdir -p experiments/fcos_v2/full_clean_v1 experiments/centernet_v1/full_clean_v1
echo "PHASE2_LAUNCH $(date -Is)" | tee experiments/phase2_launcher.log
echo "Using formal clean dataset: data/TLS_Instance_Clean_v1; GPU=${GPU}; routes A and B queued sequentially because other GPUs are occupied." | tee -a experiments/phase2_launcher.log

CUDA_VISIBLE_DEVICES=${GPU} .venv/bin/python -u experiments/fcos_v2/train.py \
  --split-dir data/TLS_Instance_Clean_v1 \
  --run-dir experiments/fcos_v2/full_clean_v1 \
  --epochs 40 --device cuda \
  > experiments/fcos_v2/full_clean_v1/launcher.log 2>&1
echo "A_FCOS_EXIT:$? $(date -Is)" | tee -a experiments/phase2_launcher.log

CUDA_VISIBLE_DEVICES=${GPU} .venv/bin/python -u experiments/centernet_v1/train.py \
  --split-dir data/TLS_Instance_Clean_v1 \
  --run-dir experiments/centernet_v1/full_clean_v1 \
  --epochs 50 --device cuda \
  > experiments/centernet_v1/full_clean_v1/launcher.log 2>&1
echo "B_CENTER_EXIT:$? $(date -Is)" | tee -a experiments/phase2_launcher.log

echo "PHASE2_AB_FINISHED $(date -Is)" | tee -a experiments/phase2_launcher.log
