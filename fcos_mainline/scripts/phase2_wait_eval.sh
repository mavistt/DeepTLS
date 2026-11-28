#!/usr/bin/env bash
set -euo pipefail
cd /data2/lyt/TLS_Detection_Starter
while ! grep -q 'PHASE2_AB_FINISHED' experiments/phase2_launcher.log 2>/dev/null; do
  sleep 30
done
export PYTHONPATH=src:experiments
CUDA_VISIBLE_DEVICES=7 .venv/bin/python -u scripts/phase2_evaluate_unified.py \
  --route fcos_v2 --run-dir experiments/fcos_v2/full_clean_v1 \
  --split-dir data/TLS_Instance_Clean_v1 --checkpoint best.pt --device cuda \
  > experiments/fcos_v2/full_clean_v1/unified_eval.log 2>&1
CUDA_VISIBLE_DEVICES=7 .venv/bin/python -u scripts/phase2_evaluate_unified.py \
  --route centernet_v1 --run-dir experiments/centernet_v1/full_clean_v1 \
  --split-dir data/TLS_Instance_Clean_v1 --checkpoint best.pt --device cuda \
  > experiments/centernet_v1/full_clean_v1/unified_eval.log 2>&1
echo "UNIFIED_EVAL_FINISHED $(date -Is)" >> experiments/phase2_launcher.log
