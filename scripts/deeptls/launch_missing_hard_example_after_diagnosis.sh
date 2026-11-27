#!/usr/bin/env bash
set -u

ROOT="/data2/lyt/TLS_Detection_Starter/DeepTLS"
PYTHON="/data2/lyt/TLS_Detection_Starter/.venv/bin/python"
REPORT_ROOT="$ROOT/reports/deeptls"
CSV="$REPORT_ROOT/train_per_instance_error_diagnosis.csv"
SUMMARY="$REPORT_ROOT/stage3_sampling_hard_example_s1024_i512_pilot_summary.json"

while [[ ! -s "$CSV" ]]; do sleep 60; done
if [[ -s "$SUMMARY" ]]; then
  echo "hard_example_summary_already_exists"
  exit 0
fi
gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/, "", $1); gsub(/[[:space:]]/, "", $2); print $2, $1}' | sort -nr | awk 'NR == 1 {print $2}')"
log="$REPORT_ROOT/stage3_sampling_hard_example_s1024_i512_pilot_recovery.log"
echo "recovery_gpu=$gpu" > "$log"
env CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/train_epochs.py" \
  --old-root /data2/lyt/TLS_Detection_Starter \
  --deeptls-root "$ROOT" \
  --manifest-prefix deeptls_rgb_tile_complete_s1024_v2 \
  --cache-dir "$ROOT/data/cache/rgb_s1024_v2" \
  --device cuda:0 --input-size 512 --epochs 2 \
  --sampling Hard-example --hard-example-csv "$CSV" \
  --seed 20261127 --eval-score-threshold 0.05 \
  --report-prefix stage3_sampling_hard_example_s1024_i512_pilot >> "$log" 2>&1
echo "hard_example_recovery_complete status=$?" >> "$log"
