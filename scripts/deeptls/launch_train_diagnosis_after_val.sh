#!/usr/bin/env bash
set -euo pipefail

ROOT="/data2/lyt/TLS_Detection_Starter/DeepTLS"
PYTHON="/data2/lyt/TLS_Detection_Starter/.venv/bin/python"
REPORT_ROOT="$ROOT/reports/deeptls"
PID_FILE="$REPORT_ROOT/single_tls_diagnosis.pid"

while [[ ! -s "$PID_FILE" ]]; do
  sleep 30
done
val_pid="$(tr -dc '0-9' < "$PID_FILE")"
echo "waiting_for_val_diagnosis_pid=$val_pid"
while kill -0 "$val_pid" 2>/dev/null; do
  sleep 60
done

checkpoint="$REPORT_ROOT/stage1_checkpoints/stage1_natural_epoch_baseline_s1024_i512_best.pt"
gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/, "", $1); gsub(/[[:space:]]/, "", $2); print $2, $1}' | sort -nr | awk 'NR == 1 {print $2}')"
if [[ -z "$gpu" || ! -f "$checkpoint" ]]; then
  echo "missing_gpu_or_checkpoint" >&2
  exit 3
fi

nohup env CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/diagnose_single_tls.py" \
  --old-root /data2/lyt/TLS_Detection_Starter \
  --deeptls-root "$ROOT" \
  --cache-dir "$ROOT/data/cache/rgb_s1024_v2" \
  --checkpoint "$checkpoint" \
  --split train \
  --output-prefix train \
  --device cuda:0 \
  --score-threshold 0.0 \
  --visual-limit 24 \
  > "$REPORT_ROOT/train_diagnosis.log" 2>&1 &
echo "$!" > "$REPORT_ROOT/train_diagnosis.pid"
echo "train_diagnosis_pid=$! gpu=$gpu"
