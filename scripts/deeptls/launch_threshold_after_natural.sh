#!/usr/bin/env bash
set -euo pipefail

ROOT="/data2/lyt/TLS_Detection_Starter/DeepTLS"
PYTHON="/data2/lyt/TLS_Detection_Starter/.venv/bin/python"
REPORT_ROOT="$ROOT/reports/deeptls"

if [[ "$#" -ne 1 ]]; then
  echo "usage: $0 NATURAL_TRAIN_PID" >&2
  exit 2
fi

natural_pid="$1"
echo "waiting_for_natural_pid=$natural_pid"
while kill -0 "$natural_pid" 2>/dev/null; do
  sleep 60
done

natural_checkpoint="$REPORT_ROOT/stage1_checkpoints/stage1_natural_epoch_baseline_s1024_i512_best.pt"
balanced_checkpoint="$REPORT_ROOT/stage1_checkpoints/stage1_e2_single_tls_balanced40_pilot_s1024_i512.pt"
old_natural_checkpoint="$REPORT_ROOT/stage1_checkpoints/stage1_e2_single_tls_natural_pilot_s1024_i512.pt"
if [[ ! -f "$natural_checkpoint" ]]; then
  echo "NATURAL_CHECKPOINT_NOT_FOUND=$natural_checkpoint" >&2
  exit 3
fi

gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/, "", $1); gsub(/[[:space:]]/, "", $2); print $2, $1}' | sort -nr | awk 'NR == 1 {print $2}')"
if [[ -z "$gpu" ]]; then
  echo "NO_GPU_FOUND" >&2
  exit 4
fi
echo "selected_physical_gpu=$gpu"

args=(
  --old-root /data2/lyt/TLS_Detection_Starter
  --deeptls-root "$ROOT"
  --cache-dir "$ROOT/data/cache/rgb_s1024_v2"
  --device cuda:0
  --checkpoint natural_epoch_best "$natural_checkpoint"
)
if [[ -f "$balanced_checkpoint" ]]; then
  args+=(--checkpoint balanced40_pilot "$balanced_checkpoint")
fi
if [[ -f "$old_natural_checkpoint" ]]; then
  args+=(--checkpoint natural_pilot "$old_natural_checkpoint")
fi

nohup env CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/score_threshold_sweep.py" \
  "${args[@]}" \
  --output "$REPORT_ROOT/score_threshold_analysis.csv" \
  > "$REPORT_ROOT/score_threshold_sweep.log" 2>&1 &
echo "$!" > "$REPORT_ROOT/threshold_sweep.pid"
echo "threshold_sweep_pid=$!"
