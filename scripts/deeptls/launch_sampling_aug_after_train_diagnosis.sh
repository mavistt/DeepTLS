#!/usr/bin/env bash
set -u

ROOT="/data2/lyt/TLS_Detection_Starter/DeepTLS"
PYTHON="/data2/lyt/TLS_Detection_Starter/.venv/bin/python"
REPORT_ROOT="$ROOT/reports/deeptls"
TRAIN_DIAG_PID_FILE="$REPORT_ROOT/train_diagnosis.pid"

while [[ ! -s "$TRAIN_DIAG_PID_FILE" ]]; do
  sleep 30
done
pid="$(tr -dc '0-9' < "$TRAIN_DIAG_PID_FILE")"
while kill -0 "$pid" 2>/dev/null; do
  sleep 60
done
# A crashed diagnosis process must not be treated as a completed hard-example
# source.  Wait for the actual Train-only per-instance artifact.
while [[ ! -s "$REPORT_ROOT/train_per_instance_error_diagnosis.csv" ]]; do
  sleep 60
done

run_experiment() {
  if [[ "$#" -lt 1 ]]; then
    echo "run_experiment requires a label" >&2
    return 2
  fi
  local experiment_label="$1"
  shift
  local log="$REPORT_ROOT/${experiment_label}.log"
  local gpu
  gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/, "", $1); gsub(/[[:space:]]/, "", $2); print $2, $1}' | sort -nr | awk 'NR == 1 {print $2}')"
  echo "experiment=$experiment_label gpu=$gpu" | tee "$log"
  env CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/train_epochs.py" \
    --old-root /data2/lyt/TLS_Detection_Starter \
    --deeptls-root "$ROOT" \
    --manifest-prefix deeptls_rgb_tile_complete_s1024_v2 \
    --cache-dir "$ROOT/data/cache/rgb_s1024_v2" \
    --device cuda:0 \
    --input-size 512 \
    --epochs 2 \
    --seed 20261127 \
    --eval-score-threshold 0.05 \
    --report-prefix "$experiment_label" \
    "$@" >> "$log" 2>&1
  local status=$?
  echo "status=$status" >> "$log"
  return "$status"
}

run_experiment stage3_sampling_wsi_balanced_s1024_i512_pilot --sampling WSI-balanced || true
run_experiment stage3_sampling_size_aware_s1024_i512_pilot --sampling Size-aware || true
run_experiment stage3_sampling_hard_example_s1024_i512_pilot --sampling Hard-example --hard-example-csv "$REPORT_ROOT/train_per_instance_error_diagnosis.csv" || true
run_experiment stage4_aug_flip_rotate_color_s1024_i512_pilot --sampling Natural --augmentation flip_rotate_color || true
echo "sampling_and_augmentation_pilots_complete" >> "$REPORT_ROOT/sampling_aug_launcher.log"
