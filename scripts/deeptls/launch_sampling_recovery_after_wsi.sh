#!/usr/bin/env bash
set -u

ROOT="/data2/lyt/TLS_Detection_Starter/DeepTLS"
PYTHON="/data2/lyt/TLS_Detection_Starter/.venv/bin/python"
REPORT_ROOT="$ROOT/reports/deeptls"
BASE_ARGS=(
  --old-root /data2/lyt/TLS_Detection_Starter
  --deeptls-root "$ROOT"
  --manifest-prefix deeptls_rgb_tile_complete_s1024_v2
  --cache-dir "$ROOT/data/cache/rgb_s1024_v2"
  --device cuda:0 --input-size 512 --epochs 2 --seed 20261127
  --eval-score-threshold 0.05
)

while [[ ! -s "$REPORT_ROOT/stage3_sampling_wsi_balanced_s1024_i512_pilot_summary.json" ]]; do sleep 60; done
while [[ ! -s "$REPORT_ROOT/train_per_instance_error_diagnosis.csv" ]]; do sleep 60; done

run_one() {
  local label="${1:-}"
  shift
  [[ -z "$label" ]] && return 2
  local summary="$REPORT_ROOT/${label}_summary.json"
  [[ -s "$summary" ]] && return 0
  local gpu
  gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/, "", $1); gsub(/[[:space:]]/, "", $2); print $2, $1}' | sort -nr | awk 'NR == 1 {print $2}')"
  local log="$REPORT_ROOT/${label}_recovery.log"
  echo "experiment=$label gpu=$gpu" > "$log"
  env CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/train_epochs.py" "${BASE_ARGS[@]}" \
    --report-prefix "$label" "$@" >> "$log" 2>&1
  echo "status=$?" >> "$log"
}

run_one stage3_sampling_size_aware_s1024_i512_pilot --sampling Size-aware || true
while [[ ! -s "$REPORT_ROOT/stage3_sampling_hard_example_s1024_i512_pilot_summary.json" ]]; do sleep 60; done
run_one stage4_aug_flip_rotate_color_s1024_i512_pilot --sampling Natural --augmentation flip_rotate_color || true
echo "sampling_and_augmentation_pilots_complete" >> "$REPORT_ROOT/sampling_aug_launcher.log"
