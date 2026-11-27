#!/usr/bin/env bash
set -euo pipefail

ROOT="/data2/lyt/TLS_Detection_Starter/DeepTLS"
PYTHON="/data2/lyt/TLS_Detection_Starter/.venv/bin/python"
CACHE_DIR="$ROOT/data/cache/rgb_s1024_v2"
REPORT_ROOT="$ROOT/reports/deeptls"
TRAIN_LOG="$REPORT_ROOT/stage1_natural_epoch_baseline.log"

if [[ "$#" -lt 1 ]]; then
  echo "usage: $0 CACHE_PID [CACHE_PID ...]" >&2
  exit 2
fi

echo "waiting_for_cache_pids=$*"
for pid in "$@"; do
  while kill -0 "$pid" 2>/dev/null; do
    sleep 30
  done
done

manifest="$ROOT/data/manifests/deeptls/deeptls_rgb_tile_complete_s1024_v2_manifest.csv"
expected="$("$PYTHON" -c 'import csv, sys; print(sum(1 for row in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig", newline="")) if row.get("split_v2") in {"train", "val"}))' "$manifest")"
actual="$(find "$CACHE_DIR" -maxdepth 1 -type f -name '*.png' | wc -l)"
echo "cache_expected=$expected cache_actual=$actual"
if [[ "$actual" -ne "$expected" ]]; then
  echo "CACHE_INCOMPLETE" >&2
  exit 3
fi

gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/, "", $1); gsub(/[[:space:]]/, "", $2); print $2, $1}' | sort -nr | awk 'NR == 1 {print $2}')"
if [[ -z "$gpu" ]]; then
  echo "NO_GPU_FOUND" >&2
  exit 4
fi
echo "selected_physical_gpu=$gpu"
nohup env CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/train_epochs.py" \
  --old-root /data2/lyt/TLS_Detection_Starter \
  --deeptls-root "$ROOT" \
  --cache-dir "$CACHE_DIR" \
  --device cuda:0 \
  --input-size 512 \
  --epochs 10 \
  --sampling Natural \
  --seed 20261127 \
  --eval-score-threshold 0.05 \
  --report-prefix stage1_natural_epoch_baseline_s1024_i512 \
  > "$TRAIN_LOG" 2>&1 &
echo "natural_baseline_pid=$!"
