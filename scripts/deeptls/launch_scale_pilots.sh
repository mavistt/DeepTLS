#!/usr/bin/env bash
set -u

ROOT="/data2/lyt/TLS_Detection_Starter/DeepTLS"
PYTHON="/data2/lyt/TLS_Detection_Starter/.venv/bin/python"
REPORT_ROOT="$ROOT/reports/deeptls"

if [[ "$#" -ne 2 ]]; then
  echo "usage: $0 NATURAL_PID SCALE_PREP_PID" >&2
  exit 2
fi

for pid in "$1" "$2"; do
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
  done
done

run_scale() {
  local size="$1"
  local input="$2"
  local prefix="deeptls_rgb_tile_s${size}"
  local cache="$ROOT/data/cache/rgb_s${size}_v2"
  local log="$REPORT_ROOT/scale_${size}_i${input}_pilot.log"
  local summary="$REPORT_ROOT/stage2_scale_s${size}_i${input}_natural_pilot_summary.json"
  local expected actual gpu
  if [[ -f "$summary" ]]; then
    echo "summary_exists size=$size input=$input summary=$summary" | tee -a "$REPORT_ROOT/scale_pilots_launcher.log"
    return 0
  fi
  if [[ ! -f "$ROOT/data/manifests/deeptls/${prefix}_target_map.csv" ]]; then
    echo "missing target map for size=$size" | tee "$log"
    return 1
  fi
  expected="$("$PYTHON" -c 'import csv,sys; print(sum(1 for row in csv.DictReader(open(sys.argv[1],encoding="utf-8-sig",newline="")) if row.get("split_v2") in {"train","val"}))' "$ROOT/data/manifests/deeptls/${prefix}_manifest.csv")"
  actual="$(find "$cache" -maxdepth 1 -type f -name '*.png' | wc -l)"
  if [[ "$expected" -ne "$actual" ]]; then
    echo "cache incomplete size=$size expected=$expected actual=$actual" | tee "$log"
    return 1
  fi
  gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/, "", $1); gsub(/[[:space:]]/, "", $2); print $2, $1}' | sort -nr | awk 'NR == 1 {print $2}')"
  echo "size=$size input=$input cache=$actual gpu=$gpu" | tee "$log"
  env CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/train_epochs.py" \
    --old-root /data2/lyt/TLS_Detection_Starter \
    --deeptls-root "$ROOT" \
    --manifest-prefix "$prefix" \
    --cache-dir "$cache" \
    --device cuda:0 \
    --input-size "$input" \
    --epochs 2 \
    --sampling Natural \
    --seed 20261127 \
    --eval-score-threshold 0.05 \
    --report-prefix "stage2_scale_s${size}_i${input}_natural_pilot" \
    >> "$log" 2>&1
}

scale_ok=1
run_scale 2048 1024 || scale_ok=0
run_scale 4096 1024 || scale_ok=0

# The 4096 -> 2048 configuration is intentionally deferred to a bounded
# memory smoke; a full run is scheduled only after a GPU-memory gate passes.
if [[ "$scale_ok" -eq 1 \
  && -f "$REPORT_ROOT/stage2_scale_s2048_i1024_natural_pilot_summary.json" \
  && -f "$REPORT_ROOT/stage2_scale_s4096_i1024_natural_pilot_summary.json" ]]; then
  echo "scale_pilots_complete" >> "$REPORT_ROOT/scale_pilots_launcher.log"
else
  echo "scale_pilots_incomplete" >> "$REPORT_ROOT/scale_pilots_launcher.log"
  exit 1
fi
