#!/usr/bin/env bash
set -euo pipefail

ROOT="/data2/lyt/TLS_Detection_Starter/DeepTLS"
PYTHON="/data2/lyt/TLS_Detection_Starter/.venv/bin/python"
DATA_ROOT="$ROOT/data/manifests/deeptls"
REPORT_ROOT="$ROOT/reports/deeptls"

for size in 2048 4096; do
  prefix="deeptls_rgb_tile_s${size}"
  if [[ ! -f "$DATA_ROOT/${prefix}_manifest.csv" ]]; then
    "$PYTHON" "$ROOT/scripts/deeptls/build_rgb_tile_manifest.py" \
      --old-root /data2/lyt/TLS_Detection_Starter \
      --deeptls-root "$ROOT" \
      --tile-size-level0 "$size" \
      --output-prefix "$prefix" \
      --report-prefix "phase4_s${size}" \
      --sample-count 8 \
      > "$REPORT_ROOT/scale_${size}_manifest.log" 2>&1
  fi
  if [[ ! -f "$DATA_ROOT/${prefix}_target_map.csv" ]]; then
    "$PYTHON" "$ROOT/scripts/deeptls/audit_mask_targets.py" \
      --deeptls-root "$ROOT" \
      --input-prefix "$prefix" \
      --report-prefix "phase4_s${size}" \
      --sample-tiles 8 \
      > "$REPORT_ROOT/scale_${size}_target_audit.log" 2>&1
  fi
  mkdir -p "$ROOT/data/cache/rgb_s${size}_v2"
  shard_pids=()
  for shard in 0 1 2 3; do
    "$PYTHON" "$ROOT/scripts/deeptls/build_rgb_cache.py" \
      --old-root /data2/lyt/TLS_Detection_Starter \
      --deeptls-root "$ROOT" \
      --manifest "$DATA_ROOT/${prefix}_manifest.csv" \
      --output-dir "$ROOT/data/cache/rgb_s${size}_v2" \
      --splits train val \
      --shard-index "$shard" \
      --shard-count 4 \
      > "$REPORT_ROOT/scale_${size}_cache_shard${shard}.log" 2>&1 &
    shard_pids+=("$!")
  done
  status=0
  for pid in "${shard_pids[@]}"; do
    wait "$pid" || status=1
  done
  if [[ "$status" -ne 0 ]]; then
    echo "scale_${size}_cache_failed" >&2
    exit "$status"
  fi
done
