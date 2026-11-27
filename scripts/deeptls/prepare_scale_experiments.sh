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
  "$PYTHON" "$ROOT/scripts/deeptls/build_rgb_cache.py" \
    --old-root /data2/lyt/TLS_Detection_Starter \
    --deeptls-root "$ROOT" \
    --manifest "$DATA_ROOT/${prefix}_manifest.csv" \
    --output-dir "$ROOT/data/cache/rgb_s${size}_v2" \
    --splits train val \
    --shard-index 0 \
    --shard-count 1 \
    > "$REPORT_ROOT/scale_${size}_cache.log" 2>&1
done
