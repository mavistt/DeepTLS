#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME=/data2/lyt/TLS_Detection_Starter/.cache/huggingface
export HF_HUB_CACHE=/data2/lyt/TLS_Detection_Starter/.cache/huggingface/hub
PYTHON="$PROJECT_ROOT/.venv/bin/python"
CFG="$PROJECT_ROOT/config/config.yaml"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"
readarray -t V < <("$PYTHON" - <<PY
from tlsdet.config import load_config,resolve_project_path
c=load_config('$CFG')
out=resolve_project_path(c,c['paths']['prepath_output_dir'])
print(resolve_project_path(c,c['paths']['prepath_dir']))
print(out)
print(out/'labeled_wsi_links')
print(c['prepath']['model'])
print(c['prepath']['batch_size'])
print(c['wsi']['slide_ext'])
PY
)
PREPATH_DIR="${V[0]}"; OUT_DIR="${V[1]}"; WSI_DIR="${V[2]}"; MODEL="${V[3]}"; BATCH_SIZE="${V[4]}"; SLIDE_EXT="${V[5]}"
COORD_DIR="$OUT_DIR/coords"
NUM_WORKERS="${NUM_WORKERS:-8}"
FEATURE_DIR="$OUT_DIR/features"
CSV_DIR="$OUT_DIR/csv"
mkdir -p "$CSV_DIR" "$FEATURE_DIR"
cd "$PREPATH_DIR"

"$PYTHON" scripts/extract_feature/generate_csv.py \
  --h5_dir "$COORD_DIR/patches" --num 1 --root "$CSV_DIR"

"$PYTHON" extract_features_fp_fast.py \
  --model "$MODEL" \
  --csv_path "$CSV_DIR/part_0.csv" \
  --data_coors_dir "$COORD_DIR" \
  --data_slide_dir "$WSI_DIR" \
  --feat_dir "$FEATURE_DIR" \
  --ignore_partial yes \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --datatype auto \
  --slide_ext "$SLIDE_EXT" \
  --save_storage yes

echo "Feature extraction finished. Check: $FEATURE_DIR/pt_files/$MODEL/*.pt"
