#!/usr/bin/env bash
set -euo pipefail

P=/data2/lyt/TLS_Detection_Starter
V="$P/.venv/bin/python"
PREPATH="$P/third_party/PrePATH"
BASE="$P/outputs/prepath/smoke_2wsi"
LINKS="$BASE/links"
COORDS="$BASE/coords"
CSV_DIR="$BASE/prepath_csv"
FEATURES="$BASE/features"

export PYTHONPATH="$P/src:${PYTHONPATH:-}"
export HF_HOME="$P/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"

mkdir -p "$BASE" "$LINKS" "$COORDS" "$CSV_DIR" "$FEATURES"

"$V" - <<'PY'
import csv
import os
from pathlib import Path

project = Path('/data2/lyt/TLS_Detection_Starter')
source_dir = project / 'outputs/prepath/full/labeled_wsi_links'
link_dir = project / 'outputs/prepath/smoke_2wsi/links'
manifest = project / 'outputs/prepath/full/wsi_annotation_manifest.csv'
selected_ids = {'1', '1700383-15-16'}

with manifest.open(encoding='utf-8-sig', newline='') as handle:
    rows = list(csv.DictReader(handle))
selected = [row for row in rows if row['slide_id'] in selected_ids]
if {row['slide_id'] for row in selected} != selected_ids:
    raise SystemExit('Smoke-test slide IDs were not found in the manifest')
if len(selected) != 2:
    raise SystemExit(f'Expected 2 smoke-test rows, found {len(selected)}')

for path in link_dir.iterdir():
    if path.is_symlink():
        path.unlink()
    else:
        raise SystemExit(f'Refusing to remove non-symlink smoke-test path: {path}')

for row in selected:
    source = source_dir / row['link_name']
    destination = link_dir / row['link_name']
    if not source.is_symlink():
        raise SystemExit(f'Expected matched source symlink: {source}')
    os.symlink(source.resolve(), destination)
    print(f"selected {row['slide_id']} -> {source.resolve()}")
PY

cd "$PREPATH"

"$V" create_patches_fp.py \
  --source "$LINKS" \
  --save_dir "$COORDS" \
  --preset tcga.csv \
  --patch_level 0 \
  --wsi_format 'mdsx;dyqx' \
  --seg --patch --stitch

"$V" scripts/extract_feature/generate_csv.py \
  --h5_dir "$COORDS/patches" \
  --num 1 \
  --root "$CSV_DIR"

"$V" extract_features_fp_fast.py \
  --model h-optimus-1 \
  --csv_path "$CSV_DIR/part_0.csv" \
  --data_coors_dir "$COORDS" \
  --data_slide_dir "$LINKS" \
  --feat_dir "$FEATURES" \
  --ignore_partial yes \
  --batch_size 32 \
  --datatype auto \
  --slide_ext '.mdsx;.dyqx' \
  --save_storage yes

sleep 10

"$V" - <<'PY'
import json
from pathlib import Path
import h5py
import torch

project = Path('/data2/lyt/TLS_Detection_Starter')
base = project / 'outputs/prepath/smoke_2wsi'
coord_dir = base / 'coords/patches'
feature_dir = base / 'features/pt_files/h-optimus-1'
storage_dir = base / 'features/h5_files/h-optimus-1'
summary = []
for slide_id in ('1', '1700383-15-16'):
    coord_path = coord_dir / f'{slide_id}.h5'
    feature_path = feature_dir / f'{slide_id}.pt'
    storage_path = storage_dir / f'{slide_id}.h5'
    if not coord_path.exists() or not feature_path.exists():
        raise SystemExit(f'Missing smoke-test output for {slide_id}')
    with h5py.File(coord_path, 'r') as handle:
        coords = handle['coords'][:]
    payload = torch.load(feature_path, map_location='cpu', weights_only=True)
    features = payload if isinstance(payload, torch.Tensor) else payload.get('features', payload.get('feature'))
    if features is None or features.ndim != 2:
        raise SystemExit(f'Unexpected feature payload for {slide_id}: {type(payload)}')
    if len(coords) != len(features):
        raise SystemExit(f'Feature/coordinate mismatch for {slide_id}: {len(features)} vs {len(coords)}')
    if not torch.isfinite(features).all():
        raise SystemExit(f'Non-finite features for {slide_id}')
    summary.append({
        'slide_id': slide_id,
        'coord_shape': list(coords.shape),
        'feature_shape': list(features.shape),
        'feature_dtype': str(features.dtype),
        'storage_h5_exists': storage_path.exists(),
    })

out = base / 'smoke_summary.json'
out.write_text(json.dumps({'slides': summary}, indent=2), encoding='utf-8')
print(json.dumps({'slides': summary}, indent=2))
PY

echo "SMOKE_TEST_OK"
