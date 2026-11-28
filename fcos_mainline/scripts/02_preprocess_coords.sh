#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
CFG="$PROJECT_ROOT/config/config.yaml"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

# This creates a manifest and a link directory containing only unambiguous,
# annotated human WSIs. Raw NAS files are never copied or modified.
"$PYTHON" "$PROJECT_ROOT/scripts/01_link_labeled_wsi.py" --config "$CFG"

readarray -t V < <("$PYTHON" - <<PY
from tlsdet.config import load_config, resolve_project_path
c = load_config('$CFG')
print(resolve_project_path(c, c['paths']['prepath_dir']))
print(resolve_project_path(c, c['paths']['prepath_output_dir']))
print(resolve_project_path(c, c['paths']['prepath_output_dir']) / 'labeled_wsi_links')
raw = c['wsi']['slide_ext']
exts = raw.split(';') if isinstance(raw, str) else raw
print(';'.join(str(ext).strip().lstrip('.') for ext in exts))
print(c['wsi']['patch_level'])
PY
)
PREPATH_DIR="${V[0]}"; OUT_DIR="${V[1]}"; LINK_DIR="${V[2]}"; WSI_FORMAT="${V[3]}"; PATCH_LEVEL="${V[4]}"
COORD_DIR="$OUT_DIR/coords"
STITCH="${STITCH:-0}"
STITCH_ARGS=()
if [[ "$STITCH" == "1" ]]; then
  STITCH_ARGS+=(--stitch)
fi
mkdir -p "$OUT_DIR" "$COORD_DIR"
cd "$PREPATH_DIR"

# PrePATH supports semicolon-delimited formats. It sees only the matched links.
"$PYTHON" create_patches_fp.py \
  --source "$LINK_DIR" \
  --save_dir "$COORD_DIR" \
  --preset tcga.csv \
  --patch_level "$PATCH_LEVEL" \
  --wsi_format "$WSI_FORMAT" \
  --seg --patch "${STITCH_ARGS[@]}"

echo "Coordinate extraction finished. Check: $COORD_DIR/patches/*.h5"

"$PYTHON" - "$LINK_DIR" "$COORD_DIR" "$COORD_DIR/coords_summary.json" <<'PY'
import csv
import json
import sys
from pathlib import Path

link_dir, coord_dir, summary_path = map(Path, sys.argv[1:])
links = sorted(p for p in link_dir.iterdir() if p.is_symlink())
expected = [p.stem for p in links]
coord_files = {p.stem for p in (coord_dir / 'patches').glob('*.h5')}
missing = sorted(set(expected) - coord_files)
status_counts = {}
process_list = coord_dir / 'process_list_autogen.csv'
if process_list.exists():
    with process_list.open(newline='') as handle:
        for row in csv.DictReader(handle):
            status = row.get('status', '')
            status_counts[status] = status_counts.get(status, 0) + 1
summary = {
    'expected_wsi': len(expected),
    'coordinate_h5': len(coord_files & set(expected)),
    'missing_coordinate_h5': missing,
    'status_counts': status_counts,
    'stitch_enabled': bool((coord_dir / 'stitches').exists() and any((coord_dir / 'stitches').glob('*.jpg'))),
}
summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
if missing:
    raise SystemExit(1)
PY
