#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME=/data2/lyt/TLS_Detection_Starter/.cache/huggingface
export HF_HUB_CACHE=/data2/lyt/TLS_Detection_Starter/.cache/huggingface/hub
V="$PROJECT_ROOT/.venv/bin/python"
PREPATH_DIR="$PROJECT_ROOT/third_party/PrePATH"
OUT_DIR="${OUT_DIR:-$PROJECT_ROOT/outputs/prepath/full}"
COORD_DIR="$OUT_DIR/coords"
FEATURE_DIR="$OUT_DIR/features"
WSI_DIR="${WSI_DIR:-$OUT_DIR/labeled_wsi_links}"
CSV_DIR="$OUT_DIR/csv_multigpu"
LOG_DIR="${LOG_DIR:-$PROJECT_ROOT/logs/features_multigpu}"
MODEL="h-optimus-1"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SLIDE_EXT=".mdsx;.dyqx;.sdpc;.svs"
GPU_LIST="${GPU_LIST:-5,6}"

IFS=',' read -r -a GPUS <<< "$GPU_LIST"
if (( ${#GPUS[@]} == 0 )); then
    echo "GPU_LIST is empty" >&2
    exit 2
fi

mkdir -p "$CSV_DIR" "$LOG_DIR"

"$V" - "$COORD_DIR/patches" "$CSV_DIR" "${#GPUS[@]}" <<'PY'
import csv
import sys
from pathlib import Path

patch_dir = Path(sys.argv[1])
csv_dir = Path(sys.argv[2])
shard_count = int(sys.argv[3])
files = sorted(patch_dir.glob('*.h5'))
if not files:
    raise SystemExit(f'No coordinate files found in {patch_dir}')

shards = [[] for _ in range(shard_count)]
loads = [0] * shard_count
for path in sorted(files, key=lambda p: p.stat().st_size, reverse=True):
    idx = min(range(shard_count), key=lambda i: loads[i])
    shards[idx].append(path)
    loads[idx] += path.stat().st_size

for idx, paths in enumerate(shards):
    out = csv_dir / f'multigpu_{idx}.csv'
    with out.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['case_id', 'slide_id'])
        for path in sorted(paths):
            slide_id = path.stem
            writer.writerow([slide_id, slide_id])
    print(f'shard={idx} slides={len(paths)} bytes={loads[idx]} csv={out}')
PY

PIDS=()
ACTIVE=0
for idx in "${!GPUS[@]}"; do
    csv_path="$CSV_DIR/multigpu_${idx}.csv"
    slide_count=$(tail -n +2 "$csv_path" | wc -l)
    if (( slide_count == 0 )); then
        continue
    fi
    gpu="${GPUS[$idx]}"
    log_path="$LOG_DIR/features_gpu${gpu}.log"
    pid_path="$LOG_DIR/features_gpu${gpu}.pid"
    echo "Launching GPU $gpu with $slide_count WSI; log=$log_path"
    CUDA_VISIBLE_DEVICES="$gpu" nohup "$V" "$PREPATH_DIR/extract_features_fp_fast.py" \
        --model "$MODEL" \
        --csv_path "$csv_path" \
        --data_coors_dir "$COORD_DIR" \
        --data_slide_dir "$WSI_DIR" \
        --feat_dir "$FEATURE_DIR" \
        --ignore_partial yes \
        --batch_size "$BATCH_SIZE" \
        --num_workers "$NUM_WORKERS" \
        --datatype auto \
        --slide_ext "$SLIDE_EXT" \
        --save_storage yes > "$log_path" 2>&1 &
    pid=$!
    echo "$pid" > "$pid_path"
    PIDS+=("$pid")
    ACTIVE=$((ACTIVE + 1))
done

if (( ACTIVE == 0 )); then
    echo "No WSI shards were launched" >&2
    exit 2
fi

status=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        status=1
    fi
done

if (( status == 0 )); then
    while find "$FEATURE_DIR/pt_files/$MODEL" -maxdepth 1 -name '*.partial' -print -quit | grep -q .; do
        sleep 2
    done
fi

"$V" - "$CSV_DIR" "$FEATURE_DIR/pt_files/$MODEL" "$FEATURE_DIR/h5_files/$MODEL" "$LOG_DIR/summary.json" <<'PY'
import csv
import json
import sys
from pathlib import Path

csv_dir, pt_dir, h5_dir, summary_path = map(Path, sys.argv[1:])
expected = set()
for csv_path in sorted(csv_dir.glob('multigpu_*.csv')):
    with csv_path.open(newline='') as handle:
        for row in csv.DictReader(handle):
            expected.add(row['slide_id'])
missing_pt = sorted(slide for slide in expected if not (pt_dir / f'{slide}.pt').exists())
missing_h5 = sorted(slide for slide in expected if not (h5_dir / f'{slide}.h5').exists())
summary = {
    'expected_wsi': len(expected),
    'feature_pt': len(expected) - len(missing_pt),
    'feature_h5': len(expected) - len(missing_h5),
    'missing_pt': missing_pt,
    'missing_h5': missing_h5,
}
summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
if missing_pt or missing_h5:
    raise SystemExit(1)
PY
if (( status != 0 )); then
    echo "One or more GPU workers failed; inspect logs in $LOG_DIR/features_gpu*.log" >&2
    exit "$status"
fi
echo "Multi-GPU feature extraction finished"
