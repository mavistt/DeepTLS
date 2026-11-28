#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
STAGE="all"
GPU_LIST="${GPU_LIST:-5,6}"
NUM_WORKERS="${NUM_WORKERS:-4}"
STITCH="${STITCH:-0}"
LOG_DIR="${LOG_DIR:-$PROJECT_ROOT/logs/pipeline_$(date +%Y%m%d_%H%M%S)}"

usage() {
    cat <<'USAGE'
Usage: bash scripts/run_prepath_pipeline.sh [options]

Options:
  --stage coords|features|all   Stage to run (default: all)
  --gpus 1,2,3                  Physical GPU IDs for feature extraction
  --workers N                   DataLoader workers per GPU (default: 4)
  --stitch                      Generate stitch QC images during coordinates
  --no-stitch                   Skip stitch QC images (default)
  --log-dir PATH                Directory for pipeline and worker logs
  -h, --help                    Show this help

The full run uses config/config.yaml and writes under outputs/prepath/full/.
The feature stage assigns each WSI to exactly one GPU worker.
USAGE
}

while (( $# > 0 )); do
    case "$1" in
        --stage) STAGE="$2"; shift 2 ;;
        --gpus) GPU_LIST="$2"; shift 2 ;;
        --workers) NUM_WORKERS="$2"; shift 2 ;;
        --stitch) STITCH=1; shift ;;
        --no-stitch) STITCH=0; shift ;;
        --log-dir) LOG_DIR="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$STAGE" in
    coords|features|all) ;;
    *) echo "Invalid --stage: $STAGE" >&2; exit 2 ;;
esac

mkdir -p "$LOG_DIR"
{
    echo "stage=$STAGE"
    echo "gpus=$GPU_LIST"
    echo "num_workers=$NUM_WORKERS"
    echo "stitch=$STITCH"
    echo "started=$(date --iso-8601=seconds)"
} > "$LOG_DIR/run_config.txt"

run_coords() {
    echo "[pipeline] coordinate extraction started"
    STITCH="$STITCH" bash "$PROJECT_ROOT/scripts/02_preprocess_coords.sh" \
        2>&1 | tee "$LOG_DIR/coords.log"
    echo "[pipeline] coordinate extraction finished"
}

run_features() {
    echo "[pipeline] multi-GPU feature extraction started: GPUs=$GPU_LIST workers_per_gpu=$NUM_WORKERS"
    GPU_LIST="$GPU_LIST" NUM_WORKERS="$NUM_WORKERS" LOG_DIR="$LOG_DIR/features" \
        bash "$PROJECT_ROOT/scripts/03_preprocess_features_multigpu.sh" \
        2>&1 | tee "$LOG_DIR/features.log"
    "$PYTHON" "$PROJECT_ROOT/scripts/04_validate_prepath_outputs.py" --split train \
        2>&1 | tee "$LOG_DIR/validate_train.log"
    echo "[pipeline] multi-GPU feature extraction finished"
}

case "$STAGE" in
    coords) run_coords ;;
    features) run_features ;;
    all) run_coords; run_features ;;
esac

printf 'finished=%s\n' "$(date --iso-8601=seconds)" >> "$LOG_DIR/run_config.txt"
echo "[pipeline] complete; logs: $LOG_DIR"
