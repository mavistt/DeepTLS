#!/usr/bin/env bash
set -u
cd /data2/lyt/TLS_Detection_Starter
RUN_DIR="${1:?run directory required}"
TRAIN_PID="${2:?training pid required}"
GPU="${3:-3}"
SPLIT_DIR="${4:-data/splits_v3}"
TARGET_MODE="${5:-center}"
CENTER_BOX_CELLS="${6:-3.0}"
LOG="${RUN_DIR}/postrun.log"
while kill -0 "$TRAIN_PID" 2>/dev/null; do
  sleep 60
done
if [ -f "$RUN_DIR/checkpoints/best.pt" ]; then
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. .venv/bin/python scripts/17_postrun_diagnose.py \
    --run-dir "$RUN_DIR" --split-dir "$SPLIT_DIR" --target-mode "$TARGET_MODE" \
    --center-box-cells "$CENTER_BOX_CELLS" --splits val,test > "$LOG" 2>&1
  POSTRUN_STATUS="$?"
  if [ "$POSTRUN_STATUS" -eq 0 ] && [ -f scripts/18_generate_diagnostic_overlays.py ]; then
    PYTHONPATH=. .venv/bin/python scripts/18_generate_diagnostic_overlays.py \
      --run-dir "$RUN_DIR" --split test --top-k 12 >> "$LOG" 2>&1
  fi
  echo "POSTRUN_EXIT:$POSTRUN_STATUS" >> "$LOG"
else
  echo "POSTRUN_SKIPPED:no_checkpoint" > "$LOG"
fi
