#!/usr/bin/env bash
set -u
cd /data2/lyt/TLS_Detection_Starter
RUN_DIR="outputs/runs/center_fcos_v1"
TRAIN_PID="${1:-}"
while [ -n "$TRAIN_PID" ] && kill -0 "$TRAIN_PID" 2>/dev/null; do
  sleep 60
done
if [ -f "$RUN_DIR/checkpoints/best.pt" ]; then
  CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. .venv/bin/python scripts/17_postrun_diagnose.py \
    --run-dir "$RUN_DIR" \
    --split-dir data/splits_v3 \
    --target-mode center \
    --center-box-cells 1.0 \
    --splits val,test \
    > "$RUN_DIR/postrun.log" 2>&1
  echo "POSTRUN_EXIT:$?" >> "$RUN_DIR/postrun.log"
fi

