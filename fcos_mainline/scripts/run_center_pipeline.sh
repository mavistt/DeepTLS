#!/usr/bin/env bash
set -u
cd /data2/lyt/TLS_Detection_Starter
RUN_DIR="outputs/runs/center_fcos_v1"
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/train_detector.py \
  --config config/config.yaml \
  --run-name center_fcos_v1 \
  --split-dir data/splits_v3 \
  --target-mode center \
  --center-box-cells 1.0 \
  --architecture feature_grid_fcos_standard \
  --nms-threshold 0.70 \
  --epochs 30 \
  > "$RUN_DIR/train_launcher.log" 2>&1
rc=$?
echo "TRAIN_EXIT:$rc" >> "$RUN_DIR/train_launcher.log"
if [ "$rc" -eq 0 ]; then
  CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. .venv/bin/python scripts/17_postrun_diagnose.py \
    --run-dir "$RUN_DIR" \
    --split-dir data/splits_v3 \
    --target-mode center \
    --center-box-cells 1.0 \
    --splits val,test \
    > "$RUN_DIR/postrun.log" 2>&1
  echo "POSTRUN_EXIT:$?" >> "$RUN_DIR/postrun.log"
fi

