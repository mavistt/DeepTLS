#!/usr/bin/env bash
set -u
cd /data2/lyt/TLS_Detection_Starter

LOG_DIR=outputs/iterative_controller
RUN_DIR=outputs/runs/center_fcos_radius5_v1
mkdir -p "$LOG_DIR" "$RUN_DIR"
LOG="$LOG_DIR/wait_radius5.log"
echo "$(date '+%F %T') waiting for a GPU with >=18GB free and <=20% utilization" >> "$LOG"

while true; do
  selected=""
  while IFS=, read -r idx free util; do
    idx="${idx// /}"
    free="${free// /}"
    util="${util// /}"
    if [[ "$free" =~ ^[0-9]+$ ]] && (( free >= 18000 )) &&
       [[ "$util" =~ ^[0-9]+$ ]] && (( util <= 20 )); then
      selected="$idx"
      break
    fi
  done < <(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits)
  if [[ -n "$selected" ]]; then
    break
  fi
  echo "$(date '+%F %T') no safe GPU yet" >> "$LOG"
  sleep 60
done

echo "$(date '+%F %T') launching radius5 on GPU $selected" >> "$LOG"
CUDA_VISIBLE_DEVICES="$selected" PYTHONPATH=. .venv/bin/python scripts/train_detector.py \
  --config config/config.yaml \
  --run-name center_fcos_radius5_v1 \
  --run-dir "$RUN_DIR" \
  --split-dir data/splits_v3 \
  --target-mode center \
  --center-box-cells 5.0 \
  --architecture feature_grid_fcos_standard \
  --nms-threshold 0.85 \
  --eval-score-threshold 0.35 \
  --oversample-dense-factor 2.0 \
  --epochs 30 > "$RUN_DIR/train.log" 2>&1 &
PID=$!
echo "$(date '+%F %T') train_pid=$PID gpu=$selected" >> "$LOG"
bash scripts/watch_run.sh "$RUN_DIR" "$PID" "$selected" data/splits_v3 center 5.0 > "$RUN_DIR/watcher.log" 2>&1 &
WATCHER=$!
echo "$(date '+%F %T') watcher_pid=$WATCHER" >> "$LOG"
wait "$PID"
echo "$(date '+%F %T') training_exit=$?" >> "$LOG"
