#!/usr/bin/env bash
set -u

ROOT="/data2/lyt/TLS_Detection_Starter/DeepTLS"
OLD_ROOT="/data2/lyt/TLS_Detection_Starter"
PYTHON="$OLD_ROOT/.venv/bin/python"
REPORT_ROOT="$ROOT/reports/deeptls"
MANIFEST="deeptls_rgb_tile_complete_s1024_v2"
CACHE="$ROOT/data/cache/rgb_s1024_v2"
SEEDS=(20261127 20261128 20261129)
CANDIDATES=(wsi_balanced size_aware)

candidate_sampling() {
  case "$1" in
    wsi_balanced) echo "WSI-balanced" ;;
    size_aware) echo "Size-aware" ;;
    *) return 1 ;;
  esac
}

adaptive_target_for_seed() {
  local candidate="$1"
  local seed="$2"
  "$PYTHON" "$ROOT/scripts/deeptls/decide_adaptive_extension.py" \
    --log "$REPORT_ROOT/stage7_stability_${candidate}_seed${seed}.log"
}

extend_candidate_to_budget() {
  local candidate="$1"
  local target="$2"
  local sampling
  sampling="$(candidate_sampling "$candidate")"
  local next_index=0
  while [[ "$next_index" -lt "${#SEEDS[@]}" ]]; do
    wait_for_gpus
    mapfile -t GPU_LIST < <(free_gpus)
    local pids=()
    local batch_size="${#GPU_LIST[@]}"
    [[ "$batch_size" -gt 3 ]] && batch_size=3
    for ((offset=0; offset<batch_size && next_index+offset<${#SEEDS[@]}; offset++)); do
      local index=$((next_index + offset))
      local seed="${SEEDS[$index]}"
      local prefix="stage7_stability_${candidate}_seed${seed}"
      local latest="$REPORT_ROOT/stage1_checkpoints/${prefix}_latest.pt"
      local log="$REPORT_ROOT/${prefix}.log"
      local decision
      decision="$(adaptive_target_for_seed "$candidate" "$seed")"
      local current
      current="$($PYTHON -c 'import json,sys; print(json.loads(sys.argv[1])["current_epoch"])' "$decision")"
      if [[ "$current" -ge "$target" ]]; then
        continue
      fi
      local gpu="${GPU_LIST[$offset]}"
      echo "adaptive_extend candidate=$candidate seed=$seed from=$current to=$target gpu=$gpu" | tee -a "$log"
      CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/train_epochs.py" \
        --old-root "$OLD_ROOT" --deeptls-root "$ROOT" --manifest-prefix "$MANIFEST" \
        --cache-dir "$CACHE" --device cuda:0 --input-size 512 --epochs "$target" \
        --sampling "$sampling" --augmentation none --seed "$seed" --eval-score-threshold 0.05 \
        --report-prefix "$prefix" --resume "$latest" >> "$log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || true; done
    next_index=$((next_index + batch_size))
  done
}

adapt_candidate_budget() {
  local candidate="$1"
  local target=10
  for seed in "${SEEDS[@]}"; do
    local decision
    decision="$(adaptive_target_for_seed "$candidate" "$seed")"
    local desired
    desired="$($PYTHON -c 'import json,sys; print(json.loads(sys.argv[1])["target_epoch"])' "$decision")"
    [[ "$desired" -gt "$target" ]] && target="$desired"
  done
  if [[ "$target" -gt 10 ]]; then
    extend_candidate_to_budget "$candidate" "$target"
  fi
  if [[ "$target" -eq 15 ]]; then
    local extend_to20=0
    for seed in "${SEEDS[@]}"; do
      local decision
      decision="$(adaptive_target_for_seed "$candidate" "$seed")"
      local desired
      desired="$($PYTHON -c 'import json,sys; print(json.loads(sys.argv[1])["target_epoch"])' "$decision")"
      [[ "$desired" -ge 20 ]] && extend_to20=1
    done
    if [[ "$extend_to20" -eq 1 ]]; then
      target=20
      extend_candidate_to_budget "$candidate" "$target"
    fi
  fi
  "$PYTHON" -c 'import json,sys; p,c,t=sys.argv[1:]; json.dump({"candidate":c,"uniform_epoch_budget":int(t),"decision_basis":"Validation tile Recall/Mask Recall/F1/AP50; cap 20","test_used":False},open(p,"w",encoding="utf-8"),ensure_ascii=False,indent=2); open(p,"a",encoding="utf-8").write("\\n")' \
    "$REPORT_ROOT/adaptive_budget_${candidate}.json" "$candidate" "$target"
}

free_gpus() {
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | awk -F, '{gsub(/[[:space:]]/, "", $1); gsub(/[[:space:]]/, "", $2); if ($2 >= 8000) print $2, $1}' \
    | sort -nr | awk '{print $2}' | head -n 3
}

wait_for_gpus() {
  while true; do
    mapfile -t GPU_LIST < <(free_gpus)
    if [[ "${#GPU_LIST[@]}" -ge 1 ]]; then return 0; fi
    echo "waiting_for_gpu available=${#GPU_LIST[@]}" >> "$REPORT_ROOT/candidate_stability_launcher.log"
    sleep 60
  done
}

run_candidate_training() {
  local candidate="$1"
  local sampling
  sampling="$(candidate_sampling "$candidate")"
  local next_index=0
  local failed=0
  while [[ "$next_index" -lt "${#SEEDS[@]}" ]]; do
    wait_for_gpus
    mapfile -t GPU_LIST < <(free_gpus)
    local pids=()
    local batch_size="${#GPU_LIST[@]}"
    [[ "$batch_size" -gt 3 ]] && batch_size=3
    for ((offset=0; offset<batch_size && next_index+offset<${#SEEDS[@]}; offset++)); do
      local index=$((next_index + offset))
      local seed="${SEEDS[$index]}"
      local prefix="stage7_stability_${candidate}_seed${seed}"
      local summary="$REPORT_ROOT/${prefix}_summary.json"
      local checkpoint="$REPORT_ROOT/stage1_checkpoints/${prefix}_best.pt"
      if [[ -s "$summary" && -s "$checkpoint" ]]; then
        echo "reuse_training candidate=$candidate seed=$seed" >> "$REPORT_ROOT/candidate_stability_launcher.log"
        continue
      fi
      local gpu="${GPU_LIST[$offset]}"
      local log="$REPORT_ROOT/${prefix}.log"
      echo "start_training candidate=$candidate sampling=$sampling seed=$seed gpu=$gpu" | tee "$log"
      local resume_args=()
      if [[ -s "$REPORT_ROOT/stage1_checkpoints/${prefix}_latest.pt" && ! -s "$summary" ]]; then
        resume_args+=(--resume "$REPORT_ROOT/stage1_checkpoints/${prefix}_latest.pt")
      fi
      CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/train_epochs.py" \
        --old-root "$OLD_ROOT" --deeptls-root "$ROOT" --manifest-prefix "$MANIFEST" \
        --cache-dir "$CACHE" --device cuda:0 --input-size 512 --epochs 10 \
        --sampling "$sampling" --augmentation none --seed "$seed" --eval-score-threshold 0.05 \
        --report-prefix "$prefix" "${resume_args[@]}" >> "$log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do
      wait "$pid" || failed=1
    done
    next_index=$((next_index + batch_size))
  done
  echo "training_batch_complete candidate=$candidate failed=$failed" >> "$REPORT_ROOT/candidate_stability_launcher.log"
  adapt_candidate_budget "$candidate"
  return "$failed"
}

run_candidate_evaluations() {
  local candidate="$1"
  local sampling
  sampling="$(candidate_sampling "$candidate")"
  local candidate_dir="$REPORT_ROOT/stability/$candidate"
  mkdir -p "$candidate_dir"
  wait_for_gpus
  mapfile -t GPU_LIST < <(free_gpus)
  for index in 0 1 2; do
    local seed="${SEEDS[$index]}"
    local prefix="stage7_stability_${candidate}_seed${seed}"
    local checkpoint="$REPORT_ROOT/stage1_checkpoints/${prefix}_best.pt"
    local seed_dir="$candidate_dir/seed${seed}"
    mkdir -p "$seed_dir"
    if [[ ! -s "$checkpoint" ]]; then
      echo "missing_checkpoint candidate=$candidate seed=$seed" >> "$REPORT_ROOT/candidate_stability_launcher.log"
      continue
    fi
    local gpu="${GPU_LIST[$((index % ${#GPU_LIST[@]}))]}"
    if [[ ! -s "$seed_dir/val_tile_evaluation.json" ]]; then
      CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/evaluate_checkpoint_split.py" \
        --old-root "$OLD_ROOT" --deeptls-root "$ROOT" --manifest-prefix "$MANIFEST" \
        --cache-dir "$CACHE" --split val --checkpoint "$checkpoint" --device cuda:0 \
        --score-threshold 0.05 --output "$seed_dir/val_tile_evaluation.json" \
        > "$seed_dir/val_tile_evaluation.log" 2>&1 || true
    fi
  done

  wait_for_gpus
  mapfile -t GPU_LIST < <(free_gpus)
  IFS=,
  local gpu_csv="${GPU_LIST[*]}"
  for seed in "${SEEDS[@]}"; do
    local prefix="stage7_stability_${candidate}_seed${seed}"
    local checkpoint="$REPORT_ROOT/stage1_checkpoints/${prefix}_best.pt"
    local seed_dir="$candidate_dir/seed${seed}"
    [[ -s "$checkpoint" ]] || continue
    if [[ ! -s "$seed_dir/val_froc.csv" ]]; then
      "$PYTHON" "$ROOT/scripts/deeptls/run_wsi_grid_split.py" \
        --old-root "$OLD_ROOT" --deeptls-root "$ROOT" --split val --checkpoint "$checkpoint" \
        --output-dir "$seed_dir/val_wsi_grid_predictions" --gpus "$gpu_csv" \
        --tile-size 1024 --stride 768 --score-threshold 0.01 \
        > "$seed_dir/val_wsi_grid_launcher.log" 2>&1 || true
      "$PYTHON" "$ROOT/scripts/deeptls/evaluate_wsi_grid_results.py" \
        --deeptls-root "$ROOT" --prediction-dir "$seed_dir/val_wsi_grid_predictions" \
        --output "$seed_dir/val_wsi_evaluation.csv" \
        > "$seed_dir/val_wsi_evaluation.log" 2>&1 || true
      "$PYTHON" "$ROOT/scripts/deeptls/compute_wsi_froc.py" \
        --deeptls-root "$ROOT" --prediction-dir "$seed_dir/val_wsi_grid_predictions" \
        --output "$seed_dir/val_froc.csv" \
        > "$seed_dir/val_froc.log" 2>&1 || true
    fi
  done
  "$PYTHON" "$ROOT/scripts/deeptls/compile_candidate_stability.py" \
    --deeptls-root "$ROOT" --candidate "$candidate" --sampling "$sampling" \
    --output "$REPORT_ROOT/stage7_candidate_stability_${candidate}_summary.json" \
    >> "$REPORT_ROOT/candidate_stability_launcher.log" 2>&1 || true
}

echo "candidate_stability_pipeline_start" >> "$REPORT_ROOT/candidate_stability_launcher.log"
for candidate in "${CANDIDATES[@]}"; do
  run_candidate_training "$candidate" || true
  run_candidate_evaluations "$candidate"
done

"$PYTHON" "$ROOT/scripts/deeptls/select_stability_candidate.py" \
  --deeptls-root "$ROOT" --output "$REPORT_ROOT/stage7_candidate_stability_selection.json" \
  >> "$REPORT_ROOT/candidate_stability_launcher.log" 2>&1

selected_candidate="$($PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1],encoding="utf-8"))["selected_candidate"])' "$REPORT_ROOT/stage7_candidate_stability_selection.json")"
selected_sampling="$($PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1],encoding="utf-8"))["selected_sampling"])' "$REPORT_ROOT/stage7_candidate_stability_selection.json")"
selected_threshold="$($PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1],encoding="utf-8"))["threshold_for_final"])' "$REPORT_ROOT/stage7_candidate_stability_selection.json")"
selected_epochs="$($PYTHON -c 'import json,sys; p=sys.argv[1]; print(json.load(open(p,encoding="utf-8")).get("uniform_epoch_budget",10))' "$REPORT_ROOT/adaptive_budget_${selected_candidate}.json" 2>/dev/null || echo 10)"

trainval_manifest="${MANIFEST}_trainval"
if [[ ! -s "$ROOT/data/manifests/deeptls/${trainval_manifest}_manifest.csv" ]]; then
  "$PYTHON" "$ROOT/scripts/deeptls/build_trainval_manifest.py" --deeptls-root "$ROOT" \
    --source-prefix "$MANIFEST" --output-prefix "$trainval_manifest"
fi

final_prefix="stage8_final_trainval_${selected_candidate}"
final_summary="$REPORT_ROOT/${final_prefix}_summary.json"
final_checkpoint="$REPORT_ROOT/stage1_checkpoints/${final_prefix}_latest.pt"
if [[ ! -s "$final_summary" || ! -s "$final_checkpoint" ]]; then
  wait_for_gpus
  gpu="${GPU_LIST[0]}"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/train_epochs.py" \
    --old-root "$OLD_ROOT" --deeptls-root "$ROOT" --manifest-prefix "$trainval_manifest" \
    --cache-dir "$CACHE" --device cuda:0 --input-size 512 --epochs "$selected_epochs" \
    --sampling "$selected_sampling" --augmentation none --seed 20261127 --eval-split none \
    --report-prefix "$final_prefix" > "$REPORT_ROOT/${final_prefix}.log" 2>&1
fi

test_cache="$ROOT/data/cache/rgb_s1024_test_final"
if [[ ! -d "$test_cache" || -z "$(find "$test_cache" -maxdepth 1 -type f -name '*.png' -print -quit 2>/dev/null)" ]]; then
  "$PYTHON" "$ROOT/scripts/deeptls/build_rgb_cache.py" --old-root "$OLD_ROOT" --deeptls-root "$ROOT" \
    --manifest "$ROOT/data/manifests/deeptls/${MANIFEST}_manifest.csv" --output-dir "$test_cache" --splits test \
    > "$REPORT_ROOT/final_test_cache.log" 2>&1
fi

if [[ ! -s "$REPORT_ROOT/final_test_evaluation.json" ]]; then
  CUDA_VISIBLE_DEVICES="$(free_gpus | head -n 1)" "$PYTHON" "$ROOT/scripts/deeptls/evaluate_checkpoint_split.py" \
    --old-root "$OLD_ROOT" --deeptls-root "$ROOT" --manifest-prefix "$MANIFEST" --cache-dir "$test_cache" \
    --split test --checkpoint "$final_checkpoint" --device cuda:0 --score-threshold "$selected_threshold" \
    --output "$REPORT_ROOT/final_test_evaluation.json" > "$REPORT_ROOT/final_test_evaluation.log" 2>&1
fi

final_prediction_dir="$REPORT_ROOT/final_wsi_grid_predictions"
if [[ ! -s "$final_prediction_dir/run_manifest.json" ]]; then
  wait_for_gpus
  mapfile -t GPU_LIST < <(free_gpus)
  IFS=,
  gpu_csv="${GPU_LIST[*]}"
  "$PYTHON" "$ROOT/scripts/deeptls/run_wsi_grid_split.py" --old-root "$OLD_ROOT" --deeptls-root "$ROOT" \
    --split test --checkpoint "$final_checkpoint" --output-dir "$final_prediction_dir" --gpus "$gpu_csv" \
    --tile-size 1024 --stride 768 --score-threshold "$selected_threshold" \
    > "$REPORT_ROOT/final_wsi_grid_launcher.log" 2>&1 || true
fi
"$PYTHON" "$ROOT/scripts/deeptls/evaluate_wsi_grid_results.py" --deeptls-root "$ROOT" \
  --prediction-dir "$final_prediction_dir" --output "$REPORT_ROOT/final_wsi_level_evaluation.csv" \
  > "$REPORT_ROOT/final_wsi_level_evaluation.log" 2>&1 || true
"$PYTHON" "$ROOT/scripts/deeptls/compute_wsi_froc.py" --deeptls-root "$ROOT" \
  --prediction-dir "$final_prediction_dir" --output "$REPORT_ROOT/final_froc_results.csv" \
  > "$REPORT_ROOT/final_froc.log" 2>&1 || true
"$PYTHON" "$ROOT/scripts/deeptls/write_final_deeptls_reports.py" --deeptls-root "$ROOT" \
  > "$REPORT_ROOT/final_reports.log" 2>&1
echo "candidate_stability_and_final_pipeline_complete" > "$REPORT_ROOT/candidate_stability_and_final_pipeline_complete.flag"
