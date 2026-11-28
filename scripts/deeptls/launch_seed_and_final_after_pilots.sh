#!/usr/bin/env bash
set -u

ROOT="/data2/lyt/TLS_Detection_Starter/DeepTLS"
PYTHON="/data2/lyt/TLS_Detection_Starter/.venv/bin/python"
REPORT_ROOT="$ROOT/reports/deeptls"
SKIP_MULTI_SEED="${DEEPLTLS_SKIP_MULTI_SEED:-1}"

echo "waiting_for_natural_summary"
while [[ ! -s "$REPORT_ROOT/stage1_natural_epoch_baseline_s1024_i512_summary.json" ]]; do sleep 60; done
echo "waiting_for_scale_pilots"
while ! grep -q "scale_pilots_complete" "$REPORT_ROOT/scale_pilots_launcher.log" 2>/dev/null \
  || [[ ! -s "$REPORT_ROOT/stage2_scale_s2048_i1024_natural_pilot_summary.json" ]] \
  || [[ ! -s "$REPORT_ROOT/stage2_scale_s4096_i1024_natural_pilot_summary.json" ]]; do
  sleep 60
done
echo "waiting_for_sampling_augmentation_pilots"
while ! grep -q "sampling_and_augmentation_pilots_complete" "$REPORT_ROOT/sampling_aug_launcher.log" 2>/dev/null || [[ ! -s "$REPORT_ROOT/stage3_sampling_hard_example_s1024_i512_pilot_summary.json" ]]; do sleep 60; done

"$PYTHON" "$ROOT/scripts/deeptls/select_pilot_configuration.py" --deeptls-root "$ROOT"
selection="$REPORT_ROOT/pilot_configuration_selection.json"
status="$($PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1],encoding="utf-8")).get("status",""))' "$selection")"
if [[ "$status" != "PILOT_SELECTION_ONLY" ]]; then
  echo "pilot_selection_failed status=$status" >&2
  exit 3
fi

read -r experiment_id manifest input_size sampling augmentation <<< "$($PYTHON -c 'import json,sys; x=json.load(open(sys.argv[1],encoding="utf-8"))["selected"]; print(x["experiment_id"],x["manifest_prefix"],x["input_size"],x["sampling"],x["augmentation"])' "$selection")"
cache_size=1024
if [[ "$manifest" =~ s([0-9]+)$ ]]; then cache_size="${BASH_REMATCH[1]}"; fi
cache="$ROOT/data/cache/rgb_s${cache_size}_v2"
echo "selected_pilot=$experiment_id manifest=$manifest input=$input_size sampling=$sampling augmentation=$augmentation cache=$cache"

run_seed() {
  local seed="$1"
  local gpu
  gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/, "", $1); gsub(/[[:space:]]/, "", $2); print $2, $1}' | sort -nr | awk 'NR == 1 {print $2}')"
  local prefix="stage7_seed${seed}_${experiment_id}"
  local log="$REPORT_ROOT/${prefix}.log"
  echo "seed=$seed gpu=$gpu" | tee "$log"
  args=(
    --old-root /data2/lyt/TLS_Detection_Starter
    --deeptls-root "$ROOT"
    --manifest-prefix "$manifest"
    --cache-dir "$cache"
    --device cuda:0
    --input-size "$input_size"
    --epochs 10
    --sampling "$sampling"
    --augmentation "$augmentation"
    --seed "$seed"
    --eval-score-threshold 0.05
    --report-prefix "$prefix"
  )
  if [[ "$sampling" == "Hard-example" && -f "$REPORT_ROOT/train_per_instance_error_diagnosis.csv" ]]; then
    args+=(--hard-example-csv "$REPORT_ROOT/train_per_instance_error_diagnosis.csv")
  fi
  env CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/train_epochs.py" "${args[@]}" >> "$log" 2>&1
  echo "seed=$seed status=$?" >> "$log"
}

if [[ "$SKIP_MULTI_SEED" == "1" ]]; then
  echo "multi_seed=SKIPPED_BY_USER" | tee "$REPORT_ROOT/multi_seed_pipeline.log"
  "$PYTHON" -c 'import json,sys; p,e=sys.argv[1:]; json.dump({"status":"SKIPPED_BY_USER","reason":"user_requested_temporarily_skip_3_seed","experiment_id":e}, open(p,"w",encoding="utf-8"), ensure_ascii=False, indent=2); open(p,"a",encoding="utf-8").write("\n")' "$REPORT_ROOT/multi_seed_summary.json" "$experiment_id"
else
  for seed in 20261127 20261128 20261129; do
    run_seed "$seed" || true
  done
fi

trainval_manifest="${manifest}_trainval"
"$PYTHON" "$ROOT/scripts/deeptls/build_trainval_manifest.py" --deeptls-root "$ROOT" --source-prefix "$manifest" --output-prefix "$trainval_manifest"

gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/, "", $1); gsub(/[[:space:]]/, "", $2); print $2, $1}' | sort -nr | awk 'NR == 1 {print $2}')"
final_prefix="stage8_final_trainval_${experiment_id}"
final_log="$REPORT_ROOT/${final_prefix}.log"
final_args=(
  --old-root /data2/lyt/TLS_Detection_Starter
  --deeptls-root "$ROOT"
  --manifest-prefix "$trainval_manifest"
  --cache-dir "$cache"
  --device cuda:0
  --input-size "$input_size"
  --epochs 10
  --sampling "$sampling"
  --augmentation "$augmentation"
  --seed 20261127
  --eval-split none
  --report-prefix "$final_prefix"
)
if [[ "$sampling" == "Hard-example" && -f "$REPORT_ROOT/train_per_instance_error_diagnosis.csv" ]]; then
  final_args+=(--hard-example-csv "$REPORT_ROOT/train_per_instance_error_diagnosis.csv")
fi
echo "final_trainval_gpu=$gpu" | tee "$final_log"
env CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/train_epochs.py" "${final_args[@]}" >> "$final_log" 2>&1 || true

final_checkpoint="$REPORT_ROOT/stage1_checkpoints/${final_prefix}_latest.pt"
if [[ ! -f "$final_checkpoint" ]]; then final_checkpoint="$REPORT_ROOT/stage1_checkpoints/${final_prefix}_best.pt"; fi
if [[ ! -f "$final_checkpoint" ]]; then echo "FINAL_CHECKPOINT_NOT_FOUND" >&2; exit 4; fi

# Calibrate the selected configuration on its own frozen Val pool before the
# final Train+Val fit is evaluated on Test.  This avoids reusing a Natural
# baseline threshold when a scale/sampling/augmentation pilot wins.
selected_seed_checkpoint="$REPORT_ROOT/stage1_checkpoints/stage7_seed20261127_${experiment_id}_best.pt"
if [[ "$SKIP_MULTI_SEED" == "1" ]]; then
  selected_seed_checkpoint="$REPORT_ROOT/stage1_checkpoints/${experiment_id}_best.pt"
fi
selected_threshold_csv="$REPORT_ROOT/selected_config_score_threshold_analysis.csv"
if [[ -f "$selected_seed_checkpoint" ]]; then
  gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/, "", $1); gsub(/[[:space:]]/, "", $2); print $2, $1}' | sort -nr | awk 'NR == 1 {print $2}')"
  env CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/score_threshold_sweep.py" \
    --old-root /data2/lyt/TLS_Detection_Starter --deeptls-root "$ROOT" \
    --manifest-prefix "$manifest" --cache-dir "$cache" --device cuda:0 \
    --checkpoint selected_seed "$selected_seed_checkpoint" --output "$selected_threshold_csv" \
    > "$REPORT_ROOT/selected_config_score_threshold_sweep.log" 2>&1 || true
fi

test_cache="$ROOT/data/cache/rgb_s${cache_size}_test_final"
if [[ ! -d "$test_cache" || -z "$(find "$test_cache" -maxdepth 1 -type f -name '*.png' -print -quit 2>/dev/null)" ]]; then
  "$PYTHON" "$ROOT/scripts/deeptls/build_rgb_cache.py" \
    --old-root /data2/lyt/TLS_Detection_Starter --deeptls-root "$ROOT" \
    --manifest "$ROOT/data/manifests/deeptls/${manifest}_manifest.csv" \
    --output-dir "$test_cache" --splits test > "$REPORT_ROOT/final_test_cache.log" 2>&1 || true
fi

threshold="0.05"
threshold_source="$selected_threshold_csv"
if [[ ! -s "$threshold_source" ]]; then threshold_source="$REPORT_ROOT/score_threshold_analysis.csv"; fi
if [[ -s "$threshold_source" ]]; then
  threshold="$($PYTHON -c 'import csv,sys; rows=list(csv.DictReader(open(sys.argv[1],encoding="utf-8"))); print(max(rows,key=lambda r:float(r.get("f1_iou_0_5",0))).get("score_threshold", "0.05"))' "$threshold_source")"
fi
"$PYTHON" "$ROOT/scripts/deeptls/evaluate_checkpoint_split.py" \
  --old-root /data2/lyt/TLS_Detection_Starter --deeptls-root "$ROOT" \
  --manifest-prefix "$manifest" --cache-dir "$test_cache" --split test \
  --checkpoint "$final_checkpoint" --device cuda:0 --score-threshold "$threshold" \
  --output "$REPORT_ROOT/final_test_evaluation.json" || true

prediction_dir="$REPORT_ROOT/wsi_grid_predictions"
mkdir -p "$prediction_dir"
stride=$((cache_size * 3 / 4))
while IFS= read -r wsi_id; do
  [[ -z "$wsi_id" ]] && continue
  output="$prediction_dir/${wsi_id}.json"
  [[ -s "$output" ]] && continue
  gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/, "", $1); gsub(/[[:space:]]/, "", $2); print $2, $1}' | sort -nr | awk 'NR == 1 {print $2}')"
  echo "wsi=$wsi_id gpu=$gpu" >> "$REPORT_ROOT/final_wsi_grid_launcher.log"
  env CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$ROOT/scripts/deeptls/infer_wsi_grid.py" \
    --old-root /data2/lyt/TLS_Detection_Starter --deeptls-root "$ROOT" \
    --wsi-id "$wsi_id" --checkpoint "$final_checkpoint" --device cuda:0 \
    --tile-size "$cache_size" --stride "$stride" --score-threshold "$threshold" \
    --output "$output" >> "$REPORT_ROOT/final_wsi_grid_launcher.log" 2>&1 || true
done < <("$PYTHON" -c 'import csv,sys; rows=csv.DictReader(open(sys.argv[1],encoding="utf-8-sig",newline="")); print("\n".join(sorted({r["wsi_id"] for r in rows if r.get("split_v2")=="test"})))' "$ROOT/data/manifests/deeptls/deeptls_wsi_manifest.csv")

"$PYTHON" "$ROOT/scripts/deeptls/evaluate_wsi_grid_results.py" --deeptls-root "$ROOT" --prediction-dir "$prediction_dir" --output "$REPORT_ROOT/wsi_level_evaluation.csv" || true
"$PYTHON" "$ROOT/scripts/deeptls/compute_wsi_froc.py" --deeptls-root "$ROOT" --prediction-dir "$prediction_dir" --output "$REPORT_ROOT/froc_results.csv" || true
"$PYTHON" "$ROOT/scripts/deeptls/compile_systematic_reports.py"
echo "seed_final_wsi_pipeline_complete" > "$REPORT_ROOT/seed_final_pipeline_complete.flag"
