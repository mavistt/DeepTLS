#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_NAME="${RUN_NAME:-vfnet_fcos_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${ROOT}/outputs/runs/${RUN_NAME}"
mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/checkpoints" "${RUN_DIR}/predictions"
exec > >(tee -a "${RUN_DIR}/logs/pipeline.log") 2>&1

echo "[$(date -Is)] run=${RUN_NAME} root=${ROOT}"
echo "[$(date -Is)] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"

TRAIN_CMD=("${ROOT}/.venv/bin/python" -u "${ROOT}/scripts/train_detector.py" --config "${ROOT}/config/config.yaml" --run-dir "${RUN_DIR}")
if [[ "${NPROC_PER_NODE:-1}" -gt 1 ]]; then
  TRAIN_CMD=("${ROOT}/.venv/bin/torchrun" --standalone --nproc_per_node="${NPROC_PER_NODE}" "${ROOT}/scripts/train_detector.py" --config "${ROOT}/config/config.yaml" --run-dir "${RUN_DIR}")
fi
if [[ -n "${RESUME:-}" ]]; then TRAIN_CMD+=(--resume "${RESUME}"); fi
"${TRAIN_CMD[@]}"

CKPT="${RUN_DIR}/checkpoints/best.pt"
MIL_CKPT="${RUN_DIR}/checkpoints_mil/best.pt"
"${ROOT}/.venv/bin/python" -u "${ROOT}/scripts/10_train_candidate_mil.py" \
  --config "${ROOT}/config/config.yaml" --device cuda \
  --detector-checkpoint "${CKPT}" --run-dir "${RUN_DIR}" \
  --checkpoint-dir "${RUN_DIR}/checkpoints_mil"
MIL_ARGS=()
if [[ -f "${MIL_CKPT}" ]]; then MIL_ARGS+=(--mil-checkpoint "${MIL_CKPT}"); fi
"${ROOT}/.venv/bin/python" -u "${ROOT}/scripts/06_tune_threshold.py" \
  --config "${ROOT}/config/config.yaml" --checkpoint "${CKPT}" \
  --prediction-dir "${RUN_DIR}/predictions" "${MIL_ARGS[@]}"
"${ROOT}/.venv/bin/python" -u "${ROOT}/scripts/07_evaluate_test.py" \
  --config "${ROOT}/config/config.yaml" --checkpoint "${CKPT}" \
  --prediction-dir "${RUN_DIR}/predictions" "${MIL_ARGS[@]}"

echo "[$(date -Is)] completed run=${RUN_NAME}"
