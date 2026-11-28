#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
PREPATH_DIR="$PROJECT_ROOT/third_party/PrePATH"

# 1) Clone/update PrePATH. It is intentionally kept as a third-party repo.
if [ ! -d "$PREPATH_DIR/.git" ]; then
  git clone https://github.com/birkhoffkiki/PrePATH.git "$PREPATH_DIR"
else
  git -C "$PREPATH_DIR" pull --ff-only
fi

# 2) Install this detector project's lightweight dependencies.
# On GPU servers, install the correct CUDA-matched torch/torchvision first.
"$PYTHON_BIN" -m pip install -r "$PROJECT_ROOT/requirements_detector.txt"

# 3) Minimal packages used by PrePATH + H-optimus-1.
# H-optimus-1 is loaded from Hugging Face through timm in PrePATH.
"$PYTHON_BIN" -m pip install 'timm>=1.0' 'huggingface_hub>=0.23' 'transformers>=4.40'

cat <<'EOF'

Setup finished.
Next:
  1. Edit config/config.yaml -> paths.wsi_dir and wsi.slide_ext
  2. If Hugging Face requests authentication for H-optimus-1, run: huggingface-cli login
  3. Run scripts/01_preprocess_coords.sh
  4. Run scripts/02_preprocess_features.sh

EOF
