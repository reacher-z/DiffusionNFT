#!/bin/bash
# Launch DiffusionNFT training for QwenImageEdit
# Usage: bash scripts/run_nft_qwenimage_edit.sh [config_name]
#   config_name: qwenimage_edit_pickscore (default), qwenimage_edit_aesthetic, qwenimage_edit_multi_reward

set -e

CONFIG_NAME=${1:-qwenimage_edit_pickscore}
N_GPUS=${2:-4}

export HF_HOME=/project/6105736/reacher/work/.hf_cache
export WANDB_API_KEY=${WANDB_API_KEY:-""}
export WANDB_ENTITY=${WANDB_ENTITY:-""}

# Activate venv
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${SCRIPT_DIR}/.venv/bin/python"

echo "Config: ${CONFIG_NAME}"
echo "GPUs: ${N_GPUS}"
echo "Python: ${PYTHON}"

cd "${SCRIPT_DIR}"

torchrun --nproc_per_node=${N_GPUS} \
    scripts/train_nft_qwenimage_edit.py \
    --config config/nft_qwenimage_edit.py:${CONFIG_NAME}
