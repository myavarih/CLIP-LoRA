#!/bin/bash
# ==============================================================================
# Execution Script for Template Feature Residual + Vision LoRA + kgCoOp (Run 6)
# Uses the exact same handcrafted prompt template as Run 2 (dataset.template)
#
# Usage:
#   ./run_run6.sh [walnut|piarom_shape|pistachio_afat|stanford_cars] [seeds] [gpu_id]
# Example:
#   ./run_run6.sh walnut "11 12 13" 0
#   ./run_run6.sh piarom_shape "21 22 23" 0
# ==============================================================================
set -e

DATASET="${1:-walnut}"
SEEDS="${2:-11 12 13}"
GPU_ID="${3:-0}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
unset ALL_PROXY

echo "========================================================"
echo "🚀 [RUN 6] Template Feature Residual + Vision LoRA + kgCoOp"
echo "📝 Prompt Anchor: dataset.template (Same as Run 2)"
echo "🎯 Dataset: ${DATASET} | Seeds: ${SEEDS} | GPU: ${GPU_ID}"
echo "========================================================"

# Auto-detect dataset root path
if [ -d "/kaggle/input/fewshotdata/FewShotData" ]; then
    ROOT_PATH="/kaggle/input/fewshotdata/FewShotData"
elif [ -d "/kaggle/input/few-shot-data/FewShotData" ]; then
    ROOT_PATH="/kaggle/input/few-shot-data/FewShotData"
elif [ -d "FewShotData" ]; then
    ROOT_PATH="FewShotData"
elif [ -d "../FewShotData" ]; then
    ROOT_PATH="../FewShotData"
else
    ROOT_PATH=""
fi

EXTRA_ARGS=""
if [ -n "$ROOT_PATH" ]; then
    EXTRA_ARGS="--root_path $ROOT_PATH"
fi

OUTPUT_DIR="experiments_output/run6_template_feat_lora_${DATASET}"
CHECKPOINTS_DIR="checkpoints/run6_template_feat_lora_${DATASET}"

python3 my_impl/run_experiments.py \
    --dataset "${DATASET}" \
    --shots 1 2 4 8 16 32 \
    --method template_feat_lora \
    --encoder vision \
    --use_kgcoop \
    --lambda_kg 2.0 \
    --lr 2e-4 \
    --lr_prompt 1e-4 \
    --n_iters 250 \
    --batch_size 32 \
    --seed ${SEEDS} \
    --output_dir "${OUTPUT_DIR}" \
    --checkpoints_dir "${CHECKPOINTS_DIR}" \
    $EXTRA_ARGS

echo "========================================================"
echo "✅ Run 6 completed successfully!"
echo "📊 Results and visualizations saved in: ${OUTPUT_DIR}"
echo "========================================================"
