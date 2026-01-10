#!/bin/bash
# Extract Qwen3VL embeddings using all 8 GPUs
# Usage: bash run_extract.sh

set -e

# Configuration
DATA_PATH="${DATA_PATH:-/kreka/datasets/old-weka/ILSVRC/Data/CLS-LOC/train}"
OUTPUT_DIR="${OUTPUT_DIR:-/kreka/datasets/ImageNet/train_embeddings}"
ENCODER_PATH="${ENCODER_PATH:-/vast/hf-cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/}"
ENCODER_INPUT_SIZE="${ENCODER_INPUT_SIZE:-512}"
IMG_SIZE="${IMG_SIZE:-256}"
BATCH_SIZE="${BATCH_SIZE:-32}"  # per GPU, adjust based on VRAM
NUM_WORKERS="${NUM_WORKERS:-8}"
NUM_GPUS="${NUM_GPUS:-8}"
SAVE_INTERVAL="${SAVE_INTERVAL:-100}"  # save chunk every N batches

echo "=========================================="
echo "Qwen3VL Embedding Extraction"
echo "=========================================="
echo "Data path: ${DATA_PATH}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Encoder path: ${ENCODER_PATH}"
echo "Input size: ${ENCODER_INPUT_SIZE}"
echo "Image size: ${IMG_SIZE}"
echo "Batch size per GPU: ${BATCH_SIZE}"
echo "Number of GPUs: ${NUM_GPUS}"
echo "=========================================="

# Create output directory
mkdir -p ${OUTPUT_DIR}

# Run extraction
torchrun --nproc_per_node=${NUM_GPUS} --nnodes=1 \
    extract_embeddings.py \
    --data_path ${DATA_PATH} \
    --output_dir ${OUTPUT_DIR} \
    --encoder_path ${ENCODER_PATH} \
    --encoder_type qwen3vl \
    --encoder_input_size ${ENCODER_INPUT_SIZE} \
    --img_size ${IMG_SIZE} \
    --batch_size ${BATCH_SIZE} \
    --num_workers ${NUM_WORKERS} \
    --save_interval ${SAVE_INTERVAL}

echo "=========================================="
echo "Extraction complete!"
echo "Output files:"
ls -lh ${OUTPUT_DIR}/
echo "=========================================="
