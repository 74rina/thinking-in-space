#!/bin/bash

set -euo pipefail

INPUT_PATH="${1:?Specify input JSONL path}"
OUTPUT_PATH="${2:?Specify output JSONL path}"

# Resolve caller-relative paths before changing to the repository directory.
[[ "$INPUT_PATH" = /* ]] || INPUT_PATH="$PWD/$INPUT_PATH"
[[ "$OUTPUT_PATH" = /* ]] || OUTPUT_PATH="$PWD/$OUTPUT_PATH"

cd "$(dirname "${BASH_SOURCE[0]}")"

MODEL="lmms-lab/llava-onevision-qwen2-0.5b-ov"
MODEL_NAME="llava_qwen"
CONV_TEMPLATE="qwen_1_5"
NUM_FRAMES=32
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python -u generate_self_explanation.py \
    --input_path "$INPUT_PATH" \
    --output_path "$OUTPUT_PATH" \
    --pretrained "$MODEL" \
    --model_name "$MODEL_NAME" \
    --conv_template "$CONV_TEMPLATE" \
    --max_frames_num "$NUM_FRAMES" \
    --max_new_tokens "$MAX_NEW_TOKENS"
