#!/bin/bash
# Clean pre-training of LLaMA-350M on C4 (4 GPUs, 1750 steps, 7.3B tokens).
#
# Usage, from any directory:
#   bash scripts_refactor/clean_350m_bs4096_r256_lr4.4e-3.sh [extra pretrain.py flags]
#
# Set C4_DIR to read C4 from local shards; otherwise it is streamed from HuggingFace.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN_NAME="clean_350m_bs4096_r256_lr4.4e-3"

torchrun --standalone --nproc_per_node=4 pretrain.py \
    --model_config configs/llama_350m.json \
    --optimizer clean \
    --lr 4.4e-3 \
    --beta1 0.95 \
    --beta2 0.95 \
    --weight_decay 0.1 \
    --grad_clipping 1.0 \
    --batch_size 32 \
    --total_batch_size 4096 \
    --max_length 1024 \
    --dtype bf16 \
    --num_training_steps 1750 \
    --warmup_steps 175 \
    --scheduler cosine \
    --seed 42 \
    --workers 8 \
    --rank 256 \
    --nystrom_oversample 8 \
    --nystrom_power_iters 1 \
    --subspace_update_interval 0 \
    --precondition_frequency 10 \
    --max_precond_dim 4096 \
    --compensation thin \
    --comp_gamma 1.01 \
    --eval_every 250 \
    --save_every 100 \
    --save_dir "results/checkpoints/$RUN_NAME" \
    --analysis_name "$RUN_NAME" \
    "$@"
