#!/bin/bash
# Step 1 (second part): retrain vanilla BSARec and FEARec on every dataset after fixing their
# implementation (attention over the sequence instead of across users, all layers stacked).
cd "$(dirname "$0")" || exit 1
source ./slurm_common.sh

experiments=()
for dataset in "${DATASETS[@]}"; do
    dataset_params $dataset
    experiments+=("./seq_rec.py --dataset=$dataset --model-name=fearec $COMMON $ATTN")
    experiments+=("./seq_rec.py --dataset=$dataset --model-name=bsarec $COMMON $ATTN $bsarec")
done

submit_experiments
