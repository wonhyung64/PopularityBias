#!/bin/bash
# Step 6: retrain the proposed method with the exact popularity-aware sampler (negatives drawn from
# the same Hawkes pi(v|t) as the popularity loss and inference; the old sampler clipped its decay at
# 1e-12 and fell back to the static base mu once beta*elapsed time grew large, which happened for
# KuaiRand and Micro-Video). Checkpoints are named *_exact_* and never resume the old ones.
# Training does not depend on eta (inference only); eta=0.5 here, tune it afterwards with step 3.
#   RUN_SEEDS="0" RUN_DATASETS="kuairand micro_video" bash step6_exact_sampler.sh    # quick check first
#   bash step6_exact_sampler.sh                                                     # everything
read -r -a seeds <<< "${RUN_SEEDS:-0 1 2 3 4}"
read -r -a datasets <<< "${RUN_DATASETS:-kuairand micro_video ml-1m}"

cd "$(dirname "$0")" || exit 1
source ./slurm_common.sh
export WANDB_TAGS=exact_sampler

BASE=${COMMON/--seed=$SEED /}
experiments=()
for seed in "${seeds[@]}"; do
    for dataset in "${datasets[@]}"; do
        dataset_params $dataset
        args="--dataset=$dataset --seed=$seed $BASE --tau=0.1 --eta=0.5"
        experiments+=("./debiased_cf.py --model-name=mf $args")
        experiments+=("./debiased_seq_rec.py --model-name=grurec $args --depth=2")
        experiments+=("./debiased_seq_rec.py --model-name=sasrec $args $ATTN")
        experiments+=("./debiased_seq_rec.py --model-name=fearec $args $ATTN")
        experiments+=("./debiased_seq_rec.py --model-name=bsarec $args $ATTN $bsarec")
        experiments+=("./debiased_seq_rec_tisasrec.py --model-name=tisasrec $args $ATTN --time-span=${time_spans[0]}")
    done
done

submit_experiments
