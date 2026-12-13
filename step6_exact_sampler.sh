#!/bin/bash
# Step 6: retrain the proposed method with the exact popularity-aware sampler (negatives drawn from
# the same Hawkes pi(v|t) as the popularity loss and inference; the old sampler clipped its decay at
# 1e-12 and fell back to the static base mu once beta*elapsed time grew large, which happened for
# KuaiRand and Micro-Video). Checkpoints are named *_exact_* and never resume the old ones.
# Training does not depend on eta (inference only); eta=0.5 here, tune it afterwards with step 3.
#   RUN_SEEDS="0" RUN_DATASETS="kuairand micro_video" bash step6_exact_sampler.sh    # quick check first
#   bash step6_exact_sampler.sh                                                     # everything
# RUN_TAUS sweeps the contrastive temperature (checkpoint names carry tau, so runs never collide);
# RUN_MODELS keeps only the listed backbones. EXTRA_ARGS is appended to every run, e.g. the learned
# per-user popularity exponent (debiased_seq_rec.py backbones only):
#   RUN_SEEDS="0" RUN_DATASETS="kuairand" RUN_MODELS="sasrec" EXTRA_ARGS="--learn-rho=true" bash step6_exact_sampler.sh
#   RUN_SEEDS="0" RUN_DATASETS="kuairand" RUN_MODELS="sasrec" RUN_TAUS="0.05 0.2" bash step6_exact_sampler.sh
read -r -a seeds <<< "${RUN_SEEDS:-0 1 2 3 4}"
read -r -a datasets <<< "${RUN_DATASETS:-kuairand micro_video ml-1m}"
read -r -a taus <<< "${RUN_TAUS:-0.1}"
read -r -a run_models <<< "${RUN_MODELS:-}"

cd "$(dirname "$0")" || exit 1
source ./slurm_common.sh
export WANDB_TAGS=exact_sampler

BASE=${COMMON/--seed=$SEED /}
experiments=()
candidates=()
for seed in "${seeds[@]}"; do
    for dataset in "${datasets[@]}"; do
        dataset_params $dataset
        for tau in "${taus[@]}"; do
            args="--dataset=$dataset --seed=$seed $BASE --tau=$tau --eta=0.5 ${EXTRA_ARGS:-}"
            candidates+=("./debiased_cf.py --model-name=mf $args")
            candidates+=("./debiased_seq_rec.py --model-name=grurec $args --depth=2")
            candidates+=("./debiased_seq_rec.py --model-name=sasrec $args $ATTN")
            candidates+=("./debiased_seq_rec.py --model-name=fearec $args $ATTN")
            candidates+=("./debiased_seq_rec.py --model-name=bsarec $args $ATTN $bsarec")
            candidates+=("./debiased_seq_rec_tisasrec.py --model-name=tisasrec $args $ATTN --time-span=${time_spans[0]}")
        done
    done
done
for experiment in "${candidates[@]}"; do
    keep=1
    if [ ${#run_models[@]} -gt 0 ]; then
        keep=0; for m in "${run_models[@]}"; do [[ $experiment == *"--model-name=$m "* ]] && keep=1; done
    fi
    [ $keep -eq 1 ] && experiments+=("$experiment")
done

submit_experiments
