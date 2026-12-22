#!/bin/bash
# Step 12: swap the popularity model of the proposed method (Hawkes) for static or sliding-window
# popularity, in the training negatives and in the inference score, and retrain. omega = 1 (eta = 0.5)
# is fixed; every job trains 500 epochs and writes results/popmodel/*.csv. Definitions (module/
# count_popularity.py) follow the ablation of the AAAI'27 submission, window = 3 days.
#   bash step12_popularity_model.sh                                                     # all 144 runs
#   RUN_SEEDS="1" RUN_DATASETS="kuairand" RUN_MODELS="mf" RUN_POPS="static" bash step12_popularity_model.sh
# RUN_POPS=hawkes WEIGHTS=<folder of the step 6 checkpoints> only evaluates the finished Hawkes runs the same way.
read -r -a seeds <<< "${RUN_SEEDS:-1 2 3 4}"
read -r -a datasets <<< "${RUN_DATASETS:-kuairand micro_video ml-1m}"
read -r -a run_models <<< "${RUN_MODELS:-mf grurec sasrec tisasrec fearec bsarec}"
read -r -a pops <<< "${RUN_POPS:-static window}"
WINDOW=${WINDOW:-3}

cd "$(dirname "$0")" || exit 1
source ./slurm_common.sh
export WANDB_TAGS=popularity_model

BASE=${COMMON/--seed=$SEED /}
experiments=()
for seed in "${seeds[@]}"; do
    for dataset in "${datasets[@]}"; do
        dataset_params $dataset
        for pop in "${pops[@]}"; do
            args="--dataset=$dataset --seed=$seed $BASE --tau=0.1 --eta=0.5 --pop-model=$pop --pop-window=$WINDOW ${EXTRA_ARGS:-}"
            [ -n "${WEIGHTS:-}" ] && args="$args --weights-path=$WEIGHTS"
            for model in "${run_models[@]}"; do
                case $model in
                    mf)            experiments+=("./debiased_cf.py --model-name=mf $args") ;;
                    grurec)        experiments+=("./debiased_seq_rec.py --model-name=grurec $args --depth=2") ;;
                    sasrec|fearec) experiments+=("./debiased_seq_rec.py --model-name=$model $args $ATTN") ;;
                    bsarec)        experiments+=("./debiased_seq_rec.py --model-name=bsarec $args $ATTN $bsarec") ;;
                    tisasrec)      experiments+=("./debiased_seq_rec_tisasrec.py --model-name=tisasrec $args $ATTN --time-span=${time_spans[0]}") ;;
                esac
            done
        done
    done
done
printf '%s\n' "${experiments[@]}"
[ -n "${DRY_RUN:-}" ] || submit_experiments
