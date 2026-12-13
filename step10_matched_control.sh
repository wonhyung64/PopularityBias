#!/bin/bash
# Step 10: matched control for "learning vs re-injection" (meta-review point 1, AI review): retrain the
# proposed model with only the training negatives changed (--neg-sampler uniform | static), keeping the
# Hawkes popularity model, its loss, the cosine/tau score and the inference f* + omega * log pi_hat.
# Then step 7 style evaluation (eval_exposure.py --neg-sampler=...) gives the same omega curve per sampler.
#   MODE=train RUN_DATASETS="kuairand" RUN_MODELS="sasrec" bash step10_matched_control.sh
#   MODE=eval  RUN_DATASETS="kuairand" RUN_MODELS="sasrec" bash step10_matched_control.sh
# Pilot (R3, few epochs, separate weights dir, nothing saved before epoch 100):
#   PILOT=1 RUN_DATASETS="kuairand" RUN_MODELS="sasrec" bash step10_matched_control.sh
read -r -a seeds <<< "${RUN_SEEDS:-0}"
read -r -a datasets <<< "${RUN_DATASETS:-kuairand micro_video ml-1m}"
read -r -a run_models <<< "${RUN_MODELS:-sasrec}"
read -r -a samplers <<< "${RUN_SAMPLERS:-uniform static}"
MODE=${MODE:-train}

cd "$(dirname "$0")" || exit 1
source ./slurm_common.sh
export WANDB_TAGS=matched_control

BASE=${COMMON/--seed=$SEED /}
[ -n "${PILOT:-}" ] && { BASE="$BASE --epochs=10 --evaluate-interval=10 --weights-path=./weights_pilot"; export WANDB_TAGS=pilot; }
script=debiased_seq_rec.py; [ "$MODE" = eval ] && script=eval_exposure.py
experiments=()
for seed in "${seeds[@]}"; do
    for dataset in "${datasets[@]}"; do
        dataset_params $dataset
        for model in "${run_models[@]}"; do
            case $model in
                grurec) extra="--depth=2" ;;
                sasrec|fearec) extra="$ATTN" ;;
                bsarec) extra="$ATTN $bsarec" ;;
                *) echo "matched control supports debiased_seq_rec.py backbones only: $model"; continue ;;
            esac
            for sampler in "${samplers[@]}"; do
                experiments+=("./$script --model-name=$model --dataset=$dataset --seed=$seed $BASE --tau=0.1 --eta=0.5 $extra --neg-sampler=$sampler ${EXTRA_ARGS:-}")
            done
        done
    done
done
printf '%s\n' "${experiments[@]}"
submit_experiments
