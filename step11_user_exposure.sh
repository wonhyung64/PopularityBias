#!/bin/bash
# Step 11: user-level exposure (kappa_u, policy G and its variants) under the 12/14 formulation, evaluation only.
# Vault note "사용자별 ω (G) 정식화 제안" (E1, E2, E4: eval_user_conformity.py; E3: eval_absorption.py).
#   MODE=conformity RUN_SEEDS="0" bash step11_user_exposure.sh        # A vs G, GEB, GL, gamma curve, AQ; 3 data x 6 models
#   MODE=control    bash step11_user_exposure.sh                      # same on the matched-control checkpoints (SASRec)
#   MODE=absorption bash step11_user_exposure.sh                      # E3 slopes, Hawkes and uniform (positive control)
# RUN_DATASETS / RUN_MODELS filter; CHUNK runs per job (R3 allows few jobs per user).
read -r -a seeds <<< "${RUN_SEEDS:-0}"
read -r -a datasets <<< "${RUN_DATASETS:-kuairand micro_video ml-1m}"
read -r -a run_models <<< "${RUN_MODELS:-mf grurec sasrec tisasrec fearec bsarec}"
MODE=${MODE:-conformity}

cd "$(dirname "$0")" || exit 1
source ./slurm_common.sh
BASE=${COMMON/--seed=$SEED /}
experiments=()
for seed in "${seeds[@]}"; do
    for dataset in "${datasets[@]}"; do
        dataset_params $dataset
        for model in "${run_models[@]}"; do
            case $model in
                mf) script_args="--model-name=mf" ;;
                grurec) script_args="--model-name=grurec --depth=2" ;;
                sasrec|fearec) script_args="--model-name=$model $ATTN" ;;
                bsarec) script_args="--model-name=bsarec $ATTN $bsarec" ;;
                tisasrec) script_args="--model-name=tisasrec $ATTN --time-span=${time_spans[0]}" ;;
            esac
            args="--dataset=$dataset --seed=$seed $BASE $script_args --tau=0.1 ${EXTRA_ARGS:-}"
            case $MODE in
                conformity) experiments+=("./eval_user_conformity.py $args") ;;
                control) for s in uniform static; do experiments+=("./eval_user_conformity.py $args --neg-sampler=$s"); done ;;
                absorption) for s in hawkes uniform; do experiments+=("./eval_absorption.py $args --neg-sampler=$s"); done ;;
            esac
        done
    done
done
printf "%s\n" "${experiments[@]}"
[ -n "${PRINT_ONLY:-}" ] && exit 0
submit_experiments
