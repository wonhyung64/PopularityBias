#!/bin/bash
# Step 13: 2x2 ablation (popularity-aware negatives x popularity at inference), all cells with the cosine/tau score.
# "sampling only" and "both" are the finished proposed runs (omega 0 and 1); this trains the uniform-negative
# counterpart (--pop-model=uniform: same loss, score, optimizer and refresh interval, only the negatives differ).
#   MODE=train bash step13_ablation.sh    # skips finished e500 checkpoints
#   MODE=eval  bash step13_ablation.sh    # eval_ablation.py on finished checkpoints without a result yet
#   POP=hawkes MODE=eval ...              # check: the proposed checkpoints, evaluated the same way
# RUN_SEEDS, RUN_DATASETS, RUN_MODELS filter. DRY_RUN=1 only prints.
read -r -a seeds <<< "${RUN_SEEDS:-1 2 3 4}"
read -r -a datasets <<< "${RUN_DATASETS:-ml-1m micro_video kuairand}"
read -r -a run_models <<< "${RUN_MODELS:-mf grurec sasrec bsarec tisasrec fearec}"
MODE=${MODE:-train}
POP=${POP:-uniform}
TAG=_pop$POP; [ "$POP" = hawkes ] && TAG=_exact

cd "$(dirname "$0")" || exit 1
source ./slurm_common.sh
export WANDB_TAGS=ablation_2x2

BASE=${COMMON/--seed=$SEED /}
experiments=()
for seed in "${seeds[@]}"; do
    for dataset in "${datasets[@]}"; do
        dataset_params $dataset
        for model in "${run_models[@]}"; do
            ts=""
            case $model in
                mf)            script=debiased_cf.py;      extra="" ;;
                grurec)        script=debiased_seq_rec.py; extra="--depth=2" ;;
                sasrec|fearec) script=debiased_seq_rec.py; extra="$ATTN" ;;
                bsarec)        script=debiased_seq_rec.py; extra="$ATTN $bsarec" ;;
                tisasrec)      script=debiased_seq_rec_tisasrec.py; extra="$ATTN --time-span=${time_spans[0]}"; ts=_ts${time_spans[0]} ;;
            esac
            ckpt=weights/$dataset/proposed_${model}_tau0.1_h1000${TAG}${ts}_e500_seed$seed.pt
            args="--model-name=$model --dataset=$dataset --seed=$seed $BASE --tau=0.1 --eta=0.5 $extra --pop-model=$POP ${EXTRA_ARGS:-}"
            if [ "$MODE" = train ]; then
                [ -f "$ckpt" ] || experiments+=("./$script $args")
            elif [ -f "$ckpt" ] && [ ! -f "results/ablation/${dataset}_${model}_${POP}_seed$seed.csv" ]; then
                experiments+=("./eval_ablation.py $args")
            fi
        done
    done
done
[ ${#experiments[@]} -gt 0 ] && printf '%s\n' "${experiments[@]}"
[ -z "${DRY_RUN:-}" ] && [ ${#experiments[@]} -gt 0 ] && submit_experiments
exit 0
