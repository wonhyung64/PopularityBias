#!/bin/bash
# Step 9: vanilla (uniform-negative) head/tail numbers with the same ranking and metrics as
# eval_exposure.py, for the "omega=0 vs vanilla" table. The vanilla scripts report overall metrics only
# and most vanilla checkpoints were not kept, so this runs in two phases:
#   MODE=train bash step9_vanilla_headtail.sh   # (re)train vanilla backbones whose e500 checkpoint is missing
#   MODE=eval  bash step9_vanilla_headtail.sh   # eval_vanilla.py on every existing checkpoint
# Results: results/vanilla_{dataset}_{model}_seed{seed}.csv and vanilla_popadj_*.csv (pop^-alpha baseline). RUN_SEEDS, RUN_DATASETS, RUN_MODELS filter.
read -r -a seeds <<< "${RUN_SEEDS:-0}"
read -r -a datasets <<< "${RUN_DATASETS:-kuairand micro_video ml-1m}"
read -r -a run_models <<< "${RUN_MODELS:-mf grurec sasrec tisasrec fearec bsarec}"
MODE=${MODE:-eval}

cd "$(dirname "$0")" || exit 1
source ./slurm_common.sh
export WANDB_TAGS=vanilla_headtail

BASE=${COMMON/--seed=$SEED /}
experiments=()
for seed in "${seeds[@]}"; do
    for dataset in "${datasets[@]}"; do
        dataset_params $dataset
        for model in "${run_models[@]}"; do
            args="--dataset=$dataset --seed=$seed $BASE"
            case $model in
                mf)       script=cf.py;               ckpt=mf;                 extra="" ;;
                grurec)   script=seq_rec.py;          ckpt=grurec;             extra="--depth=2" ;;
                sasrec)   script=seq_rec.py;          ckpt=sasrec;             extra="$ATTN" ;;
                fearec)   script=seq_rec.py;          ckpt=fearec_fixed;       extra="$ATTN" ;;
                bsarec)   script=seq_rec.py;          ckpt=bsarec_fixed;       extra="$ATTN $bsarec" ;;
                tisasrec) script=seq_rec_tisasrec.py; ckpt=tisasrec_ts${time_spans[0]}; extra="$ATTN --time-span=${time_spans[0]}" ;;
            esac
            exists=0; [ -f "weights/$dataset/backbone_${ckpt}_e500_seed${seed}.pt" ] && exists=1
            if [ "$MODE" = train ] && [ $exists -eq 0 ]; then
                experiments+=("./$script --model-name=$model $args $extra")
            elif [ "$MODE" = eval ] && [ $exists -eq 1 ]; then
                experiments+=("./eval_vanilla.py --model-name=$model $args $extra")
            fi
        done
    done
done
printf '%s\n' "${experiments[@]}"
[ ${#experiments[@]} -gt 0 ] && submit_experiments
