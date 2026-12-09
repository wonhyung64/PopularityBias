#!/bin/bash
# Step 5: final performance of the proposed method over seeds 1-4 (as in the paper), each configuration using the eta
# selected in step 3. The training scripts resume from the latest checkpoint, so seeds that already
# finished 500 epochs are only evaluated (valid/test/head-tail with the selected eta), while seed 4
# and any run that did not finish are trained first. All runs are tagged "final" in wandb.
cd "$(dirname "$0")" || exit 1
source ./slurm_common.sh

FINAL_SEEDS=(1 2 3 4)
KUAIRAND_TIME_SPAN=2048      # selected for TiSASRec on KuaiRand
export WANDB_TAGS=final      # sbatch passes the environment on to the jobs

# eta with the best validation Recall@10 in step 3 (tune_eta, seed 0)
selected_eta() {
    case $1/$2 in
        micro_video/grurec)                       echo 0.5 ;;
        micro_video/*)                            echo 0.3 ;;
        ml-1m/mf)                                 echo 0.7 ;;
        ml-1m/*)                                  echo 0.5 ;;
        kuairand/mf | kuairand/bsarec)            echo 0.5 ;;
        kuairand/*)                               echo 0.7 ;;
    esac
}

BASE=${COMMON/--seed=$SEED /}
experiments=()
for seed in "${FINAL_SEEDS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        dataset_params $dataset
        [ $dataset = kuairand ] && time_spans=($KUAIRAND_TIME_SPAN)
        args="--dataset=$dataset --seed=$seed $BASE --tau=0.1"

        experiments+=("./debiased_cf.py --model-name=mf $args --eta=$(selected_eta $dataset mf)")
        experiments+=("./debiased_seq_rec.py --model-name=grurec $args --depth=2 --eta=$(selected_eta $dataset grurec)")
        experiments+=("./debiased_seq_rec.py --model-name=sasrec $args $ATTN --eta=$(selected_eta $dataset sasrec)")
        experiments+=("./debiased_seq_rec.py --model-name=fearec $args $ATTN --eta=$(selected_eta $dataset fearec)")
        experiments+=("./debiased_seq_rec.py --model-name=bsarec $args $ATTN $bsarec --eta=$(selected_eta $dataset bsarec)")
        experiments+=("./debiased_seq_rec_tisasrec.py --model-name=tisasrec $args $ATTN --time-span=${time_spans[0]} --eta=$(selected_eta $dataset tisasrec)")
    done
done

submit_experiments
