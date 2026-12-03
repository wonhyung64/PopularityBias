#!/bin/bash
# Step 1: retrain the vanilla backbone affected by the KuaiRand timestamp-unit bug. TiSASRec is the
# only backbone that takes time as input. Pick the time span with the best valid_recall_10.
cd "$(dirname "$0")" || exit 1
source ./slurm_common.sh

experiments=()
for time_span in "${KUAIRAND_TIME_SPANS[@]}"; do
    experiments+=("./seq_rec_tisasrec.py --dataset=kuairand --model-name=tisasrec $COMMON $ATTN --time-span=$time_span")
done

submit_experiments
