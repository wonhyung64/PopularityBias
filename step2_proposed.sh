#!/bin/bash
# Step 2: train the proposed method on every dataset and backbone with eta fixed at 0.5.
# eta is only used at inference, so step 3 tunes it from the checkpoints saved here.
cd "$(dirname "$0")" || exit 1
source ./slurm_common.sh

proposed_experiments
experiments=("${experiments[@]/%/ --eta=0.5}")

submit_experiments
