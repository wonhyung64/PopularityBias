#!/bin/bash
# Step 3: tune eta over {0.1, 0.3, 0.5, 0.7, 0.9} by evaluating the step 2 checkpoints (no training).
# Run it after every step 2 job has finished. Results: results/eta_*.csv and wandb.
cd "$(dirname "$0")" || exit 1
source ./slurm_common2.sh

proposed_experiments tune_eta.py

submit_experiments
