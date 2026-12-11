#!/bin/bash
# Step 3: tune eta over {0.1, 0.3, 0.5, 0.7, 0.9} by evaluating the step 2 checkpoints (no training);
# eta=0 is scored too for diagnosis but never selected. Results: results/eta_*.csv and wandb.
# Optionally restrict to finished checkpoints, e.g.
#   RUN_DATASETS="kuairand micro_video" RUN_MODELS="mf grurec sasrec bsarec" bash step3_tune_eta.sh
read -r -a run_datasets <<< "${RUN_DATASETS:-}"
read -r -a run_models <<< "${RUN_MODELS:-}"

cd "$(dirname "$0")" || exit 1
source ./slurm_common.sh

proposed_experiments tune_eta.py

selected=()
for experiment in "${experiments[@]}"; do
    keep=1
    if [ ${#run_datasets[@]} -gt 0 ]; then
        keep=0; for d in "${run_datasets[@]}"; do [[ $experiment == *"--dataset=$d "* ]] && keep=1; done
    fi
    if [ $keep -eq 1 ] && [ ${#run_models[@]} -gt 0 ]; then
        keep=0; for m in "${run_models[@]}"; do [[ $experiment == *"--model-name=$m "* ]] && keep=1; done
    fi
    [ $keep -eq 1 ] && selected+=("$experiment")
done
experiments=("${selected[@]}")

submit_experiments
