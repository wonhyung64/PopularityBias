#!/bin/bash
# Step 8: user-level popularity sensitivity diagnostic (eval_user_conformity.py, no training) on the step 6
# checkpoints. Results: results/user_conformity_*.csv. Optionally restrict to finished checkpoints, e.g.
#   RUN_DATASETS="kuairand micro_video" RUN_MODELS="mf grurec sasrec bsarec" bash step8_user_conformity.sh
read -r -a run_datasets <<< "${RUN_DATASETS:-}"
read -r -a run_models <<< "${RUN_MODELS:-}"

cd "$(dirname "$0")" || exit 1
source ./slurm_common.sh

proposed_experiments eval_user_conformity.py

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
