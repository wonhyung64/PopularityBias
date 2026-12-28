#!/bin/bash
# simulation_mf_ranking.py: one Slurm job per setting, CPU only. rho=1 n0=400 delta=0 is shared by Q1-Q3 and runs once.
#   PARTITION=<cpu partition> CPUS=30 PYTHON=<python> TIME=06:00:00 bash simulation_mf_ranking_submit.sh
mkdir -p logs results/simulation_mf_ranking
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CPUS=${CPUS:-30}; PYTHON=${PYTHON:-python3}
for s in "1 400 0" "0 400 0" "2 400 0" "1 25 0" "1 100 0" "1 1600 0" "1 400 1" "1 400 2"; do
    read -r rho n delta <<< "$s"
    sbatch ${PARTITION:+-p $PARTITION} -c "$CPUS" --mem="${MEM:-90G}" --time="${TIME:-06:00:00}" -J "MR_${rho}_${n}_${delta}" \
        -o "logs/MR_${rho}_${n}_${delta}_%j.out" -e "logs/MR_${rho}_${n}_${delta}_%j.err" \
        --wrap="$PYTHON -u simulation_mf_ranking.py --rho $rho --n0 $n --delta $delta --seeds 1-30 --workers $CPUS"
done
