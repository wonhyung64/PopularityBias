#!/bin/bash
# simulation_recovery.py: one Slurm job per setting (30 seeds each), CPU only.
# Q1 rho sweep, Q2 events-per-user sweep, Q3 drift sweep; they share the setting rho=1 n=200 delta=1.
# usage: PARTITION=<cpu partition> CPUS=30 PYTHON=<python> bash sim_recovery_submit.sh
mkdir -p logs results/simulation_recovery
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CPUS=${CPUS:-30}; PYTHON=${PYTHON:-python3}
for s in "1 200 1" "0 200 1" "0.5 200 1" "2 200 1" "1 25 1" "1 50 1" "1 100 1" "1 400 1" \
         "1 200 0" "1 200 0.5" "1 200 1.5" "1 200 2"; do
    read -r rho n delta <<< "$s"
    [ -s "results/simulation_recovery/rho${rho}_n${n}_delta${delta}_lr0.01.csv" ] && continue
    sbatch ${PARTITION:+-p $PARTITION} -c "$CPUS" --mem="${MEM:-90G}" -J "SimR_${rho}_${n}_${delta}" -o logs/simR_%j.out -e logs/simR_%j.err \
        --wrap="$PYTHON -u simulation_recovery.py --rho $rho --n $n --delta $delta --seeds 1-30 --workers $CPUS"
done
