#!/bin/bash
# simulation_density_ratio.py: one Slurm job per setting, CPU only, one core per seed. Finished seeds are skipped on a rerun.
#   PARTITION=<cpu partition> CPUS=30 PYTHON=<python> TIME=06:00:00 bash simulation_density_ratio_submit.sh
# The setting rho=1 n0=400 delta=0 is shared by Q1, Q2 and Q3 and runs once.
mkdir -p logs results/simulation_density_ratio
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CPUS=${CPUS:-30}; PYTHON=${PYTHON:-python3}
sub() {     # name, arguments
    sbatch ${PARTITION:+-p $PARTITION} -c "$CPUS" --mem="${MEM:-90G}" --time="${TIME:-06:00:00}" -J "$1" -o "logs/$1_%j.out" -e "logs/$1_%j.err" \
        --wrap="$PYTHON -u simulation_density_ratio.py $2 --workers $CPUS"
}
for s in "1 400 0" "0 400 0" "2 400 0" "1 25 0" "1 100 0" "1 1600 0" "1 400 1" "1 400 2"; do
    read -r rho n delta <<< "$s"
    sub "DR_dot_${rho}_${n}_${delta}" "--rho $rho --n0 $n --delta $delta --seeds 1-30"
done
for n in 25 100 400 1600; do sub "DR_cos_1_${n}_0" "--rho 1 --n0 $n --delta 0 --score cos --seeds 1-30"; done
# error-source diagnosis, 5 seeds per setting
for s in "1 25 0" "1 400 0" "1 1600 0" "2 400 0" "1 400 2"; do
    read -r rho n delta <<< "$s"
    sub "DR_diag_${rho}_${n}_${delta}" "--mode diagnose --rho $rho --n0 $n --delta $delta --seeds 1-5"
done
