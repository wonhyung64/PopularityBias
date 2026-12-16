#!/bin/bash
# Shared by step1_*.sh, step2_*.sh and step3_*.sh: hyperparameters, the list of proposed runs,
# and submit_experiments, which submits every entry of `experiments` as its own SLURM job on one GPU.

ENV=$HOME/anaconda3/envs/openmmlab/bin/python3    # same layout on gate1/gate2 and R3
DATADIR=./data
SEED=0

# candidate time spans (seconds) for TiSASRec on KuaiRand, used by both vanilla and proposed
KUAIRAND_TIME_SPANS=(2048)

# R3 differs from gate1/gate2: one partition "gpu", a 1-hour default time limit and enforced
# CPU/memory limits. These options override the #SBATCH lines in SLURM_SCRIPT.
SBATCH_ARGS=()
MAX_SUBMIT=20    # jobs per user that may be queued or running at once (gate2)
if sinfo -h -o %R | grep -qx gpu; then
    SBATCH_ARGS=(--partition=gpu --time=3-00:00:00 --cpus-per-task=4 --mem=64G)
    MAX_SUBMIT=4
elif [ -n "${PARTITION:-}" ]; then
    # gate2: override the default partition list (gpu1-gpu5, any free GPU), e.g. PARTITION=gpu2,gpu6
    SBATCH_ARGS=(--partition=$PARTITION)
fi

# backbone hyperparameters, identical to report.sh
COMMON="--seed=$SEED --epochs=500 --recdim=128 --batch-size=32384 --contrast-size=16 --lr=0.001"
ATTN="--depth=2 --max-seq-len=50 --dropout=0.2 --n-heads=1"

DATASETS=(micro_video ml-1m kuairand)

# dataset-specific backbone hyperparameters: sets `bsarec` and `time_spans`
dataset_params() {
    case $1 in
        micro_video) bsarec="--alpha=0.7 --c=1"; time_spans=(512) ;;
        ml-1m)       bsarec="--alpha=0.9 --c=5"; time_spans=(2048) ;;
        kuairand)    bsarec="--alpha=0.9 --c=1"; time_spans=("${KUAIRAND_TIME_SPANS[@]}") ;;
    esac
}


# Fills `experiments` with every proposed run. Step 2 trains them; step 3 passes tune_eta.py as $1
# to evaluate exactly the same configurations from their checkpoints.
proposed_experiments() {
    local cf=${1:-debiased_cf.py} seq=${1:-debiased_seq_rec.py} tisas=${1:-debiased_seq_rec_tisasrec.py}
    local dataset time_span

    experiments=()
    for dataset in "${DATASETS[@]}"; do
        dataset_params $dataset

        experiments+=("./$cf --dataset=$dataset --model-name=mf $COMMON --tau=0.1")
        experiments+=("./$seq --dataset=$dataset --model-name=grurec $COMMON --depth=2 --tau=0.1")
        experiments+=("./$seq --dataset=$dataset --model-name=sasrec $COMMON $ATTN --tau=0.1")
        experiments+=("./$seq --dataset=$dataset --model-name=fearec $COMMON $ATTN --tau=0.1")
        experiments+=("./$seq --dataset=$dataset --model-name=bsarec $COMMON $ATTN $bsarec --tau=0.1")
        for time_span in "${time_spans[@]}"; do
            experiments+=("./$tisas --dataset=$dataset --model-name=tisasrec $COMMON $ATTN --time-span=$time_span --tau=0.1")
        done
    done
}


read -r -d '' SLURM_SCRIPT<<'EOF'
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --partition=gpu1,gpu2,gpu3,gpu4,gpu5
##
#SBATCH --job-name=PopBias
#SBATCH -o logs/s_%j.out
#SBATCH -e logs/s_%j.err
##
#SBATCH --gres=gpu:2

hostname
date
check_jobs() {
    jobs -r | wc -l
}
MAX_JOBS=2
COUNTER=0
experiments=(

EOF

read -r -d '' EXECUTER<<'EOF'
)
for index in ${!experiments[*]}; do

    while [ "$(check_jobs)" -ge "$MAX_JOBS" ]; do
        echo "Max nodes ($MAX_JOBS) running. Waiting..."
        sleep 1m
    done

    GPU_ID=$(( COUNTER % 2 ))
    export CUDA_VISIBLE_DEVICES=$GPU_ID

    # each run also gets its own log file, whose first line is the command
    LOG=logs/s_${SLURM_JOB_ID}_${index}.log
    echo "Launching on GPU $GPU_ID: ($LOG)"
    echo ${experiments[$index]} | tee $LOG
    ${experiments[$index]} >> $LOG 2>&1 &

    (( COUNTER++ ))
    sleep 5

done
wait

EOF


submit_runner() {
    # PARALLEL runs at once on PARALLEL GPUs per job (default 1)
    local P=${PARALLEL:-1}
    local executer=${EXECUTER//'COUNTER % 2'/"COUNTER % $P"}
    sed -i.bak -e "s/^MAX_JOBS=2$/MAX_JOBS=$P/" -e "s/^#SBATCH --gres=gpu:2$/#SBATCH --gres=gpu:$P/" \
        -e "s/^#SBATCH --ntasks-per-node=2$/#SBATCH --ntasks-per-node=$P/" $RUNNER && rm -f $RUNNER.bak
    echo "$executer" >> $RUNNER
    chmod +x $RUNNER

    while true; do
        JOB_COUNT=$(squeue -h -u "$USER" | wc -l)

        if [ "$JOB_COUNT" -ge "$MAX_SUBMIT" ]; then
            echo "Max jobs ($MAX_SUBMIT) running. Waiting..."
            sleep 1m
        else
            echo "Job count is $JOB_COUNT, submitting new jobs..."
            break
        fi
    done

    sbatch "${SBATCH_ARGS[@]}" $RUNNER
    rm $RUNNER
}


# One experiment per SLURM job on one GPU (user rule, 2026-12-16): independent runs go in parallel jobs, never
# one after another inside a job. CHUNK / PARALLEL override this only when explicitly asked for.
submit_experiments() {
    local index COUNTER=0
    RUNNER=runner_$$.sh    # separate name per launcher, so two steps can be submitted at once
    mkdir -p logs

    for index in ${!experiments[*]}; do
        if [ "$COUNTER" -eq 0 ]; then
            echo "$SLURM_SCRIPT" > $RUNNER
        fi

        echo "\"$ENV -u ${experiments[$index]} --data-path=$DATADIR\"" >> $RUNNER
        (( COUNTER++ ))

        if [ "$COUNTER" -eq "${CHUNK:-1}" ]; then
            submit_runner
            COUNTER=0
            sleep 1
        fi
    done

    if [ "$COUNTER" -gt 0 ]; then
        submit_runner
    fi
}
