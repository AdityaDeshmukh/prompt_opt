#!/bin/bash
###############################################################################
# E1: instruct-model baseline, no training (experiments/instruct_baseline.py).
#   slurm/nvwulf/submit.sh slurm/nvwulf/e1_instruct.slurm MODEL TASK TEMP [MAX_SIZE]
# MAX_SIZE (optional) = first N test sources, for a smoke test.
###############################################################################
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --partition=h200x4,b40x4
#SBATCH --job-name=rr_e1
source "${NV_REPO:-$SLURM_SUBMIT_DIR}/slurm/nvwulf/common.sh" || exit 1
cd "$NV_REPO" || exit 1
MODEL=$1; TASK=$2; TEMP=${3:-1.0}; MS=${4:-}
echo "[$(date)] E1 model=$MODEL task=$TASK T=$TEMP max_size=${MS:-all} node=${SLURMD_NODENAME} part=${SLURM_JOB_PARTITION} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
t0=$(date +%s)
$PY experiments/instruct_baseline.py --model "$MODEL" --task "$TASK" --temperature "$TEMP" \
    ${MS:+--max_size $MS} --out "$NV_SCRATCH/results_nvwulf/E1"
rc=$?
echo "[$(date)] E1 wall $(( $(date +%s) - t0 ))s rc=$rc"
exit $rc
