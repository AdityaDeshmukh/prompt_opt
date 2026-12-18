#!/bin/bash
###############################################################################
# E2 "no-RL" point: task LM + the run's instruction/template, EMPTY style hint.
#   slurm/nvwulf/submit.sh slurm/nvwulf/e2_empty_hint.slurm OUT_TAG VLLM_SEED [hydra overrides...]
# Output: $NV_SCRATCH/results_nvwulf/E2/empty_hint/OUT_TAG/empty_hint.seedS.json
###############################################################################
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --partition=h200x4,b40x4
#SBATCH --job-name=rr_e2eh
source "${NV_REPO:-$SLURM_SUBMIT_DIR}/slurm/nvwulf/common.sh" || exit 1
source $NV_REPO/slurm/tasks.sh
cd "$NV_REPO" || exit 1
TAG=$1; SEED=$2; shift 2
echo "[$(date)] E2 empty hint tag=$TAG seed=$SEED node=${SLURMD_NODENAME} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
t0=$(date +%s)
$PY experiments/e2_empty_hint.py --out "$NV_SCRATCH/results_nvwulf/E2/empty_hint/$TAG" -- \
    $(task_args paradetox) device=cuda:0 device_scorer=cuda:0 report_to_wandb=false \
    task_lm_backend=vllm vllm_seed=$SEED random_seed=$SEED scorer_dtype=float32 "$@"
rc=$?
echo "[$(date)] wall $(( $(date +%s) - t0 ))s rc=$rc"
exit $rc
