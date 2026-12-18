#!/bin/bash
###############################################################################
# E4 "no-RL" point: the summarization task LM with the training instruction
# and an EMPTY style hint (no policy, no training), scored like run_eval.py.
# Same script as E2 (experiments/e2_empty_hint.py), task = summ_cnndm.
#   slurm/nvwulf/submit.sh slurm/nvwulf/e4_empty_hint.slurm TASK VLLM_SEED [hydra overrides...]
# Output: $NV_SCRATCH/results_nvwulf/E4/empty_hint/TASK/empty_hint.seedS.json
# ("content" = quality, "style" = brevity there.)
###############################################################################
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --partition=h200x4,b40x4
#SBATCH --job-name=rr_e4eh
source "${NV_REPO:-$SLURM_SUBMIT_DIR}/slurm/nvwulf/common.sh" || exit 1
source $NV_REPO/slurm/nvwulf/tasks_nvwulf.sh
cd "$NV_REPO" || exit 1
TASK=$1; SEED=$2; shift 2
TASK_ARGS=$(task_args "$TASK") || exit 1
echo "[$(date)] E4 empty hint task=$TASK seed=$SEED node=${SLURMD_NODENAME} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
t0=$(date +%s)
$PY experiments/e2_empty_hint.py --out "$NV_SCRATCH/results_nvwulf/E4/empty_hint/$TASK" -- \
    $TASK_ARGS device=cuda:0 device_scorer=cuda:0 report_to_wandb=false \
    task_lm_backend=vllm vllm_seed=$SEED random_seed=$SEED scorer_dtype=float32 "$@"
rc=$?
echo "[$(date)] wall $(( $(date +%s) - t0 ))s rc=$rc"
exit $rc
