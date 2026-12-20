#!/bin/bash
###############################################################################
# NVwulf port of slurm/eval_full.slurm (the paper's final-eval protocol, v6
# settings): one array task = one (checkpoint step, task-LM seed) line of
# slurm/nvwulf/eval_jobs.txt, for one run.
#
#   slurm/nvwulf/submit.sh --array=0-11 slurm/nvwulf/eval_full_nvwulf.slurm CAMPAIGN ARM RUN_SEED TASK
#
# Same python command as eval_full.slurm with EVAL_CAMPAIGN=v6_<task>,
# EVAL_DECODE=sample, EVAL_RANDOM_SEED=seed (what train_v6.slurm submits):
# 20-point lambda grid, scorer_dtype=float32, vllm_seed = line's seed, prompts
# drawn with random_seed = the same seed. Changes: NVwulf paths; the training
# seed of the run is an argument (eval_full.slurm hard-codes seed0).
# Env: NV_EVAL_EXTRA (e.g. "max_size=50" for a smoke test), NV_EVAL_SUBDIR.
###############################################################################
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --partition=h200x4,b40x4
#SBATCH --job-name=rr_eval

source "${NV_REPO:-$SLURM_SUBMIT_DIR}/slurm/nvwulf/common.sh" || exit 1
cd "$NV_REPO" || exit 1
CAMPAIGN=$1; ARM=$2; RUN_SEED=$3; TASK=$4
JOBS=${NV_EVAL_JOBS:-$NV_REPO/slurm/nvwulf/eval_jobs.txt}
read -r STEP SEED < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOBS")
[ -z "$STEP" ] && { echo "no job line for task ${SLURM_ARRAY_TASK_ID}"; exit 1; }
GRID="[0.0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95]"
EXTRA=${NV_EVAL_EXTRA:-}
SUBDIR=${NV_EVAL_SUBDIR:-test_full}

source "$NV_REPO/slurm/grpo_arms.sh"
source "$NV_REPO/slurm/nvwulf/tasks_nvwulf.sh"   # slurm/tasks.sh + the E4 summarization task
read -r ALGO ALGO_ARGS < <(arm_args "$ARM") || { echo "unknown arm $ARM"; exit 1; }
TASK_ARGS="reward_constraint=expectation constraint_kappa=5.0 $(task_args "$TASK")" || exit 1

RUN=${CAMPAIGN}_${ARM}_seed${RUN_SEED}
RUN_DIR=$NV_SCRATCH/outputs/${CAMPAIGN}/${RUN}
CKPT=${RUN_DIR}/ckpt/ckpt.step.${STEP}.pth
ARCHIVE_DIR=$NV_ARCHIVE_ROOT/${CAMPAIGN}/${RUN}/${SUBDIR}
OUT=${RUN_DIR}/${SUBDIR}/output.step.${STEP}.seed${SEED}.json
mkdir -p "$ARCHIVE_DIR"
[ -f "$CKPT" ] || { echo "[$(date)] missing $CKPT"; exit 1; }
if [ -f "${ARCHIVE_DIR}/$(basename "$OUT")" ] && [ -z "$EXTRA" ]; then
    echo "[$(date)] already done: ${ARCHIVE_DIR}/$(basename "$OUT")"; exit 0
fi
echo "[$(date)] ${RUN} step=${STEP} seed=${SEED} node=${SLURMD_NODENAME} part=${SLURM_JOB_PARTITION} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
t0=$(date +%s)
$PY run_eval.py \
        algo=${ALGO} ${ALGO_ARGS} \
        random_seed=${SEED} report_to_wandb=false eval_decode=sample ${TASK_ARGS} \
        device=cuda:0 device_scorer=cuda:0 \
        task_lm_backend=vllm vllm_seed=${SEED} \
        scorer_dtype=float32 \
        "eval_lmbdas=${GRID}" eval_subdir=${SUBDIR} \
        save_dir=${RUN_DIR} checkpoint_path=${CKPT} ${EXTRA}
rc=$?
echo "[$(date)] eval wall $(( $(date +%s) - t0 ))s rc=$rc"
[ $rc -eq 0 ] && [ -f "$OUT" ] && cp -f "$OUT" "$ARCHIVE_DIR/" && echo "[$(date)] archived -> ${ARCHIVE_DIR}/$(basename "$OUT")"
exit $rc
