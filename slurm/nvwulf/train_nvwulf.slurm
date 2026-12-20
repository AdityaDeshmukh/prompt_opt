#!/bin/bash
###############################################################################
# NVwulf port of slurm/train_v6.slurm: one training run = one (task, arm, seed).
#
#   slurm/nvwulf/submit.sh -p h200x4-long --time=2-00:00:00 \
#          slurm/nvwulf/train_nvwulf.slurm paradetox rrebel_huber_std 1
#
# Kept from train_v6.slurm: the exact python command line and hyper-parameters,
# the resume chain (EXIT trap -> resubmit from the newest checkpoint), the
# no-progress retry budget, the STOP file, the GPU preflight, the checkpoint
# mirror, and the hand-off to the final evaluation.
# Changed: paths (NVwulf scratch / home; personal settings in env.local.sh, see
# env.example.sh), partitions (NVwulf names), arm table
# shared with eval (slurm/grpo_arms.sh, same values as train_v6.slurm), no
# Illinois --exclude / --prefer / bad-node list, no W&B, one run per job instead
# of a 12-way array, and the walltime defaults to whatever -p/--time asked for
# (long allocations = fewer resumes = fewer Adam restarts, since the optimizer
# state is not checkpointed; see AUDIT.md).
#
# Env knobs (all optional):
#   NV_MAX_STEPS   default 12000
#   NV_EXTRA       extra hydra overrides appended last (e.g. "max_size=50"); must not
#                  repeat a key set below (hydra rejects duplicate overrides)
#   NV_EVAL_STEPS  default 500 (as train_v6.slurm);  NV_SAVE_STEPS default 150 (config)
#   NV_CAMPAIGN    default nv_<task>   (output dir name)
#   NV_SMOKE=1     smoke test: no resubmit, no final eval
#   NV_FINAL_EVAL  default 1; 0 = do not submit eval_full_nvwulf.slurm at the end
#   NV_EVAL_JOBS   "STEP SEED" list for the final eval array (default slurm/nvwulf/eval_jobs.txt)
#   NV_EVAL_EXTRA  extra overrides for the final eval (e.g. the E2 task-LM settings)
#   NV_PARTS       partitions for resubmits, ':'-separated (default: the one this
#                  cycle ran on). ':' because sbatch --export splits on commas.
#   touch $NV_SCRATCH/STOP_NV   -> every chain stops at the end of its cycle
###############################################################################
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --job-name=rr_train

source "${NV_REPO:-$SLURM_SUBMIT_DIR}/slurm/nvwulf/common.sh" || exit 1
cd "$NV_REPO" || exit 1

TASK=$1; ARM=$2; SEED=$3
[ -z "$TASK" ] || [ -z "$ARM" ] || [ -z "$SEED" ] && { echo "usage: train_nvwulf.slurm TASK ARM SEED"; exit 1; }
MAX_STEPS=${NV_MAX_STEPS:-12000}
MAX_NOPROGRESS_RETRIES=3
EXTRA=${NV_EXTRA:-}
EVAL_STEPS=${NV_EVAL_STEPS:-500}
SAVE_STEPS=${NV_SAVE_STEPS:-150}
SMOKE=${NV_SMOKE:-0}
FINAL_EVAL=${NV_FINAL_EVAL:-1}
ACCOUNT=${SLURM_JOB_ACCOUNT:-$NV_ACCOUNT}
PART=$(echo "${NV_PARTS:-$SLURM_JOB_PARTITION}" | tr ':' ',')

source "$NV_REPO/slurm/nvwulf/tasks_nvwulf.sh"   # slurm/tasks.sh + the E4 summarization task
source "$NV_REPO/slurm/grpo_arms.sh"
TASK_ARGS=$(task_args "$TASK") || exit 1
read -r ALGO ALGO_ARGS < <(arm_args "$ARM") || { echo "unknown arm $ARM"; exit 1; }

CAMPAIGN=${NV_CAMPAIGN:-nv_${TASK}}
RUN=${CAMPAIGN}_${ARM}_seed${SEED}
RUN_DIR=$NV_SCRATCH/outputs/${CAMPAIGN}/${RUN}
CKPT_DIR=${RUN_DIR}/ckpt
EVAL_DIR=${RUN_DIR}/eval
ARCHIVE_DIR=$NV_ARCHIVE_ROOT/${CAMPAIGN}/${RUN}
STOP_FILE=$NV_SCRATCH/STOP_NV
RETRY_FILE=${RUN_DIR}/.noprogress_count
mkdir -p "${RUN_DIR}" "${ARCHIVE_DIR}/eval"

# Walltime of THIS allocation -> python timeout that leaves 20 min for the trap.
WALL_MIN=$(squeue -h -j "$SLURM_JOB_ID" -o %l | awk -F'[-:]' '
    NF==4{print $1*1440+$2*60+$3} NF==3{print $1*60+$2} NF==2{print $1}')
WALL_STR=$(squeue -h -j "$SLURM_JOB_ID" -o %l)
TIMEOUT_S=$(( WALL_MIN * 60 - 1200 ))
[ "$TIMEOUT_S" -lt 600 ] && TIMEOUT_S=$(( WALL_MIN * 60 - 120 ))

if [ -f "$STOP_FILE" ]; then
    echo "[$(date)] ${RUN}: STOP_NV present at start - exiting without running"; exit 0
fi

latest_step() {  # highest checkpoint step, or 0
    local f; f=$(ls -1v ${CKPT_DIR}/ckpt.step.*.pth 2>/dev/null | tail -1)
    [ -z "$f" ] && { echo 0; return; }
    basename "$f" | sed -E 's/ckpt\.step\.([0-9]+)\.pth/\1/'
}

submit_final_eval() {
    [ "$SMOKE" = "1" ] || [ "$FINAL_EVAL" != "1" ] && return 0
    # NV_EVAL_JOBS / NV_EVAL_EXTRA reach the eval array through sbatch's default --export=ALL
    local n; n=$(grep -c . "${NV_EVAL_JOBS:-$NV_REPO/slurm/nvwulf/eval_jobs.txt}")
    sbatch -A "$ACCOUNT" --array=0-$((n - 1)) -o "$NV_LOGS/%x_%A_%a.out" -e "$NV_LOGS/%x_%A_%a.err" \
        "$NV_REPO/slurm/nvwulf/eval_full_nvwulf.slurm" "$CAMPAIGN" "$ARM" "$SEED" "$TASK" \
        && touch "${RUN_DIR}/.final_eval_submitted"
}

archive_cycle() {
    local n=0
    if [ -d "$EVAL_DIR" ]; then
        cp -u ${EVAL_DIR}/outputs.step.*.json "${ARCHIVE_DIR}/eval/" 2>/dev/null
        n=$(ls -1 ${ARCHIVE_DIR}/eval/outputs.step.*.json 2>/dev/null | wc -l)
    fi
    echo "[$(date)] ${RUN}: archived ${n} eval JSONs -> ${ARCHIVE_DIR}"
}

START_STEP=$(latest_step)
if [ "$START_STEP" -ge "$MAX_STEPS" ]; then
    echo "[$(date)] ${RUN}: already at ${START_STEP} >= ${MAX_STEPS} - nothing to do"
    [ -f "${RUN_DIR}/.final_eval_submitted" ] || submit_final_eval
    exit 0
fi
_retries=$(cat "$RETRY_FILE" 2>/dev/null || echo 0)
if [ "$_retries" -gt "$MAX_NOPROGRESS_RETRIES" ]; then
    echo "[$(date)] ${RUN}: no-progress budget already exhausted (${_retries}) - standing down"; exit 0
fi

resubmit() {  # sbatch with time-bounded retries (rides out a slurmctld outage)
    local deadline=$(( $(date +%s) + 900 )) wait=30 k=0
    while [ "$(date +%s)" -lt "$deadline" ]; do
        k=$((k + 1))
        sbatch -A "$ACCOUNT" -p "$PART" --time="$WALL_STR" -o "$NV_LOGS/%x_%j.out" -e "$NV_LOGS/%x_%j.err" \
            --export=ALL,NV_MAX_STEPS="$MAX_STEPS",NV_SMOKE="$SMOKE",NV_FINAL_EVAL="$FINAL_EVAL",NV_EVAL_STEPS="$EVAL_STEPS",NV_SAVE_STEPS="$SAVE_STEPS",NV_PARTS="${NV_PARTS:-}" \
            "$NV_REPO/slurm/nvwulf/train_nvwulf.slurm" "$TASK" "$ARM" "$SEED" && return 0
        echo "[$(date)] ${RUN}: sbatch attempt ${k} failed, retrying in ${wait}s"
        sleep "$wait"; wait=$(( wait * 2 )); [ "$wait" -gt 120 ] && wait=120
    done
    echo "[$(date)] ${RUN}: ALL sbatch attempts failed over 15min - chain ends here"
    date +"%Y-%m-%dT%H:%M:%S%z chain died: sbatch unreachable for 15min" > "${RUN_DIR}/.chain_died"
    return 1
}

resubmit_decision() {
    local end_step retries
    end_step=$(latest_step)
    archive_cycle
    echo "[$(date)] ${RUN}: cycle ended at step ${end_step} (started ${START_STEP})"
    echo "$(date +%s) ${SLURM_JOB_ID} ${START_STEP} ${end_step} ${SLURMD_NODENAME}" >> "${RUN_DIR}/cycles.log"
    [ "$SMOKE" = "1" ] && { echo "[$(date)] ${RUN}: smoke test - no resubmit"; return; }
    if [ -f "$STOP_FILE" ]; then echo "[$(date)] ${RUN}: STOP_NV present - not resubmitting"; return; fi
    if [ "$end_step" -ge "$MAX_STEPS" ]; then
        echo "[$(date)] ${RUN}: reached ${MAX_STEPS} - done"
        submit_final_eval && echo "[$(date)] ${RUN}: submitted final eval" \
            || echo "[$(date)] ${RUN}: final eval sbatch FAILED - submit eval_full_nvwulf.slurm by hand"
        return
    fi
    if [ "$end_step" -gt "$START_STEP" ]; then
        rm -f "$RETRY_FILE"; echo "[$(date)] ${RUN}: progress ${START_STEP}->${end_step}"
        resubmit; return
    fi
    if [ "$PREEMPTED" = "1" ]; then
        echo "[$(date)] ${RUN}: got TERM (scancel or requeue) - not resubmitting"; return
    fi
    retries=$(( $(cat "$RETRY_FILE" 2>/dev/null || echo 0) + 1 ))
    if [ "$retries" -le "$MAX_NOPROGRESS_RETRIES" ]; then
        echo "$retries" > "$RETRY_FILE"
        echo "[$(date)] ${RUN}: NO progress (retry ${retries}/${MAX_NOPROGRESS_RETRIES})"
        resubmit
    else
        echo "[$(date)] ${RUN}: no progress after ${MAX_NOPROGRESS_RETRIES} retries - GIVING UP (investigate!)"
    fi
}

# GPU preflight: a GPU that cannot be initialised fails the cycle in seconds.
# Failures are counted: a broken Python env also fails here, on every node, and an
# unbounded resubmit would loop (seen 2026-12-12, when a scratch purge removed the
# env's stdlib). After 3 in a row the chain stands down.
PF_FILE=${RUN_DIR}/.preflight_fail_count
if ! timeout 180 $PY -c "import torch; torch.zeros(1).cuda(); torch.cuda.synchronize()" 2>/dev/null; then
    pf=$(( $(cat "$PF_FILE" 2>/dev/null || echo 0) + 1 )); echo "$pf" > "$PF_FILE"
    echo "[$(date)] ${RUN}: GPU preflight FAILED on ${SLURMD_NODENAME} (${pf} in a row)"
    echo "$(date +%s) ${SLURMD_NODENAME}" >> "$NV_SCRATCH/bad_nodes.txt"
    [ "$pf" -ge 3 ] && { echo "[$(date)] ${RUN}: 3 preflight failures in a row - GIVING UP (check the env)"; exit 1; }
    [ "$SMOKE" = "1" ] || sbatch -A "$ACCOUNT" -p "$PART" --time="$WALL_STR" --exclude="$SLURMD_NODENAME" \
        -o "$NV_LOGS/%x_%j.out" -e "$NV_LOGS/%x_%j.err" \
        --export=ALL,NV_MAX_STEPS="$MAX_STEPS",NV_SMOKE="$SMOKE",NV_FINAL_EVAL="$FINAL_EVAL",NV_EVAL_STEPS="$EVAL_STEPS",NV_SAVE_STEPS="$SAVE_STEPS",NV_PARTS="${NV_PARTS:-}" \
        "$NV_REPO/slurm/nvwulf/train_nvwulf.slurm" "$TASK" "$ARM" "$SEED"
    exit 0
fi
rm -f "$PF_FILE"
PREEMPTED=0
trap 'PREEMPTED=1' TERM
trap resubmit_decision EXIT

CKPT_ARG=""
[ "$START_STEP" -gt 0 ] && CKPT_ARG="checkpoint_path=${CKPT_DIR}/ckpt.step.${START_STEP}.pth"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "[$(date)] ${RUN}: arm=${ARM} algo=${ALGO} args='${ALGO_ARGS}' part=${SLURM_JOB_PARTITION} resubmit_parts=${PART} acct=${ACCOUNT} node=${SLURMD_NODENAME} gpu=${GPU} wall=${WALL_STR} timeout=${TIMEOUT_S}s resuming from step ${START_STEP} (target ${MAX_STEPS}) extra='${EXTRA}'"

# Python command identical to train_v6.slurm, except report_to_wandb=false and
# max_train_steps / save_steps made explicit (defaults = the config's values),
# and NV_EXTRA appended (smoke tests only).
timeout $TIMEOUT_S $PY run_tst_multi_obj.py \
        algo=${ALGO} \
        random_seed=${SEED} \
        device=cuda:0 device_scorer=cuda:0 \
        task_lm_backend=vllm \
        eval_steps=${EVAL_STEPS} save_steps=${SAVE_STEPS} \
        run_name=${RUN} \
        save_dir=${RUN_DIR} \
        ckpt_mirror_dir=${ARCHIVE_DIR} \
        reward_constraint=expectation constraint_kappa=5.0 eval_decode=sample \
        report_to_wandb=false max_train_steps=${MAX_STEPS} \
        ${TASK_ARGS} \
        ${ALGO_ARGS} \
        ${CKPT_ARG} \
        ${EXTRA}
rc=$?
[ "$rc" -eq 124 ] && exit 0
exit $rc
