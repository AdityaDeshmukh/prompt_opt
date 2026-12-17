#!/bin/bash
# Direct multi-objective fine-tuning (mo_llm/): runs line SLURM_ARRAY_TASK_ID+1 of
# a job file, one shell command per line (each a `python -m mo_llm.<...>` call;
# lines may chain several with &&). Blank lines and # comments are skipped.
#
#   sbatch --array=0-N --export=ALL,MO_JOBS=/u/ad11/prompt_opt/slurm/mo_llm_<stage>_jobs.txt slurm/mo_llm.slurm
#   (1.5B: add the same --constraint to the command and to MO_SBATCH_ARGS so resubmissions keep it)
#
# Environment: /scratch/ad11/envs/mo_rl, a venv layered on prompt_opt_v3
# (--system-site-packages) that adds trl==1.19.0, datasets, accelerate, peft.
# Rebuild after a scratch purge with slurm/mo_llm_env.sh.
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --job-name=mo_llm
#SBATCH --partition=secondary,scavenger
#SBATCH --exclude=ccc0215,ccc0287,ccc0478,ccc0232,ccc0233,ccc0234,ccc0235,ccc0236,ccc0423,ccc0351,ccc0333,ccc0496,ccc0497,ccc0499,ccc0422
#SBATCH --prefer=H100|h100|h200|rtx6000b
#SBATCH --requeue
#SBATCH --output=/u/ad11/prompt_opt/logs/%x_%A_%a.out
#SBATCH --error=/u/ad11/prompt_opt/logs/%x_%A_%a.err

PY=/scratch/ad11/envs/mo_rl/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export VLLM_LOGGING_LEVEL=WARNING
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HOME=/scratch/ad11/hf_cache
export HF_HUB_OFFLINE=1  # everything is pre-downloaded; never hit the Hub from a compute node
export TOKENIZERS_PARALLELISM=false
# TRL takes the first free port of a fixed list (29500, 23456, ...) for its
# single-process group; two jobs starting together on one node race for it
# (EADDRINUSE, pilot task 7 on 2026-12-03). A per-job port avoids the race.
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 30000))
export PATH=/scratch/ad11/envs/mo_rl/bin:$PATH
cd /u/ad11/prompt_opt

LINE=$(grep -v '^\s*#' "${MO_JOBS:?set MO_JOBS}" | grep -v '^\s*$' | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
[ -z "$LINE" ] && { echo "no line $((SLURM_ARRAY_TASK_ID + 1)) in $MO_JOBS"; exit 1; }
echo "[$(date)] node=${SLURMD_NODENAME} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) restart=${SLURM_RESTART_COUNT:-0}"
echo "[$(date)] ${LINE}"

# Same preflight as the prompt-optimization chains: a GPU that cannot initialize,
# or a full /dev/shm or /tmp (vLLM cannot create its lock), fails within seconds.
if ! timeout 180 $PY -c "
import shutil, multiprocessing, torch
assert all(shutil.disk_usage(d).free > 2**30 for d in ('/dev/shm', '/tmp'))
multiprocessing.Lock()
torch.zeros(1).cuda(); torch.cuda.synchronize()" 2>/dev/null; then
    excl=${MO_EXCLUDE:-$(grep -oP '(?<=^#SBATCH --exclude=).*' /u/ad11/prompt_opt/slurm/mo_llm.slurm)},${SLURMD_NODENAME}
    echo "[$(date)] preflight FAILED on ${SLURMD_NODENAME}"
    n=${MO_PREFLIGHT_RETRIES:-0}
    if [ "$n" -lt 3 ]; then
        sbatch --array=${SLURM_ARRAY_TASK_ID} ${MO_SBATCH_ARGS} --exclude="$excl" \
            --export=ALL,MO_JOBS=${MO_JOBS},MO_EXCLUDE=${excl},MO_PREFLIGHT_RETRIES=$((n + 1)) \
            /u/ad11/prompt_opt/slurm/mo_llm.slurm && echo "[$(date)] resubmitted excluding ${SLURMD_NODENAME}"
    fi
    exit 1
fi

# Stop before the 4-hour limit and resubmit this line; training resumes from its
# last full checkpoint (mo_llm/train.py), finished stages are skipped. Extra
# sbatch flags (e.g. a GPU constraint) are carried over in MO_SBATCH_ARGS.
timeout --kill-after=120 ${MO_TIMEOUT:-13500} bash -c "$LINE"
rc=$?
echo "[$(date)] exit ${rc}"
if [ $rc -eq 124 ] || [ $rc -eq 137 ]; then
    n=${MO_RESUBMITS:-0}
    if [ "$n" -lt 6 ]; then
        sbatch --array=${SLURM_ARRAY_TASK_ID} ${MO_SBATCH_ARGS} ${MO_EXCLUDE:+--exclude=$MO_EXCLUDE} \
            --export=ALL,MO_JOBS=${MO_JOBS},MO_RESUBMITS=$((n + 1)) \
            /u/ad11/prompt_opt/slurm/mo_llm.slurm && echo "[$(date)] time limit: resubmitted (${n})"
    fi
fi
exit $rc
