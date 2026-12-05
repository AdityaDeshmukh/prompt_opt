#!/bin/bash
# Direct multi-objective fine-tuning (mo_llm/): runs line SLURM_ARRAY_TASK_ID+1 of
# a job file, one shell command per line (each a `python -m mo_llm.<...>` call;
# lines may chain several with &&). Blank lines and # comments are skipped.
#
#   sbatch --array=0-N --export=ALL,MO_JOBS=/u/ad11/prompt_opt/slurm/mo_llm_<stage>_jobs.txt slurm/mo_llm.slurm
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
#SBATCH --exclude=ccc0089,ccc0090,ccc0215,ccc0286,ccc0287,ccc0478,ccc0232,ccc0233,ccc0234,ccc0235,ccc0236,ccc0423,ccc0351,ccc0333,ccc0496,ccc0497,ccc0499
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
    echo "[$(date)] preflight FAILED on ${SLURMD_NODENAME}; add it to --exclude and resubmit this task"
    exit 1
fi

bash -c "$LINE"
rc=$?
echo "[$(date)] exit ${rc}"
exit $rc
