#!/bin/bash
###############################################################################
# E4 pilot: instruction baseline for summarization, no training
# (experiments/e4_pilot.py).
#   slurm/nvwulf/submit.sh slurm/nvwulf/e4_pilot.slurm DATASET [MAX_SIZE]
# DATASET = summ_xsum | summ_cnndm (data/<DATASET>/test.jsonl, from
# experiments/e4_prepare_data.py); MAX_SIZE = first N articles (smoke test).
###############################################################################
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --partition=h200x4,b40x4
#SBATCH --job-name=rr_e4pilot
source "${NV_REPO:-$SLURM_SUBMIT_DIR}/slurm/nvwulf/common.sh" || exit 1
cd "$NV_REPO" || exit 1
DS=$1; MS=${2:-}
echo "[$(date)] E4 pilot dataset=$DS max_size=${MS:-all} node=${SLURMD_NODENAME} part=${SLURM_JOB_PARTITION} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
t0=$(date +%s)
$PY experiments/e4_pilot.py --dataset "$DS" ${MS:+--max_size $MS} --out "$NV_SCRATCH/results_nvwulf/E4/pilot"
rc=$?
echo "[$(date)] E4 pilot wall $(( $(date +%s) - t0 ))s rc=$rc"
exit $rc
