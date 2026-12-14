# NVwulf paths and environment, sourced by every slurm/nvwulf/*.slurm script.
# Personal settings (SLURM account, scratch path) are not kept in the scripts:
# they come from slurm/nvwulf/env.local.sh, which is git-ignored. Copy
# env.example.sh to env.local.sh and fill it in; submit jobs with
# slurm/nvwulf/submit.sh from the repo root.
# Code lives in $NV_REPO (synced from a workstation, never edited on the cluster);
# everything large -- the Python env, the HF cache, checkpoints, eval JSONs, logs --
# lives on scratch, because home is a small quota (Aditya's 2026-07 campaign died
# when home filled up).
NV_REPO=${NV_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
if [ -f "$NV_REPO/slurm/nvwulf/env.local.sh" ]; then
    source "$NV_REPO/slurm/nvwulf/env.local.sh"
fi
: "${NV_ACCOUNT:?not set - copy slurm/nvwulf/env.example.sh to env.local.sh and fill it in}"
: "${NV_SCRATCH:?not set - copy slurm/nvwulf/env.example.sh to env.local.sh and fill it in}"
export NV_REPO NV_SCRATCH NV_ACCOUNT
PY=${NV_PY:-$NV_SCRATCH/envs/rrebel/bin/python}
NV_LOGS=$NV_SCRATCH/logs
# purge-proof-ish copy of the eval JSONs + the newest checkpoint of each run
# (ScoreTrainer mirrors the checkpoint there on every save)
NV_ARCHIVE_ROOT=${NV_ARCHIVE_ROOT:-$NV_SCRATCH/archive}

# same four variables as slurm/train_v6.slurm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export VLLM_LOGGING_LEVEL=WARNING
export VLLM_USE_FLASHINFER_SAMPLER=0
# HF cache on scratch, set explicitly (see the comment in train_v6.slurm)
export HF_HOME=$NV_SCRATCH/hf_cache
# Every model is pre-downloaded on the login node (slurm/nvwulf/predownload.py),
# so jobs never touch the network. The legacy single-name ids the code hard-codes
# ('roberta-large' in BERTScorer, 'bert-base-uncased') now 404 on the hub's xet
# download path; their cache dirs are symlinks to FacebookAI/roberta-large and
# google-bert/bert-base-uncased, verified to be the SAME commit (722cf37b...,
# 86b5e093...), so the content scorer is unchanged.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TMPDIR=$NV_SCRATCH/tmp
# W&B is off for every NVwulf run (task brief, rule 6)
export WANDB_MODE=disabled

# SLURM account (NV_ACCOUNT, from env.local.sh). The `default` account is blocked
# (QOS block_default, node=0), so every sbatch needs an explicit -A.

mkdir -p "$NV_LOGS" "$TMPDIR" "$NV_ARCHIVE_ROOT"
