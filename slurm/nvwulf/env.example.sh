# Personal NVwulf settings for the scripts in slurm/nvwulf/.
# Copy this file to slurm/nvwulf/env.local.sh (git-ignored, never committed) and
# replace the placeholders. common.sh (inside every job) and submit.sh read it.

# NetID on the cluster; used only to build the scratch path below.
export NV_NETID="<netid>"
# SLURM account for sbatch -A. NVwulf's `default` account cannot start jobs.
export NV_ACCOUNT="<slurm-account>"
# Scratch root: Python env (envs/rrebel), HF cache, outputs, archive, logs.
export NV_SCRATCH="/lustre/nvwulf/scratch/$NV_NETID/rrebel"

# Optional:
# export NV_PY="$NV_SCRATCH/envs/rrebel/bin/python"   # Python of the job env
# export NV_MAIL="<email>"                             # mail on job failure (submit.sh)
