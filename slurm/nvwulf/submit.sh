#!/bin/bash
# Submit one NVwulf job with the personal settings of slurm/nvwulf/env.local.sh
# (account, scratch log directory, optional failure mail). From the repo root:
#   slurm/nvwulf/submit.sh [sbatch options] slurm/nvwulf/<script>.slurm [script args]
# Options given here come after the defaults, so they win (e.g. -o, -e).
set -e
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
ENV_FILE=$REPO/slurm/nvwulf/env.local.sh
[ -f "$ENV_FILE" ] || { echo "missing $ENV_FILE - copy slurm/nvwulf/env.example.sh and fill it in" >&2; exit 1; }
source "$ENV_FILE"
: "${NV_ACCOUNT:?not set in env.local.sh}"
: "${NV_SCRATCH:?not set in env.local.sh}"
mkdir -p "$NV_SCRATCH/logs"
cd "$REPO"
export NV_REPO=$REPO
exec sbatch -A "$NV_ACCOUNT" -o "$NV_SCRATCH/logs/%x_%j.out" -e "$NV_SCRATCH/logs/%x_%j.err" \
    ${NV_MAIL:+--mail-user="$NV_MAIL" --mail-type=FAIL} "$@"
