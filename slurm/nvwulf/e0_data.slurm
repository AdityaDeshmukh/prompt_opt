#!/bin/bash
###############################################################################
# E0: rebuild the ParaDetox / Formality / Shakespeare data with the unchanged
# analysis/prepare_tasks.py (all three tasks, in order -- they share one RNG),
# then score copy / human-reference baselines with analysis/task_baselines.py
# and compare against the paper's numbers in results/task_baselines.json.
#   slurm/nvwulf/submit.sh slurm/nvwulf/e0_data.slurm
###############################################################################
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --partition=debug-h200x4
#SBATCH --job-name=rr_e0

source "${NV_REPO:-$SLURM_SUBMIT_DIR}/slurm/nvwulf/common.sh" || exit 1
cd "$NV_REPO" || exit 1
OUT=$NV_SCRATCH/results_nvwulf/E0; mkdir -p "$OUT"
echo "[$(date)] node=${SLURMD_NODENAME} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "compute-node internet: $(curl -s -o /dev/null -m 10 -w '%{http_code}' https://huggingface.co || echo none)"

# 1. keep the paper's reference numbers (task_baselines.py overwrites the file)
[ -f results/task_baselines.paper.json ] || cp results/task_baselines.json results/task_baselines.paper.json

# 2. regenerate all three tasks, unchanged script, full run
t0=$(date +%s)
$PY analysis/prepare_tasks.py 2>&1 | tee "$OUT/prepare_tasks.log" || { echo PREPARE_FAILED; exit 1; }
echo "prepare_tasks wall $(( $(date +%s) - t0 ))s"
wc -l data/paradetox/*.txt data/formality/*.txt data/shakespeare_xu/*.txt | tee "$OUT/line_counts.txt"
md5sum data/paradetox/*.txt data/formality/*.txt data/shakespeare_xu/*.txt > "$OUT/md5.txt"

# 3. baselines for the two tasks with public classifiers
t0=$(date +%s)
$PY analysis/task_baselines.py --tasks paradetox formality 2>&1 | tee "$OUT/task_baselines.log"
echo "task_baselines wall $(( $(date +%s) - t0 ))s"
cp results/task_baselines.json "$OUT/task_baselines.nvwulf.json"
cp results/task_baselines.paper.json results/task_baselines.json   # leave the repo file as the paper's

# 4. compare
$PY - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
paper = json.load(open("results/task_baselines.paper.json"))
mine = json.load(open(f"{out}/task_baselines.nvwulf.json"))
rows = [("paradetox", "copy", "style"), ("paradetox", "copy", "content"),
        ("paradetox", "reference", "content"), ("paradetox", "reference", "style"),
        ("formality", "copy", "style"), ("formality", "copy", "content")]
res = {}
for t, k, m in rows:
    p = paper.get(t, {}).get(k, {}).get(m); q = mine.get(t, {}).get(k, {}).get(m)
    d = None if p is None or q is None else abs(p - q)
    res[f"{t}.{k}.{m}"] = {"paper": p, "nvwulf": q, "absdiff": d, "pass": d is not None and d <= 0.01}
    print(f"{t:10s} {k:9s} {m:8s} paper={p} nvwulf={q} |diff|={d}")
for t in ("paradetox", "formality"):
    res[f"{t}.n"] = {"paper": paper.get(t, {}).get("n"), "nvwulf": mine.get(t, {}).get("n")}
json.dump(res, open(f"{out}/compare.json", "w"), indent=1)
print("E0_COMPARE_DONE")
PY
