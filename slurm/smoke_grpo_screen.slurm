#!/bin/bash
# 4-step smoke test of the GRPO screen arms (slurm/grpo_arms.sh) on Yelp with
# the expectation floor, through run_tst_multi_obj.py.
#   sbatch --export=ALL,SMOKE_ARMS="gs_dapo gs_ent200" slurm/smoke_grpo_screen.slurm
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --job-name=tst_gs_smoke
#SBATCH --partition=secondary,scavenger
#SBATCH --exclude=ccc0089,ccc0090,ccc0215,ccc0286,ccc0287,ccc0478,ccc0232,ccc0233,ccc0234,ccc0235,ccc0236,ccc0423
#SBATCH --prefer=H100|h100|h200|rtx6000b
#SBATCH --output=/u/ad11/prompt_opt/logs/%x_%j.out
#SBATCH --error=/u/ad11/prompt_opt/logs/%x_%j.err
cd /u/ad11/prompt_opt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export VLLM_LOGGING_LEVEL=WARNING VLLM_USE_FLASHINFER_SAMPLER=0 HF_HOME=/scratch/ad11/hf_cache
source slurm/grpo_arms.sh
PY=/u/ad11/miniconda3/envs/prompt_opt_v3/bin/python
for ARM in ${SMOKE_ARMS:-gs_dapo gs_ent200 gs_klfull}; do
    read -r ALGO ALGO_ARGS < <(arm_args "$ARM")
    SMOKE=/scratch/ad11/prompt_opt/outputs/gs_smoke/$ARM; rm -rf $SMOKE; mkdir -p $SMOKE
    echo "===== $ARM algo=$ALGO args=$ALGO_ARGS gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    $PY run_tst_multi_obj.py algo=$ALGO $ALGO_ARGS random_seed=0 device=cuda:0 device_scorer=cuda:0 \
        task_lm_backend=vllm report_to_wandb=false max_train_steps=4 eval_steps=3 save_steps=0 \
        print_every=1 print_examples=1 save_dir=$SMOKE \
        reward_constraint=expectation constraint_kappa=5.0 eval_decode=sample \
        || echo "FAILED $ARM rc=$?"
    ls $SMOKE/eval 2>/dev/null
done
