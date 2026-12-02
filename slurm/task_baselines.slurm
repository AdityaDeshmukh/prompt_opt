#!/bin/bash
# Copy / human-reference reference points for every task (analysis/task_baselines.py).
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=tst_baselines
#SBATCH --partition=secondary,scavenger
#SBATCH --exclude=ccc0089,ccc0090,ccc0215,ccc0286,ccc0287,ccc0478,ccc0232,ccc0233,ccc0234,ccc0235,ccc0236
#SBATCH --output=/u/ad11/prompt_opt/logs/%x_%j.out
#SBATCH --error=/u/ad11/prompt_opt/logs/%x_%j.err
cd /u/ad11/prompt_opt
export HF_HOME=/scratch/ad11/hf_cache PYTHONUNBUFFERED=1
/u/ad11/miniconda3/envs/prompt_opt_v3/bin/python analysis/task_baselines.py
