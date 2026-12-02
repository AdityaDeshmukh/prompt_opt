#!/bin/bash
# Fine-tune the Shakespeare style classifier (analysis/train_style_classifier.py).
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=tst_styleclf
#SBATCH --partition=secondary,scavenger
#SBATCH --exclude=ccc0089,ccc0090,ccc0215,ccc0286,ccc0287,ccc0478,ccc0232,ccc0233,ccc0234,ccc0235,ccc0236
#SBATCH --prefer=H100|h100|h200|rtx6000b
#SBATCH --output=/u/ad11/prompt_opt/logs/%x_%j.out
#SBATCH --error=/u/ad11/prompt_opt/logs/%x_%j.err
cd /u/ad11/prompt_opt
export HF_HOME=/scratch/ad11/hf_cache PYTHONUNBUFFERED=1
/u/ad11/miniconda3/envs/prompt_opt_v3/bin/python analysis/train_style_classifier.py --task shakespeare_xu \
    --labels modern shakespeare --out /u/ad11/prompt_opt/style_classifiers/shakespeare-xu-bert-base-cased
