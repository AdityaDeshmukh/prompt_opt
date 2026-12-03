#!/bin/bash
# Rebuild the mo_llm environment (lives on /scratch, which gets purged).
# A venv layered on prompt_opt_v3 (torch 2.11+cu130, transformers 5.14.1, vllm 0.25.1),
# so the prompt-optimization env is never modified.
set -e
export PIP_CACHE_DIR=/scratch/ad11/pip_cache
/u/ad11/miniconda3/envs/prompt_opt_v3/bin/python -m venv --system-site-packages /scratch/ad11/envs/mo_rl
/scratch/ad11/envs/mo_rl/bin/pip install "trl==1.19.0" "datasets==5.2.0" "accelerate==1.16.0" "peft==0.22.0"
# Models and data (HF_HOME on scratch):
HF_HOME=/scratch/ad11/hf_cache HF_HUB_DISABLE_XET=1 /scratch/ad11/envs/mo_rl/bin/python -c "
from huggingface_hub import snapshot_download as s
for r in ['Ray2333/gpt2-large-helpful-reward_model','Ray2333/gpt2-large-harmless-reward_model',
          'Qwen/Qwen2.5-0.5B-Instruct','Qwen/Qwen2.5-1.5B-Instruct']:
    s(r, allow_patterns=['*.json','*.safetensors','*.txt','merges.txt','vocab.*','tokenizer*'])
s('Anthropic/hh-rlhf', repo_type='dataset')"
