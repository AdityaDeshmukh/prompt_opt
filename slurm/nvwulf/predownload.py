"""Pre-download every HF model the NVwulf experiments need into $HF_HOME (scratch),
on the login node, so compute jobs never depend on the network.
    HF_HOME=... python slurm/nvwulf/predownload.py [--qwen]
Prints the resolved snapshot sha of each, for the reports."""
import sys, json
from huggingface_hub import snapshot_download
MODELS = ["distilgpt2", "openai-community/gpt2-xl", "roberta-large",
          "s-nlp/roberta_toxicity_classifier", "s-nlp/roberta-base-formality-ranker",
          "bert-base-uncased", "rttl-ai/bert-base-uncased-yelp-polarity"]
if "--qwen" in sys.argv:
    MODELS += ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-4B-Instruct-2507"]
ALLOW = ["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt", "vocab.*", "tokenizer*"]
out = {}
for m in MODELS:
    try:
        p = snapshot_download(m, allow_patterns=ALLOW)
        import glob, os
        if not glob.glob(os.path.join(p, "*.safetensors")):   # older repos: .bin only
            p = snapshot_download(m, allow_patterns=ALLOW + ["pytorch_model*.bin"])
        out[m] = p.rstrip("/").split("/")[-1]
        print("OK  ", m, out[m], flush=True)
    except Exception as e:
        out[m] = f"FAILED: {type(e).__name__}: {e}"
        print("FAIL", m, out[m], flush=True)
print(json.dumps(out, indent=1))
