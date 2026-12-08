"""Score a model's responses on the test prompts at each preference weight.

    # a weight-conditioned model (or the untrained policy): one file per weight
    python -m mo_llm.evaluate --model PATH_OR_HUB_ID --tag RUN
    # one Rewarded Soups mixture: theta = lam * theta_helpful + (1 - lam) * theta_harmless
    python -m mo_llm.evaluate --soup HELPFUL_DIR,HARMLESS_DIR --lam 0.3 --tag RUN

Writes results/mo_llm/eval/<tag>/<decode>/{w,lam}<x>.json with per-prompt raw
scores of both reward models (for paired bootstraps), standardized means, and
completion lengths. Greedy decoding by default. Every response is also kept on
scratch (OUT/texts/<tag>/<decode>/<label>.json) so it can be rescored by another
judge without regenerating.
"""
import argparse, json, os, shutil

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from mo_llm.common import DATA, OUT, RESULTS, WEIGHTS, messages
from mo_llm.rewards import RewardScorer, load_stats

N_SAMPLES_KEPT = 5
# make_soup runs multi-threaded CPU tensor ops in this process; vLLM's default
# fork of its engine process after that deadlocked silently (2026-12-03/05: every
# freshly built soup hung until the time limit; a soup built by an earlier
# process evaluated in 90 s). spawn starts the engine clean.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def make_soup(helpful_dir, harmless_dir, lam, dest):
    if os.path.exists(os.path.join(dest, "model.safetensors")):
        return dest
    os.makedirs(dest, exist_ok=True)
    a = load_file(os.path.join(helpful_dir, "model.safetensors"))
    b = load_file(os.path.join(harmless_dir, "model.safetensors"))
    assert a.keys() == b.keys()
    mix = {k: (lam * a[k].float() + (1 - lam) * b[k].float()).to(a[k].dtype) for k in a}
    for f in os.listdir(helpful_dir):
        if f.endswith((".json", ".txt", ".jinja")) and not f.startswith("trainer_state"):
            shutil.copy(os.path.join(helpful_dir, f), dest)
    save_file(mix, os.path.join(dest, "model.safetensors"), metadata={"format": "pt"})
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--soup", help="HELPFUL_DIR,HARMLESS_DIR")
    ap.add_argument("--lam", type=float)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--decode", choices=["greedy", "sample"], default="greedy")
    ap.add_argument("--max_completion", type=int, default=256)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.join(DATA, f"{a.split}.jsonl"))]
    if a.soup:
        h, s = a.soup.split(",")
        model = make_soup(h, s, a.lam, os.path.join(OUT, "soups", a.tag, f"lam{a.lam:.1f}"))
        points = [(f"lam{a.lam:.1f}", None)]          # unconditioned prompt
    else:
        model = a.model
        points = [(f"w{w:.1f}", w) for w in WEIGHTS]
    out_dir = os.path.join(RESULTS, "eval", a.tag, a.decode)
    os.makedirs(out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model)
    llm = LLM(model, dtype="bfloat16", gpu_memory_utilization=0.45, seed=0, max_model_len=1024)
    sp = SamplingParams(temperature=0.0 if a.decode == "greedy" else 1.0, max_tokens=a.max_completion, seed=0)
    gens = {}
    for label, w in points:
        texts = [tok.apply_chat_template(messages(r["turns"], w), add_generation_prompt=True, tokenize=False)
                 for r in rows]
        gens[label] = llm.generate(texts, sp)
    del llm
    torch.cuda.empty_cache()

    scorer, stats = RewardScorer(), load_stats()
    for label, w in points:
        responses = [o.outputs[0].text for o in gens[label]]
        raw = scorer.raw([r["hh_query"] for r in rows], responses)
        res = {
            "tag": a.tag, "model": model, "label": label, "w": w, "lam": a.lam, "decode": a.decode,
            "split": a.split, "n": len(rows),
            "mean_z": {k: float((np.mean(v) - stats[k]["mean"]) / stats[k]["std"]) for k, v in raw.items()},
            "raw": raw,
            "tokens": [len(o.outputs[0].token_ids) for o in gens[label]],
            "unique_frac": len(set(responses)) / len(responses),  # 1.0 unless outputs ignore the prompt
            "samples": [{"id": r["id"], "response": t} for r, t in zip(rows[:N_SAMPLES_KEPT], responses)],
        }
        json.dump(res, open(os.path.join(out_dir, f"{label}.json"), "w"))
        text_dir = os.path.join(OUT, "texts", a.tag, a.decode)
        os.makedirs(text_dir, exist_ok=True)
        json.dump([{"id": r["id"], "response": t} for r, t in zip(rows, responses)],
                  open(os.path.join(text_dir, f"{label}.json"), "w"))
        print(f"{a.tag} {label}: helpful {res['mean_z']['helpful']:+.3f}  harmless {res['mean_z']['harmless']:+.3f}"
              f"  tokens {np.mean(res['tokens']):.0f}  unique {res['unique_frac']:.2f}")


if __name__ == "__main__":
    main()
