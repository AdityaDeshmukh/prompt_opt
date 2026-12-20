"""E2 "no-RL" point: the task LM with the run's own template/instruction and an
EMPTY style hint (no policy, no training), scored exactly like run_eval.py.

It goes through the same PromptedTextStyleTransferScore (PromptedGenerator +
TextStyleTransferObjectives) that training and evaluation use, so the only
difference from a trained run is the prompt string ('' here). Hydra overrides
are passed through, e.g.

  python experiments/e2_empty_hint.py --out DIR -- \
      dataset=paradetox style_classifier_path=s-nlp/roberta_toxicity_classifier \
      style_tokenizer=null style_target_label=neutral lower_outputs=false \
      task_lm=Qwen/Qwen2.5-1.5B-Instruct task_lm_chat=true task_instruction=paradetox \
      task_lm_backend=vllm vllm_seed=0 scorer_dtype=float32

Output: one (content, style) point = mean over N samples, then over sources;
its hypervolume with a bootstrap CI over sources (as analysis/full_eval.py);
per-sample success rate (style >= 50 and content >= tau) for tau = 0..95.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

# vLLM's engine process must not be forked from a parent that has touched CUDA
# (job 19805567: "Cannot re-initialize CUDA in forked subprocess")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--hint", default="", help="style hint string (default: empty)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("overrides", nargs="*", help="hydra overrides (after --)")
    a = ap.parse_args()
    os.chdir(ROOT)

    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict
    from tst_helpers import make_text_style_transfer_datasets, get_style_classifier
    from tst_score import PromptedTextStyleTransferScore
    from full_eval import hypervolume

    with initialize_config_dir(config_dir=ROOT, version_base=None):
        config = compose(config_name="tst_config", overrides=a.overrides)
    with open_dict(config):
        config.style_classifier = get_style_classifier("train", config)   # as run_eval.py
    print(OmegaConf.to_yaml(config), flush=True)

    _, _, test = make_text_style_transfer_datasets(config)
    srcs = list(test.source_texts)
    labels = list(test.target_labels)
    score = PromptedTextStyleTransferScore(config)
    N = int(config.num_samples) * int(config.num_bootstraps)

    t0 = time.time()
    hyp = score.generator.sample_generate_grouped(
        [a.hint] * len(srcs), srcs, N, score.top_k, score.top_p)
    gen_s = time.time() - t0
    flat_src = [s for s in srcs for _ in range(N)]
    flat_lab = [l for l in labels for _ in range(N)]
    flat_hyp = [h for row in hyp for h in row]
    c, s = score.objectives.compute_scores_flat(flat_src, flat_hyp, flat_lab)
    c = c.view(len(srcs), N).numpy()
    s = s.view(len(srcs), N).numpy()
    score_s = time.time() - t0 - gen_s

    rng = np.random.default_rng(0)
    cm, sm = c.mean(1), s.mean(1)            # per-source means
    point = hypervolume([cm.mean()], [sm.mean()])
    boots = []
    for _ in range(a.n_boot):
        idx = rng.integers(0, len(srcs), len(srcs))
        boots.append(hypervolume([cm[idx].mean()], [sm[idx].mean()]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    taus = list(range(0, 100, 5))
    out = {
        "hint": a.hint, "n_sources": len(srcs), "N": N,
        "task_lm": str(config.task_lm), "task_lm_chat": bool(config.get("task_lm_chat", False)),
        "task_instruction": config.get("task_instruction", None),
        "vllm_seed": config.get("vllm_seed", None),
        "content": float(cm.mean()), "style": float(sm.mean()),
        "hv": {"point": float(point), "lo": float(lo), "hi": float(hi)},
        "success_style50_content_tau": {t: float(((s >= 50) & (c >= t)).mean()) for t in taus},
        "frac_empty": float(np.mean([h.strip() == "" for h in flat_hyp])),
        "frac_exact_copy": float(np.mean([h.strip() == x.strip() for h, x in zip(flat_hyp, flat_src)])),
        "seconds": {"generation": round(gen_s, 1), "scoring": round(score_s, 1)},
        "overrides": a.overrides,
    }
    os.makedirs(a.out, exist_ok=True)
    tag = "empty_hint" if a.hint == "" else "hint"
    seed = config.get("vllm_seed", None)
    path = os.path.join(a.out, f"{tag}.seed{seed}.json")
    json.dump(out, open(path, "w"), indent=1)
    with open(path.replace(".json", ".examples.txt"), "w") as fh:
        for i in range(min(20, len(srcs))):
            fh.write(f"SRC: {srcs[i]}\n" + "".join(f"  OUT: {h}\n" for h in hyp[i][:5]))
    print(json.dumps({k: out[k] for k in ("content", "style", "hv", "frac_empty", "frac_exact_copy", "seconds")},
                     indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
