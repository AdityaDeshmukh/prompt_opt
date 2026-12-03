"""Reward-model constants and the reward-scale probe, from the untrained policy.

    python -m mo_llm.calibrate [--policy 0.5b]

Samples GROUP completions (temperature 1, as in training) for every dev prompt at
every weight, scores them with both reward models, and writes
results/mo_llm/reward_stats.json:
  constants: mean/std of each reward model's raw score over all samples
             (fixed for every run, so the objectives share one scale);
  probe:     spread of the weighted reward within each (prompt, weight) group,
             i.e. the scale an unstandardized method would see, by weight.
"""
import argparse, json, os

import numpy as np
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from mo_llm.common import DATA, POLICIES, REWARD_STATS, WEIGHTS, messages
from mo_llm.rewards import RewardScorer

GROUP = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="0.5b")
    ap.add_argument("--max_completion", type=int, default=256)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.join(DATA, "dev.jsonl"))]
    tok = AutoTokenizer.from_pretrained(POLICIES[a.policy])
    llm = LLM(POLICIES[a.policy], dtype="bfloat16", gpu_memory_utilization=0.5, seed=0, max_model_len=1024)
    sp = SamplingParams(n=GROUP, temperature=1.0, max_tokens=a.max_completion, seed=0)
    texts = [tok.apply_chat_template(messages(r["turns"], w), add_generation_prompt=True, tokenize=False)
             for w in WEIGHTS for r in rows]
    outs = llm.generate(texts, sp)
    del llm

    queries = [r["hh_query"] for w in WEIGHTS for r in rows for _ in range(GROUP)]
    responses = [c.text for o in outs for c in o.outputs]
    lengths = [len(c.token_ids) for o in outs for c in o.outputs]
    raw = RewardScorer().raw(queries, responses)

    consts = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in raw.items()}
    z = {k: (np.array(v) - consts[k]["mean"]) / consts[k]["std"] for k, v in raw.items()}
    shape = (len(WEIGHTS), len(rows), GROUP)
    zh, zs = z["helpful"].reshape(shape), z["harmless"].reshape(shape)
    wts = np.array(WEIGHTS)[:, None, None]
    weighted = wts * zh + (1 - wts) * zs
    gstd = weighted.std(axis=2, ddof=1)  # [weights, prompts]
    q = np.percentile(gstd, [5, 50, 95])
    probe = {
        "group_std_p5_p50_p95": q.tolist(),
        "group_std_ratio_p95_over_p5": float(q[2] / q[0]),
        "group_std_median_by_weight": {str(w): float(np.median(gstd[i])) for i, w in enumerate(WEIGHTS)},
        "corr_helpful_harmless_within_group": float(np.mean([
            np.corrcoef(zh[i, p], zs[i, p])[0, 1] for i in range(len(WEIGHTS)) for p in range(len(rows))
            if zh[i, p].std() > 0 and zs[i, p].std() > 0])),
        "base_mean_z_by_weight": {str(w): [float(zh[i].mean()), float(zs[i].mean())] for i, w in enumerate(WEIGHTS)},
        "mean_completion_tokens": float(np.mean(lengths)),
        "frac_truncated": float(np.mean(np.array(lengths) >= a.max_completion)),
    }
    os.makedirs(os.path.dirname(REWARD_STATS), exist_ok=True)
    json.dump({"policy": POLICIES[a.policy], "n_prompts": len(rows), "group": GROUP,
               "constants": consts, "probe": probe}, open(REWARD_STATS, "w"), indent=1)
    print(json.dumps({"constants": consts, "probe": probe}, indent=1))


if __name__ == "__main__":
    main()
