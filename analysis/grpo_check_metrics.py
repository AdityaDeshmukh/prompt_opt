"""Extra Yelp metrics for the corrected-GRPO comparison (training seed 0), used in the
paper's GRPO appendix: calibration error and binding-floor style of gs_trl200 vs R-REBEL
with paired bootstrap CIs (steps 4500, 12000), then style at tau=0 for the GRPO arms.
Moved from a session scratch script (2026-12-17). Run from the repo root with
envs/prompt_opt_v3/bin/python."""
import os, sys, json, numpy as np
sys.path.insert(0, "analysis")
import full_eval as fe
ROOT = "/u/ad11/prompt_opt"
def run(c, a, st):
    p = os.path.join(ROOT, "results", c, f"{c}_{a}_seed0", "test_full", f"output.step.{st}.seed0.json")
    return fe.seed_avg([fe.load(p)]) if os.path.exists(p) else None
for st in (4500, 12000):
    G = run("grpo_screen", "gs_trl200", st)
    R = {r: run("v5", r, st) for r in ("rrebel_huber_std", "rrebel_l1_std")}
    mg = fe.metrics(G)
    print(st, "gs_trl200", {k: round(float(mg[k]), 2) for k in ("hv", "calib", "sbind", "met", "content", "sentiment")})
    n = G["content"].shape[1]; rng = np.random.default_rng(0); idxs = [rng.integers(0, n, n) for _ in range(fe.B)]
    for r, A in R.items():
        ma = fe.metrics(A)
        print(st, r, {k: round(float(ma[k]), 2) for k in ("hv", "calib", "sbind", "met", "content", "sentiment")})
        for key in ("calib", "sbind"):
            d = [fe.metrics(A, i)[key] - fe.metrics(G, i)[key] for i in idxs]
            print("   ", key, "diff", round(ma[key] - mg[key], 2), np.round(np.percentile(d, [2.5, 97.5]), 2))


# --- style at tau=0 at step 12000 ---
def raw(c, a, st):
    return fe.load(os.path.join(ROOT, "results", c, f"{c}_{a}_seed0", "test_full", f"output.step.{st}.seed0.json"))
for c, a in [("grpo_screen", "gs_trl200"), ("v5", "rrebel_huber_std"), ("v5", "rrebel_l1_std"), ("v5", "grpo_ent"), ("v5", "grpo_baseref")]:
    try:
        r = raw(c, a, 12000)
    except Exception as e:
        print(a, "missing", e); continue
    m = fe.metrics(fe.seed_avg([r]))
    counts = fe.distinct_prompts(r) if hasattr(fe, "distinct_prompts") else None
    print(a, "style@tau0", round(float(m["es"][0]), 1), "median prompts/floor", None if counts is None else float(np.median(counts)))
