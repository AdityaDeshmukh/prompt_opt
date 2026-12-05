"""Summaries for the GRPO baseline check (2026-12-02 audit).

    python analysis/grpo_check_summary.py argmax   # most-likely-prompt re-eval of the final checkpoints
    python analysis/grpo_check_summary.py screen   # GRPO screen arms vs the paper's arms on Yelp
    python analysis/grpo_check_summary.py extension  # gs_trl200 to 12000 steps vs R-REBEL seed 0

argmax: results/<c>/<run>/test_argmax/output.step.<S>.seed0.json (slurm/eval_argmax_<c>.txt)
        against the sampled-prompt evaluation in results/<c>/full_eval_summary.json.
        If a GRPO arm gains much more than R-REBEL from argmax decoding, its
        deficit is probability on poor prompts, i.e. over-regularization.
screen: results/grpo_screen/grpo_screen_<arm>_seed0/test_full/output.step.<N>.seed0.json at
        N = 1500, 3000, 4500 against the Yelp (v5) learning-curve evals of the paper's four
        arms at the same steps (one evaluation seed each, prompts sampled from each
        arm's own training sampler).
Writes results/grpo_check_<mode>.json and prints a table.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import full_eval as fe  # noqa: E402

ROOT = fe.ROOT
PAPER_ARMS = ["rrebel_l1_std", "rrebel_huber_std", "grpo_ent", "grpo_baseref"]
CAMPAIGNS = ["v5", "v6_paradetox", "v6_formality", "v6_shakespeare_xu"]


def summarize(path):
    m = fe.metrics(fe.seed_avg([fe.load(path)]))
    return {k: float(m[k]) for k in ("hv", "calib", "sbind", "content", "sentiment")}


def argmax():
    out = {}
    for c in CAMPAIGNS:
        S = json.load(open(os.path.join(ROOT, "results", c, "full_eval_summary.json")))
        for a in PAPER_ARMS:
            run = os.path.join(ROOT, "results", c, f"{c}_{a}_seed0")
            step = open(os.path.join(run, "ckpt.latest.step")).read().strip()
            p = os.path.join(run, "test_argmax", f"output.step.{step}.seed0.json")
            if not os.path.exists(p):
                print(f"missing {p}"); continue
            am = summarize(p)
            out[f"{c}/{a}"] = {"step": int(step), "argmax": am,
                               "sampled_hv": S["arms"][a]["hv"]["point"],
                               "sampled_calib": S["arms"][a]["calib"]["point"]}
    print(f"{'campaign/arm':42s} {'HV sampled':>10s} {'HV argmax':>10s} {'gain':>6s}   Cal s/a")
    for k, v in out.items():
        print(f"{k:42s} {v['sampled_hv']:10.1f} {v['argmax']['hv']:10.1f} "
              f"{v['argmax']['hv'] - v['sampled_hv']:+6.1f}   {v['sampled_calib']:.1f}/{v['argmax']['calib']:.1f}")
    # Paired bootstrap over test sources, argmax vs argmax: better R-REBEL arm minus better GRPO arm.
    print(f"\n{'campaign':20s} {'R-REBEL arm':18s} {'GRPO arm':14s} {'HV diff':>8s}  95% CI")
    out["paired"] = {}
    for c in CAMPAIGNS:
        A = {}
        for a in PAPER_ARMS:
            if f"{c}/{a}" in out:
                A[a] = fe.seed_avg([fe.load(os.path.join(ROOT, "results", c, f"{c}_{a}_seed0", "test_argmax",
                                                         f"output.step.{out[f'{c}/{a}']['step']}.seed0.json"))])
        r = max((a for a in A if a.startswith("rrebel")), key=lambda a: out[f"{c}/{a}"]["argmax"]["hv"])
        g = max((a for a in A if a.startswith("grpo")), key=lambda a: out[f"{c}/{a}"]["argmax"]["hv"])
        n = A[r]["content"].shape[1]
        rng = np.random.default_rng(0)
        d = []
        for _ in range(fe.B):
            idx = rng.integers(0, n, n)
            d.append(fe.metrics(A[r], idx)["hv"] - fe.metrics(A[g], idx)["hv"])
        pt = out[f"{c}/{r}"]["argmax"]["hv"] - out[f"{c}/{g}"]["argmax"]["hv"]
        lo, hi = np.percentile(d, [2.5, 97.5])
        out["paired"][c] = {"rrebel": r, "grpo": g, "diff": pt, "lo": float(lo), "hi": float(hi)}
        print(f"{c:20s} {r:18s} {g:14s} {pt:+8.1f}  [{lo:+.1f}, {hi:+.1f}]")
    return out


def screen():
    source = __import__("subprocess").run(
        ["bash", "-c", "source slurm/grpo_arms.sh; echo ${GS_ARMS[@]}"],
        cwd=ROOT, capture_output=True, text=True).stdout.split()
    rows = {}
    for a in PAPER_ARMS:
        rows[a] = {}
        for st in (1500, 3000, 4500):
            p = os.path.join(ROOT, "results", "v5", f"v5_{a}_seed0", "test_full", f"output.step.{st}.seed0.json")
            if os.path.exists(p):
                rows[a][st] = summarize(p)
    for a in source:
        rows[a] = {}
        for st in (1500, 3000, 4500):
            p = os.path.join(ROOT, "results", "grpo_screen", f"grpo_screen_{a}_seed0", "test_full",
                             f"output.step.{st}.seed0.json")
            if os.path.exists(p):
                rows[a][st] = summarize(p)
    print(f"{'arm':20s} " + " ".join(f"{'HV@' + str(s):>9s}" for s in (1500, 3000, 4500)) + "   Cal@4500")
    for a, r in rows.items():
        cells = " ".join(f"{r[s]['hv']:9.1f}" if s in r else f"{'-':>9s}" for s in (1500, 3000, 4500))
        cal = f"{r[4500]['calib']:.1f}" if 4500 in r else "-"
        print(f"{a:20s} {cells}   {cal}")
    return rows


EXT_STEPS = (1500, 3000, 4500, 6000, 7500, 9000, 10500, 12000)


def extension():
    """gs_trl200 run on to 12000 steps (2026-12-03) vs R-REBEL seed 0 on the same
    Yelp test sources at every shared step; paired bootstrap over test sentences
    (one training seed each, so training-seed variance is NOT in the interval)."""
    def run(c, a, st):
        p = os.path.join(ROOT, "results", c, f"{c}_{a}_seed0", "test_full", f"output.step.{st}.seed0.json")
        return fe.seed_avg([fe.load(p)]) if os.path.exists(p) else None
    out = {}
    print(f"{'step':>6s} {'gs_trl200':>9s} {'Huber':>6s} {'L1':>6s}   Huber - trl200       L1 - trl200")
    for st in EXT_STEPS:
        G = run("grpo_screen", "gs_trl200", st)
        R = {r: run("v5", r, st) for r in ("rrebel_huber_std", "rrebel_l1_std")}
        if G is None or any(v is None for v in R.values()):
            continue
        n = G["content"].shape[1]
        rng = np.random.default_rng(0)
        idxs = [rng.integers(0, n, n) for _ in range(fe.B)]
        row = {"gs_trl200": fe.metrics(G)["hv"]}
        cells = []
        for r, A in R.items():
            row[r] = fe.metrics(A)["hv"]
            d = [fe.metrics(A, i)["hv"] - fe.metrics(G, i)["hv"] for i in idxs]
            lo, hi = np.percentile(d, [2.5, 97.5])
            row[f"{r}-gs_trl200"] = {"diff": row[r] - row["gs_trl200"], "lo": float(lo), "hi": float(hi)}
            cells.append(f"{row[r] - row['gs_trl200']:+5.1f} [{lo:+.1f}, {hi:+.1f}]")
        out[st] = row
        print(f"{st:6d} {row['gs_trl200']:9.1f} {row['rrebel_huber_std']:6.1f} {row['rrebel_l1_std']:6.1f}   " + "   ".join(cells))
    S = json.load(open(os.path.join(ROOT, "results", "v5", "full_eval_summary.json")))
    print("R-REBEL finals @12000 (5 eval seeds, 1 training run): " + ", ".join(
        f"{a} {S['arms'][a]['hv']['point']:.1f}" for a in ("rrebel_huber_std", "rrebel_l1_std")))
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "screen"
    res = {"argmax": argmax, "screen": screen, "extension": extension}[mode]()
    json.dump(res, open(os.path.join(ROOT, "results", f"grpo_check_{mode}.json"), "w"), indent=1)
