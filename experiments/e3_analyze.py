"""E3 analysis: multi-seed replication on ParaDetox (task brief, E3).

The two arms of slurm/train_v6.slurm's ParaDetox campaign (rrebel_huber_std, grpo_baseref) were retrained with
random_seed = 1 and 2, unchanged code and settings (12,000 steps, N = 50). This script reads, per arm and seed:
  <outputs>/nv_paradetox/nv_paradetox_<arm>_seed<k>/test_full/output.step.<N>.seed<S>.json  (500 src x 20 lambda)
      step 12000 with vllm seeds 0-4 (the eval_full.slurm protocol), steps 1500..10500 with vllm seed 0
  <outputs>/nv_paradetox/nv_paradetox_<arm>_seed<k>/eval/outputs.step.<N>.json              (training-time dev evals)
and, for the paper's seed 0, the repository's own files:
  results/v6_paradetox/full_eval_summary.json            (step-12000 numbers with CIs, learning curve, prompts)
  results/v6_paradetox/v6_paradetox_<arm>_seed0/eval/    (training-time dev evals)

Statistics as in analysis/full_eval.py: average the task-LM (vllm) seeds per sentence, then percentile bootstrap
over sentences (B = 2000, rng seed 0). Within a training seed both arms use the same resampled indices, so
R-REBEL - GRPO is paired. Across training seeds (0, 1, 2) the script reports each seed's value and their mean,
SD and range. "hv50" = hypervolume of the region with style >= 50, as a percentage of the 100 x 50 box (for seed 0
it is computed from the paper's point frontier, so it has no CI).

    python experiments/e3_analyze.py --outputs $S/outputs --out $S/results_nvwulf/E3/e3_summary.json
"""
import argparse, glob, json, os, re, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from full_eval import load, metrics, seed_avg, hypervolume, modal_prompt, distinct_prompts  # noqa: E402

CAMP, PAPER = "nv_paradetox", "v6_paradetox"
ARMS = ["rrebel_huber_std", "grpo_baseref"]
SEEDS = [1, 2]
FINAL = 12000
KEYS = ("hv", "hv50", "reward", "content", "sentiment", "calib", "short", "sbind", "met", "feasible")
DKEYS = ("hv", "hv50", "reward", "content", "sentiment", "calib", "sbind", "feasible")
SHOW_TAU = (0, 30, 50, 70, 90)


def ci(vals, point):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def met(A, idx=None):
    m = metrics(A, idx)
    m["hv50"] = 2.0 * float(hypervolume(m["ec"], np.maximum(m["es"] - 50.0, 0.0)))
    return m


def dev_curve(rd):
    lc = {}
    for f in glob.glob(os.path.join(rd, "eval", "outputs.step.*.json")):
        st = int(re.search(r"step\.(\d+)", f).group(1))
        d = json.load(open(f))
        r = d["rows"]
        lams = sorted(set(round(x, 4) for x in r["lmbda"]))
        c = [np.mean([r["content"][i] for i in range(len(r["src"])) if round(r["lmbda"][i], 4) == l]) for l in lams]
        s = [np.mean([r["style"][i] for i in range(len(r["src"])) if round(r["lmbda"][i], 4) == l]) for l in lams]
        lc[st] = {"dev_reward": float(np.mean(d["mean_scores"])), "dev_hv": float(hypervolume(c, s)),
                  "dev_content": float(np.mean(c)), "dev_style": float(np.mean(s))}
    return {str(k): lc[k] for k in sorted(lc)}


def spread(vals):
    v = np.asarray(vals, float)
    return {"values": v.tolist(), "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
            "min": float(v.min()), "max": float(v.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--paper", default=os.path.join(ROOT, "results", PAPER))
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()

    out = {"protocol": "slurm/train_v6.slurm ParaDetox settings, 12000 steps, N=50; eval 20 lambdas x N=50 x 5 vllm "
                       "seeds at step 12000 (vllm seed 0 at earlier steps), 500 test sources, scorer_dtype=float32",
           "seeds": [0] + SEEDS, "arms": {arm: {} for arm in ARMS}, "pairwise": {}}

    # ---- the paper's seed 0, from the repository's summary (computed by analysis/full_eval.py) ----
    P = json.load(open(os.path.join(a.paper, "full_eval_summary.json")))
    for arm in ARMS:
        A = P["arms"][arm]
        fr = A["frontier"]
        hv_check = float(hypervolume(fr["content"], fr["sentiment"]))
        hv50 = 2.0 * float(hypervolume(fr["content"], np.maximum(np.asarray(fr["sentiment"]) - 50.0, 0.0)))
        tau = [round(t) for t in fr["tau"]]
        out["arms"][arm]["seed0"] = {
            "source": f"results/{PAPER}/full_eval_summary.json",
            "final": {**{k: A[k] for k in KEYS if k in A}, "hv50": {"point": hv50, "lo": None, "hi": None},
                      "hv_from_frontier": hv_check, "n_eval_seeds": len(A["seed_hv"]), "seed_hv": A["seed_hv"],
                      "frontier": {k: fr[k] for k in ("tau", "content", "sentiment", "feasible")},
                      "prompts": {"distinct_per_tau": dict(zip(map(str, tau), A["distinct_prompts"])),
                                  "distinct_median": A["distinct_prompts_median"],
                                  "distinct_total": A["distinct_prompts_total"],
                                  "modal": {str(t): A["modal_prompts"][f"{t:g}"] for t in SHOW_TAU}}},
            "test_curve": {k: {q: v[q] for q in ("hv", "reward", "content", "sentiment")}
                           for k, v in sorted(P["learning_curve_seed0"][arm].items(), key=lambda t: int(t[0]))},
            "dev_curve": dev_curve(os.path.join(a.paper, f"{PAPER}_{arm}_seed0")),
        }
    pw = next(p for p in P["pairwise"] if p["a"] == ARMS[0] and p["b"] == ARMS[1])
    out["pairwise"]["seed0"] = {k: {q: pw[k][q] for q in ("point", "lo", "hi")} for k in DKEYS if k in pw}
    out["pairwise"]["seed0"]["hv50"] = {"point": out["arms"][ARMS[0]]["seed0"]["final"]["hv50"]["point"]
                                        - out["arms"][ARMS[1]]["seed0"]["final"]["hv50"]["point"], "lo": None, "hi": None}

    # ---- seeds 1 and 2: recomputed from the per-(sentence, lambda) rows ----
    for sd in SEEDS:
        runs = {}
        for arm in ARMS:
            rd = os.path.join(a.outputs, CAMP, f"{CAMP}_{arm}_seed{sd}")
            by_step = {}
            for f in glob.glob(os.path.join(rd, "test_full", "output.step.*.seed*.json")):
                st, vs = map(int, re.search(r"step\.(\d+)\.seed(\d+)", f).groups())
                by_step.setdefault(st, {})[vs] = f
            runs[arm] = {st: {vs: load(f) for vs, f in sorted(d.items())} for st, d in by_step.items()}
            out["arms"][arm][f"seed{sd}"] = {
                "source": f"{CAMP}_{arm}_seed{sd}",
                "test_files": {str(st): sorted(d) for st, d in sorted(by_step.items())},
                "dev_curve": dev_curve(rd),
                # learning curve on vllm seed 0 only, like the paper's learning_curve_seed0
                "test_curve": {str(st): {q: float(v) for q, v in met(seed_avg([runs[arm][st][0]])).items()
                                         if q in ("hv", "reward", "content", "sentiment")}
                               for st in sorted(runs[arm]) if 0 in runs[arm][st]},
            }
        avg = {arm: seed_avg(list(runs[arm][FINAL].values())) for arm in ARMS}
        n_src = avg[ARMS[0]]["content"].shape[1]
        point = {arm: met(avg[arm]) for arm in ARMS}
        rng = np.random.default_rng(0)
        boot = {arm: {k: [] for k in KEYS} for arm in ARMS}
        diff = {k: [] for k in DKEYS}
        for _ in range(a.B):
            idx = rng.integers(0, n_src, n_src)
            m = {arm: met(avg[arm], idx) for arm in ARMS}
            for arm in ARMS:
                for k in KEYS:
                    boot[arm][k].append(m[arm][k])
            for k in DKEYS:
                diff[k].append(m[ARMS[0]][k] - m[ARMS[1]][k])
        for arm in ARMS:
            p = point[arm]
            r0 = runs[arm][FINAL][0]
            tau = [round(100 * l) for l in r0["lams"]]
            dp = distinct_prompts(r0)
            out["arms"][arm][f"seed{sd}"]["final"] = {
                "n_eval_seeds": len(runs[arm][FINAL]),
                **{k: ci(boot[arm][k], p[k]) for k in KEYS},
                "seed_hv": [float(hypervolume(r["content"].mean(1), r["style"].mean(1)))
                            for r in runs[arm][FINAL].values()],
                "frontier": {"tau": (100 * avg[arm]["lams"]).tolist(), "content": p["ec"].tolist(),
                             "sentiment": p["es"].tolist(), "feasible": p["ef"].tolist()},
                "prompts": {"distinct_per_tau": dict(zip(map(str, tau), dp)),
                            "distinct_median": float(np.median(dp)),
                            "distinct_total": len({" ".join(x) for row in r0["prompts"] for x in row}),
                            "modal": {str(t): modal_prompt(r0, tau.index(t)) for t in SHOW_TAU}},
            }
        out["pairwise"][f"seed{sd}"] = {k: ci(diff[k], point[ARMS[0]][k] - point[ARMS[1]][k]) for k in DKEYS}

    # ---- across training seeds 0, 1, 2 ----
    seeds = out["seeds"]
    X = {}
    for arm in ARMS:
        X[arm] = {k: spread([out["arms"][arm][f"seed{s}"]["final"][k]["point"] for s in seeds])
                  for k in ("hv", "hv50", "reward", "content", "sentiment", "calib", "sbind", "met", "feasible")}
        X[arm]["test_curve_hv"] = {st: spread([out["arms"][arm][f"seed{s}"]["test_curve"][st]["hv"] for s in seeds])
                                   for st in out["arms"][arm]["seed0"]["test_curve"]
                                   if all(st in out["arms"][arm][f"seed{s}"]["test_curve"] for s in seeds)}
    X["diff"] = {k: spread([out["pairwise"][f"seed{s}"][k]["point"] for s in seeds])
                 for k in ("hv", "hv50", "reward", "content", "sentiment", "calib", "sbind", "feasible")}
    out["across_seeds"] = X

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for arm in ARMS:
        for s in seeds:
            v = out["arms"][arm][f"seed{s}"]["final"]
            print(f"{arm:17s} seed{s} HV {v['hv']['point']:5.1f} [{v['hv']['lo']:.1f},{v['hv']['hi']:.1f}]"
                  f"  HV50 {v['hv50']['point']:5.1f}  reward {v['reward']['point']:6.2f}"
                  f"  content {v['content']['point']:5.1f}  style {v['sentiment']['point']:5.1f}"
                  f"  calib {v['calib']['point']:4.1f}  met {v['met']['point']:.0f}"
                  f"  seedHV {np.round(v['seed_hv'], 1).tolist()}  distinct {v['prompts']['distinct_median']}"
                  + (f"  (HV from frontier {v['hv_from_frontier']:.2f})" if "hv_from_frontier" in v else ""))
        print(f"{arm:17s} test HV curve: " + "  ".join(
            f"{st}:" + "/".join(f"{out['arms'][arm][f'seed{s}']['test_curve'].get(st, {}).get('hv', float('nan')):.1f}"
                                 for s in seeds) for st in out["arms"][arm]["seed0"]["test_curve"]))
    for s in seeds:
        v = out["pairwise"][f"seed{s}"]
        print(f"R-REBEL - GRPO seed{s}: HV {v['hv']['point']:+.1f} [{v['hv']['lo']},{v['hv']['hi']}]"
              f"  reward {v['reward']['point']:+.2f}")
    for k in ("hv", "hv50", "reward"):
        print(f"across seeds {k}: " + "  ".join(
            f"{n} {X[n][k]['mean']:.2f}±{X[n][k]['sd']:.2f} ({X[n][k]['min']:.1f}-{X[n][k]['max']:.1f})"
            for n in ARMS + ["diff"]))


if __name__ == "__main__":
    main()
