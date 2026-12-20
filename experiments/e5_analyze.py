"""E5 analysis: HyperLoRA policy head vs the MLP head (E2's GPT-2 XL control), short protocol (task brief, E5).

Both campaigns use GPT-2 XL with the paper's template on ParaDetox, 3000 steps, N=16, seed 0; the only
difference is adaptor_type (hyperlora vs the default MLP head). A third "head" is the approved add-on run:
HyperLoRA with learning_rate=1e-3 instead of 1e-4 (campaign nv_e5_hyperlora_lr1e3), otherwise identical.
Reads, for each head and arm:
  <outputs>/<camp>/<camp>_<arm>_seed0/test_full/output.step.<N>.seed<S>.json   (500 src x 20 lambda)
  <outputs>/<camp>/<camp>_<arm>_seed0/eval/outputs.step.<N>.json               (training-time dev evals)

Statistics as in e2_analyze.py / analysis/full_eval.py: task-LM seeds averaged per sentence, percentile
bootstrap over sentences (B=2000, rng seed 0). One index draw per bootstrap replicate is shared by all six
runs, so every difference (R-REBEL - GRPO within a head; HyperLoRA - MLP, lr 1e-3 - lr 1e-4 and
lr 1e-3 - MLP within an arm) is paired. With the same draws as e2_analyze.py, the MLP numbers here equal E2's,
and the lr 1e-4 HyperLoRA and MLP numbers equal those of the first E5 summary (adding a head does not change
the draws). "hv50" = hypervolume of the region with
style >= 50, as a percentage of the 100 x 50 box. Also records each run's representative prompts.

    python experiments/e5_analyze.py --outputs $S/outputs --out $S/results_nvwulf/E5/e5_summary.json
"""
import argparse, glob, json, os, re, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from full_eval import load, metrics, seed_avg, hypervolume, modal_prompt, distinct_prompts  # noqa: E402

HEADS = {"hyperlora": "nv_e5_hyperlora", "hyperlora_lr1e3": "nv_e5_hyperlora_lr1e3", "mlp": "nv_e2_gpt2"}
ARMS = ["rrebel_huber_std", "grpo_baseref"]
KEYS = ("hv", "hv50", "reward", "content", "sentiment", "calib", "sbind", "met", "feasible")
DKEYS = ("hv", "hv50", "reward", "content", "sentiment", "calib", "sbind")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()

    runs, out = {}, {"protocol": "GPT-2 XL, paper template, ParaDetox; max_train_steps=3000, num_samples=16, seed 0; "
                                 "eval 20 lambdas x N=50, 500 test sources",
                     "heads": {h: {"campaign": c, "arms": {}} for h, c in HEADS.items()}, "pairwise": {}}
    for h, camp in HEADS.items():
        for arm in ARMS:
            rd = os.path.join(a.outputs, camp, f"{camp}_{arm}_seed0")
            by_step = {}
            for f in glob.glob(os.path.join(rd, "test_full", "output.step.*.seed*.json")):
                st, sd = map(int, re.search(r"step\.(\d+)\.seed(\d+)", f).groups())
                by_step.setdefault(st, {})[sd] = f
            runs[h, arm] = {st: {sd: load(f) for sd, f in sorted(d.items())} for st, d in by_step.items()}
            out["heads"][h]["arms"][arm] = {"dev_curve": dev_curve(rd),
                                            "test_files": {str(st): sorted(d) for st, d in sorted(by_step.items())}}

    keys = list(runs)
    steps = sorted(set.intersection(*[set(runs[k]) for k in keys]))
    for st in steps:
        avg = {k: seed_avg(list(runs[k][st].values())) for k in keys}
        n_src = avg[keys[0]]["content"].shape[1]
        point = {k: met(avg[k]) for k in keys}
        pairs = {f"{h}: R-REBEL - GRPO": ((h, ARMS[0]), (h, ARMS[1])) for h in HEADS}
        pairs |= {f"{arm}: HyperLoRA - MLP": (("hyperlora", arm), ("mlp", arm)) for arm in ARMS}
        pairs |= {f"{arm}: HyperLoRA lr1e-3 - lr1e-4": (("hyperlora_lr1e3", arm), ("hyperlora", arm)) for arm in ARMS}
        pairs |= {f"{arm}: HyperLoRA lr1e-3 - MLP": (("hyperlora_lr1e3", arm), ("mlp", arm)) for arm in ARMS}
        rng = np.random.default_rng(0)
        boot = {k: {m: [] for m in KEYS} for k in keys}
        diff = {p: {m: [] for m in DKEYS} for p in pairs}
        for _ in range(a.B):
            idx = rng.integers(0, n_src, n_src)
            m = {k: met(avg[k], idx) for k in keys}
            for k in keys:
                for q in KEYS:
                    boot[k][q].append(m[k][q])
            for p, (x, y) in pairs.items():
                for q in DKEYS:
                    diff[p][q].append(m[x][q] - m[y][q])
        for k in keys:
            h, arm = k
            p = point[k]
            r0 = runs[k][st][min(runs[k][st])]
            tau = [round(100 * l) for l in r0["lams"]]
            out["heads"][h]["arms"][arm][f"step{st}"] = {
                "n_eval_seeds": len(runs[k][st]),
                **{q: ci(boot[k][q], p[q]) for q in KEYS},
                "seed_hv": [float(hypervolume(r["content"].mean(1), r["style"].mean(1))) for r in runs[k][st].values()],
                "frontier": {"tau": (100 * avg[k]["lams"]).tolist(), "content": p["ec"].tolist(),
                             "sentiment": p["es"].tolist(), "feasible": p["ef"].tolist()},
                "prompts_seed%d" % min(runs[k][st]): {
                    "distinct_per_tau": dict(zip(map(str, tau), distinct_prompts(r0))),
                    "modal": {str(t): modal_prompt(r0, tau.index(t)) for t in SHOW_TAU if t in tau}},
            }
        out["pairwise"][f"step{st}"] = {p: {q: ci(diff[p][q], point[x][q] - point[y][q]) for q in DKEYS}
                                        for p, (x, y) in pairs.items()}

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for h, H in out["heads"].items():
        for arm, A in H["arms"].items():
            for k, v in A.items():
                if k.startswith("step"):
                    print(f"{h:15s} {arm:17s} {k:9s} HV {v['hv']['point']:5.1f} [{v['hv']['lo']:.1f},{v['hv']['hi']:.1f}]"
                          f"  HV50 {v['hv50']['point']:5.1f}  reward {v['reward']['point']:6.2f}"
                          f"  content {v['content']['point']:5.1f}  style {v['sentiment']['point']:5.1f}"
                          f"  calib {v['calib']['point']:5.1f}  seedHV {np.round(v['seed_hv'], 1).tolist()}")
            print(f"{h:15s} {arm:17s} dev: " + "  ".join(
                f"{s}:{d['dev_reward']:.1f}/HV{d['dev_hv']:.0f}" for s, d in A["dev_curve"].items()))
    for st, P in out["pairwise"].items():
        for p, v in P.items():
            print(f"{st:9s} {p:44s} dHV {v['hv']['point']:+5.1f} [{v['hv']['lo']:+.1f},{v['hv']['hi']:+.1f}]"
                  f"  dHV50 {v['hv50']['point']:+5.1f} [{v['hv50']['lo']:+.1f},{v['hv50']['hi']:+.1f}]"
                  f"  dreward {v['reward']['point']:+.2f}")


if __name__ == "__main__":
    main()
