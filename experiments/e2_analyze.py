"""E2 analysis: Qwen chat task LM vs the GPT-2 XL control, short protocol (task brief, E2).

Reads, for each campaign (task LM) and arm:
  <outputs>/<camp>/<camp>_<arm>_seed0/test_full/output.step.<N>.seed<S>.json   (500 src x 20 lambda)
  <outputs>/<camp>/<camp>_<arm>_seed0/eval/outputs.step.<N>.json               (training-time dev evals)
and the empty-hint points <results>/E2/empty_hint/<tag>/empty_hint.seed<S>.json.

Statistics follow analysis/full_eval.py: average the task-LM (vllm) seeds per sentence first,
then percentile bootstrap over sentences (B=2000, rng seed 0), same indices for both arms of a
campaign, so the arm difference is paired. Writes one JSON; plotting is in e2_report.py (run locally).

    python experiments/e2_analyze.py --outputs $S/outputs --results $S/results_nvwulf --out E2/e2_summary.json

Qwen3-4B-Instruct-2507 (optional in the brief) is the third campaign; a campaign whose run directories do
not exist is skipped, so the output for the first two is unchanged.
"""
import argparse, glob, json, os, re, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from full_eval import load, metrics, seed_avg, hypervolume  # noqa: E402

CAMPS = {"qwen15": "nv_e2_qwen15", "gpt2": "nv_e2_gpt2", "qwen3_4b": "nv_e2_qwen3_4b"}
EMPTY = {"qwen15": "qwen15_chat", "gpt2": "gpt2xl_template", "qwen3_4b": "qwen3_4b_chat"}
ARMS = ["rrebel_huber_std", "grpo_baseref"]
KEYS = ("hv", "reward", "content", "sentiment", "calib", "short", "sbind", "met", "feasible")


def ci(vals, point):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()

    out = {"protocol": "max_train_steps=3000, num_samples=16, seed 0; eval 20 lambdas x N=50, 500 test sources",
           "campaigns": {}}
    for lm, camp in CAMPS.items():
        if not glob.glob(os.path.join(a.outputs, camp, f"{camp}_*_seed0")):
            continue
        C = out["campaigns"][lm] = {"campaign": camp, "arms": {}, "pairwise": {}}
        runs = {}
        for arm in ARMS:
            rd = os.path.join(a.outputs, camp, f"{camp}_{arm}_seed0")
            files = glob.glob(os.path.join(rd, "test_full", "output.step.*.seed*.json"))
            by_step = {}
            for f in files:
                st, sd = map(int, re.search(r"step\.(\d+)\.seed(\d+)", f).groups())
                by_step.setdefault(st, {})[sd] = f
            runs[arm] = {st: {sd: load(f) for sd, f in sorted(d.items())} for st, d in by_step.items()}
            # training-time dev evals (10 sources x 10 lambdas, every 500 steps)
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
            C["arms"][arm] = {"dev_curve": {str(k): lc[k] for k in sorted(lc)},
                              "test_files": {str(st): sorted(d) for st, d in sorted(by_step.items())}}

        steps = sorted(set.intersection(*[set(runs[arm]) for arm in ARMS])) if all(runs.values()) else []
        for st in steps:
            avg = {arm: seed_avg(list(runs[arm][st].values())) for arm in ARMS}
            n_src = avg[ARMS[0]]["content"].shape[1]
            point = {arm: metrics(avg[arm]) for arm in ARMS}
            rng = np.random.default_rng(0)
            boot = {arm: {k: [] for k in KEYS} for arm in ARMS}
            diff = {k: [] for k in ("hv", "reward", "content", "sentiment", "calib", "sbind")}
            for _ in range(a.B):
                idx = rng.integers(0, n_src, n_src)
                m = {arm: metrics(avg[arm], idx) for arm in ARMS}
                for arm in ARMS:
                    for k in KEYS:
                        boot[arm][k].append(m[arm][k])
                for k in diff:
                    diff[k].append(m[ARMS[0]][k] - m[ARMS[1]][k])
            for arm in ARMS:
                p = point[arm]
                C["arms"][arm][f"step{st}"] = {
                    "n_eval_seeds": len(runs[arm][st]),
                    **{k: ci(boot[arm][k], p[k]) for k in KEYS},
                    "seed_hv": [float(hypervolume(r["content"].mean(1), r["style"].mean(1)))
                                for r in runs[arm][st].values()],
                    "frontier": {"tau": (100 * avg[arm]["lams"]).tolist(), "content": p["ec"].tolist(),
                                 "sentiment": p["es"].tolist(), "feasible": p["ef"].tolist()},
                }
            C["pairwise"][f"step{st}"] = {k: ci(diff[k], point[ARMS[0]][k] - point[ARMS[1]][k]) for k in diff}

        eh = []
        for f in sorted(glob.glob(os.path.join(a.results, "E2", "empty_hint", EMPTY[lm], "empty_hint.seed*.json"))):
            d = json.load(open(f))
            eh.append({"seed": d["vllm_seed"], "content": d["content"], "style": d["style"], "hv": d["hv"]})
        C["empty_hint"] = {
            "tag": EMPTY[lm], "seeds": eh,
            "content": float(np.mean([e["content"] for e in eh])) if eh else None,
            "style": float(np.mean([e["style"] for e in eh])) if eh else None,
            "hv": float(np.mean([e["hv"]["point"] for e in eh])) if eh else None,
        }

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for lm, C in out["campaigns"].items():
        for arm, A in C["arms"].items():
            for k, v in A.items():
                if k.startswith("step"):
                    print(f"{lm:8s} {arm:17s} {k:9s} HV {v['hv']['point']:5.1f} [{v['hv']['lo']:.1f},{v['hv']['hi']:.1f}]"
                          f"  reward {v['reward']['point']:7.2f}  content {v['content']['point']:5.1f}"
                          f"  style {v['sentiment']['point']:5.1f}  calib {v['calib']['point']:5.1f}"
                          f"  seeds {len(v['seed_hv'])} seedHV {np.round(v['seed_hv'], 1).tolist()}")
            print(f"{lm:8s} {arm:17s} dev curve: " + "  ".join(
                f"{s}:{d['dev_reward']:.1f}/HV{d['dev_hv']:.0f}" for s, d in A["dev_curve"].items()))
        for k, v in C["pairwise"].items():
            print(f"{lm:8s} R-REBEL - GRPO {k}: HV {v['hv']['point']:+.1f} [{v['hv']['lo']:+.1f},{v['hv']['hi']:+.1f}]")
        print(f"{lm:8s} empty hint: {C['empty_hint']}")


if __name__ == "__main__":
    main()
