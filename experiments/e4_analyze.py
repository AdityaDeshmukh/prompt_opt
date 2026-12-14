"""E4 analysis: summarization on CNN/DailyMail, quality against brevity (task brief, E4), short protocol.

Units are the training units fixed by the pilot (results/nvwulf/E4/pilot_report.md):
  'content' = quality = min(2 x BERTScore-F1 x 100, 100)   (summ_quality_scale=2)
  'style'   = brevity = 100 x (1 - min(words / 50, 1))      (summ_l_max=50)

Reads
  <outputs>/nv_e4_summ/nv_e4_summ_<arm>_seed0/test_full/output.step.<N>.seed<S>.json   (500 articles x 20 lambda)
  <outputs>/nv_e4_summ/nv_e4_summ_<arm>_seed0/eval/outputs.step.<N>.json               (training-time dev evals)
  <results>/E4/empty_hint/summ_cnndm/empty_hint.seed<S>.json                           (S = 0..4; smoke files skipped)
  <results>/E4/pilot/summ_cnndm/rows_qs2.npz, summary_qs2.json   (instruction baselines: per instruction x article
                                                                   means over 50 samples, same units)

Statistics as in e2_analyze.py / analysis/full_eval.py: task-LM seeds averaged per article, percentile bootstrap
over the 500 test articles (B=2000, rng seed 0). One index draw per replicate is shared by all arms AND the
instruction baselines, so every difference below is paired. This is valid because the pilot and the evaluation
read the same test.jsonl through tst_data_utils.load_summarization_dataset, in the same order (checked: both have
500 articles). Baseline HV = hypervolume of the article-averaged points of an instruction set (A: 8 x "about n
words", B: 5 levels, A+B), as in the pilot; with the shared draws its CI can differ slightly from the pilot's.

An arm without evaluation files is skipped, so the script also runs while evaluations are still missing.

    python experiments/e4_analyze.py --outputs $S/outputs --results $S/results_nvwulf --out $S/results_nvwulf/E4/e4_summary.json
"""
import argparse, glob, json, os, re, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from full_eval import load, metrics, seed_avg, hypervolume, modal_prompt, distinct_prompts  # noqa: E402

CAMP = "nv_e4_summ"
ARMS = ["rrebel_huber_std", "grpo_baseref", "grpo_ent"]
PAIRS = {"R-REBEL - GRPO base-ref": ("rrebel_huber_std", "grpo_baseref"),
         "R-REBEL - GRPO entropy": ("rrebel_huber_std", "grpo_ent"),
         "GRPO entropy - GRPO base-ref": ("grpo_ent", "grpo_baseref")}
BASE_SETS = {"A": list(range(0, 8)), "B": list(range(8, 13)), "AB": list(range(0, 13))}
E_IDX = 13  # training instruction with an empty hint (pilot point E)
KEYS = ("hv", "reward", "content", "sentiment", "calib", "short", "sbind", "met", "feasible")
DKEYS = ("hv", "reward", "content", "sentiment", "calib", "sbind")
SHOW_TAU = (0, 30, 50, 70, 90)


def ci(vals, point):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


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


def base_hv(Q, B, rows, idx=None):
    sl = slice(None) if idx is None else idx
    return float(hypervolume(Q[rows][:, sl].mean(1), B[rows][:, sl].mean(1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()

    pil = os.path.join(a.results, "E4", "pilot", "summ_cnndm")
    P = np.load(os.path.join(pil, "rows_qs2.npz"))
    Q, BR = P["Q"], P["B50"]
    pts = json.load(open(os.path.join(pil, "summary_qs2.json")))["points"]
    names = [p.get("name") or p.get("label") for p in pts]

    out = {"protocol": "Qwen2.5-1.5B-Instruct chat, CNN/DailyMail (articles <= 400 words), summ_l_max=50, "
                       "summ_quality_scale=2; max_train_steps=3000, num_samples=16, seed 0; "
                       "eval 20 lambdas x N=50, 500 test articles",
           "arms": {}, "pairwise": {}, "vs_baseline": {},
           "baselines": {"instructions": [{"name": names[i] if i < len(names) else str(i),
                                           "kind": pts[i].get("kind") if i < len(pts) else None,
                                           "words": pts[i].get("words_mean") if i < len(pts) else None,
                                           "quality": float(Q[i].mean()), "brevity": float(BR[i].mean())}
                                          for i in range(Q.shape[0])]}}
    runs = {}
    for arm in ARMS:
        rd = os.path.join(a.outputs, CAMP, f"{CAMP}_{arm}_seed0")
        by_step = {}
        for f in glob.glob(os.path.join(rd, "test_full", "output.step.*.seed*.json")):
            st, sd = map(int, re.search(r"step\.(\d+)\.seed(\d+)", f).groups())
            by_step.setdefault(st, {})[sd] = f
        out["arms"][arm] = {"dev_curve": dev_curve(rd) if os.path.isdir(rd) else {},
                            "test_files": {str(st): sorted(d) for st, d in sorted(by_step.items())}}
        if by_step:
            runs[arm] = {st: {sd: load(f) for sd, f in sorted(d.items())} for st, d in by_step.items()}

    n_art = Q.shape[1]
    steps = sorted(set().union(*[set(r) for r in runs.values()])) if runs else []
    for st in steps:
        have = [arm for arm in ARMS if arm in runs and st in runs[arm]]
        avg = {arm: seed_avg(list(runs[arm][st].values())) for arm in have}
        for arm in have:
            assert avg[arm]["content"].shape[1] == n_art, (arm, st, avg[arm]["content"].shape, n_art)
        point = {arm: metrics(avg[arm]) for arm in have}
        pairs = {p: xy for p, xy in PAIRS.items() if xy[0] in have and xy[1] in have}
        rng = np.random.default_rng(0)
        boot = {arm: {k: [] for k in KEYS} for arm in have}
        diff = {p: {k: [] for k in DKEYS} for p in pairs}
        bboot = {s: [] for s in BASE_SETS}
        vsb = {(arm, s): [] for arm in have for s in ("A", "AB")}
        for _ in range(a.B):
            idx = rng.integers(0, n_art, n_art)
            m = {arm: metrics(avg[arm], idx) for arm in have}
            bh = {s: base_hv(Q, BR, rows, idx) for s, rows in BASE_SETS.items()}
            for arm in have:
                for k in KEYS:
                    boot[arm][k].append(m[arm][k])
            for p, (x, y) in pairs.items():
                for k in DKEYS:
                    diff[p][k].append(m[x][k] - m[y][k])
            for s in BASE_SETS:
                bboot[s].append(bh[s])
            for arm, s in vsb:
                vsb[arm, s].append(m[arm]["hv"] - bh[s])
        bpoint = {s: base_hv(Q, BR, rows) for s, rows in BASE_SETS.items()}
        for arm in have:
            p = point[arm]
            r0 = runs[arm][st][min(runs[arm][st])]
            tau = [round(100 * l) for l in r0["lams"]]
            out["arms"][arm][f"step{st}"] = {
                "n_eval_seeds": len(runs[arm][st]),
                **{k: ci(boot[arm][k], p[k]) for k in KEYS},
                "seed_hv": [float(hypervolume(r["content"].mean(1), r["style"].mean(1))) for r in runs[arm][st].values()],
                "frontier": {"tau": (100 * avg[arm]["lams"]).tolist(), "content": p["ec"].tolist(),
                             "sentiment": p["es"].tolist(), "feasible": p["ef"].tolist()},
                "prompts_seed%d" % min(runs[arm][st]): {
                    "distinct_per_tau": dict(zip(map(str, tau), distinct_prompts(r0))),
                    "modal": {str(t): modal_prompt(r0, tau.index(t)) for t in SHOW_TAU if t in tau}},
            }
        out["pairwise"][f"step{st}"] = {p: {k: ci(diff[p][k], point[x][k] - point[y][k]) for k in DKEYS}
                                        for p, (x, y) in pairs.items()}
        out["vs_baseline"][f"step{st}"] = {f"{arm} - instructions {s}": ci(vsb[arm, s], point[arm]["hv"] - bpoint[s])
                                           for arm, s in vsb}
        out["baselines"]["hv"] = {s: ci(bboot[s], bpoint[s]) for s in BASE_SETS}
    if "hv" not in out["baselines"]:  # no arm evaluated yet: baseline CIs on their own
        rng = np.random.default_rng(0)
        bb = {s: [] for s in BASE_SETS}
        for _ in range(a.B):
            idx = rng.integers(0, n_art, n_art)
            for s, rows in BASE_SETS.items():
                bb[s].append(base_hv(Q, BR, rows, idx))
        out["baselines"]["hv"] = {s: ci(bb[s], base_hv(Q, BR, rows)) for s, rows in BASE_SETS.items()}
    out["baselines"]["E_pilot"] = {"quality": float(Q[E_IDX].mean()), "brevity": float(BR[E_IDX].mean())}

    eh = []
    for f in sorted(glob.glob(os.path.join(a.results, "E4", "empty_hint", "summ_cnndm", "empty_hint.seed*.json"))):
        if not re.search(r"empty_hint\.seed\d+\.json$", f):
            continue
        d = json.load(open(f))
        eh.append({"seed": d["vllm_seed"], "content": d["content"], "style": d["style"], "hv": d["hv"]})
    out["empty_hint"] = {"seeds": eh,
                         "content": float(np.mean([e["content"] for e in eh])) if eh else None,
                         "style": float(np.mean([e["style"] for e in eh])) if eh else None,
                         "hv": float(np.mean([e["hv"]["point"] for e in eh])) if eh else None}

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for arm, A in out["arms"].items():
        for k, v in A.items():
            if k.startswith("step"):
                print(f"{arm:17s} {k:9s} HV {v['hv']['point']:5.1f} [{v['hv']['lo']:.1f},{v['hv']['hi']:.1f}]"
                      f"  reward {v['reward']['point']:6.2f}  quality {v['content']['point']:5.1f}"
                      f"  brevity {v['sentiment']['point']:5.1f}  calib {v['calib']['point']:5.1f}"
                      f"  met {v['met']['point']:.0f}  seedHV {np.round(v['seed_hv'], 1).tolist()}")
        print(f"{arm:17s} dev: " + "  ".join(f"{s}:{d['dev_reward']:.1f}/HV{d['dev_hv']:.0f}"
                                            for s, d in A["dev_curve"].items()))
    for st, Pp in out["pairwise"].items():
        for p, v in Pp.items():
            print(f"{st:9s} {p:30s} dHV {v['hv']['point']:+5.1f} [{v['hv']['lo']:+.1f},{v['hv']['hi']:+.1f}]"
                  f"  dreward {v['reward']['point']:+.2f}")
    for st, V in out["vs_baseline"].items():
        for p, v in V.items():
            print(f"{st:9s} {p:40s} dHV {v['point']:+5.1f} [{v['lo']:+.1f},{v['hi']:+.1f}]")
    print("baselines HV:", {s: round(v["point"], 1) for s, v in out["baselines"]["hv"].items()},
          "| empty hint:", {k: out["empty_hint"][k] for k in ("content", "style", "hv")})


if __name__ == "__main__":
    main()
