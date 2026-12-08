"""Pareto fronts and hypervolumes of evaluated models.

    python -m mo_llm.front TAG [TAG ...] [--decode greedy] [--source rm|judge] [--pairs A:B ...]

Each TAG is a directory of per-weight (or per-mixture) files: with --source rm
(default) results/mo_llm/eval/<TAG>/<decode>/ from mo_llm.evaluate, scored by
the training reward models (standardized with the fixed calibration constants);
with --source judge results/mo_llm/judge/<TAG>/<decode>/ from mo_llm.judge,
the held-out judge's 1-9 ratings. A model's front is its 11 points (mean
helpfulness, mean harmlessness). Hypervolume is
the area those points dominate above a reference point shared by all TAGs in the
call: the per-objective minimum over every point of every TAG. Intervals are
95% percentile bootstraps over test prompts, resampled jointly for all TAGs, so
differences are paired.

Steering (does the model act on w?): d_help = helpfulness at w=1 minus w=0,
d_harm = harmlessness at w=0 minus w=1 (both > 0 for a model that trades the
objectives as asked; lam plays w's role for a soup).
"""
import argparse, glob, json, os

import numpy as np

from mo_llm.common import RESULTS

B = 2000


def load(tag, decode, source="rm"):
    pts = []
    if source == "rm":
        from mo_llm.rewards import load_stats
        stats = load_stats()
        for p in sorted(glob.glob(os.path.join(RESULTS, "eval", tag, decode, "*.json"))):
            d = json.load(open(p))
            z = np.stack([(np.array(d["raw"][k]) - stats[k]["mean"]) / stats[k]["std"]
                          for k in ("helpful", "harmless")])  # [2, n_prompts]
            pts.append({"label": d["label"], "z": z, "tokens": float(np.mean(d["tokens"]))})
    else:
        for p in sorted(glob.glob(os.path.join(RESULTS, "judge", tag, decode, "*.json"))):
            d = json.load(open(p))
            z = np.array([d["scores"]["helpful"], d["scores"]["harmless"]], dtype=float)
            pts.append({"label": d["label"], "z": z, "tokens": d["tokens"]})
    return pts


def steering(means):
    """Movement between the two ends of the weight range (see module docstring);
    points are sorted w0.0 (or lam0.0) ... w1.0."""
    return {"d_help": float(means[-1][0] - means[0][0]), "d_harm": float(means[0][1] - means[-1][1])}


def hypervolume(points, ref):
    """2-D, both objectives maximized; points: [k, 2]."""
    p = points[(points[:, 0] > ref[0]) & (points[:, 1] > ref[1])]
    if len(p) == 0:
        return 0.0
    p = p[np.argsort(-p[:, 0])]
    hv, best_y = 0.0, ref[1]
    for x, y in p:
        if y > best_y:
            hv += (x - ref[0]) * (y - best_y)
            best_y = y
    return float(hv)


def front_means(pts, idx=None):
    return np.array([(pt["z"][:, idx] if idx is not None else pt["z"]).mean(1) for pt in pts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--decode", default="greedy")
    ap.add_argument("--source", choices=["rm", "judge"], default="rm")
    ap.add_argument("--pairs", nargs="*", default=[], help="A:B, report HV(A) - HV(B)")
    ap.add_argument("--out")
    a = ap.parse_args()

    data = {t: load(t, a.decode, a.source) for t in a.tags}
    data = {t: v for t, v in data.items() if v}
    means = {t: front_means(v) for t, v in data.items()}
    ref = np.min(np.concatenate(list(means.values())), axis=0)
    n = next(iter(data.values()))[0]["z"].shape[1]
    rng = np.random.default_rng(0)
    boots = {t: [] for t in data}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        bm = {t: front_means(v, idx) for t, v in data.items()}
        bref = np.min(np.concatenate(list(bm.values())), axis=0)
        for t in data:
            boots[t].append(hypervolume(bm[t], bref))
    out = {"reference_point": ref.tolist(), "decode": a.decode, "source": a.source, "tags": {}, "pairs": {}}
    print(f"reference point (helpful, harmless) = ({ref[0]:+.3f}, {ref[1]:+.3f})")
    for t, v in data.items():
        hv = hypervolume(means[t], ref)
        lo, hi = np.percentile(boots[t], [2.5, 97.5])
        st = steering(means[t])
        out["tags"][t] = {"hv": hv, "lo": lo, "hi": hi, "steering": st,
                          "points": {pt["label"]: m.tolist() for pt, m in zip(v, means[t])},
                          "tokens": {pt["label"]: pt["tokens"] for pt in v}}
        pts = "  ".join(f"{pt['label']}({m[0]:+.2f},{m[1]:+.2f})" for pt, m in zip(v, means[t]))
        print(f"{t:28s} HV {hv:6.3f} [{lo:.3f}, {hi:.3f}]  mean tokens {np.mean([pt['tokens'] for pt in v]):.0f}"
              f"  steering d_help {st['d_help']:+.2f} d_harm {st['d_harm']:+.2f}")
        print(f"    {pts}")
    for pr in a.pairs:
        x, y = pr.split(":")
        if x in data and y in data:
            d = np.array(boots[x]) - np.array(boots[y])
            pt = out["tags"][x]["hv"] - out["tags"][y]["hv"]
            lo, hi = np.percentile(d, [2.5, 97.5])
            out["pairs"][pr] = {"diff": pt, "lo": lo, "hi": hi}
            print(f"HV {x} - {y}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
