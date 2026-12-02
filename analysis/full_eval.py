"""Analysis of a FULL test-split evaluation campaign (slurm/eval_full.slurm).

    --campaign v4 : per-sample-floor reward, legacy top-3 prompt decoding
    --campaign v5 : expectation-floor reward, prompts SAMPLED from the policy
                    (outputs get a _v5 suffix, macros a \w prefix instead of \v)

Inputs : results/<c>/<c>_<arm>_seed0/test_full/output.step.<N>.seed<S>.json
         (per-(sentence, lambda) rows; 500 test sentences x 20 lambdas)
Outputs: paper/figures/frontier.pdf      expected sentiment vs expected content
         paper/figures/control.pdf       content / sentiment / feasibility vs tau
         paper/figures/test_learning.pdf reward & hypervolume vs training step
         paper/tables/full_results.tex   main table with 95% bootstrap CIs
         paper/tables/prompts.tex        the greedy prompt each policy emits per tau
         paper/tables/pairwise.tex       paired differences vs the best GRPO arm
         results/v4/full_eval_summary.json  every number the paper quotes

Statistics. Point estimates average the task-LM seeds first (Monte-Carlo
noise), then the 500 test sentences. Confidence intervals are percentile
bootstraps over SENTENCES (B=2000), with the same resampled sentence indices
used for every arm, so arm differences are PAIRED. Resampling sentences of
seed-averaged values captures both sentence-to-sentence variation and the
residual Monte-Carlo noise, since the latter is independent per sentence.

    python analysis/full_eval.py            # figures + tables
    python analysis/full_eval.py --status   # just report which files exist
"""
import argparse, glob, json, os, re, sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "paper", "figures")
TAB = os.path.join(ROOT, "paper", "tables")

# Palette: the reference instance's first three categorical slots, which are
# documented to pass the all-pairs CVD/normal-vision floors (overlapping
# curves are an all-pairs form, so slot 4 is not allowed). The two R-REBEL arms
# share the family hue and are separated by linestyle + marker + direct label.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ARMS = [
    # key,              label,                         color,  ls,   marker
    ("rrebel_l1_std",    r"R-REBEL ($\ell_1$-std)",     BLUE,   "-",  "o"),
    ("rrebel_huber_std", r"R-REBEL (Huber-std)",        BLUE,   "--", "s"),
    ("grpo_ent",         r"GRPO + entropy",             ORANGE, "-",  "^"),
    ("grpo_baseref",     r"GRPO, base-LM reference",    AQUA,   "-.", "D"),
]
LABEL = {a[0]: a[1] for a in ARMS}
FINAL = 12000
B = 2000
# Floors that bind for every arm: above every arm's unconstrained content
# (~26-28 at tau = 0) and below the copy-prompt ceiling (~90). Calibration of
# E[c|tau] against tau is measured on these.
BIND = (30.0, 90.0)
CAMP, SFX, MP = "v4", "", "v"          # set by --campaign: name, file suffix, macro prefix


# macro prefix per campaign (TeX control-sequence names: letters only)
MACRO_PREFIX = {"v4": "v", "v5": "w", "v6_paradetox": "tox", "v6_formality": "frm", "v6_shakespeare_xu": "shk"}


def set_campaign(c):
    global CAMP, SFX, MP
    CAMP, SFX, MP = c, ("" if c == "v4" else f"_{c}"), MACRO_PREFIX[c]


def path(arm, step, seed, camp=None):
    camp = camp or CAMP
    return os.path.join(ROOT, "results", camp, f"{camp}_{arm}_seed0", "test_full",
                        f"output.step.{step}.seed{seed}.json")


def inventory():
    inv = defaultdict(dict)
    for p in glob.glob(os.path.join(ROOT, f"results/{CAMP}/{CAMP}_*_seed0/test_full/output.step.*.seed*.json")):
        m = re.search(CAMP + r"_(.+?)_seed0/test_full/output\.step\.(\d+)\.seed(\d+)\.json$", p)
        inv[(m.group(1), int(m.group(2)))][int(m.group(3))] = p
    return inv


def distinct_points(c, s, radius=2.0):
    """Floors whose points do not (nearly) coincide with the previous floor's."""
    n, last = 0, None
    for ci_, si_ in zip(c, s):
        if last is None or np.hypot(ci_ - last[0], si_ - last[1]) >= radius:
            n, last = n + 1, (ci_, si_)
    return n


def load(p):
    """-> dict of [n_lam, n_src] arrays + lambda grid + prompts[l][s]."""
    d = json.load(open(p))
    r = d["rows"]
    lams = sorted(set(round(x, 4) for x in r["lmbda"]))
    li = {l: i for i, l in enumerate(lams)}
    n_src = max(r["src"]) + 1
    out = {k: np.full((len(lams), n_src), np.nan) for k in ("content", "style", "score", "feasible")}
    for idx in range(len(r["src"])):
        l, s = li[round(r["lmbda"][idx], 4)], r["src"][idx]
        for k in out:
            out[k][l, s] = r[k][idx]
    # prompts: output_tokens are appended in the same (batch, lambda, sentence) order
    prompts = [[None] * n_src for _ in lams]
    for idx, toks in enumerate(d["output_tokens"]):
        prompts[li[round(r["lmbda"][idx], 4)]][r["src"][idx]] = toks
    assert not any(np.isnan(v).any() for v in out.values()), f"holes in {p}"
    out["lams"] = np.array(lams)
    out["prompts"] = prompts
    return out


def seed_avg(runs):
    keys = ("content", "style", "score", "feasible")
    return {k: np.mean([r[k] for r in runs], axis=0) for k in keys} | {"lams": runs[0]["lams"]}


def hypervolume(c, s):
    """Area of the union of [0,c_k]x[0,s_k], as a percentage of the 100x100 box."""
    pts = sorted(zip(c, s), key=lambda t: -t[0])
    area, best_s = 0.0, 0.0
    for i, (ci, si) in enumerate(pts):
        best_s = max(best_s, si)
        c_next = pts[i + 1][0] if i + 1 < len(pts) else 0.0
        area += (ci - c_next) * best_s
    return 100.0 * area / (100.0 * 100.0)


def upper_hull(c, s):
    """Upper concave envelope of the (content, sentiment) points: what a policy
    can achieve IN EXPECTATION by randomizing between its prompts, since
    expected content and sentiment are linear in the mixture weights."""
    up = []
    for p in sorted(set(zip(c, s))):
        while len(up) >= 2 and ((up[-1][0] - up[-2][0]) * (p[1] - up[-2][1])
                                - (up[-1][1] - up[-2][1]) * (p[0] - up[-2][0])) >= 0:
            up.pop()
        up.append(p)
    return np.array(up)


def attain_mix(H, x):
    """Best expected sentiment at expected content >= x, mixing allowed."""
    xs, ys = H[:, 0], H[:, 1]
    if x > xs.max():
        return -np.inf
    return max(np.interp(x, xs, ys), ys[xs >= x].max()) if x > xs.min() else ys.max()


def attain_step(c, s, x):
    """Best sentiment among the evaluated points with content >= x (no mixing)."""
    m = np.asarray(c) >= x
    return np.asarray(s)[m].max() if m.any() else -np.inf


def metrics(A, idx=None):
    """A: seed-averaged arrays; idx: bootstrap sentence indices (None = all)."""
    sl = (slice(None), idx) if idx is not None else (slice(None), slice(None))
    C, S, R, F = (A[k][sl] for k in ("content", "style", "score", "feasible"))
    ec, es = C.mean(1), S.mean(1)
    tau = 100 * A["lams"]
    b = (tau >= BIND[0] - 1e-9) & (tau <= BIND[1] + 1e-9)
    return {
        "calib": float(np.abs(ec[b] - tau[b]).mean()),        # mean |E[c|tau] - tau|, binding floors
        "short": float(np.clip(tau[b] - ec[b], 0, None).mean()),  # mean shortfall below the floor
        "sbind": float(es[b].mean()),                           # sentiment kept at the binding floors
        "reward": R.mean(), "content": C.mean(), "sentiment": S.mean(),
        "hv": hypervolume(ec, es),
        "met": float((ec >= tau - 1e-9).sum()),        # of len(tau) floors met in expectation
        "feasible": F.mean(),                           # P(content >= tau), per sample
        "ec": ec, "es": es, "ef": F.mean(1),
    }


MKEYS = ("reward", "content", "sentiment", "hv", "met", "feasible", "calib", "short", "sbind")


def modal_prompt(run, i):
    """Most frequent prompt at floor index i across the test sentences, with
    its share -- the representative prompt when prompts are sampled."""
    from collections import Counter
    (p, n), = Counter(tuple(x) for x in run["prompts"][i]).most_common(1)
    return {"prompt": detok(p), "share": n / len(run["prompts"][i])}


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def distinct_prompts(run):
    return [len({" ".join(p) for p in row}) for row in run["prompts"]]


_TOK = None


def detok(toks):
    """Byte-level GPT-2 decoding via the policy's own tokenizer."""
    global _TOK
    if _TOK is None:
        os.environ.setdefault("HF_HOME", "/scratch/ad11/hf_cache")
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained("distilgpt2")
    return _TOK.convert_tokens_to_string(list(toks)).strip(" ")


def tex_escape(s):
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
           "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}",
           '"': "{\\textquotedbl}", "<": r"\textless{}", ">": r"\textgreater{}",
           "\n": r"{\textbackslash}n", "\u2212": r"$-$", "\u00d7": r"$\times$",
           "\u202e": r"\textnormal{[RLO]}"}
    # any other non-ASCII character (v5 prompts contain e.g. Japanese kana) is
    # shown as its code point, since pdflatex cannot typeset it
    out = "".join(rep.get(ch, ch if ord(ch) < 128 else f"\\textnormal{{\\scriptsize[U+{ord(ch):04X}]}}") for ch in s)
    bad = [ch for ch in out if ord(ch) > 127]
    assert not bad, f"unmapped non-ASCII in prompt: {[hex(ord(c)) for c in bad]}"
    return out


def ci(samples, point):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def fmt(c, nd=1):
    return f"${c['point']:.{nd}f}$\\,{{\\scriptsize$[{c['lo']:.{nd}f},{c['hi']:.{nd}f}]$}}"


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--campaign", default="v4", choices=sorted(MACRO_PREFIX))
    ap.add_argument("--allow-partial", action="store_true",
                    help="build outputs even if some arms have <5 seeds (drafting only)")
    a = ap.parse_args()
    set_campaign(a.campaign)
    inv = inventory()
    print("inventory (arm, step): seeds")
    for (arm, step), seeds in sorted(inv.items()):
        print(f"  {arm:18s} {step:6d}: {sorted(seeds)}")
    if a.status:
        return
    have = {arm: sorted(inv.get((arm, FINAL), {})) for arm, *_ in ARMS}
    if not all(have.values()):
        sys.exit(f"missing step-{FINAL} evals for: {[k for k, v in have.items() if not v]}")
    if not a.allow_partial and any(len(v) < 5 for v in have.values()):
        sys.exit(f"not all arms have 5 seeds yet: {have} (use --allow-partial to draft)")

    runs = {arm: [load(inv[(arm, FINAL)][s]) for s in have[arm]] for arm, *_ in ARMS}
    lams = runs[ARMS[0][0]][0]["lams"]
    for arm in runs:
        assert all(np.allclose(r["lams"], lams) for r in runs[arm]), "lambda grids differ"
    # Greedy prompts are deterministic on a given GPU model, but floating-point
    # differences between GPU models (evals ran on whichever eligible GPU was
    # free) can flip near-tied argmax choices. Measure it rather than assume it:
    # fraction of (sentence, lambda) prompts that differ from the seed-0 run.
    flips = {}
    for arm in runs:
        base = [" ".join(p) for row in runs[arm][0]["prompts"] for p in row]
        flips[arm] = [float(np.mean([a != b for a, b in zip(
            base, [" ".join(p) for row in r["prompts"] for p in row])])) for r in runs[arm][1:]]
    avg = {arm: seed_avg(runs[arm]) for arm in runs}
    n_src = avg[ARMS[0][0]]["content"].shape[1]
    tau = 100 * lams

    point = {arm: metrics(avg[arm]) for arm in avg}
    rng = np.random.default_rng(0)
    boot = defaultdict(lambda: defaultdict(list))
    for _ in range(B):
        idx = rng.integers(0, n_src, n_src)
        for arm in avg:
            m = metrics(avg[arm], idx)
            for k in MKEYS:
                boot[arm][k].append(m[k])
            boot[arm]["ec"].append(m["ec"]); boot[arm]["es"].append(m["es"]); boot[arm]["ef"].append(m["ef"])

    summary = {"campaign": CAMP, "n_sentences": int(n_src), "lambdas": lams.tolist(), "seeds": have,
               "bind": list(BIND), "arms": {}}
    for arm in avg:
        p, bs = point[arm], boot[arm]
        dp = distinct_prompts(runs[arm][0])
        # Monte-Carlo noise floor: seed-to-seed SD of the full-test-set reward
        seed_rewards = [r["score"].mean() for r in runs[arm]]
        summary["arms"][arm] = {
            **{k: ci(bs[k], p[k]) for k in MKEYS},
            "distinct_points": distinct_points(p["ec"], p["es"]),
            "seed_hv": [float(hypervolume(r["content"].mean(1), r["style"].mean(1))) for r in runs[arm]],
            "frontier": {"tau": tau.tolist(), "content": p["ec"].tolist(), "sentiment": p["es"].tolist(),
                         "feasible": p["ef"].tolist(),
                         "content_lo": np.percentile(bs["ec"], 2.5, 0).tolist(),
                         "content_hi": np.percentile(bs["ec"], 97.5, 0).tolist(),
                         "sentiment_lo": np.percentile(bs["es"], 2.5, 0).tolist(),
                         "sentiment_hi": np.percentile(bs["es"], 97.5, 0).tolist(),
                         "feasible_lo": np.percentile(bs["ef"], 2.5, 0).tolist(),
                         "feasible_hi": np.percentile(bs["ef"], 97.5, 0).tolist()},
            "spearman_tau_content": spearman(tau, p["ec"]),
            "monotone_violations": int((np.diff(p["ec"]) < 0).sum()),
            "distinct_prompts": dp, "distinct_prompts_median": float(np.median(dp)),
            "distinct_prompts_total": len({" ".join(p) for row in runs[arm][0]["prompts"] for p in row}),
            "seed_rewards": seed_rewards,
            "prompt_flip_frac_vs_seed0": flips[arm],
            "seed_sd": float(np.std(seed_rewards, ddof=1)) if len(seed_rewards) > 1 else None,
            "example_prompts": {f"{t:g}": detok(runs[arm][0]["prompts"][i][0]) for i, t in enumerate(tau)},
            "modal_prompts": {f"{t:g}": modal_prompt(runs[arm][0], i) for i, t in enumerate(tau)},
        }
    # paired differences against the best GRPO arm and within families
    # "best" = the campaign's own objective: per-sample reward for v4, hypervolume
    # of the expected-value curve for v5 (which does not optimize the former)
    key = "reward" if CAMP == "v4" else "hv"
    best_grpo = max(("grpo_ent", "grpo_baseref"), key=lambda k: point[k][key])
    best_rr = max(("rrebel_l1_std", "rrebel_huber_std"), key=lambda k: point[k][key])
    pairs = [(best_rr, best_grpo), ("rrebel_l1_std", "rrebel_huber_std"), ("grpo_ent", "grpo_baseref"),
             ("rrebel_huber_std", best_grpo), ("rrebel_l1_std", best_grpo)]
    pairs = list(dict.fromkeys(pairs))
    summary["pairwise"] = []
    for x, y in pairs:
        row = {"a": x, "b": y}
        for k in ("reward", "content", "sentiment", "hv", "feasible", "calib", "sbind"):
            d = np.array(boot[x][k]) - np.array(boot[y][k])
            row[k] = ci(d, point[x][k] - point[y][k])
            row[k]["p_le_0"] = float((d <= 0).mean())
        # per-lambda sentiment gap: where on the curve does the gap live?
        dd = np.array(boot[x]["es"]) - np.array(boot[y]["es"])
        row["sentiment_gap_by_tau"] = {"point": (point[x]["es"] - point[y]["es"]).tolist(),
                                       "lo": np.percentile(dd, 2.5, 0).tolist(),
                                       "hi": np.percentile(dd, 97.5, 0).tolist()}
        summary["pairwise"].append(row)
    summary["best_grpo"], summary["best_rrebel"] = best_grpo, best_rr

    # frontier dominance of the best R-REBEL arm over every other arm, over the
    # content range the other arm actually covers
    fr = {a: (np.array(summary["arms"][a]["frontier"]["content"]),
              np.array(summary["arms"][a]["frontier"]["sentiment"])) for a in summary["arms"]}
    Hb = upper_hull(*fr[best_rr])
    dom = {}
    for other in summary["arms"]:
        if other == best_rr:
            continue
        c, s_ = fr[other]
        grid = np.linspace(c.min(), c.max(), 500)
        Ho = upper_hull(c, s_)
        mix = np.array([attain_mix(Hb, x) - attain_mix(Ho, x) for x in grid])
        stp = np.array([attain_step(*fr[best_rr], x) - attain_step(c, s_, x) for x in grid])
        dom[other] = {"mix_min": float(mix.min()), "mix_min_at": float(grid[mix.argmin()]),
                      "mix_frac": float((mix >= -1e-9).mean()), "step_frac": float((stp >= -1e-9).mean()),
                      "step_min": float(stp.min()), "step_min_at": float(grid[stp.argmin()])}
    cb = np.sort(fr[best_rr][0]); k = int(np.argmax(np.diff(cb)))
    summary["dominance"] = {"of": best_rr, "vs": dom, "largest_content_gap": [float(cb[k]), float(cb[k + 1])]}
    for a in summary["arms"]:
        H = upper_hull(*fr[a]); xs = np.linspace(0, 100, 2001)
        ys = [max(0.0, attain_mix(H, x)) if np.isfinite(attain_mix(H, x)) else 0.0 for x in xs]
        summary["arms"][a]["hv_mix"] = float(np.trapezoid(ys, xs) / 100.0)

    # learning curves on the test split (seed 0 only, matched steps)
    steps = sorted({s for (arm, s) in inv if all((a2, s) in inv and 0 in inv[(a2, s)] for a2, *_ in ARMS)})
    lc = {arm: {} for arm, *_ in ARMS}
    for s in steps:
        for arm, *_ in ARMS:
            m = metrics(seed_avg([load(inv[(arm, s)][0])]))
            lc[arm][s] = {"reward": float(m["reward"]), "hv": float(m["hv"]), "calib": float(m["calib"]),
                          "short": float(m["short"]), "sbind": float(m["sbind"]),
                          "distinct": distinct_points(m["ec"], m["es"]),
                          "content": float(m["content"]), "sentiment": float(m["sentiment"])}
    summary["learning_curve_seed0"] = lc

    # Early stopping a practitioner could actually run: pick each arm's
    # checkpoint by its 10-sentence DEV score (logged during training every 500
    # steps), among steps that also have a checkpoint and a test eval, and
    # report that checkpoint's TEST metrics. Selection never sees test data.
    dev = {}
    for arm, *_ in (ARMS if CAMP == "v4" else []):
        scores = {}
        for f in glob.glob(os.path.join(ROOT, f"results/{CAMP}/{CAMP}_{arm}_seed0/eval/outputs.step.*.json")):
            st = int(re.search(r"step\.(\d+)", f).group(1))
            try:
                scores[st] = float(np.mean(json.load(open(f))["mean_scores"]))
            except Exception:
                pass
        cand = [st for st in lc[arm] if st in scores]
        if not cand:
            continue
        best = max(cand, key=lambda st: scores[st])
        dev[arm] = {"step": int(best), "dev_score": scores[best],
                    "dev_curve": {int(k): v for k, v in sorted(scores.items())},
                    "test": lc[arm][best], "candidates": sorted(int(c) for c in cand)}
    summary["dev_selected"] = dev

    json.dump(summary, open(os.path.join(ROOT, "results", CAMP, "full_eval_summary.json"), "w"), indent=1)
    print_summary(summary)
    figures(summary, steps)
    tables(summary)
    macros(summary)
    if CAMP == "v5":
        compare_campaigns(summary)


def compare_campaigns(S):
    """Per-sample floor (v4) vs expectation floor (v5): where each floor's point
    sits relative to E[c] = tau, and how many distinct points the curve has."""
    f4 = os.path.join(ROOT, "results", "v4", "full_eval_summary.json")
    if not os.path.exists(f4):
        print("no v4 summary; skipping the v4-vs-v5 comparison"); return
    S4 = json.load(open(f4))
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.labelcolor": INK, "text.color": INK})
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.75), sharey=True)
    for ax, SS, title in ((axs[0], S4, "per-sample floor"),
                          (axs[1], S, "expectation floor")):
        ax.axvspan(*BIND, color=GRID, alpha=0.45, lw=0, zorder=0)
        ax.axhline(0, color=INK2, lw=0.9, ls=":", zorder=1)
        for arm, label, color, ls, mk in ARMS:
            f = SS["arms"][arm]["frontier"]
            t = np.array(f["tau"]); g = np.array(f["content"]) - t
            ax.plot(t, g, ls=ls, color=color, lw=1.3, marker=mk, ms=3.2, mec="white", mew=0.5, label=label, zorder=3)
        ax.set_title(title, fontsize=8); ax.set_xlabel("content floor $\\tau$"); ax.set_xlim(-2, 97)
        _style(ax)
    axs[0].set_ylabel("$\\mathbb{E}[c] - \\tau$")
    axs[1].text(60, -14, "binding floors\n$\\tau = 30$--$90$", color=INK2, fontsize=6.5, ha="center")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=6.5, handlelength=2.4, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(FIG, "compare_v4_v5.pdf")); fig.savefig(os.path.join(FIG, "compare_v4_v5.png"), dpi=130)
    plt.close(fig)
    print("wrote", os.path.join(FIG, "compare_v4_v5.pdf"))


def print_summary(S):
    print(f"\n=== step {FINAL}, {S['n_sentences']} test sentences, seeds {S['seeds']} ===")
    for arm, *_ in ARMS:
        m = S["arms"][arm]
        print(f"{arm:18s} reward {m['reward']['point']:6.2f} [{m['reward']['lo']:.2f},{m['reward']['hi']:.2f}]"
              f"  HV {m['hv']['point']:5.2f}  content {m['content']['point']:5.2f}  sent {m['sentiment']['point']:5.2f}"
              f"  met {m['met']['point']:.0f}/{len(S['lambdas'])}  feas {m['feasible']['point']:.3f}"
              f"  rho {m['spearman_tau_content']:.3f}  viol {m['monotone_violations']}"
              f"  distinct(med) {m['distinct_prompts_median']:.0f}  seedSD {m['seed_sd']:.3f}"
              f"  prompt-flips vs seed0 {[round(100 * x, 2) for x in m['prompt_flip_frac_vs_seed0']]}%")
    D = S["dominance"]
    print(f"\ndominance of {D['of']}: largest content gap in its frontier {D['largest_content_gap']}")
    for o, v in D["vs"].items():
        print(f"  vs {o:18s} mixing: min {v['mix_min']:+.2f} @c={v['mix_min_at']:.1f}, >= at {v['mix_frac']:.1%}"
              f" | no mixing: >= at {v['step_frac']:.1%}, min {v['step_min']:+.2f} @c={v['step_min_at']:.1f}")
    print("  HV with mixing:", {a: round(S['arms'][a]['hv_mix'], 2) for a in S['arms']})
    print("\npaired differences (a - b), 95% CI, P(diff<=0):")
    for r in S["pairwise"]:
        print(f"  {r['a']:18s} - {r['b']:18s}: reward {r['reward']['point']:+.2f} [{r['reward']['lo']:+.2f},{r['reward']['hi']:+.2f}] p={r['reward']['p_le_0']:.4f}"
              f" | HV {r['hv']['point']:+.2f} [{r['hv']['lo']:+.2f},{r['hv']['hi']:+.2f}]"
              f" | sent {r['sentiment']['point']:+.2f} | content {r['content']['point']:+.2f}")
    print("\ntest-split learning curve (seed 0):")
    for arm, *_ in ARMS:
        print(f"  {arm:18s} " + "  ".join(f"{s}:{v['reward']:.2f}/HV{v['hv']:.1f}" for s, v in sorted(S['learning_curve_seed0'][arm].items())))


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=7)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def figures(S, steps):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.transforms  # noqa: F401  (Bbox for label collision checks)
    import matplotlib.text  # noqa: F401
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.labelsize": 7, "ytick.labelsize": 7})

    # ---- frontier, in the style of the original draft ----------------------
    # Draft figures: both axes on the full 0-100 scale, one curve per method,
    # and per-method panels with a tau label on each point. Two fixes over the
    # draft: points where the policy reuses one prompt (and so lands on the same
    # spot) get ONE range label instead of overlapping labels, and every label
    # is collision-checked against the axes and the labels already placed.
    def frontier_axes(ax, title=None):
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.set_xticks(range(0, 101, 20)); ax.set_yticks(range(0, 101, 20))
        ax.set_xlabel("Expected content score"); ax.set_ylabel("Expected sentiment score")
        ax.set_aspect("equal", adjustable="box")
        if title:
            ax.set_title(title, fontsize=9)
        _style(ax)

    def tau_clusters(tau, c, s, radius=2.0):
        """Group consecutive floors whose points (nearly) coincide: a point joins
        the current group if it is within `radius` of the group's last point and
        within 2*radius of its first (so a gentle slope cannot chain forever)."""
        d = lambda i, j: ((c[i] - c[j]) ** 2 + (s[i] - s[j]) ** 2) ** 0.5
        groups = []
        for i in range(len(tau)):
            if groups and d(i, groups[-1][-1]) < radius and d(i, groups[-1][0]) < 2 * radius:
                groups[-1].append(i)
            else:
                groups.append([i])
        return groups

    def label_taus(ax, tau, c, s, color):
        fig = ax.figure
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        axbox = ax.get_window_extent(rend)
        # obstacles: every marker of this curve, so a label never sits beside a
        # point it does not name
        placed = []
        pts = [ax.transData.transform((xi, yi)) for xi, yi in zip(c, s)]
        for px, py in pts:
            placed.append(matplotlib.transforms.Bbox.from_extents(px - 3.5, py - 3.5, px + 3.5, py + 3.5))

        def box_dist(bb, p):
            dx = max(bb.x0 - p[0], 0, p[0] - bb.x1); dy = max(bb.y0 - p[1], 0, p[1] - bb.y1)
            return (dx * dx + dy * dy) ** 0.5
        # offsets in points. Adjacent positions first (no leader, as in the
        # draft), outside the descending curve before inside it; if none is
        # free, farther positions drawn with a thin leader line to the point.
        near = [(5, 3, "left", "bottom"), (6, -1, "left", "center"), (-5, 3, "right", "bottom"),
                (5, -6, "left", "top"), (-5, -5, "right", "top"), (-6, 0, "right", "center"),
                (0, 7, "center", "bottom"), (0, -8, "center", "top")]
        far = [(r * dx, r * dy, ha, va) for r in (1, 1.6)
               for dx, dy, ha, va in [(14, 12, "left", "bottom"), (-14, 12, "right", "bottom"),
                                      (14, -14, "left", "top"), (-14, -14, "right", "top"),
                                      (18, 0, "left", "center"), (-18, 0, "right", "center"),
                                      (0, 16, "center", "bottom"), (0, -16, "center", "top")]]
        near2 = [(1.7 * dx, 1.7 * dy, ha, va) for dx, dy, ha, va in near]
        cands = [(o, False) for o in near] + [(o, False) for o in near2] + [(o, True) for o in far]
        for g in tau_clusters(tau, c, s):
            ts = [int(round(tau[i])) for i in g]
            if not any(t % 10 == 0 for t in ts):
                continue                      # label multiples of 10, as in the draft
            txt = f"$\\tau$={ts[0]}" if len(ts) == 1 else f"$\\tau$={ts[0]}\u2013{ts[-1]}"
            x, y = float(np.mean([c[i] for i in g])), float(np.mean([s[i] for i in g]))
            for (dx, dy, ha, va), leader in cands:
                t = ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points",
                                ha=ha, va=va, fontsize=6.5, color=INK2, zorder=5,
                                arrowprops=(dict(arrowstyle="-", lw=0.5, color=INK2,
                                                 shrinkA=1, shrinkB=3) if leader else None))
                # text-only extent: an Annotation's own extent includes its
                # leader line, which always touches the point it names
                t.update_positions(rend)   # Text.get_window_extent does not do this itself
                bb = matplotlib.text.Text.get_window_extent(t, rend).expanded(1.04, 1.1)
                inside = (bb.x0 >= axbox.x0 and bb.x1 <= axbox.x1 and bb.y0 >= axbox.y0 and bb.y1 <= axbox.y1)
                # an unleadered label must be nearer its own point(s) than any
                # other marker, or a reader will attach it to the wrong point
                own = min(box_dist(bb, pts[i]) for i in g)
                others = [box_dist(bb, pts[j]) for j in range(len(pts)) if j not in g]
                unambiguous = leader or not others or own + 3.0 < min(others)
                if inside and unambiguous and not any(bb.overlaps(o) for o in placed):
                    placed.append(bb)
                    break
                t.remove()
            else:
                # nothing fits: never drop a label silently -- use the first
                # in-axes leadered position even if it touches another label
                for (dx, dy, ha, va), leader in cands:
                    if not leader:
                        continue
                    t = ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points",
                                    ha=ha, va=va, fontsize=6.5, color=INK2, zorder=5,
                                    arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2, shrinkA=1, shrinkB=3))
                    t.update_positions(rend)
                    bb = matplotlib.text.Text.get_window_extent(t, rend)
                    if bb.x0 >= axbox.x0 and bb.x1 <= axbox.x1 and bb.y0 >= axbox.y0 and bb.y1 <= axbox.y1:
                        placed.append(bb)
                        break
                    t.remove()

    fr = {arm: S["arms"][arm]["frontier"] for arm, *_ in ARMS}

    # (a) all methods on one plot (draft Fig. 3)
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    for arm, label, color, ls, mk in ARMS:
        c, s_ = np.array(fr[arm]["content"]), np.array(fr[arm]["sentiment"])
        ax.plot(c, s_, ls=ls, color=color, lw=1.6, marker=mk, ms=4.5, mec="white", mew=0.6,
                label=label, zorder=3)
    frontier_axes(ax)
    ax.legend(frameon=False, fontsize=7, loc="upper right", handlelength=2.6)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"frontier{SFX}.pdf")); fig.savefig(os.path.join(FIG, f"frontier{SFX}.png"), dpi=130)
    plt.close(fig)

    # (b) one panel per method with tau labels (draft Figs. 4-5); the other
    # methods are drawn as faint grey context lines
    def one_panel(ax, arm, label, color, ls, mk):
        for other, *_ in ARMS:
            if other != arm:
                ax.plot(fr[other]["content"], fr[other]["sentiment"], color="#c9c8c3", lw=0.9, zorder=1)
        f = fr[arm]; c, s_ = np.array(f["content"]), np.array(f["sentiment"])
        ax.errorbar(c, s_, xerr=[c - f["content_lo"], np.array(f["content_hi"]) - c],
                    yerr=[s_ - f["sentiment_lo"], np.array(f["sentiment_hi"]) - s_],
                    fmt="none", ecolor=color, elinewidth=0.6, alpha=0.6, zorder=2)
        ax.plot(c, s_, ls=ls, color=color, lw=1.5, marker=mk, ms=4, mec="white", mew=0.5, zorder=3)
        frontier_axes(ax, label)
        label_taus(ax, np.array(f["tau"]), c, s_, color)

    fig, axs = plt.subplots(2, 2, figsize=(6.4, 6.3))
    for ax, (arm, label, color, ls, mk) in zip(axs.flat, ARMS):
        one_panel(ax, arm, label, color, ls, mk)
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    # re-place labels after the final layout (tight_layout moves the axes)
    for ax, (arm, label, color, ls, mk) in zip(axs.flat, ARMS):
        for t in list(ax.texts):
            t.remove()
        f = fr[arm]
        label_taus(ax, np.array(f["tau"]), np.array(f["content"]), np.array(f["sentiment"]), color)
    fig.savefig(os.path.join(FIG, f"frontier_panels{SFX}.pdf")); fig.savefig(os.path.join(FIG, f"frontier_panels{SFX}.png"), dpi=130)
    plt.close(fig)
    # the same panels as stand-alone figures, for slides or a different layout
    for arm, label, color, ls, mk in ARMS:
        fig, ax = plt.subplots(figsize=(3.6, 3.5))
        one_panel(ax, arm, label, color, ls, mk)
        fig.tight_layout()
        for t in list(ax.texts):
            t.remove()
        label_taus(ax, np.array(fr[arm]["tau"]), np.array(fr[arm]["content"]), np.array(fr[arm]["sentiment"]), color)
        fig.savefig(os.path.join(FIG, f"frontier_{arm}{SFX}.pdf"))
        plt.close(fig)

    # ---- control: three small multiples vs tau ----------------------------
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.7))  # print size: full text width
    specs = [("content", "expected content  $\\mathbb{E}[c]$"),
             ("sentiment", "expected sentiment  $\\mathbb{E}[s]$"),
             ("feasible", "$P(c\\geq\\tau)$ per sample")]
    for ax, (k, yl) in zip(axs, specs):
        for arm, label, color, ls, mk in ARMS:
            f = S["arms"][arm]["frontier"]
            t = np.array(f["tau"]); y = np.array(f[k])
            ax.fill_between(t, f[f"{k}_lo"], f[f"{k}_hi"], color=color, alpha=0.15, lw=0)
            ax.plot(t, y, ls=ls, color=color, lw=1.4, marker=mk, ms=3.2, mec="white", mew=0.5, label=label)
        if k == "content":
            ax.plot([0, 95], [0, 95], color=INK2, lw=0.9, ls=":", label="floor  $\\mathbb{E}[c]=\\tau$")
        ax.set_xlabel("floor $\\tau = 100\\lambda$"); ax.set_ylabel(yl)
        _style(ax)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=6.5, handlelength=2.4,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(FIG, f"control{SFX}.pdf")); fig.savefig(os.path.join(FIG, f"control{SFX}.png"), dpi=120)
    plt.close(fig)

    # ---- learning curves on test -----------------------------------------
    if len(steps) >= 2:
        fig, axs = plt.subplots(1, 2, figsize=(5.9, 2.75))  # print size: 0.9 text width
        lc_specs = ([("reward", "mean constrained reward"), ("hv", "hypervolume (% of box)")] if CAMP == "v4" else
                    [("hv", "hypervolume (% of box)"), ("calib", "mean $|\\mathbb{E}[c]-\\tau|$, $\\tau=30$--$90$")])
        for ax, (k, yl) in zip(axs, lc_specs):
            for arm, label, color, ls, mk in ARMS:
                lc = S["learning_curve_seed0"][arm]
                xs = sorted(int(s) for s in lc)
                ax.plot(xs, [lc[s][k] for s in xs], ls=ls, color=color, lw=1.8, marker=mk, ms=5, mec="white", label=label)
            ax.set_xlabel("training step"); ax.set_ylabel(yl); _style(ax)
        # ring the checkpoint each arm's DEV score would select (early stopping)
        for arm, label, color, ls, mk in ARMS:
            d = S.get("dev_selected", {}).get(arm)
            if d:
                axs[0].plot([d["step"]], [d["test"]["reward"]], "o", ms=11, mfc="none", mec=color, mew=1.2, zorder=1)
        if S.get("dev_selected"):
            axs[0].plot([], [], "o", ms=8, mfc="none", mec=INK2, mew=1.1, label="dev-selected checkpoint")
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=6.5, handlelength=2.4,
                   bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig(os.path.join(FIG, f"test_learning{SFX}.pdf")); fig.savefig(os.path.join(FIG, f"test_learning{SFX}.png"), dpi=120); plt.close(fig)


def tables(S):
    if CAMP != "v4":
        return tables_v5(S)
    n = len(S["lambdas"])
    rows = []
    for arm, label, *_ in ARMS:
        m = S["arms"][arm]
        rows.append(f"{label} & {fmt(m['reward'])} & {fmt(m['hv'])} & {fmt(m['content'])} & "
                    f"{fmt(m['sentiment'])} & ${m['met']['point']:.0f}/{n}$ & "
                    f"${m['feasible']['point']:.2f}$ & ${m['distinct_prompts_median']:.0f}$ \\\\")
    with open(os.path.join(TAB, f"full_results{SFX}.tex"), "w") as fh:
        fh.write("% generated by analysis/full_eval.py -- do not edit by hand\n")
        fh.write("\\begin{tabular}{lccccccc}\n\\toprule\n")
        fh.write("Arm & Reward & Hypervolume & Content & Sentiment & Floors met & "
                 "$P(c\\geq\\tau)$ & Prompts/$\\tau$ \\\\\n\\midrule\n")
        fh.write("\n".join(rows[:2]) + "\n\\midrule\n" + "\n".join(rows[2:]) + "\n\\bottomrule\n\\end{tabular}\n")

    with open(os.path.join(TAB, f"pairwise{SFX}.tex"), "w") as fh:
        fh.write("% generated by analysis/full_eval.py -- do not edit by hand\n")
        fh.write("\\begin{tabular}{llccc}\n\\toprule\n$a$ & $b$ & $\\Delta$ reward & $\\Delta$ hypervolume & $\\Delta$ sentiment \\\\\n\\midrule\n")
        for r in S["pairwise"]:
            f2 = lambda c: f"${c['point']:+.2f}$\\,{{\\scriptsize$[{c['lo']:+.2f},{c['hi']:+.2f}]$}}"
            fh.write(f"{LABEL[r['a']]} & {LABEL[r['b']]} & {f2(r['reward'])} & {f2(r['hv'])} & {f2(r['sentiment'])} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

    taus = ["0", "30", "50", "70", "90"]
    short = {"rrebel_l1_std": r"R-REBEL $\ell_1$-std", "rrebel_huber_std": "R-REBEL Huber-std",
             "grpo_ent": "GRPO + entropy", "grpo_baseref": "GRPO, base-LM ref."}
    with open(os.path.join(TAB, f"prompts{SFX}.tex"), "w") as fh:
        fh.write("% generated by analysis/full_eval.py -- do not edit by hand\n")
        fh.write("\\begin{tabular}{r" + ">{\\raggedright\\arraybackslash\\ttfamily\\footnotesize}p{0.205\\textwidth}" * len(ARMS) + "}\n\\toprule\n")
        fh.write("$\\tau$ & " + " & ".join("\\normalfont\\small " + short[a] for a, *_ in ARMS) + " \\\\\n\\midrule\n")
        for t in taus:
            cells = [tex_escape(S["arms"][a]["example_prompts"][t]) for a, *_ in ARMS]
            fh.write(f"${t}$ & " + " & ".join(cells) + " \\\\[2pt]\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    print(f"\nwrote tables -> {TAB}/{{full_results,pairwise,prompts}}{SFX}.tex")


SHORT = {"rrebel_l1_std": r"R-REBEL $\ell_1$-std", "rrebel_huber_std": "R-REBEL Huber-std",
         "grpo_ent": "GRPO + entropy", "grpo_baseref": "GRPO, base-LM ref."}


def breakable(tex):
    """Allow a line break before an internal capital of a long camel-case
    token (e.g. delighted|Interstitial), which a narrow tt column cannot fit."""
    return re.sub(r"(?<=[a-z])(?=[A-Z][a-z]{3,})", r"\\allowbreak{}", tex)


def tables_v5(S):
    """Expectation-floor campaign: the curve's calibration and spread are the
    point, so they get columns; the per-sample reward is kept for reference."""
    n = len(S["lambdas"])
    # Yelp's style score is sentiment; the v6 tasks score other attributes
    STYLE_WORD = "Style" if CAMP.startswith("v6") else "Sentiment"
    rows = []
    for arm, label, *_ in ARMS:
        m = S["arms"][arm]
        rows.append(f"{label} & {fmt(m['hv'])} & {fmt(m['calib'])} & {fmt(m['short'])} & {fmt(m['sbind'])} & "
                    f"${m['distinct_points']}/{n}$ & ${m['distinct_prompts_median']:.0f}$ & {fmt(m['reward'])} \\\\")
    with open(os.path.join(TAB, f"full_results{SFX}.tex"), "w") as fh:
        fh.write("% generated by analysis/full_eval.py -- do not edit by hand\n")
        fh.write("\\begin{tabular}{lccccccc}\n\\toprule\n")
        fh.write(f"Arm & Hypervolume & $|\\mathbb{{E}}[c]-\\tau|$ & Shortfall & {STYLE_WORD} & Distinct points & "
                 "Prompts/$\\tau$ & Per-sample reward \\\\\n\\midrule\n")
        fh.write("\n".join(rows[:2]) + "\n\\midrule\n" + "\n".join(rows[2:]) + "\n\\bottomrule\n\\end{tabular}\n")
    with open(os.path.join(TAB, f"pairwise{SFX}.tex"), "w") as fh:
        fh.write("% generated by analysis/full_eval.py -- do not edit by hand\n")
        fh.write("\\begin{tabular}{llccc}\n\\toprule\n$a$ & $b$ & $\\Delta$ hypervolume & "
                 f"$\\Delta$ {STYLE_WORD.lower()} & $\\Delta\\,|\\mathbb{{E}}[c]-\\tau|$ \\\\\n\\midrule\n")
        f2 = lambda c: f"${c['point']:+.2f}$\\,{{\\scriptsize$[{c['lo']:+.2f},{c['hi']:+.2f}]$}}"
        for r in S["pairwise"]:
            fh.write(f"{LABEL[r['a']]} & {LABEL[r['b']]} & {f2(r['hv'])} & {f2(r['sbind'])} & {f2(r['calib'])} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    taus = ["0", "30", "50", "70", "90"]
    with open(os.path.join(TAB, f"prompts{SFX}.tex"), "w") as fh:
        fh.write("% generated by analysis/full_eval.py -- do not edit by hand\n")
        fh.write("\\begin{tabular}{r" + ">{\\raggedright\\arraybackslash\\ttfamily\\footnotesize}p{0.205\\textwidth}" * len(ARMS) + "}\n\\toprule\n")
        fh.write("$\\tau$ & " + " & ".join("\\normalfont\\small " + SHORT[a] for a, *_ in ARMS) + " \\\\\n\\midrule\n")
        for t in taus:
            cells = [breakable(tex_escape(S["arms"][a]["modal_prompts"][t]["prompt"]))
                     + f" \\normalfont\\scriptsize({100 * S['arms'][a]['modal_prompts'][t]['share']:.0f}\\%)" for a, *_ in ARMS]
            fh.write(f"${t}$ & " + " & ".join(cells) + " \\\\[2pt]\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    print(f"\nwrote tables -> {TAB}/{{full_results,pairwise,prompts}}{SFX}.tex")


MACRO_ARM = {"rrebel_l1_std": "Lone", "rrebel_huber_std": "Huber", "grpo_ent": "Gent", "grpo_baseref": "Gbase"}
MACRO_STEP = {1500: "Sa", 3000: "Sb", 4500: "Sc", 6000: "Sd", 7500: "Se", 9000: "Sf", 10500: "Sg", 12000: "Sh"}


def macros(S):
    """paper/tables/v4_numbers.tex: one \\newcommand per number the text quotes."""
    L = ["% generated by analysis/full_eval.py -- do not edit by hand"]
    def m(name, val):
        assert name[0] == "v", name
        L.append(f"\\newcommand{{\\{MP + name[1:]}}}{{{val}}}")
    m("vNsent", S["n_sentences"]); m("vNlam", len(S["lambdas"]))
    m("vNseeds", min(len(v) for v in S["seeds"].values()))
    m("vSeedSDmax", f"{max(S['arms'][a]['seed_sd'] for a in MACRO_ARM):.2f}")
    m("vSeedRangeMax", f"{max(max(S['arms'][a]['seed_rewards']) - min(S['arms'][a]['seed_rewards']) for a in MACRO_ARM):.2f}")
    for arm, A in MACRO_ARM.items():
        a = S["arms"][arm]
        for k, K in (("reward", "Rew"), ("hv", "HV"), ("content", "Con"), ("sentiment", "Sen")):
            m(f"v{A}{K}", f"{a[k]['point']:.1f}"); m(f"v{A}{K}Lo", f"{a[k]['lo']:.1f}"); m(f"v{A}{K}Hi", f"{a[k]['hi']:.1f}")
        m(f"v{A}Met", f"{a['met']['point']:.0f}"); m(f"v{A}Feas", f"{a['feasible']['point']:.2f}")
        for k, K in (("calib", "Calib"), ("short", "Short"), ("sbind", "Sbind")):
            m(f"v{A}{K}", f"{a[k]['point']:.1f}"); m(f"v{A}{K}Lo", f"{a[k]['lo']:.1f}"); m(f"v{A}{K}Hi", f"{a[k]['hi']:.1f}")
        m(f"v{A}Distinct", a["distinct_points"])
        fgap = np.array(a["frontier"]["content"]) - np.array(a["frontier"]["tau"])
        bm = (np.array(a["frontier"]["tau"]) >= BIND[0]) & (np.array(a["frontier"]["tau"]) <= BIND[1])
        m(f"v{A}GapMin", f"{fgap[bm].min():.1f}"); m(f"v{A}GapMax", f"{fgap[bm].max():.1f}")
        m(f"v{A}SenZero", f"{a['frontier']['sentiment'][0]:.1f}")
        m(f"v{A}HVseedSD", f"{np.std(a['seed_hv'], ddof=1):.2f}" if len(a["seed_hv"]) > 1 else "--")
        m(f"v{A}Prompts", f"{a['distinct_prompts_median']:.0f}")
        m(f"v{A}PromptsMax", f"{max(a['distinct_prompts'])}")
        m(f"v{A}PromptsTotal", a["distinct_prompts_total"])
        m(f"v{A}Rho", f"{a['spearman_tau_content']:.2f}")
        m(f"v{A}SeedSD", f"{a['seed_sd']:.2f}" if a['seed_sd'] is not None else "--")
        fl = a.get("prompt_flip_frac_vs_seed0") or [0.0]
        m(f"v{A}FlipMax", f"{100 * max(fl):.1f}")
        m(f"v{A}SeedRange", f"{max(a['seed_rewards']) - min(a['seed_rewards']):.2f}")
        f = a["frontier"]
        m(f"v{A}ConMax", f"{max(f['content']):.1f}"); m(f"v{A}SenMax", f"{max(f['sentiment']):.1f}")
        for st, T in MACRO_STEP.items():
            lc = S["learning_curve_seed0"][arm].get(st) or S["learning_curve_seed0"][arm].get(str(st))
            if lc:
                m(f"v{A}Rew{T}", f"{lc['reward']:.1f}"); m(f"v{A}HV{T}", f"{lc['hv']:.1f}")
                m(f"v{A}Calib{T}", f"{lc['calib']:.1f}")
        d = S.get("dev_selected", {}).get(arm)
        if d:
            m(f"v{A}DevStep", f"{d['step']:,}".replace(",", "{,}")); m(f"v{A}DevRew", f"{d['test']['reward']:.1f}")
            m(f"v{A}DevHV", f"{d['test']['hv']:.1f}")
    for a, A in MACRO_ARM.items():
        m(f"v{A}HVmix", f"{S['arms'][a]['hv_mix']:.1f}")
    # learning-curve derived quantities (robust to which checkpoints exist)
    LC = {a: {int(k): v for k, v in S["learning_curve_seed0"][a].items()} for a in MACRO_ARM}
    common = sorted(set.intersection(*[set(v) for v in LC.values()]))
    m("vLcNsteps", len(common))
    m("vLcFirst", f"{common[0]:,}".replace(",", "{,}")); m("vLcLast", f"{common[-1]:,}".replace(",", "{,}"))
    gHG = [LC["rrebel_huber_std"][t]["reward"] - LC["grpo_ent"][t]["reward"] for t in common]
    m("vLcHuberGentMin", f"{min(gHG):.1f}"); m("vLcHuberGentMax", f"{max(gHG):.1f}")
    # first checkpoint from which Huber-std leads GRPO+entropy at every later one
    lead = next((i for i in range(len(common)) if all(g > 0 for g in gHG[i:])), None)
    if lead is not None:
        m("vLcLeadFrom", f"{common[lead]:,}".replace(",", "{,}"))
        m("vLcLeadMin", f"{min(gHG[lead:]):.1f}"); m("vLcLeadMax", f"{max(gHG[lead:]):.1f}")
    # the same, on hypervolume (the v5 headline metric)
    hHG = [LC["rrebel_huber_std"][t]["hv"] - LC["grpo_ent"][t]["hv"] for t in common]
    leadh = next((i for i in range(len(common)) if all(g > 0 for g in hHG[i:])), None)
    if leadh is not None:
        m("vLcHVLeadFrom", f"{common[leadh]:,}".replace(",", "{,}"))
        m("vLcHVLeadMin", f"{min(hHG[leadh:]):.1f}"); m("vLcHVLeadMax", f"{max(hHG[leadh:]):.1f}")
    m("vLcFirstGapAbs", f"{abs(gHG[0]):.1f}")
    early = [LC[a][common[0]]["reward"] for a in ("rrebel_l1_std", "rrebel_huber_std", "grpo_ent")]
    m("vLcFirstSpread", f"{max(early) - min(early):.1f}")
    gLG = [LC["rrebel_l1_std"][t]["reward"] - LC["grpo_ent"][t]["reward"] for t in common]
    m("vLcLoneGentPosSteps", sum(g > 0 for g in gLG))
    pk = max(common, key=lambda t: LC["rrebel_l1_std"][t]["reward"])
    m("vLonePeakStep", f"{pk:,}".replace(",", "{,}")); m("vLonePeakRew", f"{LC['rrebel_l1_std'][pk]['reward']:.1f}")
    m("vLoneDrop", f"{LC['rrebel_l1_std'][pk]['reward'] - LC['rrebel_l1_std'][common[-1]]['reward']:.1f}")
    hvs = [LC["rrebel_l1_std"][t]["hv"] for t in common if t >= pk]   # from the peak onward
    m("vLoneHVmin", f"{min(hvs):.1f}"); m("vLoneHVmax", f"{max(hvs):.1f}")
    for a, A in MACRO_ARM.items():
        r = [LC[a][t]["reward"] for t in common]
        m(f"v{A}LcMin", f"{min(r):.1f}"); m(f"v{A}LcMax", f"{max(r):.1f}")
        m(f"v{A}HVfirst", f"{LC[a][common[0]]['hv']:.1f}")
        h = [LC[a][t]["hv"] for t in common]
        m(f"v{A}HVLcMin", f"{min(h):.1f}"); m(f"v{A}HVLcMax", f"{max(h):.1f}")
        pkh = max(common, key=lambda t: LC[a][t]["hv"])
        m(f"v{A}HVPeakStep", f"{pkh:,}".replace(",", "{,}")); m(f"v{A}HVPeak", f"{LC[a][pkh]['hv']:.1f}")
        m(f"v{A}CalibFirst", f"{LC[a][common[0]]['calib']:.1f}")
        cl = [LC[a][t]["calib"] for t in common[1:]]          # after the first checkpoint
        m(f"v{A}CalibLcMin", f"{min(cl):.1f}"); m(f"v{A}CalibLcMax", f"{max(cl):.1f}")
    dsel = S.get("dev_selected", {})
    if dsel:
        rr = min(dsel[a]["test"]["reward"] for a in ("rrebel_l1_std", "rrebel_huber_std"))
        gg = max(dsel[a]["test"]["reward"] for a in ("grpo_ent", "grpo_baseref"))
        m("vDevFamilyGap", f"{rr - gg:.1f}")
    D = S["dominance"]
    for other, v in D["vs"].items():
        O = MACRO_ARM[other]
        m(f"vDom{O}MixMin", f"{v['mix_min']:+.1f}"); m(f"vDom{O}MixFrac", f"{100 * v['mix_frac']:.0f}")
        m(f"vDom{O}StepFrac", f"{100 * v['step_frac']:.0f}")
    m("vDomGapLo", f"{D['largest_content_gap'][0]:.0f}"); m("vDomGapHi", f"{D['largest_content_gap'][1]:.0f}")
    for r in S["pairwise"]:
        n = f"vGap{MACRO_ARM[r['a']]}{MACRO_ARM[r['b']]}"
        for k, K in (("reward", "Rew"), ("hv", "HV"), ("sentiment", "Sen"), ("content", "Con")):
            m(f"{n}{K}", f"{r[k]['point']:.1f}"); m(f"{n}{K}Lo", f"{r[k]['lo']:.1f}"); m(f"{n}{K}Hi", f"{r[k]['hi']:.1f}")
    # slope of each curve's upper concave envelope over the binding floors, in
    # sentiment points per content point: Prop. "What Reward II converges to"
    # predicts a shortfall of |slope|/nu
    slopes = []
    for arm in MACRO_ARM:
        f = S["arms"][arm]["frontier"]
        H = upper_hull(np.array(f["content"]), np.array(f["sentiment"]))
        for (c1, s1), (c2, s2) in zip(H[:-1], H[1:]):
            if c2 > BIND[0] and c1 < BIND[1] and c2 > c1:
                slopes.append(abs((s2 - s1) / (c2 - c1)))
    m("vSlopeMed", f"{np.median(slopes):.1f}"); m("vSlopeMax", f"{max(slopes):.1f}")
    gaps = []
    for arm in MACRO_ARM:
        f = S["arms"][arm]["frontier"]; t = np.array(f["tau"])
        b = (t >= BIND[0]) & (t <= BIND[1]); gaps += list((np.array(f["content"]) - t)[b])
    m("vGapAllMax", f"{max(gaps):.0f}"); m("vGapAllMinAbs", f"{abs(min(gaps)):.0f}")
    m("vSlopeMin", f"{min(slopes):.1f}")
    for r in S["pairwise"]:
        n = f"vGap{MACRO_ARM[r['a']]}{MACRO_ARM[r['b']]}"
        for k, K in (("calib", "Calib"), ("sbind", "Sbind")):
            m(f"{n}{K}", f"{r[k]['point']:.1f}"); m(f"{n}{K}Lo", f"{r[k]['lo']:.1f}"); m(f"{n}{K}Hi", f"{r[k]['hi']:.1f}")
    open(os.path.join(TAB, f"{CAMP}_numbers.tex"), "w").write("\n".join(L) + "\n")
    print(f"wrote {len(L) - 1} macros -> {TAB}/{CAMP}_numbers.tex")


if __name__ == "__main__":
    main()
