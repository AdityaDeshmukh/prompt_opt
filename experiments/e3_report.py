"""E3 figures and tables from experiments/e3_analyze.py's summary (run locally).

  python experiments/e3_report.py --e3 results/nvwulf/E3

Writes into --e3:
  e3_frontier.png  expected style vs expected content at step 12000 (5 task-LM seeds averaged), one panel per arm,
                   one line per training seed (seed 0 = the paper's run, from results/v6_paradetox).
  e3_curves.png    test HV during training (vllm seed 0, 500 sources x 20 lambdas) and the training-time dev reward
                   (10 sources x 10 lambdas, every 500 steps), one line per arm and training seed.
  e3_tables.md     step-12000 results with 95% bootstrap CIs, paired R-REBEL - GRPO differences per seed, the spread
                   across training seeds, the learning curves, per-task-LM-seed HV and representative prompts.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ARMS = [("rrebel_huber_std", "R-REBEL Huber-std", BLUE), ("grpo_baseref", "GRPO (base-LM ref.)", ORANGE)]
SEED_LS = {0: "-", 1: "--", 2: ":"}
SEED_MK = {0: "o", 1: "s", 2: "^"}
SEED_NAME = {0: "seed 0 (paper)", 1: "seed 1", 2: "seed 2"}


def style_axes(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def fig_frontier(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), sharey=True)
    for ax, (arm, name, col) in zip(axes, ARMS):
        for s in S["seeds"]:
            v = S["arms"][arm][f"seed{s}"]["final"]
            f = v["frontier"]
            ax.plot(f["content"], f["sentiment"], color=col, ls=SEED_LS[s], marker=SEED_MK[s], ms=4.5, lw=2,
                    zorder=3, label=f"{SEED_NAME[s]}, HV {v['hv']['point']:.1f}")
        ax.set_title(f"{name}, step 12,000", fontsize=10, color=INK)
        ax.set_xlabel("content (BERTScore × 100)", color=INK2)
        ax.set_xlim(0, 100); ax.set_ylim(0, 102)
        style_axes(ax)
        ax.legend(fontsize=8, loc="lower left", frameon=False)
    axes[0].set_ylabel("style (classifier P(non-toxic) × 100)", color=INK2)
    fig.suptitle("ParaDetox, task LM GPT-2 XL: one curve per training seed (each point = one floor τ)",
                 fontsize=10.5, color=INK)
    fig.tight_layout()
    p = os.path.join(out, "e3_frontier.png"); fig.savefig(p, dpi=160); plt.close(fig)
    return p


def fig_curves(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))
    for arm, name, col in ARMS:
        for s in S["seeds"]:
            A = S["arms"][arm][f"seed{s}"]
            tc, dc = A["test_curve"], A["dev_curve"]
            st = sorted(int(k) for k in tc)
            axes[0].plot(st, [tc[str(k)]["hv"] for k in st], color=col, ls=SEED_LS[s], marker=SEED_MK[s], ms=4,
                         lw=2, label=f"{name}, {SEED_NAME[s]}")
            sd = sorted(int(k) for k in dc)
            axes[1].plot(sd, [dc[str(k)]["dev_reward"] for k in sd], color=col, ls=SEED_LS[s], lw=1.8)
    axes[0].set_title("test hypervolume (500 sources × 20 λ, task-LM seed 0)", fontsize=10, color=INK)
    axes[1].set_title("training-time dev reward (10 sources × 10 λ)", fontsize=10, color=INK)
    for ax in axes:
        ax.set_xlabel("training step", color=INK2); ax.set_xlim(0, 12300); style_axes(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    fig.tight_layout()
    p = os.path.join(out, "e3_curves.png"); fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig)
    return p


def f(d, nd=1):
    if d.get("lo") is None:
        return f"{d['point']:.{nd}f}"
    return f"{d['point']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]"


def tables(S, out):
    seeds = S["seeds"]
    L = ["### Step 12,000 (500 sources × 20 λ × N = 50; 5 task-LM seeds averaged; 95% bootstrap CI over sources)", "",
         "Seed 0 is the paper's run (`results/v6_paradetox/full_eval_summary.json`); its HV with style ≥ 50 comes "
         "from the point frontier and has no CI.", "",
         "| Arm | Training seed | HV | HV, style ≥ 50 | reward | content | style | calib. error (τ 30–90) | "
         "style at binding floors | floors met (of 20) | P(content ≥ τ) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, name, _ in ARMS:
        for s in seeds:
            v = S["arms"][arm][f"seed{s}"]["final"]
            L.append(f"| {name} | {SEED_NAME[s]} | {f(v['hv'])} | {f(v['hv50'])} | {f(v['reward'], 2)} | "
                     f"{f(v['content'])} | {f(v['sentiment'])} | {f(v['calib'])} | {f(v['sbind'])} | "
                     f"{v['met']['point']:.0f} | {f(v['feasible'], 3)} |")
    L += ["", "### Paired difference R-REBEL − GRPO within each training seed (same bootstrap indices for both arms)", "",
          "| Training seed | ΔHV | ΔHV, style ≥ 50 | Δreward | Δcontent | Δstyle | Δcalib. error |",
          "|---|---|---|---|---|---|---|"]
    for s in seeds:
        v = S["pairwise"][f"seed{s}"]
        L.append(f"| {SEED_NAME[s]} | {f(v['hv'])} | {f(v['hv50'])} | {f(v['reward'], 2)} | {f(v['content'])} | "
                 f"{f(v['sentiment'])} | {f(v['calib'])} |")
    X = S["across_seeds"]
    L += ["", "### Across training seeds 0, 1, 2 (point estimates)", "",
          "| Quantity | R-REBEL: mean ± SD (min–max) | GRPO: mean ± SD (min–max) | R-REBEL − GRPO: mean ± SD (min–max) |",
          "|---|---|---|---|"]
    for k, lab in (("hv", "HV"), ("hv50", "HV, style ≥ 50"), ("reward", "reward"), ("content", "content"),
                   ("sentiment", "style"), ("calib", "calib. error"), ("met", "floors met")):
        row = [X[a][k] for a, _, _ in ARMS] + ([X["diff"][k]] if k in X["diff"] else [None])
        L.append(f"| {lab} | " + " | ".join(
            (f"{r['mean']:.1f} ± {r['sd']:.1f} ({r['min']:.1f}–{r['max']:.1f})" if r else "") for r in row) + " |")
    steps = sorted(int(k) for k in S["arms"][ARMS[0][0]]["seed0"]["test_curve"])
    L += ["", "### Test HV during training (task-LM seed 0; 500 sources × 20 λ)", "",
          "| Arm | Training seed | " + " | ".join(f"{s:,}" for s in steps) + " |", "|---|---|" + "---|" * len(steps)]
    for arm, name, _ in ARMS:
        for s in seeds:
            tc = S["arms"][arm][f"seed{s}"]["test_curve"]
            L.append(f"| {name} | {SEED_NAME[s]} | " + " | ".join(
                (f"{tc[str(k)]['hv']:.1f}" if str(k) in tc else "") for k in steps) + " |")
    dsteps = list(range(500, 12001, 500))
    L += ["", "### Training-time dev reward (10 sources × 10 λ, every 500 steps)", "",
          "| Arm | Training seed | " + " | ".join(f"{s:,}" for s in dsteps if s % 1000 == 0 or s <= 2000) + " |",
          "|---|---|" + "---|" * len([s for s in dsteps if s % 1000 == 0 or s <= 2000])]
    for arm, name, _ in ARMS:
        for s in seeds:
            dc = S["arms"][arm][f"seed{s}"]["dev_curve"]
            L.append(f"| {name} | {SEED_NAME[s]} | " + " | ".join(
                (f"{dc[str(k)]['dev_reward']:.1f}" if str(k) in dc else "") for k in dsteps
                if k % 1000 == 0 or k <= 2000) + " |")
    L += ["", "### HV per task-LM seed at step 12,000 (vllm seeds 0–4)", "", "| Arm | Training seed | HV per task-LM seed |",
          "|---|---|---|"]
    for arm, name, _ in ARMS:
        for s in seeds:
            v = S["arms"][arm][f"seed{s}"]["final"]
            L.append(f"| {name} | {SEED_NAME[s]} | {', '.join(f'{x:.1f}' for x in v['seed_hv'])} |")
    L += ["", "### Prompts at step 12,000 (task-LM seed 0): distinct prompts over the 500 sources, and the most frequent "
          "prompt with its share", ""]
    for arm, name, _ in ARMS:
        for s in seeds:
            P = S["arms"][arm][f"seed{s}"]["final"]["prompts"]
            L += [f"**{name}, {SEED_NAME[s]}**: median {P['distinct_median']:g} distinct prompts per τ (of 500), "
                  f"{P['distinct_total']:,} distinct over all 20 τ.", "",
                  "| τ | most frequent prompt | share | distinct prompts / 500 |", "|---|---|---|---|"]
            for t, m in P["modal"].items():
                txt = m["prompt"].replace("\n", "⏎").replace("|", "\\|").replace("`", "'")
                L.append(f"| {t} | `{txt}` | {100 * m['share']:.0f}% | {P['distinct_per_tau'][t]} |")
            L.append("")
    p = os.path.join(out, "e3_tables.md"); open(p, "w").write("\n".join(L) + "\n")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e3", required=True)
    ap.add_argument("--summary", default="e3_summary.json")
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.e3, a.summary)))
    for p in (fig_frontier(S, a.e3), fig_curves(S, a.e3), tables(S, a.e3)):
        print("wrote", p)


if __name__ == "__main__":
    main()
