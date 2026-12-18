"""E4 figures and tables from experiments/e4_analyze.py's summary (run locally).

  python experiments/e4_report.py --e4 results/nvwulf/E4

Writes into --e4:
  e4_frontier.png   expected brevity vs expected quality (training units) at each of the 20 floors: the three arms
                    at step 3000 (solid, 5 task-LM seeds averaged) and step 1500 (dashed); the untrained baselines in
                    gray: instruction set A ("about n words", connected in order of n), set B (five levels) and the
                    training instruction with an empty hint (star).
  e4_dev_curves.png training-time dev reward and dev HV (10 articles x 10 lambdas, every 500 steps).
  e4_tables.md      HV / reward / quality / brevity / calibration with 95% bootstrap CIs, paired differences between
                    arms, each arm against the instruction baselines, baselines, per-seed HV, dev curve, hints.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
ARMS = [("rrebel_huber_std", "R-REBEL Huber-std", BLUE), ("grpo_baseref", "GRPO (base-LM ref.)", ORANGE),
        ("grpo_ent", "GRPO (entropy bonus)", AQUA)]
QLAB = "quality (2 × BERTScore F1 × 100, capped at 100)"
BLAB = "brevity (100 × (1 − words / 50), 0 above 50 words)"


def style_axes(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def fig_frontier(S, out):
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    xs = []
    for arm, name, col in ARMS:
        A = S["arms"].get(arm, {})
        for st, lw, ls, al, z in (("step3000", 2, "-", 1.0, 4), ("step1500", 1, "--", 0.7, 3)):
            if st in A:
                f, hv = A[st]["frontier"], A[st]["hv"]["point"]
                ax.plot(f["content"], f["sentiment"], color=col, lw=lw, ls=ls, alpha=al, zorder=z,
                        marker="o" if st == "step3000" else None, ms=4,
                        label=f"{name}, step {st[4:]}, HV {hv:.1f}")
                xs += f["content"]
    I = S["baselines"]["instructions"]
    hvb = S["baselines"]["hv"]
    a_pts = [p for p in I if p["kind"] == "A"]
    b_pts = [p for p in I if p["kind"] == "B"]
    ax.plot([p["quality"] for p in a_pts], [p["brevity"] for p in a_pts], color=GRAY, lw=1, zorder=2)
    ax.scatter([p["quality"] for p in a_pts], [p["brevity"] for p in a_pts], s=30, color=GRAY, edgecolor="white",
               lw=0.8, zorder=5, label=f'instructions A, "about n words" (n = 5 top … 80 bottom), no training, HV {hvb["A"]["point"]:.1f}')
    for p in a_pts:  # label the upper points only; n = 40, 60, 80 sit in the crowded corner near the star
        if p["brevity"] <= 10 or p["name"] == "about 40 words":
            continue
        n = p["name"].replace("about ", "").replace(" words", "")
        ax.annotate(f"n={n}", (p["quality"], p["brevity"]), textcoords="offset points", xytext=(5, 3),
                    fontsize=6.5, color=INK2)
    ax.scatter([p["quality"] for p in b_pts], [p["brevity"] for p in b_pts], s=30, marker="s", facecolor="white",
               edgecolor=GRAY, lw=1.3, zorder=5, label=f"instructions B, five levels, no training, HV {hvb['B']['point']:.1f}")
    eh = S.get("empty_hint") or {}
    if eh.get("content") is not None:
        ax.scatter([eh["content"]], [eh["style"]], s=120, marker="*", color=INK2, edgecolor="white", lw=0.8, zorder=6,
                   label=f"training instruction, empty hint, no training, HV {eh['hv']:.1f}")
    xs += [p["quality"] for p in I]
    lo, hi = max(0, 5 * int(min(xs) // 5) - 5), min(100, 5 * int(max(xs) // 5) + 10)
    ax.set_xlim(lo, hi); ax.set_ylim(0, 102)
    ax.set_xlabel(QLAB + (f"; axis starts at {lo}" if lo > 0 else ""), color=INK2, fontsize=9)
    ax.set_ylabel(BLAB, color=INK2, fontsize=9)
    ax.set_title("CNN/DailyMail summaries, task LM Qwen2.5-1.5B-Instruct, 3,000 steps", fontsize=10, color=INK)
    style_axes(ax)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    fig.tight_layout()
    p = os.path.join(out, "e4_frontier.png"); fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig)
    return p


def fig_dev(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    for arm, name, col in ARMS:
        d = S["arms"].get(arm, {}).get("dev_curve", {})
        if not d:
            continue
        st = sorted(int(k) for k in d)
        for ax, key in zip(axes, ("dev_reward", "dev_hv")):
            ax.plot(st, [d[str(s)][key] for s in st], color=col, lw=2, marker="o", ms=4, label=name)
    hvab = S["baselines"]["hv"]["AB"]["point"]
    axes[1].axhline(hvab, color=GRAY, lw=1, ls="--")
    axes[1].annotate(f"instructions A+B on the test set, HV {hvab:.1f}", (100, hvab), textcoords="offset points",
                     xytext=(0, -11), fontsize=7, color=INK2)
    for ax, t in zip(axes, ("dev reward (mean constrained score)", "dev hypervolume (% of box)")):
        ax.set_title(t, fontsize=10, color=INK); ax.set_xlabel("training step", color=INK2)
        ax.set_xlim(0, 3100); style_axes(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    fig.text(0.5, -0.13, "Dev = the 10-article × 10-λ evaluation logged during training (seed 0); noisy, for trend only. "
             "The baseline line is on the 500-article test set.", ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    p = os.path.join(out, "e4_dev_curves.png"); fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig)
    return p


def f(d, nd=1):
    return f"{d['point']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]"


def tables(S, out):
    name = {a: n for a, n, _ in ARMS}
    L = ["### Test results (500 articles × 20 λ × N = 50; task-LM seeds averaged; 95% bootstrap CI over articles; training units)", "",
         "| Arm | Step | eval seeds | HV | reward | quality | brevity | calib. error (τ 30–90) | brevity at binding floors | floors met |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, nm, _ in ARMS:
        for st in ("step1500", "step3000"):
            v = S["arms"].get(arm, {}).get(st)
            if v:
                L.append(f"| {nm} | {st[4:]} | {v['n_eval_seeds']} | {f(v['hv'])} | {f(v['reward'], 2)} | {f(v['content'])} | "
                         f"{f(v['sentiment'])} | {f(v['calib'])} | {f(v['sbind'])} | {v['met']['point']:.0f} |")
    eh = S.get("empty_hint") or {}
    if eh.get("content") is not None:
        L.append(f"| empty hint, no training | – | {len(eh['seeds'])} | {eh['hv']:.1f} | | {eh['content']:.1f} | {eh['style']:.1f} | | | |")
    hv = S["baselines"]["hv"]
    L += ["", "### Instruction baselines (pilot, same 500 articles and units; HV with the same bootstrap draws)", "",
          "| Set | HV |", "|---|---|",
          f"| A: \"about n words\", n = 5 … 80 | {f(hv['A'])} |", f"| B: five length levels | {f(hv['B'])} |",
          f"| A and B together | {f(hv['AB'])} |", "",
          "| Instruction | words (mean) | quality | brevity |", "|---|---|---|---|"]
    for p in S["baselines"]["instructions"]:
        w = f"{p['words']:.1f}" if p.get("words") is not None else ""
        L.append(f"| {p['name']} | {w} | {p['quality']:.1f} | {p['brevity']:.1f} |")
    L += ["", "### Paired differences between arms (same bootstrap draws)", "",
          "| Comparison | Step | ΔHV | Δreward | Δquality | Δbrevity | Δcalib. error | Δbrevity at binding floors |",
          "|---|---|---|---|---|---|---|---|"]
    for st, P in sorted(S["pairwise"].items(), key=lambda kv: int(kv[0][4:])):
        for p, v in P.items():
            L.append(f"| {p} | {st[4:]} | {f(v['hv'])} | {f(v['reward'], 2)} | {f(v['content'])} | {f(v['sentiment'])} | "
                     f"{f(v['calib'])} | {f(v['sbind'])} |")
    L += ["", "### Each arm against the instruction baselines (ΔHV, paired over articles)", "",
          "| Comparison | Step | ΔHV |", "|---|---|---|"]
    for st, V in sorted(S["vs_baseline"].items(), key=lambda kv: int(kv[0][4:])):
        for p, v in V.items():
            arm, rest = p.split(" - ", 1)
            L.append(f"| {name.get(arm, arm)} − {rest.replace('instructions AB', 'instructions A and B')} | {st[4:]} | {f(v)} |")
    L += ["", "### Per-seed HV at step 3000 (task-LM sampling seeds 0–4)", "", "| Arm | HV per seed |", "|---|---|"]
    for arm, nm, _ in ARMS:
        v = S["arms"].get(arm, {}).get("step3000")
        if v:
            L.append(f"| {nm} | {', '.join(f'{x:.1f}' for x in v['seed_hv'])} |")
    L += ["", "### Dev curve (training-time, 10 articles × 10 λ): reward / HV", "",
          "| Arm | " + " | ".join(str(s) for s in range(500, 3001, 500)) + " |", "|---|" + "---|" * 6]
    for arm, nm, _ in ARMS:
        d = S["arms"].get(arm, {}).get("dev_curve", {})
        if d:
            L.append(f"| {nm} | " + " | ".join((f"{d[str(s)]['dev_reward']:.1f} / {d[str(s)]['dev_hv']:.0f}" if str(s) in d else "")
                                               for s in range(500, 3001, 500)) + " |")
    L += ["", "### Hints at step 3000 (vllm seed 0): most frequent hint over the 500 articles, its share, and the number of distinct hints", ""]
    for arm, nm, _ in ARMS:
        v = S["arms"].get(arm, {}).get("step3000", {})
        pr = next((x for k, x in v.items() if k.startswith("prompts_seed")), None)
        if not pr:
            continue
        L += [f"**{nm}**", "", "| τ | most frequent hint | share | distinct hints / 500 |", "|---|---|---|---|"]
        for t, m in pr["modal"].items():
            txt = m["prompt"].replace("\n", "⏎").replace("|", "\\|")
            L.append(f"| {t} | `{txt}` | {100 * m['share']:.0f}% | {pr['distinct_per_tau'][t]} |")
        L.append("")
    p = os.path.join(out, "e4_tables.md"); open(p, "w").write("\n".join(L) + "\n")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e4", required=True)
    ap.add_argument("--summary", default="e4_summary.json")
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.e4, a.summary)))
    for p in (fig_frontier(S, a.e4), fig_dev(S, a.e4), tables(S, a.e4)):
        print(p)


if __name__ == "__main__":
    main()
