"""E5 figures and tables from experiments/e5_analyze.py's summary (run locally).

  python experiments/e5_report.py --e5 results/nvwulf/E5 --e2 results/nvwulf/E2

Writes into --e5:
  e5_frontier.png   expected style vs expected content, one panel per policy head (HyperLoRA lr 1e-4,
                    HyperLoRA lr 1e-3 = the approved add-on, MLP = E2's GPT-2 control); step 3000 solid
                    (5 task-LM seeds averaged), step 1500 dashed; the GPT-2 empty-hint point from E2.
  e5_dev_curves.png training-time dev reward and dev HV (10 sources x 10 lambdas, every 500 steps).
  e5_tables.md      HV / HV(style >= 50) / reward / content / style / calibration with 95% bootstrap CIs,
                    paired differences, per-seed HV, dev curve, representative prompts.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ARMS = [("rrebel_huber_std", "R-REBEL Huber-std", BLUE), ("grpo_baseref", "GRPO (base-LM ref.)", ORANGE)]
HEAD_NAME = {"hyperlora": "HyperLoRA head, lr 1e-4 (E5)", "hyperlora_lr1e3": "HyperLoRA head, lr 1e-3 (E5 add-on)",
             "mlp": "MLP head, lr 1e-4 (E2 GPT-2 control)"}
HEAD_SHORT = {"hyperlora": "HyperLoRA lr 1e-4", "hyperlora_lr1e3": "HyperLoRA lr 1e-3", "mlp": "MLP"}
HEAD_LS = {"hyperlora": "--", "hyperlora_lr1e3": "-", "mlp": ":"}
HEAD_MK = {"hyperlora": "s", "hyperlora_lr1e3": "o", "mlp": "^"}


def style_axes(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def fig_frontier(S, eh, out):
    heads = list(S["heads"])
    fig, axes = plt.subplots(1, len(heads), figsize=(5.4 * len(heads), 4.8), sharey=True, squeeze=False)
    for ax, h in zip(axes[0], heads):
        H = S["heads"][h]
        for arm, name, col in ARMS:
            A = H["arms"].get(arm, {})
            if "step3000" in A:
                f, hv = A["step3000"]["frontier"], A["step3000"]["hv"]["point"]
                ax.plot(f["content"], f["sentiment"], color=col, lw=2, marker="o", ms=4, zorder=3,
                        label=f"{name}, step 3000, HV {hv:.1f}")
            if "step1500" in A:
                f, hv = A["step1500"]["frontier"], A["step1500"]["hv"]["point"]
                ax.plot(f["content"], f["sentiment"], color=col, lw=1, ls="--", alpha=0.7, zorder=2,
                        label=f"{name}, step 1500, HV {hv:.1f}")
        if eh and eh.get("content") is not None:
            ax.scatter([eh["content"]], [eh["style"]], s=110, marker="*", color=AQUA, edgecolor="white", lw=0.8,
                       zorder=6, label=f"empty hint, no training, HV {eh['hv']:.1f}")
        ax.set_title(HEAD_NAME[h], fontsize=10, color=INK)
        ax.set_xlabel("content (BERTScore × 100)", color=INK2)
        ax.set_xlim(0, 100); ax.set_ylim(0, 102)
        style_axes(ax)
        ax.legend(fontsize=7.2, loc="lower left", frameon=False)
    axes[0][0].set_ylabel("style (classifier P(non-toxic) × 100)", color=INK2)
    fig.suptitle("ParaDetox, task LM GPT-2 XL, 3,000 steps", fontsize=10.5, color=INK)
    fig.tight_layout()
    p = os.path.join(out, "e5_frontier.png"); fig.savefig(p, dpi=160); plt.close(fig)
    return p


def fig_dev(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1))
    for h in S["heads"]:
        for arm, name, col in ARMS:
            d = S["heads"][h]["arms"].get(arm, {}).get("dev_curve", {})
            if not d:
                continue
            st = sorted(int(k) for k in d)
            for ax, key in zip(axes, ("dev_reward", "dev_hv")):
                ax.plot(st, [d[str(s)][key] for s in st], color=col, ls=HEAD_LS[h], lw=2, marker=HEAD_MK[h], ms=4,
                        label=f"{name}, {HEAD_SHORT[h]}")
    for ax, t in zip(axes, ("dev reward (mean constrained score)", "dev hypervolume (% of box)")):
        ax.set_title(t, fontsize=10, color=INK); ax.set_xlabel("training step", color=INK2)
        ax.set_xlim(0, 3100); style_axes(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    fig.text(0.5, -0.02 - 0.065 * ((len(l) + 2) // 3) - 0.03,
             "Dev = the 10-source × 10-λ evaluation logged during training (seed 0); noisy, for trend only.",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    p = os.path.join(out, "e5_dev_curves.png"); fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig)
    return p


def f(d, nd=1):
    return f"{d['point']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]"


def tables(S, eh, out):
    L = ["### Test results (500 sources × 20 λ × N = 50; task-LM seeds averaged; 95% bootstrap CI over sources)", "",
         "| Head | Arm | Step | eval seeds | HV | HV, style ≥ 50 | reward | content | style | calib. error (τ 30–90) | style at binding floors | floors met |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h, H in S["heads"].items():
        for arm, name, _ in ARMS:
            for st in ("step1500", "step3000"):
                v = H["arms"].get(arm, {}).get(st)
                if v:
                    L.append(f"| {HEAD_SHORT[h]} | {name} | {st[4:]} | {v['n_eval_seeds']} | {f(v['hv'])} | {f(v['hv50'])} | "
                             f"{f(v['reward'], 2)} | {f(v['content'])} | {f(v['sentiment'])} | {f(v['calib'])} | "
                             f"{f(v['sbind'])} | {v['met']['point']:.0f} |")
    if eh and eh.get("content") is not None:
        L.append(f"| – | empty hint, no training (E2, one point) | – | {len(eh['seeds'])} | {eh['hv']:.1f} | | | "
                 f"{eh['content']:.1f} | {eh['style']:.1f} | | | |")
    L += ["", "### Paired differences (same bootstrap indices for all runs)", "",
          "| Comparison | Step | ΔHV | ΔHV, style ≥ 50 | Δreward | Δcontent | Δstyle | Δcalib. error |",
          "|---|---|---|---|---|---|---|---|"]
    for st, P in sorted(S["pairwise"].items(), key=lambda kv: int(kv[0][4:])):
        for p, v in P.items():
            lab = p.replace("rrebel_huber_std", "R-REBEL").replace("grpo_baseref", "GRPO") \
                   .replace("hyperlora_lr1e3:", "HyperLoRA lr 1e-3:").replace("hyperlora:", "HyperLoRA lr 1e-4:") \
                   .replace(": HyperLoRA - MLP", ": HyperLoRA lr 1e-4 - MLP") \
                   .replace("lr1e-3", "lr 1e-3").replace("lr1e-4", "lr 1e-4").replace("mlp:", "MLP:")
            L.append(f"| {lab} | {st[4:]} | {f(v['hv'])} | {f(v['hv50'])} | {f(v['reward'], 2)} | {f(v['content'])} | "
                     f"{f(v['sentiment'])} | {f(v['calib'])} |")
    L += ["", "### Per-seed HV at step 3000 (task-LM sampling seeds 0–4)", "", "| Head | Arm | HV per seed |", "|---|---|---|"]
    for h, H in S["heads"].items():
        for arm, name, _ in ARMS:
            v = H["arms"].get(arm, {}).get("step3000")
            if v:
                L.append(f"| {HEAD_SHORT[h]} | {name} | {', '.join(f'{x:.1f}' for x in v['seed_hv'])} |")
    L += ["", "### Dev curve (training-time, 10 sources × 10 λ): reward / HV", "", "| Head | Arm | " +
          " | ".join(str(s) for s in range(500, 3001, 500)) + " |", "|---|---|" + "---|" * 6]
    for h, H in S["heads"].items():
        for arm, name, _ in ARMS:
            d = H["arms"].get(arm, {}).get("dev_curve", {})
            if d:
                L.append(f"| {HEAD_SHORT[h]} | {name} | " + " | ".join(
                    (f"{d[str(s)]['dev_reward']:.1f} / {d[str(s)]['dev_hv']:.0f}" if str(s) in d else "") for s in range(500, 3001, 500)) + " |")
    L += ["", "### Representative prompts at step 3000 (vllm seed 0): most frequent prompt over the 500 sources, its share, and the number of distinct prompts", ""]
    for h, H in S["heads"].items():
        for arm, name, _ in ARMS:
            v = H["arms"].get(arm, {}).get("step3000", {})
            pr = next((x for k, x in v.items() if k.startswith("prompts_seed")), None)
            if not pr:
                continue
            L += [f"**{HEAD_SHORT[h]}, {name}**", "", "| τ | most frequent prompt | share | distinct prompts / 500 |", "|---|---|---|---|"]
            for t, m in pr["modal"].items():
                txt = m["prompt"].replace("\n", "⏎").replace("|", "\\|")
                L.append(f"| {t} | `{txt}` | {100 * m['share']:.0f}% | {pr['distinct_per_tau'][t]} |")
            L.append("")
    p = os.path.join(out, "e5_tables.md"); open(p, "w").write("\n".join(L) + "\n")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e5", required=True)
    ap.add_argument("--e2", default=None)
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.e5, "e5_summary.json")))
    eh = None
    if a.e2 and os.path.exists(os.path.join(a.e2, "e2_summary.json")):
        eh = json.load(open(os.path.join(a.e2, "e2_summary.json")))["campaigns"].get("gpt2", {}).get("empty_hint")
    for p in (fig_frontier(S, eh, a.e5), fig_dev(S, a.e5), tables(S, eh, a.e5)):
        print(p)


if __name__ == "__main__":
    main()
