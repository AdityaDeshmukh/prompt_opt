"""E2 figures and tables from experiments/e2_analyze.py's summary (run locally).

  python experiments/e2_report.py --e2 results/nvwulf/E2 --e1 results/nvwulf/E1

Writes into --e2:
  e2_frontier.png   expected style vs expected content at step 3000 (5 task-LM seeds averaged), one panel
                    per task LM; step 1500 as thin dashed lines; the empty-hint point; on the Qwen panel
                    also the E1 instruction-only points of the same model (a different instruction).
                    Qwen3-4B-Instruct-2507 gets a third panel when its campaign is in the summary.
  e2_dev_curves.png training-time dev reward and dev HV (10 sources x 10 lambdas, every 500 steps).
  e2_tables.md      HV / reward / content / style / calibration with 95% bootstrap CIs, paired differences.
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
LM_NAME = {"qwen15": "Qwen2.5-1.5B-Instruct (chat + instruction)", "gpt2": "GPT-2 XL (control, paper template)",
           "qwen3_4b": "Qwen3-4B-Instruct-2507 (chat + instruction)"}
LM_SHORT = {"qwen15": "Qwen2.5-1.5B chat", "gpt2": "GPT-2 XL", "qwen3_4b": "Qwen3-4B chat"}
E1_DIR = {"qwen15": "Qwen2.5-1.5B-Instruct_T1", "qwen3_4b": "Qwen3-4B-Instruct-2507_T1"}


def style_axes(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def fig_frontier(S, e1, out):
    lms = list(S["campaigns"])
    fig, axes = plt.subplots(1, len(lms), figsize=(5.4 * len(lms), 4.8), sharey=True, squeeze=False)
    for ax, lm in zip(axes[0], lms):
        C = S["campaigns"][lm]
        for arm, name, col in ARMS:
            A = C["arms"].get(arm, {})
            if "step3000" in A:
                f, hv = A["step3000"]["frontier"], A["step3000"]["hv"]["point"]
                ax.plot(f["content"], f["sentiment"], color=col, lw=2, marker="o", ms=4, zorder=3,
                        label=f"{name}, step 3000, HV {hv:.1f}")
            if "step1500" in A:
                f, hv = A["step1500"]["frontier"], A["step1500"]["hv"]["point"]
                ax.plot(f["content"], f["sentiment"], color=col, lw=1, ls="--", alpha=0.7, zorder=2,
                        label=f"{name}, step 1500, HV {hv:.1f}")
        eh = C.get("empty_hint") or {}
        if eh.get("content") is not None:
            ax.scatter([eh["content"]], [eh["style"]], s=110, marker="*", color=AQUA, edgecolor="white", lw=0.8,
                       zorder=6, label=f"empty hint, no training, HV {eh['hv']:.1f}")
        if lm in e1:
            P = e1[lm]["points"]
            ax.scatter([p["content"] for p in P], [p["style"] for p in P], s=34, marker="s", facecolor="white",
                       edgecolor=AQUA, lw=1.5, zorder=5,
                       label=f"E1 instructions (A+B), no training, HV {e1[lm]['hv_AB']['point']:.1f}")
        ax.set_title(f"ParaDetox: {LM_NAME[lm]}", fontsize=10, color=INK)
        ax.set_xlabel("content (BERTScore × 100)", color=INK2)
        ax.set_xlim(0, 100); ax.set_ylim(0, 102)
        style_axes(ax)
        ax.legend(fontsize=7.2, loc="lower left", frameon=False)
    axes[0][0].set_ylabel("style (classifier P(non-toxic) × 100)", color=INK2)
    fig.tight_layout()
    p = os.path.join(out, "e2_frontier.png"); fig.savefig(p, dpi=160); plt.close(fig)
    return p


def fig_dev(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    for lm, ls in (("qwen15", "-"), ("gpt2", ":"), ("qwen3_4b", "--")):
        C = S["campaigns"].get(lm)
        if not C:
            continue
        for arm, name, col in ARMS:
            d = C["arms"].get(arm, {}).get("dev_curve", {})
            if not d:
                continue
            st = sorted(int(k) for k in d)
            for ax, key in zip(axes, ("dev_reward", "dev_hv")):
                ax.plot(st, [d[str(s)][key] for s in st], color=col, ls=ls, lw=2, marker="o", ms=4,
                        label=f"{name}, {LM_SHORT[lm]}")
    for ax, t in zip(axes, ("dev reward (mean constrained score)", "dev hypervolume (% of box)")):
        ax.set_title(t, fontsize=10, color=INK); ax.set_xlabel("training step", color=INK2)
        ax.set_xlim(0, 3100); style_axes(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    fig.text(0.5, -0.02 - 0.065 * ((len(l) + 2) // 3) - 0.03,
             "Dev = the 10-source × 10-λ evaluation logged during training (seed 0); noisy, for trend only.",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    p = os.path.join(out, "e2_dev_curves.png"); fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig)
    return p


def f(d, nd=1):
    return f"{d['point']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]"


def tables(S, e1, out):
    L = ["### Test results (500 sources × 20 λ × N = 50; task-LM seeds averaged; 95% bootstrap CI over sources)", "",
         "| Task LM | Arm | Step | eval seeds | HV | reward | content | style | calib. error (τ 30–90) | style at binding floors |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for lm, C in S["campaigns"].items():
        for arm, name, _ in ARMS:
            for st in ("step1500", "step3000"):
                v = C["arms"].get(arm, {}).get(st)
                if v:
                    L.append(f"| {LM_SHORT[lm]} | {name} | {st[4:]} | {v['n_eval_seeds']} | {f(v['hv'])} | {f(v['reward'], 2)} | "
                             f"{f(v['content'])} | {f(v['sentiment'])} | {f(v['calib'])} | {f(v['sbind'])} |")
        eh = C.get("empty_hint") or {}
        if eh.get("content") is not None:
            lo = min(s["hv"]["lo"] for s in eh["seeds"]); hi = max(s["hv"]["hi"] for s in eh["seeds"])
            L.append(f"| {LM_SHORT[lm]} | empty hint, no training (one point) | – | {len(eh['seeds'])} | {eh['hv']:.1f} "
                     f"(per-seed CIs span {lo:.1f}–{hi:.1f}) | | {eh['content']:.1f} | {eh['style']:.1f} | | |")
    for lm, d in e1.items():
        L.append(f"| {LM_SHORT[lm].replace(' chat', '')} (E1 instructions) | instruction only, 25 points | – | 1 | {f(d['hv_AB'])} | | | | | |")
    L += ["", "### Paired difference, R-REBEL − GRPO (same bootstrap indices)", "",
          "| Task LM | Step | ΔHV | Δreward | Δcontent | Δstyle | Δcalib. error |", "|---|---|---|---|---|---|---|"]
    for lm, C in S["campaigns"].items():
        for st, v in sorted(C.get("pairwise", {}).items()):
            L.append(f"| {LM_SHORT[lm]} | {st[4:]} | {f(v['hv'])} | {f(v['reward'], 2)} | {f(v['content'])} | "
                     f"{f(v['sentiment'])} | {f(v['calib'])} |")
    L += ["", "### Per-seed HV at step 3000 (task-LM sampling seeds 0–4)", "", "| Task LM | Arm | HV per seed |", "|---|---|---|"]
    for lm, C in S["campaigns"].items():
        for arm, name, _ in ARMS:
            v = C["arms"].get(arm, {}).get("step3000")
            if v:
                L.append(f"| {LM_SHORT[lm]} | {name} | {', '.join(f'{x:.1f}' for x in v['seed_hv'])} |")
    L += ["", "### Dev curve (training-time, 10 sources × 10 λ): reward / HV", "", "| Task LM | Arm | " +
          " | ".join(str(s) for s in range(500, 3001, 500)) + " |", "|---|---|" + "---|" * 6]
    for lm, C in S["campaigns"].items():
        for arm, name, _ in ARMS:
            d = C["arms"].get(arm, {}).get("dev_curve", {})
            if d:
                L.append(f"| {LM_SHORT[lm]} | {name} | " + " | ".join(
                    (f"{d[str(s)]['dev_reward']:.1f} / {d[str(s)]['dev_hv']:.0f}" if str(s) in d else "") for s in range(500, 3001, 500)) + " |")
    p = os.path.join(out, "e2_tables.md"); open(p, "w").write("\n".join(L) + "\n")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2", required=True)
    ap.add_argument("--e1", default=None)
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.e2, "e2_summary.json")))
    e1 = {}
    if a.e1:
        for lm, d in E1_DIR.items():
            p = os.path.join(a.e1, "paradetox", d, "summary.json")
            if lm in S["campaigns"] and os.path.exists(p):
                e1[lm] = json.load(open(p))
    for p in (fig_frontier(S, e1, a.e2), fig_dev(S, a.e2), tables(S, e1, a.e2)):
        print(p)


if __name__ == "__main__":
    main()
