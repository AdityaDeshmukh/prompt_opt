"""E1 figures and tables from experiments/instruct_baseline.py summaries.

  python experiments/e1_report.py --e1 results/nvwulf/E1 --paper results

For each task: one figure with a panel per instruct model, showing the paper's
R-REBEL Huber-std and best-GRPO curves (full_eval_summary.json: 20 floors, 5
vLLM seeds, 12,000 steps, N=50) and the instruct model's A (numeric tau) and B
(graded) instruction points at temperature 1.0. Writes e1_<task>.png and
e1_tables.md next to the summaries.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# reference categorical palette (dataviz skill, light mode), fixed order
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TASK_NAME = {"paradetox": "ParaDetox", "formality": "Formality"}
ARM_NAME = {"rrebel_huber_std": "R-REBEL Huber-std", "grpo_baseref": "GRPO (base-LM ref.)",
            "grpo_ent": "GRPO (entropy)"}


def load(e1_dir):
    runs = {}
    for p in glob.glob(os.path.join(e1_dir, "*", "*", "summary.json")):
        s = json.load(open(p))
        if "_n" in os.path.basename(os.path.dirname(p)).split("_T")[-1]:
            continue                                  # smoke runs (first N sources)
        runs[(s["task"], s["model"].split("/")[-1], float(s["temperature"]))] = s
    return runs


def paper(paper_dir, task):
    S = json.load(open(os.path.join(paper_dir, f"v6_{task}", "full_eval_summary.json")))
    return S, S["best_grpo"]


def fig_task(task, runs, paper_dir, out):
    S, g = paper(paper_dir, task)
    models = sorted({m for (t, m, T) in runs if t == task})
    if not models:
        return None
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.6), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for arm, col in (("rrebel_huber_std", BLUE), (g, ORANGE)):
            f = S["arms"][arm]["frontier"]
            hv = S["arms"][arm]["hv"]["point"]
            ax.plot(f["content"], f["sentiment"], color=col, lw=2, marker="o", ms=4,
                    label=f"{ARM_NAME.get(arm, arm)} (paper), HV {hv:.1f}", zorder=3)
        s = runs.get((task, m, 1.0))
        if s:
            A = [p for p in s["points"] if p["kind"] == "A"]
            B = [p for p in s["points"] if p["kind"] == "B"]
            ax.plot([p["content"] for p in A], [p["style"] for p in A], color=AQUA, lw=1, marker="o", ms=6,
                    mec="white", mew=1, label=f"{m}, numeric τ (A), HV {s['hv_A']['point']:.1f}", zorder=4)
            ax.scatter([p["content"] for p in B], [p["style"] for p in B], s=50, marker="s",
                       facecolor="white", edgecolor=AQUA, lw=2, zorder=5,
                       label=f"{m}, graded (B), HV {s['hv_B']['point']:.1f}")
        ax.set_title(f"{TASK_NAME[task]}: {m} (T=1.0, top-k 10)", fontsize=10, color=INK)
        ax.set_xlabel("content (BERTScore × 100)", color=INK2)
        ax.set_xlim(0, 100); ax.set_ylim(0, 102)
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#bbbbbb")
        ax.tick_params(colors=INK2)
        ax.legend(fontsize=7.5, loc="lower left", frameon=False)
    axes[0][0].set_ylabel("style (classifier P(target) × 100)", color=INK2)
    fig.tight_layout()
    path = os.path.join(out, f"e1_{task}.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def ci(d):
    return f"{d['point']:.1f} [{d['lo']:.1f}, {d['hi']:.1f}]"


def tables(runs, paper_dir, out):
    L = []
    for task in ("paradetox", "formality"):
        if not any(t == task for (t, _, _) in runs):
            continue
        S, g = paper(paper_dir, task)
        L += [f"### {TASK_NAME[task]}: hypervolume (95% bootstrap CI over sources)", "",
              "| Policy | T | HV, A (20 τ) | HV, B (5 levels) | HV, A+B |", "|---|---|---|---|---|"]
        for arm in ("rrebel_huber_std", g):
            L.append(f"| {ARM_NAME.get(arm, arm)} (paper, trained) | 1.0 | {ci(S['arms'][arm]['hv'])} | | |")
        for (t, m, T), s in sorted(runs.items()):
            if t == task:
                L.append(f"| {m} (instruction only) | {T:g} | {ci(s['hv_A'])} | {ci(s['hv_B'])} | {ci(s['hv_AB'])} |")
        L += ["", f"### {TASK_NAME[task]}: per-point means and per-rewrite outcomes (T=1.0)", "",
              "Success = style ≥ 50 and content ≥ τ, at the point's own τ (A only). "
              "Paper Table 2 columns (τ = 30 / 50 / 70): success / drift (style ≥ 50, content < τ) / "
              "copy (style < 50, content ≥ 95), in % of rewrites.", "",
              "| Model | Instruction | content | style | success | τ=30 | τ=50 | τ=70 | refusal |",
              "|---|---|---|---|---|---|---|---|---|"]
        for (t, m, T), s in sorted(runs.items()):
            if t != task or T != 1.0:
                continue
            for p in s["points"]:
                if p["kind"] == "A" and p["val"] not in (0, 30, 50, 70, 90):
                    continue
                t2 = p.get("table2")
                cells = (["/".join(f"{100 * t2[k][q]:.0f}" for q in ("success", "drift", "copy"))
                          for k in ("30", "50", "70")] if t2 else ["", "", ""])
                succ = p["success_style50_content_tau"]
                lab = f"A, τ={p['val']}" if p["kind"] == "A" else f"B{p['val']}: {p['label']}"
                L.append(f"| {m} | {lab} | {p['content']:.1f} | {p['style']:.1f} | "
                         f"{'' if succ is None else f'{100 * succ:.0f}%'} | " + " | ".join(cells) +
                         f" | {100 * p.get('frac_refusal', float('nan')):.1f}% |")
        L.append("")
    path = os.path.join(out, "e1_tables.md")
    open(path, "w").write("\n".join(L) + "\n")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", required=True)
    ap.add_argument("--paper", default="results")
    a = ap.parse_args()
    runs = load(a.e1)
    print("runs:", sorted(runs))
    for task in ("paradetox", "formality"):
        print(fig_task(task, runs, a.paper, a.e1))
    print(tables(runs, a.paper, a.e1))


if __name__ == "__main__":
    main()
