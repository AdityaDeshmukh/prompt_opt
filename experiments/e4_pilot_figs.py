"""E4 pilot: figures and tables for results/nvwulf/E4/pilot_report.md (run locally).

Reads the summary.json written by experiments/e4_pilot.py for each dataset.

  python experiments/e4_pilot_figs.py --pilot <copy of $NV_SCRATCH/results_nvwulf/E4/pilot> \
      --datasets summ_xsum summ_cnndm --lmax summ_xsum=40 summ_cnndm=80 \
      --out results/nvwulf/E4

Writes e4_pilot_tradeoff.png (quality against summary length) and
e4_pilot_plane.png (quality against brevity at the given L_max, the plane
the training reward and HV use), and prints markdown tables.
"""
import argparse, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DS_NAME = {"summ_xsum": "XSum", "summ_cnndm": "CNN/DailyMail"}


def style(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def bin_mid(label):
    lo, hi = label.split("-")
    lo, hi = int(lo), int(hi)
    return (lo + min(hi, 200)) / 2


def frontier(pts):
    """Upper-right staircase of (quality, brevity) points, sorted by quality."""
    pts = sorted(pts, key=lambda p: (-p[0], -p[1]))
    out, best = [], -1
    for q, b in pts:
        if b > best:
            out.append((q, b)); best = b
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--datasets", nargs="+", default=["summ_xsum", "summ_cnndm"])
    ap.add_argument("--lmax", nargs="*", default=[], help="dataset=L_max for the plane figure")
    ap.add_argument("--plane_qs", default=None,
                    help="quality scale of the plane figure: reads summary_qs<x>.json (the training units)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lmax = {k: v for k, v in (s.split("=") for s in a.lmax)}
    S = {d: json.load(open(os.path.join(a.pilot, d, "summary.json"))) for d in a.datasets}
    SQ = {d: json.load(open(os.path.join(a.pilot, d, f"summary_qs{a.plane_qs}.json"))) for d in a.datasets} \
        if a.plane_qs else S
    os.makedirs(a.out, exist_ok=True)

    # ---------- quality against length ----------
    fig, axes = plt.subplots(1, len(S), figsize=(5.2 * len(S), 4.0), squeeze=False)
    for ax, (d, s) in zip(axes[0], S.items()):
        style(ax)
        bins = [b for b in s["quality_by_word_bin"] if b["n"] >= 200]
        ax.plot([bin_mid(b["words"]) for b in bins], [b["quality_mean"] for b in bins], color="#aaaaaa",
                lw=1.5, ls="--", zorder=1, label="all samples, by length bin")
        A = [p for p in s["points"] if p["kind"] == "A"]
        B = [p for p in s["points"] if p["kind"] == "B"]
        E = [p for p in s["points"] if p["kind"] == "E"]
        ax.plot([p["words_mean"] for p in A], [p["quality"] for p in A], color=BLUE, lw=2, marker="o", ms=5,
                zorder=3, label='A: "in about n words"')
        for p in A:
            ax.annotate(str(p["val"]), (p["words_mean"], p["quality"]), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=7, color=INK2)
        ax.scatter([p["words_mean"] for p in B], [p["quality"] for p in B], s=38, marker="s",
                   facecolor="white", edgecolor=ORANGE, lw=1.6, zorder=4, label="B: five length levels")
        ax.scatter([p["words_mean"] for p in E], [p["quality"] for p in E], s=120, marker="*", color=AQUA,
                   edgecolor="white", lw=0.8, zorder=5, label="training instruction, empty hint")
        ax.axvline(s["reference_words_mean"], color=INK2, lw=1, ls=":", zorder=1)
        ax.text(s["reference_words_mean"], ax.get_ylim()[0], " reference mean", rotation=90, va="bottom",
                ha="right", fontsize=7, color=INK2)
        ax.set_xlim(0, None)
        ax.set_title(f"{DS_NAME.get(d, d)} ({s['n_articles']} test articles)", fontsize=10, color=INK)
        ax.set_xlabel("summary length (words, mean per instruction)", color=INK2)
    axes[0][0].set_ylabel("quality (BERTScore F1 × 100 vs reference)", color=INK2)
    axes[0][0].legend(frameon=False, fontsize=7.5, loc="best")
    fig.tight_layout()
    p = os.path.join(a.out, "e4_pilot_tradeoff.png"); fig.savefig(p, dpi=160); plt.close(fig)
    print("wrote", p)

    # ---------- quality against brevity at L_max ----------
    if lmax:
        ds = [d for d in S if d in lmax]
        fig, axes = plt.subplots(1, len(ds), figsize=(4.6 * len(ds), 4.2), squeeze=False)
        for ax, d in zip(axes[0], ds):
            style(ax); s = SQ[d]; L = lmax[d]
            for kind, col, mk, lab in (("A", BLUE, "o", "A"), ("B", ORANGE, "s", "B"), ("E", AQUA, "*", "empty hint")):
                P = [p for p in s["points"] if p["kind"] == kind]
                kw = dict(s=120, color=col, edgecolor="white") if kind == "E" else \
                    dict(s=34, facecolor=col if kind == "A" else "white", edgecolor=col, lw=1.5)
                ax.scatter([p["quality"] for p in P], [p["brevity"][str(L)] for p in P], marker=mk, zorder=4,
                           label=lab, **kw)
            # boundary of the region the A+B points dominate (a staircase)
            fq = frontier([(p["quality"], p["brevity"][str(L)]) for p in s["points"] if p["kind"] in "AB"])
            step_x, step_y = [0], [fq[0][1]]
            for i, (q, b) in enumerate(fq):
                step_x += [q, q]
                step_y += [b, fq[i + 1][1] if i + 1 < len(fq) else 0]
            ax.plot(step_x, step_y, color=INK2, lw=1, ls="--", zorder=2, label="A+B frontier")
            hv = s["hv_by_lmax"][str(L)]
            ax.set_title(f"{DS_NAME.get(d, d)}, L_max = {L}: HV A+B = {hv['AB']['point']:.1f}",
                         fontsize=10, color=INK)
            ax.set_xlim(0, 100); ax.set_ylim(0, 100)
            ax.set_xlabel("quality (BERTScore F1 × 100" + (f" × {a.plane_qs}, capped at 100)" if a.plane_qs else ")"),
                          color=INK2)
        axes[0][0].set_ylabel("brevity  100 × (1 − min(words / L_max, 1))", color=INK2)
        axes[0][0].legend(frameon=False, fontsize=7.5, loc="upper right")
        fig.tight_layout()
        p = os.path.join(a.out, "e4_pilot_plane.png"); fig.savefig(p, dpi=160); plt.close(fig)
        print("wrote", p)

    # ---------- tables ----------
    for d, s in S.items():
        print(f"\n### {DS_NAME.get(d, d)}\n")
        Ls = sorted(int(k) for k in s["points"][0]["brevity"])
        print("| instruction | words mean (p10–p90) | quality | ROUGE-L | multiline raw | truncated |")
        print("|---|---|---|---|---|---|")
        for p in s["points"]:
            lo, hi = p["words_p10_p90"]
            print(f"| {p['kind']}: {p['label']} | {p['words_mean']:.1f} ({lo:.0f}–{hi:.0f}) | {p['quality']:.1f} | "
                  f"{p['rougeL']:.1f} | {100 * p['frac_multiline_raw']:.1f}% | {100 * p['frac_truncated']:.1f}% |")
        print("\n| L_max | " + " | ".join(["HV A", "HV B", "HV A+B", "HV empty hint"]) + " |")
        print("|---|---|---|---|---|")
        for L in Ls:
            h = s["hv_by_lmax"][str(L)]
            print(f"| {L} | " + " | ".join(f"{h[k]['point']:.1f} [{h[k]['lo']:.1f}, {h[k]['hi']:.1f}]"
                                            for k in ("A", "B", "AB", "E")) + " |")
        print("\n| words | n | quality mean | quality p90 |\n|---|---|---|---|")
        for b in s["quality_by_word_bin"]:
            print(f"| {b['words']} | {b['n']} | {b['quality_mean']:.1f} | {b['quality_p90']:.1f} |")
        if a.plane_qs:
            sq = SQ[d]
            print(f"\nHV with quality x{a.plane_qs} (capped samples: {100 * sq['frac_samples_capped']:.1f}%)\n")
            print("| L_max | HV A | HV B | HV A+B | HV empty hint |\n|---|---|---|---|---|")
            for L in Ls:
                h = sq["hv_by_lmax"][str(L)]
                print(f"| {L} | " + " | ".join(f"{h[k]['point']:.1f} [{h[k]['lo']:.1f}, {h[k]['hi']:.1f}]"
                                                for k in ("A", "B", "AB", "E")) + " |")
            print("\n| point | quality x" + str(a.plane_qs) + " | brevity at each L_max |\n|---|---|---|")
            for p in sq["points"]:
                print(f"| {p['kind']}{p['val']} | {p['quality']:.1f} | " + ", ".join(f"{L}: {p['brevity'][str(L)]:.1f}" for L in Ls) + " |")
        print("\ntradeoff:", json.dumps(s["tradeoff"]))
        print("seconds:", json.dumps(s["seconds"]), s.get("gpu"))


if __name__ == "__main__":
    main()
