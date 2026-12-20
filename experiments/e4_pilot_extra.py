"""E4 pilot: extra numbers for the pilot report, from the saved generations
and scores (no GPU). Writes <pilot_dir>/extra.json:
  - per-sample quality percentiles (to choose summ_quality_scale);
  - per article, the best mean quality over the 14 instruction points;
  - how often post-processing skipped a header line ("Summary:");
  - a few example outputs per instruction, with the reference.

  python experiments/e4_pilot_extra.py --dir $S/results_nvwulf/E4/pilot/summ_cnndm --dataset summ_cnndm
"""
import argparse, gzip, json, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n_examples", type=int, default=3)
    a = ap.parse_args()
    from tst_data_utils import load_summarization_dataset
    from tst_modules.prompted_generator import PromptedGenerator
    arts, refs = load_summarization_dataset(a.dataset, "test", os.path.join(ROOT, "data"), None)
    recs = [json.loads(l) for l in gzip.open(os.path.join(a.dir, "generations.jsonl.gz"), "rt")]
    q = np.load(os.path.join(a.dir, "scores.npz"))["quality"]
    rows = np.load(os.path.join(a.dir, "rows.npz"))

    pct = [50, 75, 90, 95, 99, 99.9]
    out = {"quality_percentiles_all_samples": {str(p): float(np.percentile(q, p)) for p in pct},
           "quality_max": float(q.max()), "n_samples": int(len(q))}
    Q = rows["Q"]                                  # points x articles, mean over 50 samples
    best = Q.max(0)
    out["per_article_best_point_quality"] = {str(p): float(np.percentile(best, p)) for p in (10, 50, 90)}

    # header lines skipped by _summ_cut, and what the old first-line rule would have kept
    n_hdr = n_tot = 0
    hdr_by_point = {}
    for r in recs:
        k = f"{r['kind']}{r['val']}"
        for raw in r["raw"]:
            skipped = PromptedGenerator._chat_cut(raw) != PromptedGenerator._summ_cut(raw)
            n_hdr += skipped; n_tot += 1
            hdr_by_point[k] = hdr_by_point.get(k, 0) + skipped
    per = len(recs[0]["raw"]) * len(arts)
    out["frac_changed_by_header_skip"] = n_hdr / n_tot
    out["frac_changed_by_header_skip_by_point"] = {k: v / per for k, v in hdr_by_point.items()}

    # examples: the first n_examples articles, first sample of every instruction
    ex = []
    off = {}
    i = 0
    for r in recs:
        off[(r["src"], r["kind"], r["val"])] = i
        i += len(r["out"])
    for si in range(a.n_examples):
        e = {"article": arts[si], "reference": refs[si], "outputs": []}
        for r in recs:
            if r["src"] != si:
                continue
            j = off[(si, r["kind"], r["val"])]
            e["outputs"].append({"point": f"{r['kind']}{r['val']}", "out": r["out"][0],
                                 "words": len(r["out"][0].split()), "quality": round(float(q[j]), 1)})
        ex.append(e)
    out["examples"] = ex
    json.dump(out, open(os.path.join(a.dir, "extra.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1))


if __name__ == "__main__":
    main()
