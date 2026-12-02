"""Reference points for each task's tradeoff plot, scored with the same
objectives as training (BERTScore content vs. the source, target-style
probability from the task's classifier):

  copy       the source itself, unchanged (content 100 by construction)
  reference  the human target-style rewrite, where the dataset has one
             (ParaDetox neutral paraphrase, Shakespeare original line,
             Yelp human positive rewrite)

    python analysis/task_baselines.py [--tasks yelp paradetox formality shakespeare_xu]
    -> results/task_baselines.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = {
    "yelp": dict(src="data/yelp/clean/sentiment.test.0.clean", ref="data/yelp/clean/sentiment.ref.0.clean",
                 clf="./style_classifiers/yelp-bert-base-uncased-train/", tok="bert-base-uncased",
                 label="LABEL_1"),
    "paradetox": dict(src="data/paradetox/test.txt", ref="data/paradetox/test.ref.txt",
                      clf="s-nlp/roberta_toxicity_classifier", tok=None, label="neutral"),
    "formality": dict(src="data/formality/test.txt", ref=None,
                      clf="s-nlp/roberta-base-formality-ranker", tok=None, label="formal"),
    "shakespeare_xu": dict(src="data/shakespeare_xu/test.txt", ref="data/shakespeare_xu/test.ref.txt",
                           clf="./style_classifiers/shakespeare-xu-bert-base-cased", tok=None, label="shakespeare"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    a = ap.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault("HF_HOME", "/scratch/ad11/hf_cache")
    import torch
    from tst_modules.objectives import TextStyleTransferObjectives
    dev = 0 if torch.cuda.is_available() else -1
    out_path = os.path.join(ROOT, "results", "task_baselines.json")
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for t in a.tasks:
        cfg = TASKS[t]
        if not os.path.exists(cfg["clf"]) and cfg["clf"].startswith("./"):
            print(f"{t}: classifier {cfg['clf']} not available yet; skipped"); continue
        obj = TextStyleTransferObjectives(cfg["clf"], cfg["tok"] or cfg["clf"], 64, dev, scorer_dtype="float32")
        src = [l.rstrip("\n") for l in open(cfg["src"]) if l.strip()]
        res = {"n": len(src)}
        c, s = obj.compute_scores_flat(src, src, [cfg["label"]] * len(src))
        res["copy"] = {"content": float(c.mean()), "style": float(s.mean())}
        if cfg["ref"]:
            ref = [l.rstrip("\n") for l in open(cfg["ref"]) if l.strip()][:len(src)]
            c, s = obj.compute_scores_flat(src[:len(ref)], ref, [cfg["label"]] * len(ref))
            res["reference"] = {"content": float(c.mean()), "style": float(s.mean()),
                                "frac_target_style": float((s >= 50).float().mean())}
        out[t] = res
        print(t, json.dumps(res))
        del obj
    json.dump(out, open(out_path, "w"), indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
