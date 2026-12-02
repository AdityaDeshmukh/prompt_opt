"""Build the three additional rewriting tasks (campaign v6). Each has a source
style, a target style judged by a classifier, and content preservation judged
by BERTScore, so the two objectives compete exactly as in Yelp.

  paradetox      toxic -> neutral        s-nlp/paradetox (Logacheva et al. 2022);
                                         style = s-nlp/roberta_toxicity_classifier
  formality      informal -> formal      Pavlick & Tetreault (2016) sentences;
                                         style = s-nlp/roberta-base-formality-ranker
  shakespeare_xu modern -> Shakespearean Xu et al. (2012) parallel plays;
                                         style = our BERT classifier (train plays)

Writes data/<task>/{train,dev,test}.txt (one source per line), test.ref.txt
(a human target-style rewrite, where one exists) and stats.json; for Shakespeare
also data/shakespeare_xu/clf_{train,dev,test}.tsv for the classifier.
Splits: test = 500 sources, dev = 10 (the in-training monitor, as for Yelp),
train = the rest. Shakespeare uses the standard play split: Twelfth Night dev,
Romeo and Juliet test, the other 15 plays train.

    python analysis/prepare_tasks.py
"""
import os, json, re
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
N_TEST, N_DEV = 500, 10
MIN_W, MAX_W = 4, 30
rng = np.random.default_rng(0)


def nwords(s):
    return len(s.split())


def ok(s):
    return isinstance(s, str) and MIN_W <= nwords(s) <= MAX_W and "\t" not in s and "\n" not in s


def write(task, train, dev, test, test_ref=None, extra=None):
    d = os.path.join(DATA, task)
    os.makedirs(d, exist_ok=True)
    for name, xs in (("train", train), ("dev", dev), ("test", test)):
        with open(os.path.join(d, f"{name}.txt"), "w") as fh:
            fh.write("\n".join(xs) + "\n")
    if test_ref is not None:
        with open(os.path.join(d, "test.ref.txt"), "w") as fh:
            fh.write("\n".join(test_ref) + "\n")
    st = {"train": len(train), "dev": len(dev), "test": len(test),
          "test_words_median": float(np.median([nwords(s) for s in test]))} | (extra or {})
    json.dump(st, open(os.path.join(d, "stats.json"), "w"), indent=1)
    print(task, st)


def split(sources, refs=None):
    idx = rng.permutation(len(sources))
    te, dv, tr = idx[:N_TEST], idx[N_TEST:N_TEST + N_DEV], idx[N_TEST + N_DEV:]
    pick = lambda xs, ii: [xs[i] for i in ii]
    return pick(sources, tr), pick(sources, dv), pick(sources, te), (pick(refs, te) if refs else None)


def paradetox():
    d = pd.read_csv(os.path.join(DATA, "paradetox/raw/train.tsv"), sep="\t")
    d = d[d.en_toxic_comment.map(ok)]
    first = d.groupby("en_toxic_comment", sort=False).en_neutral_comment.first()   # one reference per source
    src, ref = first.index.tolist(), first.tolist()
    tr, dv, te, te_ref = split(src, ref)
    write("paradetox", tr, dv, te, te_ref, {"source": "s-nlp/paradetox train.tsv, unique toxic sentences"})


def formality():
    """Informal = human mean score < -1 AND the formality ranker agrees
    (P(formal) < 0.5), so no source starts out already formal."""
    from transformers import pipeline
    f = pd.read_csv(os.path.join(DATA, "formality/raw/all.csv"))
    f = f[(f.avg_score < -1.0) & f.sentence.map(ok)].drop_duplicates("sentence")
    clf = pipeline("text-classification", model="s-nlp/roberta-base-formality-ranker", device=-1, truncation=True)
    out = clf(f.sentence.tolist(), batch_size=64)
    pf = np.array([o["score"] if o["label"] == "formal" else 1 - o["score"] for o in out])
    f = f[pf < 0.5]
    src = f.sentence.tolist()
    tr, dv, te, _ = split(src)
    write("formality", tr, dv, te, None, {"source": "Pavlick & Tetreault 2016 (osyvokon/pavlick-formality-scores)",
                                          "kept_after_classifier_filter": len(src)})


def shakespeare():
    al = os.path.join(DATA, "shakespeare_xu/raw/data/align/plays/merged")
    plays = sorted({re.sub(r"_(modern|original)\.snt\.aligned$", "", f) for f in os.listdir(al) if f.endswith(".aligned")})
    def pairs(p):
        m = open(os.path.join(al, f"{p}_modern.snt.aligned")).read().splitlines()
        o = open(os.path.join(al, f"{p}_original.snt.aligned")).read().splitlines()
        assert len(m) == len(o), p
        return [(a.strip(), b.strip()) for a, b in zip(m, o)]
    dev_p, test_p = "twelfthnight", "romeojuliet"
    train_p = [p for p in plays if p not in (dev_p, test_p)]
    keep = lambda ps: [(m, o) for m, o in ps if ok(m) and ok(o) and m != o]
    trp = keep([x for p in train_p for x in pairs(p)]); dvp = keep(pairs(dev_p)); tep = keep(pairs(test_p))
    # classifier data: every original line is "shakespeare", every modern line "modern"
    for name, ps in (("train", trp), ("dev", dvp), ("test", tep)):
        rows = [(o, 1) for _, o in ps] + [(m, 0) for m, _ in ps]
        pd.DataFrame(rows, columns=["text", "label"]).to_csv(
            os.path.join(DATA, f"shakespeare_xu/clf_{name}.tsv"), sep="\t", index=False)
    te_idx = rng.permutation(len(tep))[:N_TEST]
    dv_idx = rng.permutation(len(dvp))[:N_DEV]
    write("shakespeare_xu", [m for m, _ in trp], [dvp[i][0] for i in dv_idx], [tep[i][0] for i in te_idx],
          [tep[i][1] for i in te_idx], {"source": "Xu et al. 2012 (github.com/cocoxu/Shakespeare), merged aligned plays",
                                        "train_plays": train_p, "dev_play": dev_p, "test_play": test_p})


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", "/scratch/ad11/hf_cache")
    paradetox(); formality(); shakespeare()
