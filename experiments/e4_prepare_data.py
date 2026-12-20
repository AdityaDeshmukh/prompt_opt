"""E4 data: short news articles with reference summaries, from the HF hub.

    python experiments/e4_prepare_data.py --dataset xsum  --out $SCRATCH/data_e4
    python experiments/e4_prepare_data.py --dataset cnndm --out $SCRATCH/data_e4

Writes <out>/summ_<dataset>/{train,dev,test}.jsonl ({"id", "article", "summary",
"article_words", "summary_words"} per line) and meta.json. The repo's data/
directory gets a symlink to it, read by tst_data_utils.load_summarization_dataset
(task_type=summarization, dataset=summ_<dataset>).

Split rule (task brief, E4):
  * sources: XSum = EdinburghNLP/xsum (document, summary);
             CNN/DailyMail = abisee/cnn_dailymail 3.0.0 (article, highlights)
  * text clean-up: mis-encoded "\u00c2\u00a3"-style pairs (UTF-8 read as Latin-1,
    ~10% of XSum articles) repaired, soft hyphens dropped; all whitespace runs
    (newlines included) -> one space; for
    CNN/DM highlights, the per-line highlights are joined with spaces and a
    space before . , ! ? ; : is removed (they come as "... Monday ."), and
    the "(CNN) -- " / "(CNN)" lead-in of articles is dropped
  * keep articles of 50..400 words (whitespace tokens) whose summary has >= 3
    words; exact duplicate articles are dropped
  * test = 500 of the OFFICIAL test split, dev = 10 of the official
    validation split, train = up to --n_train of the official train split;
    each a random sample (numpy default_rng(seed), seed 0) of the filtered
    split, stored in that random order
  * last, rows whose article is longer than --max_policy_tokens (1000) tokens
    of the policy's tokenizer (distilgpt2) are dropped, keeping the order of
    the rest. The policy encodes the whole article and then samples a 5-token
    prompt, and distilgpt2 has only 1024 positions: a longer article made the
    E4 training crash with a CUDA index error (job 19806447, 2026-12-13).
    For CNN/DM this drops 2 train rows (1195 and 1266 tokens) and no test or
    dev row; it runs after the sampling, so the other rows and their order are
    unchanged.
"""
import argparse
import json
import os
import re

import numpy as np

SPECS = {
    "xsum": dict(repo="EdinburghNLP/xsum", rev=None,
                 files={"train": "data/train-00000-of-00001.parquet",
                        "validation": "data/validation-00000-of-00001.parquet",
                        "test": "data/test-00000-of-00001.parquet"},
                 art="document", ref="summary"),
    "cnndm": dict(repo="abisee/cnn_dailymail", rev=None,
                  files={"train": ["3.0.0/train-0000%d-of-00003.parquet" % i for i in range(3)],
                         "validation": "3.0.0/validation-00000-of-00001.parquet",
                         "test": "3.0.0/test-00000-of-00001.parquet"},
                  art="article", ref="highlights"),
}


def fix_mojibake(t):
    # UTF-8 read as Latin-1 for U+00A0..U+00BF ("\u00c2\u00a3" for the pound
    # sign: ~10% of XSum articles); soft hyphens dropped
    return re.sub("\u00c2([\u00a0-\u00bf])", r"\1", str(t)).replace("\u00ad", "")


def clean_article(t, ds):
    t = " ".join(fix_mojibake(t).split())
    if ds == "cnndm":
        t = re.sub(r"^.{0,60}?\(CNN\)\s*(--\s*)?", "", t, count=1)
    return t


def clean_ref(t, ds):
    t = fix_mojibake(t)
    if ds == "cnndm":
        t = " ".join(l.strip() for l in str(t).splitlines() if l.strip())
        t = re.sub(r"\s+([.,!?;:])", r"\1", t)
    return " ".join(str(t).split())


def load_split(spec, split):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    files = spec["files"][split]
    files = files if isinstance(files, list) else [files]
    dfs = [pd.read_parquet(hf_hub_download(spec["repo"], f, repo_type="dataset", revision=spec["rev"]),
                           columns=["id", spec["art"], spec["ref"]]) for f in files]
    return pd.concat(dfs, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(SPECS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_words", type=int, default=50)
    ap.add_argument("--max_words", type=int, default=400)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--n_dev", type=int, default=10)
    ap.add_argument("--n_train", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_policy_tokens", type=int, default=1000)
    ap.add_argument("--policy_tokenizer", default="distilgpt2")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    ptok = AutoTokenizer.from_pretrained(a.policy_tokenizer)
    spec = SPECS[a.dataset]
    od = os.path.join(a.out, f"summ_{a.dataset}")
    os.makedirs(od, exist_ok=True)
    meta = {"dataset": a.dataset, "hf_repo": spec["repo"], "files": spec["files"],
            "filter": f"{a.min_words} <= article words <= {a.max_words}, summary words >= 3, "
                      "exact-duplicate articles dropped; after sampling, articles longer than "
                      f"{a.max_policy_tokens} {a.policy_tokenizer} tokens dropped",
            "seed": a.seed, "splits": {}}
    for split, name, n in (("test", "test", a.n_test), ("validation", "dev", a.n_dev),
                           ("train", "train", a.n_train)):
        df = load_split(spec, split)
        n_raw = len(df)
        arts = [clean_article(x, a.dataset) for x in df[spec["art"]]]
        refs = [clean_ref(x, a.dataset) for x in df[spec["ref"]]]
        aw = np.array([len(x.split()) for x in arts])
        rw = np.array([len(x.split()) for x in refs])
        seen, keep = set(), []
        for i in range(n_raw):
            if a.min_words <= aw[i] <= a.max_words and rw[i] >= 3 and arts[i] not in seen:
                seen.add(arts[i]); keep.append(i)
        rng = np.random.default_rng(a.seed)
        pick = [keep[j] for j in rng.permutation(len(keep))[:n]]
        ptoks = [len(x) for x in ptok([arts[i] for i in pick])["input_ids"]]
        too_long = [(str(df["id"].iloc[i]), t) for i, t in zip(pick, ptoks) if t > a.max_policy_tokens]
        pick = [i for i, t in zip(pick, ptoks) if t <= a.max_policy_tokens]
        with open(os.path.join(od, f"{name}.jsonl"), "w") as fh:
            for i in pick:
                fh.write(json.dumps({"id": str(df["id"].iloc[i]), "article": arts[i], "summary": refs[i],
                                     "article_words": int(aw[i]), "summary_words": int(rw[i])}) + "\n")
        meta["splits"][name] = {
            "official_split": split, "n_official": n_raw, "n_after_filter": len(keep),
            "n_dropped_policy_tokens": len(too_long), "dropped_policy_tokens": too_long, "n_written": len(pick),
            "article_words_mean": float(aw[pick].mean()), "article_words_median": float(np.median(aw[pick])),
            "summary_words_mean": float(rw[pick].mean()), "summary_words_median": float(np.median(rw[pick])),
            "summary_words_p10_p90": [float(np.percentile(rw[pick], 10)), float(np.percentile(rw[pick], 90))],
        }
        print(name, meta["splits"][name], flush=True)
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    print("wrote", od)


if __name__ == "__main__":
    main()
