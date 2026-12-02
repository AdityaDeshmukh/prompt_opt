"""Fine-tune a binary style classifier (here: modern vs. Shakespearean English)
from data/<task>/clf_{train,dev,test}.tsv (columns text, label). Saves a
transformers text-classification model whose id2label is used as the target
label in the reward (tst_score.py, style_target_label).

    python analysis/train_style_classifier.py --task shakespeare_xu \
        --labels modern shakespeare --out style_classifiers/shakespeare-xu-bert-base-cased
"""
import argparse, json, os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--labels", nargs=2, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="google-bert/bert-base-cased")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.base, num_labels=2, id2label={0: a.labels[0], 1: a.labels[1]},
        label2id={a.labels[0]: 0, a.labels[1]: 1}).to(dev)
    load = lambda s: pd.read_csv(os.path.join(ROOT, "data", a.task, f"clf_{s}.tsv"), sep="\t", keep_default_na=False)
    tr, dv, te = load("train"), load("dev"), load("test")

    def batches(df, shuffle):
        idx = np.random.default_rng(0).permutation(len(df)) if shuffle else np.arange(len(df))
        for i in range(0, len(df), a.bs):
            b = df.iloc[idx[i:i + a.bs]]
            enc = tok(b.text.tolist(), padding=True, truncation=True, max_length=64, return_tensors="pt")
            yield {k: v.to(dev) for k, v in enc.items()}, torch.tensor(b.label.values, device=dev)

    @torch.no_grad()
    def acc(df):
        model.eval(); hit = 0
        for enc, y in batches(df, False):
            hit += (model(**enc).logits.argmax(-1) == y).sum().item()
        model.train(); return hit / len(df)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    model.train()
    for ep in range(a.epochs):
        for enc, y in batches(tr, True):
            loss = torch.nn.functional.cross_entropy(model(**enc).logits, y)
            loss.backward(); opt.step(); sch.step(); opt.zero_grad()
        print(f"epoch {ep + 1}: dev acc {acc(dv):.4f}", flush=True)
    res = {"dev_acc": acc(dv), "test_acc": acc(te), "n_train": len(tr), "base": a.base, "labels": a.labels}
    print(res)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out); tok.save_pretrained(a.out)
    json.dump(res, open(os.path.join(a.out, "train_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
