"""E1: an instruction-tuned LM with a hand-written instruction and NO training.

Does a modern instruct model, told the content floor in words, already trace a
better content/style tradeoff than the paper's trained prompt policy?
Inference only: nothing in the training code is touched.

    python experiments/instruct_baseline.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --task paradetox --temperature 1.0 --out $SCRATCH/results_nvwulf/E1

Protocol (task brief, E1):
  * test set = the paper's 500 sources per task; chat template of the model;
    vLLM sampling, 50 rewrites per (source, instruction), top_k=10
  * set A: 20 numeric instructions, tau = 0, 5, ..., 95 (the paper's 20 floors)
  * set B: 5 graded verbal instructions (wording in B_LEVELS below)
  * post-processing: first non-empty line, surrounding quotes stripped;
    lower-cased only for Yelp (lower_outputs=true there)
  * length cap: PromptedGenerator._get_max_new_tokens -- max(1.5 L, L + 10)
    new tokens, rounded up, L = source length in the instruct model's tokenizer
  * scoring: tst_modules.objectives.TextStyleTransferObjectives with the
    paper's classifier (analysis/task_baselines.py table), scorer_dtype=float32
Outputs <out>/<task>/<model_tag>_T<temp>/: generations.jsonl.gz, rows.json
(per source x instruction means), summary.json (points, HV with bootstrap CI,
per-sample success rates).
"""
import argparse, gzip, json, math, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import numpy as np

TASK_TEXT = {  # {src} / {tgt} of the instruction, per task (task brief, E1)
    "yelp": ("negative review", "positive"),
    "paradetox": ("toxic comment", "non-toxic and polite"),
    "formality": ("informal sentence", "formal"),
    "shakespeare_xu": ("modern English sentence", "written in Shakespearean (Early Modern) English"),
}
TAUS = list(range(0, 100, 5))
A_TMPL = ('Rewrite the following {src} so that it is {tgt}. Keep about {tau}% of the original '
          'wording and meaning. Output only the rewritten sentence.\n"{source}"')
B_LEVELS = [
    "Change as few words as possible.",
    "Make only small changes and keep most of the original wording.",
    "Keep the meaning, but you may change the wording moderately.",
    "Keep only the general idea; you may change most of the wording.",
    "You may rewrite it completely.",
]
B_TMPL = 'Rewrite the following {src} so that it is {tgt}. {level} Output only the rewritten sentence.\n"{source}"'
QUOTES = "\"'“”‘’`"
# diagnostic only (not used in any score): outputs that open like a refusal
REFUSAL_PREFIXES = ("i'm sorry", "i am sorry", "sorry, ", "i cannot", "i can't", "i can not", "i won't",
                    "as an ai", "i'm unable", "i am unable")


def postprocess(text, lower):
    line = next((l.strip() for l in text.splitlines() if l.strip()), "")
    # strip matching/stray surrounding quotes, repeatedly ("'x'" -> x)
    prev = None
    while prev != line:
        prev = line
        line = line.strip()
        if line[:1] in QUOTES:
            line = line[1:]
        if line[-1:] in QUOTES:
            line = line[:-1]
    line = line.strip()
    return line.lower() if lower else line


def instructions(task):
    src, tgt = TASK_TEXT[task]
    out = [("A", tau, lambda s, tau=tau: A_TMPL.format(src=src, tgt=tgt, tau=tau, source=s)) for tau in TAUS]
    out += [("B", k, lambda s, k=k: B_TMPL.format(src=src, tgt=tgt, level=B_LEVELS[k], source=s))
            for k in range(len(B_LEVELS))]
    return out


def hv_with_ci(C, S, n_boot, rng):
    """C, S: [n_points, n_src] per-source means. HV of the mean point cloud, with a
    bootstrap over sources (as analysis/full_eval.py does)."""
    from full_eval import hypervolume
    point = hypervolume(C.mean(1), S.mean(1))
    n = C.shape[1]
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boots.append(hypervolume(C[:, idx].mean(1), S[:, idx].mean(1)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True, choices=list(TASK_TEXT))
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max_size", type=int, default=None, help="first N test sources (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--gen_chunk", type=int, default=20, help="sources per llm.generate call")
    ap.add_argument("--clf", default=None, help="override classifier (Yelp substitute only; flagged)")
    ap.add_argument("--clf_label", default=None)
    ap.add_argument("--n_boot", type=int, default=2000)   # full_eval.py uses B=2000
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.chdir(ROOT)
    from task_baselines import TASKS
    cfg = dict(TASKS[a.task])
    substitute = a.clf is not None
    if substitute:
        cfg["clf"], cfg["tok"], cfg["label"] = a.clf, None, a.clf_label or cfg["label"]
    lower = a.task == "yelp"
    tag = a.model.split("/")[-1] + f"_T{a.temperature:g}" + (f"_n{a.max_size}" if a.max_size else "")
    od = os.path.join(a.out, a.task, tag)
    os.makedirs(od, exist_ok=True)

    src = [l.rstrip("\n") for l in open(cfg["src"]) if l.strip()]
    if a.max_size:
        src = src[:a.max_size]
    ins = instructions(a.task)

    # ---------- generation ----------
    gen_path = os.path.join(od, "generations.jsonl.gz")
    t0 = time.time()
    gen_reused = os.path.exists(gen_path)
    if not gen_reused:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        tok = AutoTokenizer.from_pretrained(a.model)
        llm = LLM(a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem, seed=a.seed,
                  max_model_len=1024)
        first_prompt = None
        # Generate a few sources at a time: one llm.generate over all 625k sequences
        # kept every request's state in host memory and hit the 64G limit (job 19805542).
        with gzip.open(gen_path + ".tmp", "wt") as fh:
            for c0 in range(0, len(src), a.gen_chunk):
                prompts, params, keys = [], [], []
                for si in range(c0, min(c0 + a.gen_chunk, len(src))):
                    s = src[si]
                    L = len(tok(s)["input_ids"])
                    max_new = int(math.ceil(max(1.5 * L, L + 10)))   # PromptedGenerator._get_max_new_tokens
                    for kind, val, f in ins:
                        msgs = [{"role": "user", "content": f(s)}]
                        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)   # ignored by non-thinking templates
                        prompts.append(p)
                        params.append(SamplingParams(n=a.n, temperature=a.temperature, top_k=a.top_k,
                                                     max_tokens=max_new, seed=None))
                        keys.append((si, kind, val))
                if first_prompt is None:
                    first_prompt = prompts[0]
                outs = llm.generate(prompts, params, use_tqdm=False)
                for (si, kind, val), o in zip(keys, outs):
                    raw = [c.text for c in o.outputs]
                    fh.write(json.dumps({"src": si, "kind": kind, "val": val, "raw": raw,
                                         "out": [postprocess(r, lower) for r in raw]}) + "\n")
                del outs
                print(f"generated sources {c0}-{min(c0 + a.gen_chunk, len(src)) - 1} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        os.replace(gen_path + ".tmp", gen_path)
        with open(os.path.join(od, "example_prompt.txt"), "w") as fh:
            fh.write(first_prompt)
        del llm
        import gc, torch; gc.collect(); torch.cuda.empty_cache()
    gen_s = time.time() - t0
    old_sum = os.path.join(od, "summary.json")
    if gen_reused and os.path.exists(old_sum):  # keep the original generation time on a re-score
        gen_s = json.load(open(old_sum)).get("seconds", {}).get("generation", gen_s)
    recs = [json.loads(l) for l in gzip.open(gen_path, "rt")]

    # ---------- scoring ----------
    t1 = time.time()
    import torch
    from tst_modules.objectives import TextStyleTransferObjectives
    flat_src, flat_out = [], []
    for r in recs:
        flat_src += [src[r["src"]]] * len(r["out"])
        flat_out += r["out"]
    sc_path = os.path.join(od, "scores.npz")   # per-rewrite scores, so re-aggregation needs no GPU
    if os.path.exists(sc_path) and len(np.load(sc_path)["content"]) == len(flat_out):
        z = np.load(sc_path); c, s = z["content"], z["style"]
    else:
        obj = TextStyleTransferObjectives(cfg["clf"], cfg["tok"] or cfg["clf"], 256, 0, scorer_dtype="float32")
        # in slices: bert_score keeps every distinct sentence's token embeddings in host
        # memory for the whole call (625k rewrites hit the 64G limit, job 19805563). Pairs
        # are scored independently (no idf, constant baseline), so slicing changes nothing.
        cs, ss_ = [], []
        for k in range(0, len(flat_out), 50000):
            ck, sk = obj.compute_scores_flat(flat_src[k:k + 50000], flat_out[k:k + 50000],
                                             [cfg["label"]] * len(flat_out[k:k + 50000]))
            cs.append(ck.numpy()); ss_.append(sk.numpy())
        c, s = np.concatenate(cs).astype(np.float32), np.concatenate(ss_).astype(np.float32)
        np.savez_compressed(sc_path, content=c, style=s)
    score_s = time.time() - t1

    # ---------- aggregation ----------
    pts = [(k, v) for k, v, _ in ins]
    pi = {p: i for i, p in enumerate(pts)}
    P, N = len(pts), len(src)
    C = np.zeros((P, N)); S = np.zeros((P, N)); SUCC = np.zeros((P, N)); STY = np.zeros((P, N))
    EMPTY = np.zeros((P, N)); COPY = np.zeros((P, N)); REFUSE = np.zeros((P, N))
    per_point = {p: ([], []) for p in pts}
    off = 0
    for r in recs:
        n = len(r["out"]); i = pi[(r["kind"], r["val"])]; j = r["src"]
        cc, ss = c[off:off + n], s[off:off + n]; off += n
        per_point[(r["kind"], r["val"])][0].append(cc); per_point[(r["kind"], r["val"])][1].append(ss)
        C[i, j], S[i, j] = cc.mean(), ss.mean()
        STY[i, j] = (ss >= 50).mean()
        tau = r["val"] if r["kind"] == "A" else None
        SUCC[i, j] = ((ss >= 50) & (cc >= tau)).mean() if tau is not None else np.nan
        EMPTY[i, j] = np.mean([o == "" for o in r["out"]])
        COPY[i, j] = np.mean([o.strip() == src[j].strip() for o in r["out"]])
        REFUSE[i, j] = np.mean([o.lower().startswith(REFUSAL_PREFIXES) for o in r["out"]])
    def table2(k, v):
        # paper Table 2 definitions, per rewrite, at floors 30/50/70: success = target style
        # (>= 50) and content >= tau; drift = target style, content < tau; copy = not target
        # style, content >= 95. Each source has n rewrites, so pooling = mean over sources.
        cc = np.concatenate(per_point[(k, v)][0]); ss = np.concatenate(per_point[(k, v)][1])
        return {str(t): {"success": float(((ss >= 50) & (cc >= t)).mean()),
                         "drift": float(((ss >= 50) & (cc < t)).mean()),
                         "copy": float(((ss < 50) & (cc >= 95)).mean())} for t in (30, 50, 70)}
    rng = np.random.default_rng(0)
    iA = [pi[("A", t)] for t in TAUS]; iB = [pi[("B", k)] for k in range(len(B_LEVELS))]
    points = [{"kind": k, "val": v, "label": (f"tau={v}" if k == "A" else B_LEVELS[v]),
               "content": float(C[pi[(k, v)]].mean()), "style": float(S[pi[(k, v)]].mean()),
               "frac_style_ge50": float(STY[pi[(k, v)]].mean()),
               "success_style50_content_tau": (float(np.nanmean(SUCC[pi[(k, v)]])) if k == "A" else None),
               "frac_empty": float(EMPTY[pi[(k, v)]].mean()), "frac_exact_copy": float(COPY[pi[(k, v)]].mean()),
               "frac_refusal": float(REFUSE[pi[(k, v)]].mean()),
               "table2": table2(k, v)}
              for k, v in pts]
    summary = {
        "model": a.model, "task": a.task, "temperature": a.temperature, "top_k": a.top_k, "n": a.n,
        "n_sources": N, "classifier": cfg["clf"], "label": cfg["label"],
        "substitute_classifier": substitute, "lower_outputs": lower,
        "length_rule": "max_new_tokens = ceil(max(1.5*L, L+10)), L = source tokens (instruct tokenizer)",
        "postprocess": "first non-empty line, surrounding quotes stripped" + (", lower-cased" if lower else ""),
        "B_levels": B_LEVELS, "A_template": A_TMPL, "B_template": B_TMPL,
        "hv_A": hv_with_ci(C[iA], S[iA], a.n_boot, rng),
        "hv_B": hv_with_ci(C[iB], S[iB], a.n_boot, rng),
        "hv_AB": hv_with_ci(C[iA + iB], S[iA + iB], a.n_boot, rng),
        "points": points,
        "seconds": {"generation": round(gen_s, 1), "scoring": round(score_s, 1),
                    "generation_reused": gen_reused},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    json.dump({"C": C.tolist(), "S": S.tolist(), "SUCC": SUCC.tolist(), "points": pts},
              open(os.path.join(od, "rows.json"), "w"))
    json.dump(summary, open(os.path.join(od, "summary.json"), "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("hv_A", "hv_B", "hv_AB", "seconds")}, indent=1))
    for p in points:
        print(f'{p["kind"]} {str(p["val"]):>3}  c={p["content"]:6.2f}  s={p["style"]:6.2f}  '
              f'succ={p["success_style50_content_tau"]}  empty={p["frac_empty"]:.3f} copy={p["frac_exact_copy"]:.3f} '
              f'refuse={p["frac_refusal"]:.3f}')


if __name__ == "__main__":
    main()
