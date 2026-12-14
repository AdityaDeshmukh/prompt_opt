"""E4 pilot = the instruction baseline for summarization (no training).

    python experiments/e4_pilot.py --dataset summ_xsum --out $SCRATCH/results_nvwulf/E4/pilot

Checks, before any training code runs (task brief, E4 step 2):
  * is there a real quality/length trade-off (longer summaries -> higher quality)?
  * which dataset and which L_max?
  * the instruction baseline's hypervolume, as the later reference.

Protocol, as E1 (experiments/instruct_baseline.py):
  * task LM Qwen/Qwen2.5-1.5B-Instruct, its chat template, vLLM sampling,
    temperature 1.0, top_k 10, 50 summaries per (article, instruction)
  * post-processing: first non-empty line, surrounding quotes stripped (the
    same rule as PromptedGenerator's chat path); no lower-casing
  * scoring: tst_modules.summarization.SummarizationObjectives, scorer_dtype
    float32 -- quality = BERTScore F1 vs the reference summary (x100), brevity
    = 100*(1 - min(words/L_max, 1)), reported for several candidate L_max
  * ROUGE-L F1 for reference only, on the first --n_rouge summaries per cell
Instruction sets (wording below):
  A  "Summarize the following article in about {n} words.", n = 5..80
  B  5 graded levels, from "as briefly as possible" to "in detail"
  E  the planned training instruction (tst_config.yaml preset `summ`) with an
     EMPTY style hint = the untrained starting point of the trained runs
Only difference from E1 that the task forces: the token cap is a fixed
--max_new_tokens (E1's source-length rule would allow ~800 tokens here).
Outputs <out>/<dataset>/: generations.jsonl.gz, scores.npz, summary.json.
"""
import argparse, gzip, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import numpy as np

A_NS = [5, 10, 15, 20, 30, 40, 60, 80]
TAIL = ' Output only the summary.\nArticle: "{article}"'
A_TMPL = "Summarize the following article in about {n} words." + TAIL
B_LEVELS = [
    "as briefly as possible",
    "in one short sentence",
    "in two or three sentences",
    "in a short paragraph",
    "in detail",
]
B_TMPL = "Summarize the following article {level}." + TAIL
L_MAX_CANDIDATES = [20, 30, 40, 50, 60, 80, 100]
WORD_BINS = [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 10000]


def postprocess(text):
    from tst_modules.prompted_generator import PromptedGenerator
    return PromptedGenerator._summ_cut(text)  # as the summarization generator


def instructions(train_instruction):
    out = [("A", n, lambda art, n=n: A_TMPL.format(n=n, article=art)) for n in A_NS]
    out += [("B", k, lambda art, k=k: B_TMPL.format(level=B_LEVELS[k], article=art))
            for k in range(len(B_LEVELS))]
    out += [("E", 0, lambda art: train_instruction.format(prompt="", sentence_1=art))]
    return out


def hv_with_ci(C, S, n_boot, rng):
    """C, S: [n_points, n_src] per-source means; HV of the mean point cloud with
    a bootstrap over sources, as analysis/full_eval.py."""
    from full_eval import hypervolume
    point = hypervolume(C.mean(1), S.mean(1))
    n = C.shape[1]
    boots = [hypervolume(C[:, idx].mean(1), S[:, idx].mean(1))
             for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="data/<dataset>/test.jsonl, e.g. summ_xsum")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--max_size", type=int, default=None, help="first N test articles (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--gen_chunk", type=int, default=25, help="articles per llm.generate call")
    ap.add_argument("--n_rouge", type=int, default=10)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--quality_scale", type=float, default=1.0,
                    help="as summ_quality_scale: quality = min(scale * BERTScore F1 x 100, 100); "
                         "!= 1 writes summary_qs<scale>.json / rows_qs<scale>.npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.chdir(ROOT)
    from omegaconf import OmegaConf
    from tst_data_utils import load_summarization_dataset
    from tst_modules.summarization import word_count, brevity_score, rouge_l_f1
    train_instruction = OmegaConf.load("tst_config.yaml").task_instruction_presets["summ"]
    arts, refs = load_summarization_dataset(a.dataset, "test", "./data", a.max_size)
    ins = instructions(train_instruction)
    tag = a.dataset + (f"_n{a.max_size}" if a.max_size else "")
    od = os.path.join(a.out, tag)
    os.makedirs(od, exist_ok=True)

    # ---------- generation ----------
    gen_path = os.path.join(od, "generations.jsonl.gz")
    t0 = time.time()
    gen_reused = os.path.exists(gen_path)
    if not gen_reused:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        tok = AutoTokenizer.from_pretrained(a.model)
        llm = LLM(a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem, seed=a.seed,
                  max_model_len=2048)
        sp = SamplingParams(n=a.n, temperature=a.temperature, top_k=a.top_k,
                            max_tokens=a.max_new_tokens, seed=None)
        # One file per chunk, written atomically, so a job that hits its time
        # limit can be resubmitted and continues from the first missing chunk.
        cdir = os.path.join(od, "gen_chunks")
        os.makedirs(cdir, exist_ok=True)
        examples = {}
        for c0 in range(0, len(arts), a.gen_chunk):
            cpath = os.path.join(cdir, f"chunk_{c0:05d}.jsonl.gz")
            prompts, keys = [], []
            for si in range(c0, min(c0 + a.gen_chunk, len(arts))):
                for kind, val, f in ins:
                    msgs = [{"role": "user", "content": f(arts[si])}]
                    prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                           enable_thinking=False))  # as PromptedGenerator
                    keys.append((si, kind, val))
                    examples.setdefault(f"{kind}{val}", prompts[-1])
            if os.path.exists(cpath):
                continue
            outs = llm.generate(prompts, sp, use_tqdm=False)
            with gzip.open(cpath + ".tmp", "wt") as fh:
                for (si, kind, val), o in zip(keys, outs):
                    raw = [c.text for c in o.outputs]
                    fh.write(json.dumps({"src": si, "kind": kind, "val": val, "raw": raw,
                                         "trunc": [c.finish_reason == "length" for c in o.outputs],
                                         "out": [postprocess(r) for r in raw]}) + "\n")
            os.replace(cpath + ".tmp", cpath)
            del outs
            print(f"generated articles {c0}-{min(c0 + a.gen_chunk, len(arts)) - 1} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        with gzip.open(gen_path + ".tmp", "wt") as fh:
            for c0 in range(0, len(arts), a.gen_chunk):
                with gzip.open(os.path.join(cdir, f"chunk_{c0:05d}.jsonl.gz"), "rt") as ch:
                    for line in ch:
                        fh.write(line)
        os.replace(gen_path + ".tmp", gen_path)
        json.dump(examples, open(os.path.join(od, "example_prompts.json"), "w"), indent=1)
        del llm
        import gc, torch; gc.collect(); torch.cuda.empty_cache()
    gen_s = time.time() - t0
    old_sum = os.path.join(od, "summary.json")
    if gen_reused and os.path.exists(old_sum):
        gen_s = json.load(open(old_sum)).get("seconds", {}).get("generation", gen_s)
    recs = [json.loads(l) for l in gzip.open(gen_path, "rt")]

    # ---------- scoring ----------
    t1 = time.time()
    import torch
    flat_out, flat_ref = [], []
    for r in recs:
        flat_out += r["out"]; flat_ref += [refs[r["src"]]] * len(r["out"])
    sc_path = os.path.join(od, "scores.npz")
    sc_reused = os.path.exists(sc_path) and len(np.load(sc_path)["quality"]) == len(flat_out)
    if sc_reused:
        z = np.load(sc_path); q = z["quality"]
    else:
        from tst_modules.summarization import SummarizationObjectives
        obj = SummarizationObjectives(l_max=100, device_id=0, batch_size=256, scorer_dtype="float32")
        qs = [obj.quality_flat(flat_out[k:k + 50000], flat_ref[k:k + 50000]).numpy()
              for k in range(0, len(flat_out), 50000)]
        q = np.concatenate(qs).astype(np.float32)
        np.savez_compressed(sc_path, quality=q)
    q_raw = q
    q = np.minimum(q_raw * a.quality_scale, 100.0) if a.quality_scale != 1.0 else q_raw
    words = np.array([word_count(t) for t in flat_out])
    score_s = time.time() - t1
    if sc_reused and os.path.exists(old_sum):   # keep the first run's scoring time
        score_s = json.load(open(old_sum)).get("seconds", {}).get("scoring", score_s)

    # ---------- aggregation ----------
    pts = [(k, v) for k, v, _ in ins]
    pi = {p: i for i, p in enumerate(pts)}
    P, N = len(pts), len(arts)
    Q = np.zeros((P, N)); W = np.zeros((P, N)); RL = np.full((P, N), np.nan)
    B = {L: np.zeros((P, N)) for L in L_MAX_CANDIDATES}
    stats = {p: {"empty": [], "multiline": [], "trunc": [], "words": []} for p in pts}
    off = 0
    for r in recs:
        n = len(r["out"]); i = pi[(r["kind"], r["val"])]; j = r["src"]
        qq, ww = q[off:off + n], words[off:off + n]; off += n
        Q[i, j], W[i, j] = qq.mean(), ww.mean()
        for L in L_MAX_CANDIDATES:
            B[L][i, j] = np.mean([brevity_score(w, L) for w in ww])
        RL[i, j] = np.mean([rouge_l_f1(o, refs[j]) for o in r["out"][:a.n_rouge]])
        st = stats[(r["kind"], r["val"])]
        st["empty"].append(np.mean([o == "" for o in r["out"]]))
        st["multiline"].append(np.mean([sum(1 for l in x.splitlines() if l.strip()) > 1 for x in r["raw"]]))
        st["trunc"].append(np.mean(r["trunc"]))
        st["words"].append(ww)
    rng = np.random.default_rng(0)
    label = lambda k, v: (f"about {v} words" if k == "A" else B_LEVELS[v] if k == "B" else "training instruction, empty hint")
    points = []
    for k, v in pts:
        i = pi[(k, v)]; st = stats[(k, v)]; allw = np.concatenate(st["words"])
        points.append({"kind": k, "val": v, "label": label(k, v),
                       "quality": float(Q[i].mean()), "rougeL": float(np.nanmean(RL[i])),
                       "words_mean": float(allw.mean()), "words_median": float(np.median(allw)),
                       "words_p10_p90": [float(np.percentile(allw, 10)), float(np.percentile(allw, 90))],
                       "brevity": {str(L): float(B[L][i].mean()) for L in L_MAX_CANDIDATES},
                       "frac_empty": float(np.mean(st["empty"])), "frac_multiline_raw": float(np.mean(st["multiline"])),
                       "frac_truncated": float(np.mean(st["trunc"]))})
    iA = [pi[("A", n)] for n in A_NS]; iB = [pi[("B", k)] for k in range(len(B_LEVELS))]; iE = [pi[("E", 0)]]
    hv = {str(L): {"A": hv_with_ci(Q[iA], B[L][iA], a.n_boot, rng),
                   "B": hv_with_ci(Q[iB], B[L][iB], a.n_boot, rng),
                   "AB": hv_with_ci(Q[iA + iB], B[L][iA + iB], a.n_boot, rng),
                   "E": hv_with_ci(Q[iE], B[L][iE], a.n_boot, rng)} for L in L_MAX_CANDIDATES}
    # trade-off check 1: across the instruction points, does quality rise with length?
    trade = {"spearman_words_quality_A": spearman(W[iA].mean(1), Q[iA].mean(1)),
             "spearman_words_quality_AB": spearman(W[iA + iB].mean(1), Q[iA + iB].mean(1))}
    # check 2: per summary, mean quality by word-count bin (all instructions pooled)
    bins = []
    for lo, hi in zip(WORD_BINS[:-1], WORD_BINS[1:]):
        m = (words >= lo) & (words < hi)
        if m.sum():
            bins.append({"words": f"{lo}-{hi - 1}", "n": int(m.sum()), "quality_mean": float(q[m].mean()),
                         "quality_p90": float(np.percentile(q[m], 90))})
    # check 3: within each article, does a longer instruction give higher quality? (A only)
    order = np.argsort(W[iA].mean(1))
    qa = Q[iA][order]
    trade["frac_articles_quality_rises_A_shortest_to_peak"] = float(np.mean(qa.max(0) > qa[0]))
    trade["per_article_spearman_words_quality_A_mean"] = float(np.mean(
        [spearman(W[iA][:, j], Q[iA][:, j]) for j in range(N) if np.ptp(W[iA][:, j]) > 0]))
    summary = {
        "dataset": a.dataset, "model": a.model, "temperature": a.temperature, "top_k": a.top_k, "n": a.n,
        "max_new_tokens": a.max_new_tokens, "n_articles": N, "reference_words_mean": float(np.mean([word_count(x) for x in refs])),
        "postprocess": "first non-empty line after skipping header lines such as 'Summary:', inline 'Summary:' label dropped, surrounding quotes stripped (PromptedGenerator._summ_cut)",
        "quality": "BERTScore F1 roberta-large, baseline-rescaled, clamped at 0, x100, vs the reference summary; float32"
                   + (f"; then x{a.quality_scale:g}, capped at 100" if a.quality_scale != 1.0 else ""),
        "quality_scale": a.quality_scale,
        "frac_samples_capped": float(np.mean(q_raw * a.quality_scale > 100.0)),
        "brevity": "100*(1 - min(words/L_max, 1)), words = whitespace tokens",
        "A_template": A_TMPL, "A_ns": A_NS, "B_template": B_TMPL, "B_levels": B_LEVELS,
        "E_instruction": train_instruction,
        "points": points, "hv_by_lmax": hv, "tradeoff": trade, "quality_by_word_bin": bins,
        "seconds": {"generation": round(gen_s, 1), "scoring": round(score_s, 1), "generation_reused": gen_reused, "scores_reused": sc_reused},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    sfx = "" if a.quality_scale == 1.0 else f"_qs{a.quality_scale:g}"
    np.savez_compressed(os.path.join(od, f"rows{sfx}.npz"), Q=Q, W=W, RL=RL, **{f"B{L}": B[L] for L in L_MAX_CANDIDATES})
    json.dump(summary, open(os.path.join(od, f"summary{sfx}.json"), "w"), indent=1)
    print(json.dumps({"tradeoff": trade, "seconds": summary["seconds"]}, indent=1))
    for p in points:
        print(f'{p["kind"]} {str(p["val"]):>3} q={p["quality"]:6.2f} rL={p["rougeL"]:6.2f} '
              f'words={p["words_mean"]:6.1f} (med {p["words_median"]:.0f}) b60={p["brevity"]["60"]:6.2f} '
              f'empty={p["frac_empty"]:.3f} multiline={p["frac_multiline_raw"]:.3f} trunc={p["frac_truncated"]:.3f}  {p["label"]}')
    for b in bins:
        print(f'words {b["words"]:>9}: n={b["n"]:7d}  quality={b["quality_mean"]:6.2f}  p90={b["quality_p90"]:6.2f}')
    for L in L_MAX_CANDIDATES:
        print(f'L_max={L:3d}: HV A={hv[str(L)]["A"]["point"]:.2f} B={hv[str(L)]["B"]["point"]:.2f} '
              f'AB={hv[str(L)]["AB"]["point"]:.2f} E={hv[str(L)]["E"]["point"]:.2f}')


if __name__ == "__main__":
    main()
