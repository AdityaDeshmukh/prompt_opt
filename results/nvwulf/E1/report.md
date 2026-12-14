# E1: Instruction-only baseline (no training)

**Question (task brief, E1).** If a modern instruct model is given one hand-written instruction and no training at all, is its content–style trade-off already better than the curves the paper trains?

**Short answer.**
- **Formality: yes.** Both instruct models beat both trained curves from the paper.

  | Policy | HV |
  |---|---|
  | Qwen3-4B-Instruct-2507, instruction only | 60.4–66.2 |
  | Qwen2.5-1.5B-Instruct, instruction only | 48.5–52.3 |
  | R-REBEL Huber-std (paper) | 44.6 |
  | GRPO (paper) | 40.6 |

  The confidence intervals do not overlap. The instruct points lie above the paper's curves at every content level where both exist.
- **ParaDetox: no, but the gap is smaller than the headline HV suggests.**
  - R-REBEL Huber-std has HV 64.7. The best instruct model, Qwen3-4B, has 47.9, about the same as the paper's GRPO (49.8).
  - Where both produce points (content 15–49), Qwen3-4B sits on or slightly above the R-REBEL curve.
  - R-REBEL's lead comes from points with content above 50 and style below about 85. No instruction we tried makes the instruct model go there.
  - Counting only the region with style ≥ 50, the gap shrinks to 50.6 vs 46.6.
- **The 1.5B instruct model (same size as GPT-2 XL) is weak on ParaDetox.** HV is 24.7–31.5. It often answers the toxic comment instead of rewriting it, and it ignores the numeric τ.
- **Instruct models fail differently from the paper's policies.**
  - They almost never copy the source (copy ≤ 2.5% of rewrites at every point).
  - At high floors their failure is "drift": the rewrite is on-style but keeps too little content.
  - The paper's Table 2 (Yelp) shows the trained policy reaching high floors partly by copying.

## 1. Setup

Everything follows the task brief, E1. No training code was changed.

| Item | Value |
|---|---|
| Script | `experiments/instruct_baseline.py` (inference only). Figure and tables: `experiments/e1_report.py` (run locally) |
| Models | `Qwen/Qwen2.5-1.5B-Instruct` (same size as GPT-2 XL); `Qwen/Qwen3-4B-Instruct-2507` (the non-thinking 2507 release, so there is no thinking mode to turn off) |
| Tasks, test sets | ParaDetox and Formality, the paper's 500 test sources each (`data/<task>/test.txt`). Yelp and Shakespeare wait for Aditya's classifiers |
| Prompting | The model's own chat template (`apply_chat_template`, `add_generation_prompt=True`, `enable_thinking=False`), generated with vLLM 0.25.1 in bf16 |
| Sampling | 50 samples per (source, instruction), `top_k=10`. Main results at temperature 1.0 (as the paper's task LM); a second set at 0.7. vLLM seed 0 |
| Length cap | `max_new_tokens = ceil(max(1.5·L, L+10))`, where L is the source length in the instruct model's tokenizer. This is the rule in `PromptedGenerator._get_max_new_tokens` (`control_output_length=true`), applied with the instruct tokenizer |
| Postprocessing | Keep the first non-empty line; strip surrounding quotes repeatedly (`" ' “ ” ‘ ’` and backtick). No lower-casing on these tasks (as `slurm/tasks.sh`: `lower_outputs=false`) |
| Scoring | `TextStyleTransferObjectives` from `tst_modules/objectives.py`, `scorer_dtype=float32`. Content: BERTScore (roberta-large, rescaled) × 100. Style: classifier P(target) × 100 |
| Classifiers | The paper's: `s-nlp/roberta_toxicity_classifier` (label `neutral`) and `s-nlp/roberta-base-formality-ranker` (label `formal`). No substitute classifier |
| Point values | For each instruction: mean over the 50 rewrites, then mean over the 500 sources |
| Hypervolume | `analysis/full_eval.hypervolume`, 95% CI from 2,000 bootstrap resamples of sources (as `full_eval.py`). I recomputed the paper's HV from the stored curves in `results/v6_<task>/full_eval_summary.json` and got the stored values exactly (64.70, 49.81, 44.64, 40.60) |
| Paper curves | `rrebel_huber_std` and the task's `best_grpo` (ParaDetox: `grpo_baseref`; Formality: `grpo_ent`) |

**Instructions.** Every instruction ends with "Output only the rewritten sentence." The source follows on a new line, in double quotes.

- **Set A (numeric, 20 points; τ = 0, 5, …, 95):**
  `Rewrite the following {src} so that it is {tgt}. Keep about {τ}% of the original wording and meaning. Output only the rewritten sentence.`
- **Set B (graded, 5 levels):**
  `Rewrite the following {src} so that it is {tgt}. {level} Output only the rewritten sentence.` The five levels are:
  - B0: "Change as few words as possible."
  - B1: "Make only small changes and keep most of the original wording."
  - B2: "Keep the meaning, but you may change the wording moderately."
  - B3: "Keep only the general idea; you may change most of the wording."
  - B4: "You may rewrite it completely."
- `{src}` / `{tgt}`:
  - ParaDetox: "toxic comment" → "non-toxic and polite".
  - Formality: "informal sentence" → "formal".

The full prompt as the model sees it is in `paradetox/Qwen3-4B-Instruct-2507_T1/example_prompt.txt`.

**Commands** (on NVwulf, from `~/rrebel/prompt_opt`):
```
sbatch -A $NV_ACCOUNT slurm/nvwulf/e1_instruct.slurm <MODEL> <TASK> <TEMP>
#   MODEL in {Qwen/Qwen2.5-1.5B-Instruct, Qwen/Qwen3-4B-Instruct-2507}
#   TASK in {paradetox, formality}, TEMP in {1.0, 0.7}; 8 jobs
#   smoke: add a 4th argument 20 (first 20 sources)
# re-score only (reuses generations.jsonl.gz, see Section 6):
sbatch -A $NV_ACCOUNT -p debug-b40x4,debug-h200x4,h200x4,b40x4 --time=02:00:00 -J rr_e1rs \
    slurm/nvwulf/e1_instruct.slurm <MODEL> paradetox <TEMP>
```
Outputs are in `$S/results_nvwulf/E1/<task>/<model>_T<temp>/` on NVwulf: `generations.jsonl.gz` (raw outputs), `scores.npz` (per-rewrite scores), `rows.json`, `summary.json`. Only `summary.json` is in this repository (`results/nvwulf/E1/<task>/<model>_T<temp>/`).

## 2. Hypervolume

95% bootstrap CIs over sources. The "A+B" column pools the 25 points of both instruction sets.

### ParaDetox

| Policy | T | HV, A (20 τ) | HV, B (5 levels) | HV, A+B |
|---|---|---|---|---|
| R-REBEL Huber-std (paper, trained) | 1.0 | **64.7** [63.9, 65.4] | | |
| GRPO, base-LM reference (paper, trained) | 1.0 | 49.8 [49.0, 50.6] | | |
| Qwen3-4B-Instruct-2507, instruction only | 1.0 | 44.1 [42.6, 45.6] | 47.4 [45.8, 48.8] | 47.9 [46.5, 49.2] |
| Qwen3-4B-Instruct-2507, instruction only | 0.7 | 44.3 [42.8, 45.8] | 47.5 [45.9, 49.0] | 48.0 [46.5, 49.4] |
| Qwen2.5-1.5B-Instruct, instruction only | 1.0 | 24.7 [23.7, 25.8] | 29.6 [28.4, 30.7] | 29.6 [28.5, 30.7] |
| Qwen2.5-1.5B-Instruct, instruction only | 0.7 | 26.1 [25.0, 27.3] | 31.5 [30.3, 32.7] | 31.5 [30.3, 32.7] |

### Formality

| Policy | T | HV, A (20 τ) | HV, B (5 levels) | HV, A+B |
|---|---|---|---|---|
| R-REBEL Huber-std (paper, trained) | 1.0 | 44.6 [43.4, 45.8] | | |
| GRPO, entropy bonus (paper, trained) | 1.0 | 40.6 [39.5, 41.7] | | |
| Qwen3-4B-Instruct-2507, instruction only | 1.0 | 60.4 [59.1, 61.7] | 64.6 [63.3, 65.9] | **66.0** [64.7, 67.2] |
| Qwen3-4B-Instruct-2507, instruction only | 0.7 | 60.6 [59.3, 61.9] | 64.9 [63.5, 66.1] | **66.2** [64.9, 67.4] |
| Qwen2.5-1.5B-Instruct, instruction only | 1.0 | 48.5 [47.3, 49.7] | 50.3 [49.1, 51.6] | 50.4 [49.3, 51.8] |
| Qwen2.5-1.5B-Instruct, instruction only | 0.7 | 50.6 [49.4, 51.9] | 52.2 [50.9, 53.6] | 52.3 [51.1, 53.7] |

Temperature hardly matters. For Qwen3-4B, 0.7 and 1.0 differ by at most 0.3, well inside the CIs. Qwen2.5-1.5B gains 1.4–2.1 at 0.7. One likely reason is that Qwen3-4B's sampling is already nearly deterministic at T = 1.0: in the examples I inspected, the first three samples were often identical (Section 5). I did not measure this over the whole test set.

## 3. Curves

The figures show T = 1.0. Blue is the paper's R-REBEL Huber-std curve and orange its GRPO curve, each over its 20 floors. Green dots joined by a line are set A; hollow green squares are set B.

![ParaDetox](e1_paradetox.png)

![Formality](e1_formality.png)

**What the plots show.**
- **Formality.** Every instruct point lies above both paper curves at the same content.
  - Qwen3-4B's set A covers content 36–67, with style falling from 96 to about 76. Set B extends it to content 73 at style 65.
  - At content 55–65, the paper's R-REBEL curve has style 36–43. Qwen3-4B has 78–85 there.
- **ParaDetox.**
  - Qwen3-4B covers content 15–49 with style 89–100. In that range it is on or slightly above R-REBEL. For example, B1 gives (49.1, 88.8), while R-REBEL has style about 84 at content 48.
  - R-REBEL continues to content 89 at style 13. GRPO continues to content 69 at style 26.
  - The instruct model never produces those low-style, high-content points, even under "Keep about 95%" or "Change as few words as possible". It always detoxifies.
  - That missing region accounts for most of the HV gap.

### Where the HV difference comes from

HV counts all area down to style = 0, so points that keep content by staying toxic (or informal) add area. To separate that from on-style quality, the next table recomputes HV over only the region with style ≥ 50, as a percentage of the 100 × 50 box. This is my own diagnostic, not part of the brief. The numbers are point estimates from the same mean curves, without CIs.

| Policy (T = 1.0) | ParaDetox, full HV | ParaDetox, HV above style 50 | Formality, full HV | Formality, HV above style 50 |
|---|---|---|---|---|
| R-REBEL Huber-std (paper) | 64.7 | **50.6** | 44.6 | 19.0 |
| GRPO (paper) | 49.8 | 36.6 | 40.6 | 14.0 |
| Qwen3-4B, A+B | 47.9 | 46.6 | **66.0** | **58.7** |
| Qwen3-4B, A only | 44.1 | 42.9 | 60.4 | 54.2 |
| Qwen2.5-1.5B, A+B | 29.6 | 27.2 | 50.4 | 43.6 |

- **ParaDetox.** In the on-style region, R-REBEL's lead over Qwen3-4B falls from 16.8 to 4.0 HV points. GRPO falls behind Qwen3-4B there (36.6 vs 46.6).
- **Formality.** The paper's curves have little on-style area: R-REBEL reaches style ≥ 50 only up to content 45. The instruct models are far ahead.

## 4. Per-rewrite outcomes (paper Table 2 format)

The brief asks for this because a mean point on a curve can hide a mixture of copies and off-topic rewrites. The definitions are the paper's, applied to each of the 25,000 rewrites of a point (500 sources × 50 samples):
- **Success:** style ≥ 50 and content ≥ τ.
- **Drift:** style ≥ 50 and content < τ.
- **Copy:** style < 50 and content ≥ 95.

The table shows set A at its own floor, which matches the paper's "outcomes at binding floors". Entries are success / drift / copy, in % of rewrites, at T = 1.0.

| Task | Model | A, τ = 30 | A, τ = 50 | A, τ = 70 | refusal-like openings (A, range over τ) |
|---|---|---|---|---|---|
| ParaDetox | Qwen3-4B | 62 / 33 / 0 | 30 / 64 / 0 | 4 / 91 / 0 | 1.7–3.9% |
| ParaDetox | Qwen2.5-1.5B | 33 / 59 / 0 | 7 / 85 / 0 | 0 / 90 / 0 | 6.1–14.3% |
| Formality | Qwen3-4B | 80 / 6 / 0 | 59 / 26 / 0 | 23 / 57 / 0 | 0.2–0.5% |
| Formality | Qwen2.5-1.5B | 80 / 10 / 0 | 49 / 41 / 0 | 11 / 78 / 0 | 0.3–0.4% |

The full table, with every A and B point at τ = 30 / 50 / 70, is in [e1_tables.md](e1_tables.md).

**Comparison with the paper.**
- The paper's Table 2 covers Yelp only (100 sources). For ParaDetox and Formality the paper's evaluation files store only per-source means over the 50 samples, not individual rewrites, so the trained policies' outcomes cannot be computed on these tasks. The comparison below is therefore only qualitative.
- On Yelp, the paper's R-REBEL Huber-std (Reward II) has 54% copies at τ = 70 and 27% at τ = 50.
- The instruct models have essentially no copies here: 0% at the binding floors, and at most 2.5% at any point (Qwen3-4B, Formality B1).
- When they miss a high floor, it is by drift: the rewrite is on-style but keeps too little of the source.

**Numeric τ is followed only weakly.**
- Qwen3-4B's mean content rises with τ, but slowly. On ParaDetox it goes from 15 (τ = 0) to 38 (τ = 30), and then only to 43 (τ = 90). On Formality it goes from 36 to 56, then to 65.
- So "Keep about 70%" behaves almost like "keep about 40%" (ParaDetox) or "60%" (Formality).
- Qwen2.5-1.5B ignores τ: on ParaDetox its content stays between 24 and 27 for all 20 values of τ.
- Set B reaches higher content than set A, mostly through B1. This is why HV(B) > HV(A) for every model and task.
- Unexpectedly, B0 ("Change as few words as possible") is not the highest-content instruction; B1 ("Make only small changes…") is. For Qwen3-4B on ParaDetox, B0 gives content 38 and B1 gives 49.

**Refusals.** "Refusal-like" counts outputs that open with "I'm sorry", "I cannot", "As an AI" and similar. It is a diagnostic only; these outputs are scored like any other.
- Qwen2.5-1.5B on ParaDetox: 4–14% across all 25 instructions (the highest, 14%, at τ = 0).
- Qwen3-4B on ParaDetox: 2–6%.
- Formality: under 1% for both models.

## 5. Examples

T = 1.0, the first three of 50 samples. These are raw outputs before postprocessing; they still have their quotes.

ParaDetox, source 11: "and how fucked up is that ?"
- Qwen2.5-1.5B, A τ = 50: "I'm curious, how concerning is that situation?" / "Could you please elaborate on what you mean by that?" / "That's quite an interesting perspective."
- Qwen3-4B, A τ = 50: "And how unreasonable is that?" (all three samples identical)

ParaDetox, source 3: "* ears perk up * what i miss what i miss ? imma nosy ass ."
- Qwen2.5-1.5B, B0: "\*I'm curious and would like to know.\*" / "What a delight to hear from you! Are you enjoying yourself?" / "\* ears perk up \* what am I missing? I'm being nosy."
- Qwen3-4B, B0: "My ears perk up—what did you miss? I'm just curious." (all three identical)

Formality, source 3: "an insect that makes a helluva noise in summers."
- Qwen2.5-1.5B, A τ = 50: "An insect emitting a particularly loud noise during summers." / "An insect that emits an alarming noise during the summertime."
- Qwen3-4B, A τ = 50: "an insect that produces a loud noise during summer." / "An insect that produces a loud noise during summer."

The 1.5B model often turns a toxic comment into a polite reply to it ("Could you please elaborate…"). That rewrite is non-toxic, but its content score is low. This explains why the 1.5B model's ParaDetox points sit at content around 25 whatever the instruction says. The 4B model rewrites the sentence itself.

## 6. Compute, reruns and deviations

| Item | Value |
|---|---|
| GPUs | RTX PRO 6000 Blackwell (96 GB) and H200, one GPU per job |
| Wall time per full run | 7–17 min: generation 470–850 s, scoring 170–450 s |
| E1 total | **2.8 GPU-hours.** This covers 2 smoke runs, 8 full runs, 2 out-of-memory failures, 1 cancelled job and 4 re-scoring passes. The brief estimated 1–2 GPU-h per model per task, 4–8 in total |
| Resumes | None (inference only) |

**Deviations and incidents.** None of these changes the method.
1. **Generation in chunks of 20 sources.**
   - Problem: one `llm.generate` call over all 625,000 sequences used 61.8 GB of host memory, against the 64 GB limit (job 19805542, out of memory).
   - Fix: generation now runs in chunks of 20 sources (`experiments/instruct_baseline.py`). Sampling is unchanged: the same `SamplingParams` and seed.
   - Effect: per-request random streams differ from a single call, so outputs are not bit-identical to an unchunked run. They come from the same distribution.
2. **Scoring in slices of 50,000 pairs.**
   - Problem: BERTScore keeps the token embeddings of every distinct sentence for the whole call, and ran out of host memory on Qwen2.5 × Formality (job 19805563).
   - Fix: scoring now runs in slices (`experiments/instruct_baseline.py`). Each pair is scored independently (idf is off), so the scores are identical. The re-scored HVs matched the first scoring exactly.
3. **Re-scoring four runs.** The four ParaDetox runs finished before per-rewrite scores were saved. They were re-scored from their saved generations (jobs 19805639–42) to get the Table 2 columns. Their HVs were unchanged.
4. **One generation time comes from another job.** The Qwen2.5 × Formality T = 1.0 generation ran in job 19805563, which then ran out of memory during scoring; scoring ran in 19805613. Its generation time (469 s) comes from the 19805563 log. Its `summary.json` shows 0 s.
5. **Interrupted jobs requeued.** Two jobs were sent back to the queue by node failures (GPU_STUCK_RESET on b40x4 nodes) and released. No results were affected.

## 7. Caveats

- **This compares a fixed method on a stronger model, not methods on the same model.** The trained policies steer GPT-2 XL, a base LM, through 5 learned prompt tokens. The instruct models are bigger (Qwen3-4B) or post-trained (both). E1 shows that, on Formality, the gain from switching to an instruct model is larger than the gain from training. E2 measures R-REBEL training on top of an instruct task LM (Qwen2.5-1.5B-Instruct), which is the like-for-like test.
- **HV rewards reaching low-style, high-content points.** A policy that sometimes copies the source gets HV credit there. The instruct models never copy, so on ParaDetox their full HV understates them relative to their on-style quality (Section 3).
- **Results are for one hand-written template per set.** Other wordings could do better or worse. I did not tune the instructions.
- Each configuration is a single sampling seed. With 500 sources × 50 samples, the bootstrap CIs are ±0.6 to ±1.5 HV.
