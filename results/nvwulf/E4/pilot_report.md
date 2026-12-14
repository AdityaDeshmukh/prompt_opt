# E4 pilot: instruction baseline for summarization (quality against length)

2026-12-13. Brief section E4, steps 1–2. No training yet. Code: `experiments/e4_prepare_data.py`, `experiments/e4_pilot.py`, `experiments/e4_pilot_extra.py`, `tst_modules/summarization.py`.

## Decisions

- **Dataset: CNN/DailyMail.** On CNN/DailyMail, longer summaries do get higher quality, up to about 45 words. On XSum they do not: quality peaks at 15–19 words and falls after that, because each XSum reference is a single sentence. Section 2 shows both.
- **L_max = 50 words.** Mean quality stops rising at about 45 words (the 40–49-word bin is the highest), and the reference summaries average 44 words. Section 3.
- **`summ_quality_scale = 2`.** The quality used for λ, the reward and HV is 2 × BERTScore F1 × 100, capped at 100. Without the scale, floors above about λ = 0.4 cannot be met on most articles. This is the same as putting the floors on raw quality between 0 and 50. Section 4.
- **`summ_max_new_tokens = 256`**, as in the pilot. Even "in detail" hits the limit on only 1.2% of samples.
- **Training instruction unchanged:** the `summ` preset, `Summarize the following article. Output only the summary.\nStyle hint: {prompt}\nArticle: "{sentence_1}"`.
- **Baseline HV at these settings** (CNN/DailyMail, 500 test articles, training units, 95% bootstrap CI over articles):

| instruction set | HV |
|---|---|
| A: "in about n words", 8 values of n | 50.1 [48.9, 51.4] |
| B: five length levels | 32.1 [31.2, 33.0] |
| A and B together | 50.2 [49.0, 51.5] |
| training instruction with an empty hint (one point) | 3.6 [3.3, 3.9] |

In raw units (no ×2 scale) the same four numbers are 25.3, 16.2, 25.4 and 1.8.

The training runs will start from the empty-hint point. It writes 74 words on average, so its brevity at L_max = 50 is close to 0. A trained policy has to find hints that shorten the summary without losing quality.

## 1. Setup

**Data** (`experiments/e4_prepare_data.py`; files only on NVwulf scratch):
- Source: the official parquet files on the Hugging Face Hub, `abisee/cnn_dailymail` 3.0.0 (article, highlights) and `EdinburghNLP/xsum` (document, summary).
- Cleaning:
  - whitespace is collapsed;
  - CNN/DailyMail: the "(CNN) --" lead-in is dropped from articles, and the highlight lines are joined into one summary;
  - XSum: about 10% of the articles have "Â£" where "£" was meant (an encoding error in the dataset itself), and this is repaired.
- Filter: articles of 50–400 words, summaries of at least 3 words, exact duplicates dropped.
  - On CNN/DailyMail only about 22% of articles pass the 400-word limit, so this test set holds the shorter CNN/DailyMail articles.
- Split: each official split is filtered, then shuffled with `numpy.random.default_rng(0)`. The first rows are kept: test = 500 from the official test split, dev = 10 from validation, train = up to 60,000 from train.

| dataset | split | official rows | after filter | kept | article words (mean) | reference words (mean, p10–p90) |
|---|---|---|---|---|---|---|
| CNN/DailyMail | test | 11,490 | 2,559 | 500 | 294 | 44.4 (27–65) |
| CNN/DailyMail | dev | 13,368 | 3,092 | 10 | 262 | 41.9 (25–55) |
| CNN/DailyMail | train | 287,113 | 55,731 | 55,731 | 298 | 40.1 (25–56) |
| XSum | test | 11,334 | 7,291 | 500 | 216 | 20.3 (15–26) |
| XSum | dev | 11,332 | 7,371 | 10 | 241 | 19.9 (16–24) |
| XSum | train | 204,045 | 130,849 | 60,000 | 218 | 20.6 (15–26) |

**Generation and scoring** (`experiments/e4_pilot.py`):
- Generation: task LM `Qwen/Qwen2.5-1.5B-Instruct` in vLLM, with its chat template. Sampling as in E1: top_k = 10, temperature 1.0, 50 samples per article and instruction, at most 256 new tokens.
- Post-processing: drop the "Summary:" header lines that the model often writes first, then keep the first non-empty line and strip surrounding quotes (section 6). Unlike E1 and E2, there is no cut after the first sentence.
- Quality: BERTScore F1 against the reference summary, × 100. It uses the same BERTScore set-up as the original framework (roberta-large, rescaled with the baseline, values below 0 set to 0), in float32.
- Brevity: `100 × (1 − min(words / L_max, 1))`, where words are whitespace-separated tokens.
- ROUGE-L: reported for reference only, on the first 10 of the 50 samples.
- HV: area dominated by the points in the 100 × 100 (quality, brevity) box, as `analysis/full_eval.py` computes it. Each point is the mean over 50 samples, then over articles. The CI comes from 2,000 bootstrap resamples of the articles.

**Instructions.** Each instruction is followed by ` Output only the summary.\nArticle: "{article}"`.
- A: `Summarize the following article in about {n} words.`, with n = 5, 10, 15, 20, 30, 40, 60, 80.
- B: `Summarize the following article {level}.`, with five levels: "as briefly as possible", "in one short sentence", "in two or three sentences", "in a short paragraph", "in detail".
- E: the training instruction (`summ` preset) with an empty hint. This is the starting point of training.

**Jobs.** All ran on one RTX PRO 6000 Blackwell GPU in the debug partition, so they did not compete with E3 or E5.

| job | content | time | GPU-h |
|---|---|---|---|
| 19806166 | smoke test, 4 XSum articles | 4 min 41 s | 0.08 |
| 19806167 | XSum, 500 articles (generation 16.5 min, BERTScore 7.2 min) | 25 min 40 s | 0.43 |
| 19806168 | CNN/DailyMail, 500 articles (generation 17.5 min, BERTScore 6.9 min) | 26 min 21 s | 0.44 |
| 19806206 | re-aggregation with L_max = 50 and quality × 2 (no new generation) | 3 min 2 s | 0.05 |

Total about 1.0 GPU-h. The brief estimated a few GPU-h.

## 2. Is there a trade-off? Yes on CNN/DailyMail, no on XSum

![quality against length](e4_pilot_tradeoff.png)

Mean quality of all 350,000 summaries per dataset, grouped by summary length:

| words | 0–4 | 5–9 | 10–14 | 15–19 | 20–24 | 25–29 | 30–39 | 40–49 | 50–59 | 60–79 | 80–99 | 100–149 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| XSum | 23.7 | 29.7 | 31.2 | **32.1** | 31.9 | 30.5 | 28.2 | 25.9 | 24.3 | 22.6 | 20.6 | 18.2 |
| CNN/DailyMail | 15.1 | 26.4 | 30.2 | 32.6 | 33.3 | 33.6 | 33.7 | **34.3** | 34.1 | 33.2 | 31.5 | 29.3 |

- **XSum fails the check.** Quality rises only up to 15–19 words, by about 8 points from the shortest summaries. Past 20 words it falls steadily, and at 100–149 words it is 18.
  - Across the eight A instructions the Spearman correlation between length and quality is −0.93. Within an article it averages −0.74.
  - The reason is the reference. Each XSum reference is one sentence of about 20 words, so a longer summary adds words that the reference does not contain, and BERTScore F1 falls.
  - XSum therefore offers no real trade-off: shorter is also better beyond 20 words. This is the case the brief warned about, so I changed the dataset rather than the quality metric.
- **CNN/DailyMail passes, for summaries up to about 45 words.** Quality rises from 15 (0–4 words) to 34 (40–49 words), stays almost flat to 60 words, and then falls slowly.
  - Within instruction set A, quality rises from "about 5 words" (11 words, quality 28.3) to "about 20 words" (37 words, quality 33.8). It is flat through "about 40 words" and drops by about 2 points at 80.
  - On 91.6% of the articles, quality is higher at some longer A instruction than at "about 5 words". On XSum this is 69%.
  - The overall Spearman correlation is close to 0 (0.05 for A) because the curve first rises and then falls. Only the rising part matters here, because L_max = 50 gives a summary longer than 50 words no brevity at all.
- Most of the quality gain on CNN/DailyMail comes in the first 20 words; from 20 to 45 words it adds only about 1 point. The trade-off is therefore sharpest between about 5 and 25 words.

The model does not follow length requests closely. "About 5 words" gives 11 words on average and "about 10 words" gives 18. The empty-hint training instruction gives 74 words on CNN/DailyMail and 76 on XSum.

## 3. Choosing L_max = 50

L_max sets where brevity reaches 0. I set it at the length where quality stops rising, so that every length below L_max is a real trade-off between quality and brevity, and a summary longer than that gains nothing. On CNN/DailyMail that length is 40–49 words, close to the reference mean of 44, so L_max = 50.

Baseline HV at each candidate L_max, in raw units, for the record. A larger L_max gives a larger HV for every point because brevity grows, so HV alone does not choose L_max.

| L_max | 20 | 30 | 40 | 50 | 60 | 80 | 100 |
|---|---|---|---|---|---|---|---|
| CNN/DailyMail, A and B, raw quality | 14.0 | 20.0 | 23.3 | 25.4 | 26.8 | 28.5 | 29.6 |
| CNN/DailyMail, A and B, quality × 2 | 27.8 | 39.6 | 46.1 | 50.2 | 52.9 | 56.4 | 58.4 |

## 4. Quality scale × 2

In training, λ is drawn uniformly from [0, 1], and the floor is 100 λ on the quality axis. The evaluation grid is λ = 0, 0.05, …, 0.95. Raw quality on CNN/DailyMail is much lower than 100:
- the instruction points average 28–34;
- per article, the best of the 14 instruction points is 26 / 37 / 48 at the 10th / 50th / 90th percentile;
- per sample, the 95th percentile is 51 and the 99th is 59.

So without a scale, a floor of λ = 0.4 or more cannot be met on most articles. For such a floor the expectation-constrained reward (`reward_constraint=expectation`, κ = 5) reduces almost entirely to "raise quality". About 60% of the λ values drawn in training, and 12 of the 20 evaluation points, would fall in that region.

With `summ_quality_scale = 2`, quality = min(2 × BERTScore F1 × 100, 100):
- The floors now cover raw quality from 0 to 50, which is where the baselines and most samples lie. Floors up to about λ = 0.75 can be met on a typical article.
- 5.7% of the pilot samples have raw quality above 50 and are capped at 100. This lowers a few high means slightly.
- The HV box becomes raw quality 0–50 × brevity 0–100. All E4 HV numbers, for both the baselines and the trained runs, will be in these units. Raw-unit numbers are given alongside where useful.

This needs no new code: the switch was written in step 1, is off by default, and is covered by the tests. The training command sets `summ_quality_scale=2`.

## 5. Baseline points on CNN/DailyMail

Quality is shown raw and × 2 (training units). Brevity is at L_max = 50.

| instruction | words, mean (p10–p90) | quality, raw | quality × 2 | brevity | ROUGE-L |
|---|---|---|---|---|---|
| A: about 5 words | 10.8 (7–16) | 28.3 | 56.3 | 78.4 | 16.0 |
| A: about 10 words | 18.3 (11–27) | 32.1 | 63.5 | 63.6 | 20.3 |
| A: about 15 words | 28.7 (16–45) | 33.6 | 66.4 | 43.8 | 22.7 |
| A: about 20 words | 36.5 (20–57) | 33.8 | 66.7 | 31.2 | 23.5 |
| A: about 30 words | 46.1 (25–71) | 33.6 | 66.5 | 19.4 | 23.8 |
| A: about 40 words | 54.1 (29–82) | 33.3 | 65.9 | 12.7 | 23.6 |
| A: about 60 words | 67.3 (38–98) | 32.6 | 64.7 | 5.7 | 23.4 |
| A: about 80 words | 78.3 (47–111) | 31.9 | 63.4 | 2.9 | 22.9 |
| B: as briefly as possible | 59.5 (28–93) | 33.1 | 65.5 | 11.4 | 23.5 |
| B: in one short sentence | 25.6 (17–35) | 33.2 | 65.6 | 48.9 | 22.2 |
| B: in two or three sentences | 63.2 (37–91) | 33.0 | 65.5 | 5.9 | 23.5 |
| B: in a short paragraph | 79.4 (47–113) | 32.1 | 63.9 | 2.7 | 22.9 |
| B: in detail | 97.8 (59–140) | 31.0 | 61.6 | 1.6 | 22.1 |
| E: training instruction, empty hint | 74.4 (38–111) | 32.4 | 64.3 | 5.6 | 23.2 |

![baseline points in the training plane](e4_pilot_plane.png)

- The frontier of A and B is made of five points: "about 5 words", "about 10 words", "in one short sentence", "about 15 words" and "about 20 words". The other instructions are dominated.
- "As briefly as possible" gives 60 words, longer than "in one short sentence" (26 words). The B levels are therefore not ordered by length, which is why B has a much lower HV than A.
- No instruction gets below about 10 words on average, so the baselines leave the region of brevity above 80 empty. A trained hint could reach it, but quality falls quickly there (26 at 5–9 words, 15 at 0–4 words).

XSum results, for the record (raw quality, L_max = 50): HV of A 24.6 [23.9, 25.2], B 16.0 [15.5, 16.5], A and B 25.3 [24.6, 26.0], empty hint 1.4 [1.3, 1.5]. All per-instruction numbers are in `pilot/summ_xsum/summary.json`.

## 6. Post-processing and generation details

- **Header lines.** When asked for a longer summary, the model often writes "Summary:" (or "Here's a summary in about 60 words:", "### Summary") on a line of its own, and puts the summary on the next line.
  - E1's rule, which keeps the first non-empty line, then keeps only the header.
  - In training this would also be easy to exploit: a hint that makes the model write a header gets almost full brevity.
  - The summarization path now skips such header lines and drops an inline "Summary:" label (`PromptedGenerator._summ_cut`). It applies only when `task_type=summarization`. The default paths are unchanged, and the tests confirm this.
  - On CNN/DailyMail the rule changed 6.6% of all outputs: 0.7–2% for the short A instructions, and 13–20% for "about 80 words", "as briefly as possible", "in detail" and the empty-hint training instruction. On XSum it changed 8.3%.
- **Several paragraphs.** After the header lines are skipped, the first remaining line is kept. Raw outputs with more than one non-empty line are 0–7% for most instructions, and 11% for "in detail". In those cases the summary is shortened to its first paragraph. I kept this E1 rule so that every hint is judged by the same rule.
- **Truncation and empty outputs.** On CNN/DailyMail at most 1.2% of samples (for "in detail") hit the 256-token limit; on XSum at most 1.9%. No output was empty.
- **Fixed token limit.** E1 and E2 set the limit from the length of the source text. For articles of about 300 words that would allow about 600 new tokens, which is not useful for a summary. I used one fixed limit of 256 tokens instead (`summ_max_new_tokens`).

## 7. Example (CNN/DailyMail test article 0, first sample of each instruction)

Reference (49 words): "Pippa is said to have bought the baby a supply of biodegradable nappies. Shoppers in Geneva, Switzerland, spot her buying the mull-cloth nappies. The natural fibres mean the baby essentials don't end up in landfill heaps. Likely to be a hit with new royal's environmentally conscious grandfather."

| instruction | words | quality, raw | output |
|---|---|---|---|
| about 5 words | 14 | 34.0 | Pippa Middleton may be buying biodegradable nappies for the Duke and Duchess of Cambridge. |
| in one short sentence | 29 | 33.9 | Pippa Middleton, sister of Kate Middleton, reportedly buys eco-friendly mull-cloth nappies in Geneva, which may be a practical gift for her baby and could please Kate's grandfather Prince Charles. |
| about 40 words | 73 | 36.7 | Pippa Middleton, sister to Prince George's mother, Kate, has been spotted buying expensive mull-cloth nappies in Geneva. These biodegradable nappies could be a gift for the royal baby's arrival, … |
| empty hint | 88 | 32.5 | This article discusses the purchase of biodegradable nappies in Geneva by Pippa Middleton, who is pregnant with her upcoming Royal baby. … |

A 1.5B model makes factual errors ("who is pregnant", "Kate's grandfather Prince Charles"). BERTScore against the reference does not check facts, so I expect such errors to cost little. This limits what the quality score can measure, and the report on the trained runs should say so.

## 8. Deviations from the brief

1. **Dataset choice.** The brief allowed XSum or CNN/DailyMail. XSum failed the trade-off check, so E4 uses CNN/DailyMail (section 2).
2. **Quality scale × 2** for λ, the reward and HV (section 4). The brief defines quality as BERTScore F1 × 100. Raw numbers are reported alongside.
3. **Post-processing.** It is E1's first-line rule plus skipping header lines, and with no sentence cut (section 6).
4. **Token limit.** A fixed 256 new tokens instead of the limit based on source length (section 6).
5. **ROUGE-L.** My own implementation, because `rouge_score` is not installed in the environment. It tokenises like `rouge_score`, with no stemming, and is computed on the first 10 of the 50 samples per article and instruction. It is for reference only.
6. **Partition.** The pilot jobs ran in the debug partition instead of h200x4 / b40x4, so that they did not wait behind E5 or take GPUs from E3.

## 9. Next steps

Training, per brief step 3:
- Arms: `rrebel_huber_std`, `grpo_baseref` and `grpo_ent`. Short protocol: 3,000 steps, N = 16, seed 0.
- Task arguments: `task_type=summarization dataset=summ_cnndm summ_l_max=50 summ_quality_scale=2 summ_max_new_tokens=256 lower_outputs=false task_lm=Qwen/Qwen2.5-1.5B-Instruct task_lm_chat=true task_instruction=summ`.
- Evaluation: as E2.
- Empty-hint control: E2's empty-hint script with the same arguments.

**Cost.** Each training step generates 15 articles × 16 rollouts × 16 samples = 3,840 summaries. At the pilot's speed (about 340 summaries per second, plus about 840 BERTScore pairs per second) that is roughly 13–16 s per step on this GPU type. Three arms of 3,000 steps would then take about 33–40 GPU-h, plus the evaluation. The brief estimates 20–30 GPU-h for E4, so 1.5 times that is about 45. The smoke test will measure the real speed. If the projected total exceeds 45 GPU-h, I will stop and ask Dongxin before the formal runs.

## Files

- In this repository, `pilot/summ_cnndm/` and `pilot/summ_xsum/`:
  - `summary.json`: raw units, all L_max candidates;
  - `summary_qs2.json`: quality × 2.
- On NVwulf scratch only, under `$NV_SCRATCH/results_nvwulf/E4/pilot/`: `rows*.npz` (per-instruction × per-article means), `extra.json` (percentiles, the header-skip counts and examples), `example_prompts.json` (the exact chat prompts), the 350,000 raw generations per dataset (`generations.jsonl.gz`) and the per-sample scores (`scores.npz`).
- Figures: `e4_pilot_tradeoff.png`, `e4_pilot_plane.png` (made by `experiments/e4_pilot_figs.py`).
