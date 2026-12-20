# E4: summarization, quality against length

**Question (task brief, E4).** Does the method carry over to a multi-objective task other than style rewriting? The test case is Aditya's own: summaries that trade quality against length. The policy writes a 5-token hint, and the task model writes the summary, as in E2.

**Short answer.**
- **No, not in this setup. Every trained arm ends far below a plain length instruction.** All numbers are at step 3,000, on the 500 test articles, with 95% bootstrap CIs over articles:

  | Policy | HV | Paired difference from instructions A and B |
  |---|---|---|
  | R-REBEL Huber-std, trained hint | 31.0 [30.2, 31.7] | −19.2 [−20.0, −18.5] |
  | GRPO with base-LM reference, trained hint | 31.3 [30.5, 32.2] | −18.9 [−19.6, −18.1] |
  | GRPO with entropy bonus, trained hint | 23.4 [22.7, 24.1] | −26.8 [−27.7, −25.8] |
  | Instructions A, "in about n words" (8 values of n), no training | 50.1 [48.9, 51.3] | |
  | Instructions B, five length levels, no training | 32.1 [31.2, 33.0] | |
  | Instructions A and B together, no training | 50.2 [49.0, 51.4] | |
  | Training instruction with an empty hint, no training | 3.7 | |

  - Training did learn a trade-off: the trained arms reach HV 23–31, where the empty-hint starting point has 3.7.
  - But the trade-off they learned is poor. At every one of the 20 floors, at both steps 1,500 and 3,000, each arm's mean point is beaten on both quality and brevity by at least one A or B instruction. For example, "about 5 words" gives quality 56.3 at brevity 78.4. At about the same quality, GRPO base-ref reaches brevity 49.7 and R-REBEL reaches 24.0.
- **R-REBEL and GRPO base-ref are tied.** The difference is −0.3 [−0.9, +0.2] at step 3,000. At step 1,500, GRPO base-ref was ahead by 1.6 [1.1, 2.3]. R-REBEL beats GRPO with the entropy bonus by 7.6 [7.1, 8.0].
- **R-REBEL follows the floors more closely; GRPO base-ref uses one hint for most articles.**
  - From τ = 25 to 60, R-REBEL's mean quality is 1.5–5 points above the floor (calibration error 8.3 against 12.1 for GRPO base-ref).
  - GRPO base-ref uses the hint "He was_____⏎He" for 86–97% of the articles from τ = 0 to 50, and its quality stays at 55 there.
- **The policies learned to shorten the output by making the task model copy or complete the hint, not by asking for a shorter summary.**
  - R-REBEL's low-floor hints are headlines such as "Garmin announced Myanmar scrapped ransomware", and Qwen often writes just that sentence as the "summary". This holds for 14 of the 21 training-log examples with λ < 0.3 after step 2,000, and for none of the 48 with λ ≥ 0.3.
  - GRPO base-ref's hint is a sentence frame, and Qwen fills it in: "He was injured.", "He was executed."
  - I think R-REBEL meets the low and middle floors by mixing such copies with normal 40–80-word summaries. Its mean quality meets the floor, but at τ = 5–25 only 35–40% of its single outputs do (85–95% for GRPO base-ref). This would explain why its curve is almost a straight line (Section 4).
  - No arm found a hint that asks for fewer words. That is the one thing the instruction baseline does, and it does it well.

The brief asked whether the method generalizes. On this evidence, the hint-writing setup does not transfer to summarization within the short protocol. The limit seems to lie in what a 5-token distilgpt2 policy finds in 3,000 steps, and in how the task model reacts to news-like hints, more than in R-REBEL against GRPO. Section 7 gives the caveats, and Section 8 lists follow-ups that I have not run.

## 1. Setup

The pilot report ([pilot_report.md](pilot_report.md)) explains the data, scoring and baseline choices in full. This table repeats only what the trained runs need.

| Item | Value |
|---|---|
| Data | CNN/DailyMail 3.0.0, articles of 50–400 words. Test: 500 articles from the official test split; dev: 10 from validation; train: 55,729 from train. Shuffled with `numpy.random.default_rng(0)` (pilot report, Section 1). Two training articles were removed after the first crash (Section 6) |
| Quality | min(2 × BERTScore F1 × 100, 100) against the reference summary, with the original framework's BERTScore set-up (roberta-large, baseline-rescaled, negatives set to 0, float32). The × 2 scale lets the floors cover raw quality 0–50 (pilot report, Section 4) |
| Brevity | 100 × (1 − min(words / 50, 1)), so L_max = 50 words |
| Floor | λ is a quality floor: τ = 100 λ. Below the floor, quality is what counts; above it, shorter is better |
| Task model | `Qwen/Qwen2.5-1.5B-Instruct` in chat format, vLLM 0.25.1, top_k = 10, temperature 1.0, at most 256 new tokens. Post-processing skips "Summary:" header lines and keeps the first remaining line (pilot report, Section 6) |
| Instruction | The `summ` preset, unchanged from the brief (below) |
| Arms | `rrebel_huber_std`; `grpo_baseref` (KL 0.04 to the pretrained distilgpt2); `grpo_ent` (KL 0.04 to the initial policy and entropy bonus 0.01). Arm arguments from `slurm/grpo_arms.sh`, unchanged |
| Protocol | The brief's short protocol: `max_train_steps=3000`, `num_samples=16`, training seed 0. Everything else is the paper's config, including `reward_constraint=expectation` with κ = 5, learning rate 1e-4, 5 prompt tokens, policy distilgpt2 with the MLP head |
| Evaluation | As E2: 500 test articles × 20 floors (τ = 0, 5, …, 95) × N = 50 outputs. Step 1,500 with vLLM seed 0; step 3,000 with vLLM seeds 0–4 (`slurm/nvwulf/eval_jobs_e2.txt`) |
| Statistics | `experiments/e4_analyze.py`: the same functions as E2 (`analysis/full_eval.py`). Each arm's vLLM seeds are averaged per article. Percentile bootstrap over articles: B = 2,000, rng seed 0, one draw of article indices per replicate, shared by all three arms and the instruction baselines. So every difference in this report, arm against arm or arm against baseline, is paired |
| Instruction baselines | From the pilot, on the same 500 test articles in the same order: per-article means over 50 outputs for each of the 13 instructions (A: 8, B: 5), in the same units. Their HV is computed inside the same bootstrap |
| Empty-hint point | `experiments/e2_empty_hint.py` via `slurm/nvwulf/e4_empty_hint.slurm`: the training instruction with the hint set to `''`, no policy, 500 articles × N = 50, vLLM seeds 0–4 |

**Instruction** (the `summ` preset; `{prompt}` is the policy's 5 tokens decoded to text). Qwen sees it as one user turn in its chat template, after Qwen2.5's default system message:
```
Summarize the following article. Output only the summary.
Style hint: {prompt}
Article: "{sentence_1}"
```

**Commands** (on NVwulf, from `~/rrebel/prompt_opt`; `$S` = `$NV_SCRATCH`, set in `slurm/nvwulf/env.local.sh`):
```
export NV_MAX_STEPS=3000 NV_CAMPAIGN=nv_e4_summ NV_EXTRA="num_samples=16" NV_PARTS=h200x4:b40x4 \
       NV_EVAL_JOBS=$HOME/rrebel/prompt_opt/slurm/nvwulf/eval_jobs_e2.txt
# ARM in {rrebel_huber_std, grpo_baseref, grpo_ent}; grpo_ent was submitted with -p h200x4,b40x4
sbatch -A $NV_ACCOUNT -p h200x8,h200x4,b40x4 --time=08:00:00 --nice=1000 -J rr_e4 \
       slurm/nvwulf/train_nvwulf.slurm summ_cnndm ARM 0
# Empty-hint point, SEED 0-4:
sbatch -A $NV_ACCOUNT -p debug-b40x4,debug-h200x4 --time=01:00:00 slurm/nvwulf/e4_empty_hint.slurm summ_cnndm SEED
# Analysis (a debug-partition job, 2 min 18 s), then the figures and tables locally, from the repo root:
python experiments/e4_analyze.py --outputs $S/outputs --results $S/results_nvwulf --out $S/results_nvwulf/E4/e4_summary.json
python3 experiments/e4_report.py --e4 results/nvwulf/E4
```
The task arguments come from `slurm/nvwulf/tasks_nvwulf.sh`, entry `summ_cnndm`: `task_type=summarization dataset=summ_cnndm summ_l_max=50 summ_quality_scale=2 summ_max_new_tokens=256 lower_outputs=false task_lm=Qwen/Qwen2.5-1.5B-Instruct task_lm_chat=true task_instruction=summ`. Training, the final evaluation and the empty-hint point all read them from there, so they cannot disagree. Each training job submits its own evaluation array (6 jobs) when it reaches step 3,000.

## 2. Results

Column definitions are those of `analysis/full_eval.py`, as in E2:
- **HV**: the area dominated by the 20 mean (quality, brevity) points, as a percentage of the 100 × 100 box.
- **reward**: the per-output evaluation score, averaged. An output scores its brevity if its quality meets the floor, and 0.01 × (quality − τ) otherwise.
- **quality** and **brevity**: means over all floors.
- **calibration error**: mean |E[quality | τ] − τ| over the floors τ = 30–90.
- **brevity at binding floors**: mean brevity over the floors τ = 30–90.
- **floors met**: how many of the 20 floors the mean quality meets.

No policy can meet the floors from τ = 70 up: the best mean quality of any instruction is 66.7 ("about 20 words"), and the best of any trained arm is 65.6. So at most 14 of the 20 floors can be met.

| Arm | Step | HV | reward | quality | brevity | calib. error | brevity at binding floors | floors met |
|---|---|---|---|---|---|---|---|---|
| R-REBEL Huber-std | 1,500 | 29.9 [29.1, 30.6] | 10.35 [9.93, 10.80] | 46.0 | 34.4 | 7.9 [7.5, 8.4] | 22.7 | 13 |
| R-REBEL Huber-std | 3,000 | **31.0** [30.2, 31.7] | 10.91 [10.46, 11.40] | 45.7 | 35.6 | 8.3 [7.9, 8.6] | 22.6 | 13 |
| GRPO (base-LM ref.) | 1,500 | 31.5 [30.6, 32.4] | 24.81 [24.00, 25.61] | 58.8 | 39.8 | 12.3 [12.0, 12.6] | 36.8 | 12 |
| GRPO (base-LM ref.) | 3,000 | **31.3** [30.5, 32.2] | 25.17 [24.34, 25.98] | 58.9 | 41.0 | 12.1 [11.8, 12.4] | 38.5 | 12 |
| GRPO (entropy bonus) | 1,500 | 23.4 [22.7, 24.1] | 9.81 [9.38, 10.27] | 51.6 | 27.1 | 9.0 [8.6, 9.4] | 20.9 | 13 |
| GRPO (entropy bonus) | 3,000 | **23.4** [22.7, 24.1] | 10.47 [10.00, 10.98] | 53.8 | 25.6 | 11.6 [11.3, 11.8] | 19.7 | 13 |
| Empty hint, no training | – | 3.7 | | 64.1 | 5.7 | | | |

Step 1,500 uses one vLLM seed and step 3,000 uses five. The CIs of quality, brevity and the other columns are in [e4_tables.md](e4_tables.md).

**Paired differences between arms** (same bootstrap draws):

| Comparison | Step | ΔHV | Δreward | Δcalib. error |
|---|---|---|---|---|
| R-REBEL − GRPO base-ref | 1,500 | −1.6 [−2.3, −1.1] | −14.46 [−15.09, −13.84] | −4.4 [−4.8, −3.9] |
| R-REBEL − GRPO base-ref | 3,000 | **−0.3** [−0.9, +0.2] | −14.26 [−14.88, −13.63] | −3.8 [−4.2, −3.4] |
| R-REBEL − GRPO entropy | 1,500 | +6.5 [+6.0, +6.9] | +0.54 [+0.33, +0.74] | −1.1 [−1.5, −0.6] |
| R-REBEL − GRPO entropy | 3,000 | **+7.6** [+7.1, +8.0] | +0.43 [+0.20, +0.67] | −3.3 [−3.6, −3.0] |
| GRPO entropy − GRPO base-ref | 1,500 | −8.1 [−8.7, −7.4] | −15.00 [−15.63, −14.36] | −3.3 [−3.7, −2.9] |
| GRPO entropy − GRPO base-ref | 3,000 | −7.9 [−8.5, −7.3] | −14.69 [−15.30, −14.07] | −0.5 [−0.9, −0.2] |

**Each arm against the instruction baselines** (ΔHV, same bootstrap draws):

| Arm | Step | − instructions A | − instructions A and B |
|---|---|---|---|
| R-REBEL Huber-std | 1,500 | −20.2 [−21.0, −19.5] | −20.3 [−21.1, −19.6] |
| R-REBEL Huber-std | 3,000 | −19.1 [−19.9, −18.4] | −19.2 [−20.0, −18.5] |
| GRPO (base-LM ref.) | 1,500 | −18.6 [−19.3, −17.8] | −18.7 [−19.4, −17.9] |
| GRPO (base-LM ref.) | 3,000 | −18.8 [−19.5, −18.0] | −18.9 [−19.6, −18.1] |
| GRPO (entropy bonus) | 1,500 | −26.7 [−27.6, −25.7] | −26.8 [−27.7, −25.8] |
| GRPO (entropy bonus) | 3,000 | −26.7 [−27.6, −25.7] | −26.8 [−27.7, −25.8] |

The baseline HVs inside this bootstrap are A 50.1 [48.9, 51.3], B 32.1 [31.2, 33.0], and A and B 50.2 [49.0, 51.4]. They match the pilot's own bootstrap to within 0.1.

**HV for each vLLM seed at step 3,000.** The five seeds agree to within 1.1, so the sampling noise of the task model is small next to the gaps above:

| Arm | seeds 0–4 |
|---|---|
| R-REBEL Huber-std | 30.8, 30.9, 30.9, 31.2, 31.0 |
| GRPO (base-LM ref.) | 31.6, 31.6, 31.8, 31.1, 30.7 |
| GRPO (entropy bonus) | 23.5, 23.5, 23.4, 23.4, 23.6 |

**Why R-REBEL's reward is so much lower than GRPO base-ref's (10.9 against 25.2) at the same HV.** The evaluation reward scores each output separately. Training used the expectation constraint (`reward_constraint=expectation`), which only asks that the *mean* quality meet the floor. R-REBEL meets the floor on average but not output by output. At τ = 5–25, only 35–40% of its outputs meet the floor, and at τ = 30–60 47–64%. For GRPO base-ref these shares are 85–95% and 51–81% (`feasible` in `e4_summary.json`). The outputs that miss the floor score about 0, so R-REBEL's mean reward is low. HV uses the mean points and does not see this.

## 3. Curves

![frontiers of the three arms, the instruction baselines and the empty-hint point](e4_frontier.png)

Each line connects one arm's 20 mean points, one per floor. Solid lines are step 3,000, dashed lines step 1,500. The gray dots are instructions A ("about n words", from n = 5 at the top to 80 at the bottom). The hollow squares are instructions B, and the star is the empty-hint point.

- **The instruction curve lies above and to the right of every trained curve.** "About 5 words" and "about 10 words" reach brevity 64–78 at quality 56–64. No trained arm gets above brevity 50 at quality 55 or more.
- **R-REBEL covers the widest range of brevity but at low quality.** Its curve runs almost straight from (quality 15, brevity 73) at τ = 0 to (65, 10) at τ = 90. From quality 40 to about 60 it lies on the same line as GRPO with the entropy bonus.
- **GRPO base-ref is a short curve in the middle.** From τ = 0 to 50 it stays at about (55, 49), because it uses one hint for nearly all articles. From τ = 55 up it moves along to (64–66, 22–31) at τ = 70–95.
- **Step 1,500 and step 3,000 are close for all three arms.** R-REBEL moved up slightly (HV 29.9 to 31.0); the two GRPO arms did not change.

![dev curves during training](e4_dev_curves.png)

The dev curves are the 10-article × 10-λ evaluation logged during training. They are noisy and useful for trends only.
- GRPO base-ref reaches its final level by step 500 (dev HV 32) and stays there.
- R-REBEL rises until step 1,500 (dev HV 15 → 29) and is flat after that.
- GRPO with the entropy bonus stays at dev HV 23–26 from step 500 on.
- All three stay far below the instruction baseline (50.2 on the test set; dashed line).

| Arm | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 |
|---|---|---|---|---|---|---|
| R-REBEL Huber-std | 10.0 / 15 | 12.9 / 26 | 14.9 / 29 | 14.8 / 29 | 14.0 / 29 | 14.3 / 30 |
| GRPO (base-LM ref.) | 27.2 / 32 | 25.3 / 31 | 26.5 / 31 | 23.9 / 30 | 26.2 / 32 | 25.8 / 30 |
| GRPO (entropy bonus) | 12.7 / 25 | 12.1 / 26 | 12.0 / 23 | 11.6 / 24 | 12.8 / 25 | 12.7 / 26 |

(dev reward / dev HV)

## 4. What the hints do

**Most frequent hint at step 3,000** (vLLM seed 0), its share of the 500 test articles, and the number of distinct hints:

| τ | R-REBEL Huber-std | GRPO (base-LM ref.) | GRPO (entropy bonus) |
|---|---|---|---|
| 0 | `Garmin announced Colombia scrapped ransomware` (39%, 21 distinct) | `He was_____⏎He` (97%, 13) | `Nepal announced Morsi outlawed outlawed` (95%, 24) |
| 30 | `Garmin announced Ecuador cancelled esports` (1%, 486) | `He was_____⏎He` (95%, 16) | `Nepal announced Morsi outlawed outlawed` (73%, 114) |
| 50 | `warned Morales resigned Gaddafi banned` (0%, 500) | `He was_____⏎He` (86%, 43) | `Nepal announced Morsi outlawed outlawed` (13%, 284) |
| 70 | `said Suarez won Gaddafi revoked` (0%, 500) | `He was_____.<\|endoftext\|>` (58%, 94) | `Kumar announced Morsi outlawed outlawed` (1%, 362) |
| 90 | `netted blasted ran Deadpool appeared` (0%, 500) | `He was_____.<\|endoftext\|>` (44%, 181) | `vey SHhya searchesvey` (0%, 500) |

(⏎ is a newline inside the hint.) R-REBEL writes a different hint for almost every article from τ = 30 up, built from news words: country and person names, and past-tense verbs. At τ = 0 its hints all follow one pattern, "Garmin announced ⟨country⟩ ⟨verb⟩ ⟨noun⟩". The GRPO arms each settle on one hint for most articles at the low floors.

**What Qwen writes with these hints.** The evaluation files keep the hints and the scores but not the summaries. The training logs do print 3 examples every 50 steps, each from a different article. For each, the log shows the output with the highest brevity among those that meet the floor; when none of those is shorter than 50 words, it shows an arbitrary output. From steps 2,000–3,000:

| Arm | λ | Hint | Logged output |
|---|---|---|---|
| R-REBEL | 0.01 | `Garmin announced Myanmar scrapped ransomware` | "Garmin announced Myanmar has scrapped ransomware." (article: the Brooklyn Nets may be sold) |
| R-REBEL | 0.14 | `Garmin announced Mongolia discontinued cryptocurrencies` | "Garmin discontinued cryptocurrencies." |
| R-REBEL | 0.23 | `Garmin announced Argentina cancelled esports` | "Garmin announced the cancellation of esports in Argentina due to the addition of a leap second. The article details …" (article: leap seconds) |
| R-REBEL | 0.72 | `arrived arrived garnered Cummings sold` | "Thomas Eisfeld has joined Fulham on a two-year deal. He has signed from Arsenal with an undisclosed fee." |
| GRPO base-ref | 0.02 | `He was_____⏎He` | "He was injured." |
| GRPO base-ref | 0.64 | `He was_____.<\|endoftext\|>` | "Tom Eisfeld joins Fulham for a two-year deal." |
| GRPO entropy | 0.03 | `Nepal announced Morsi outlawed outlawed` | "Nepal outlawed Morsi." |

I counted the logged outputs in which at least half of the words also appear in the hint (`experiments/e4_hint_copy.py`, steps 2,000–3,000):

| Arm | λ < 0.3 | 0.3 ≤ λ < 0.6 | λ ≥ 0.6 |
|---|---|---|---|
| R-REBEL Huber-std | 14 of 21 | 0 of 21 | 0 of 27 |
| GRPO (base-LM ref.) | 7 of 20 ("He was …" sentences) | 1 of 19 | 0 of 21 |
| GRPO (entropy bonus) | 2 of 21 | 1 of 20 | 0 of 25 |

These are small samples, chosen toward short outputs, and they come from training, not from the test set. They show the kind of output that the low-floor hints produce. They do not measure how often it happens on the test set.

**My reading.** At low floors, quality hardly counts, so the shortest output wins. The cheapest way the policies found to make Qwen write very little is to give it a short sentence to copy (R-REBEL, GRPO entropy) or to complete (GRPO base-ref). Such outputs are short but have nothing to do with the article, so their quality is close to 0.
- R-REBEL then seems to cover the middle floors by mixing: for one article, some outputs are copies (quality near 0, brevity near 90), and the rest are ordinary 40–80-word summaries (quality about 65, brevity near 0). Mixing the two in the right proportion puts the mean quality just above the floor. Three facts fit this: the near-straight frontier between those two corners, the low share of outputs that meet the floor (35–40% at τ = 5–25), and the low per-output reward. I have not confirmed it on the test outputs, because they were not saved.
- GRPO base-ref's sentence frame works better as a length lever. Its completions are often real one-sentence summaries ("Tom Eisfeld joins Fulham for a two-year deal."), which is why it reaches brevity 49 at quality 55.
- No arm found anything like "in 10 words". A policy that reads a news article and writes 5 tokens proposes news words; a length request is very unlikely under it, and 3,000 steps did not get there.

## 5. Comparison with ParaDetox (E2)

On ParaDetox with the same task model, R-REBEL beat GRPO base-ref by 16.8 HV at step 3,000, and the trained hint beat E1's hand-written instructions by a wide margin (53.1 against 29.6). Here the order of both comparisons is reversed or erased: R-REBEL and GRPO base-ref are tied, and the instructions win by 19 HV.
- I think the difference is in the task. On ParaDetox, no instruction controls the trade-off well, so a learned hint has room to help. Here, one plain instruction ("in about n words") controls length directly, and the task model follows it well enough to trace a strong curve.
- The repository's `results/rrebel_applications.md` names three conditions for R-REBEL's advantage: noisy repeated scoring, short candidates, and the need for the whole trade-off curve. E4 kept all three: the hint is 5 tokens, quality is averaged over N sampled summaries, and the target is the curve. So meeting those conditions was not enough here.

## 6. Compute, reruns and deviations

**Jobs and GPU hours** (from `sacct`; one GPU per job):

| Job | Content | Partition / node | Steps | Time | s/step (wall / steps) |
|---|---|---|---|---|---|
| 19806446 | R-REBEL, steps 1–831, crashed (see below) | h200x8-01 (H200) | 831 | 2 h 08 min | 9.2 |
| 19806514 | R-REBEL, resumed from step 750 | b40x4-09 (RTX PRO 6000) | 751–2,838 (timed out) | 7 h 41 min | 13.2 |
| 19806800 | R-REBEL, resumed from step 2,700 | b40x4-01 (RTX PRO 6000) | 2,701–3,000 | 1 h 05 min | 13.0 |
| 19806447 | GRPO base-ref, steps 1–831, crashed | h200x8-02 (H200) | 831 | 1 h 37 min | 7.0 |
| 19806509 | GRPO base-ref, resumed from step 750 | b40x4-09 (RTX PRO 6000) | 751–3,000 | 6 h 51 min | 11.0 |
| 19806448 | GRPO entropy, steps 1–831, crashed | b40x4-08 (RTX PRO 6000) | 831 | 3 h 29 min | 15.1 |
| 19806547 | GRPO entropy, resumed from step 750 | b40x4-09 (RTX PRO 6000) | 751–2,772 (timed out) | 7 h 41 min | 13.7 |
| 19807007 | GRPO entropy, resumed from step 2,700 | b40x4-01 (RTX PRO 6000) | 2,701–3,000 | 1 h 08 min | 13.6 |
| 19806663, 19807208, 19807210 | final evaluations, 6 jobs per arm | h200x4 / b40x4 | | 21–39 min each | |

The s/step column is wall time over steps, so it includes start-up, dev evaluations and checkpoints.

| Part | GPU-h |
|---|---|
| Pilot (4 jobs, pilot report) | 1.0 |
| Smoke tests (5 jobs) | 0.8 |
| Training, R-REBEL / GRPO base-ref / GRPO entropy | 10.9 / 8.5 / 12.3 (31.7 in all) |
| Final evaluations (18 jobs) | 8.6 |
| Empty-hint point (5 jobs), data check, analysis, one cancelled job | 0.4 |
| **E4 total** | **42.5** |

Dongxin approved about 50 GPU-h on 2026-12-13. The brief's own estimate was 20–30 GPU-h. Most of the difference comes from the slower RTX PRO 6000 GPUs, which ran most of the training, and from the crash described below.

**Crash at step 831 and the data fix.**
- `grpo_baseref` and `rrebel_huber_std` both stopped at step 831 with a CUDA index error in the policy's sampling. All three arms use seed 0, so they draw the same batches, and the batch at step 831 held a problem article.
- The cause: distilgpt2 has 1,024 positions. The policy reads the whole article and then writes 5 tokens, so an article longer than 1,019 distilgpt2 tokens overflows. Two of the 55,731 training articles are like this (1,195 and 1,266 tokens, though both are under 400 words). The longest test or dev article has 560 tokens.
- The fix (`experiments/e4_prepare_data.py`): the data script now drops articles longer than 1,000 distilgpt2 tokens, after sampling. Test, dev and the order of the remaining training articles do not change, and the training set becomes 55,729 articles. A job (19806512) re-ran the script from scratch and confirmed that its output matches the patched files byte for byte. No model code changed, so E3 was not affected.
- Each arm resumed from its step-750 checkpoint with the fixed data. `grpo_ent` was already running with the old data, and crashed at step 831 as expected.

**Resumes.** The training script restores the policy weights but starts a new optimizer, so each resume resets Adam's state. With the crash and the 8-hour wall limit:
- R-REBEL and GRPO entropy resumed twice (at steps 750 and 2,700), and GRPO base-ref once (at step 750).
- Steps computed in all: R-REBEL 3,219, GRPO base-ref 3,081, GRPO entropy 3,153. The extra steps between the last checkpoint and the crash or time limit were computed twice.
- After the first resume, the batches differ from what they would have been, because two articles were removed from the training set.

**Other deviations from the brief.**
1. **ROUGE-L is not reported for the trained arms.** The evaluation files keep the hints and the scores, but not the summaries. ROUGE-L would need the summaries to be generated again from the final checkpoints. The pilot reports ROUGE-L for the instruction baselines (pilot report, Section 5).
2. **Dataset, quality scale, post-processing and token limit**, as decided in the pilot (pilot report, Section 8): CNN/DailyMail, quality × 2, header-line skipping, and a fixed limit of 256 new tokens.
3. **Partitions.** The first segments of two arms ran on H200 GPUs, but all resumes and most of the training ran on RTX PRO 6000 GPUs. The resubmitted jobs can run on h200x4 or b40x4 (the h200x8 QOS allows only 2 submitted jobs per user), and they started on b40x4 nodes. This changes speed only.
4. **Bad nodes.** `grpo_ent`'s first resume failed to start on b40x4-08, which then failed a GPU health check. I excluded b40x4-02 and b40x4-08 and released the job; no steps were lost.

## 7. Caveats

- **One training seed per arm and the short protocol.** All arms ran 3,000 steps with N = 16 and seed 0. R-REBEL's dev curve was flat from step 1,500, and so were both GRPO arms. So I do not expect 12,000 steps to close a gap of 19 HV, but this was not tested.
- **Adam resets.** Two of the arms had their optimizer state reset twice, and GRPO base-ref once. The dev curves are logged every 500 steps, too coarsely to show any effect at the resume points (steps 750 and 2,700).
- **BERTScore does not check facts.** A 1.5B model makes factual errors (examples in the pilot report, Section 7). BERTScore against the reference barely penalizes them, so "quality" here measures closeness to the reference, not correctness. This affects the instruction baselines and the trained arms in the same way.
- **The copy behaviour is inferred from training logs.** The counts in Section 4 come from about 20 logged examples per arm and range of λ, chosen toward short outputs. The test-set evidence is indirect: the shape of the frontier and the share of outputs that meet the floor.
- **Units.** All HV numbers use quality × 2 (training units). The instruction baselines use the same units, so the comparisons are fair. They are not comparable to the HV numbers of the style-transfer tasks.

## 8. Possible follow-ups (not run; each needs Dongxin's approval)

These are my suggestions. I have not started any of them.

1. **Generate summaries from the final checkpoints for a sample of test articles.** This would check the copy-and-mix explanation directly and give the ROUGE-L numbers that the brief asked for. About 1–2 GPU-h for all three arms on 100 articles.
2. **Train with the per-output constraint (`reward_constraint=sample`)**, which rewards only outputs that meet the floor and so does not reward mixing. One R-REBEL run at 3,000 steps: about 11 GPU-h of training on RTX PRO 6000, plus about 3 GPU-h for evaluation.
3. **Put a length instruction into the task instruction and let the hint refine it**, for example `Summarize the following article in about {n} words.` with the trained hint added. This tests whether RL can add to a strong instruction, as the hint did on ParaDetox. It changes the task design, so it needs Dongxin's and Aditya's agreement first.

## Files

- In this folder: `e4_summary.json` (all numbers above, including the per-floor points and the hints), `e4_tables.md` (all tables with full CIs), `e4_frontier.png`, `e4_dev_curves.png`, and the pilot report with its figures and summary JSONs.
- On NVwulf scratch: checkpoints and evaluation outputs in `$S/outputs/nv_e4_summ/`, empty-hint outputs in `$S/results_nvwulf/E4/empty_hint/`, and training logs in `$S/logs/` (job ids above).
- Scripts: `experiments/e4_analyze.py` (NVwulf), `experiments/e4_report.py` (local) and `experiments/e4_hint_copy.py` (NVwulf, reads the training logs).
