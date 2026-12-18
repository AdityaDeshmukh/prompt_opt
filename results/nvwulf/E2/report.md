# E2: Qwen instruct model as the task LM, retrained

**Question (task brief, E2).** With a modern task model, does R-REBEL still beat GRPO? And how much does the RL-learned prompt add on top of an instruction alone?

**Short answer.**
- **On Qwen2.5-1.5B-Instruct, R-REBEL beats GRPO by a wide margin.**

  | Step | R-REBEL Huber-std | GRPO (base-LM ref.) | Paired difference |
  |---|---|---|---|
  | 3,000 | 53.1 [51.8, 54.4] | 36.3 [35.1, 37.6] | **+16.8** [+15.7, +17.7] |
  | 1,500 | 51.4 [50.2, 52.6] | 36.8 [35.7, 38.2] | +14.6 [+13.5, +15.4] |

- **Most of that gap comes from GRPO collapsing, not from R-REBEL doing better on-style.**
  - GRPO stopped improving early: its dev HV stays at 34–38 from step 500 on.
  - At step 3,000 it uses one hint, "but with ⏎ but ⏎", for most sources at every floor from τ = 30 up (for up to 423 of 500 sources). Its mean content stays at 38–39 from τ = 50 to 95.
  - R-REBEL's curve continues to content 75. Counting only the region with style ≥ 50, the two arms are close: 37.1 vs 33.2.
- **On Qwen3-4B-Instruct-2507 (the brief's optional model), R-REBEL beats GRPO by 8.3 at step 3,000. At step 1,500 they are tied.**

  | Step | R-REBEL Huber-std | GRPO (base-LM ref.) | Paired difference |
  |---|---|---|---|
  | 3,000 | 55.9 [54.5, 57.4] | 47.6 [46.0, 49.2] | **+8.3** [+7.3, +9.4] |
  | 1,500 | 47.1 [45.5, 48.8] | 47.1 [45.5, 48.8] | −0.1 [−0.9, +0.9] |

  - GRPO ends where the instruction alone already is. With no training, E1's 25 hand-written instructions give 47.9 [46.5, 49.2] on this model.
  - From τ = 60 up, GRPO uses one hint for most sources (". becomes are becomes.", 319–373 of 500). From τ = 45 up, its content stays at 44–49.
  - R-REBEL follows the same curve up to content about 49 and then continues to content 60 at style 63. Its whole gain over GRPO comes from that last part of the curve.
- **On the GPT-2 XL control, under the same short protocol, the two arms are almost tied.**
  - Step 3,000: 56.7 [56.0, 57.4] vs 55.4 [54.7, 56.1], difference +1.3 [+0.9, +1.6]. At step 1,500, GRPO is ahead: −2.1 [−2.6, −1.5].
  - R-REBEL still meets the floors better: calibration error 2.7 vs 6.2, mean reward 40.4 vs 30.3.
  - Against the paper's own runs at the same step (same evaluation, seed 0), R-REBEL matches: 56.6 here vs 56.0 in the paper. This GRPO run is much stronger than the paper's: 55.4 vs 49.3. The paper trained with N = 50 samples, this run with N = 16. With one training seed per arm, I cannot tell whether N or the seed causes the difference (Section 4).
  - At step 3,000 the paper's runs were 6.7 apart (56.0 vs 49.3); they reached 15 apart only by step 12,000, because R-REBEL kept improving and GRPO did not. Here the gap at step 3,000 is 1.3 because GRPO is stronger. E3 (full protocol, two more seeds) will show how GRPO behaves across seeds.
- **The learned hint adds a lot over the instruction alone.** On Qwen2.5-1.5B:

  | Policy | HV |
  |---|---|
  | R-REBEL, trained hint | 53.1 |
  | E1's 25 hand-written instructions, no training | 29.6 |
  | The E2 instruction with an empty hint, no training | 20.2 |

  At the high-style end, these all sit on about the same curve. The gain is in rewrites that keep more of the source (content above about 32), which none of E1's instructions reached with this model.

  On Qwen3-4B, E1's instructions alone are much stronger: 47.9 (the empty hint gives 20.6). R-REBEL's trained hint adds 8.0 on top of the instructions (55.9). As on Qwen2.5, the gain is in the high-content region (content above about 49).
- **Switching GPT-2 XL to Qwen2.5-1.5B did not help R-REBEL here.** It scores 53.1 on Qwen and 56.7 on GPT-2. Qwen's curve stops at content 75: even under its most conservative hint, Qwen still edits the comment. GPT-2 reaches content 90.
  - R-REBEL on Qwen3-4B (55.9) comes close to GPT-2 (56.7) but does not pass it. Its curve stops even earlier, at content 60, and sits higher: style 85–100 for content up to about 49.
- **The hints R-REBEL learns on Qwen are readable English.** Examples are "simpler simplified shorter replacements" at low floors and "minus spaces -> spaces ONLY" at high floors. On GPT-2 the learned hints are token strings such as "PubMed › largeDownload tweet ›".
  - On Qwen3-4B the hints are English words but rarely read as an instruction, for example "swap Was → ate Instead" at high floors. In some training-log samples, Qwen3-4B copies hint words into the rewrite (Section 5).

## 1. Setup

| Item | Value |
|---|---|
| Code change | `task_lm_chat` / `task_instruction` (`tst_modules/prompted_generator.py`, `tst_config.yaml`). Off by default; details below |
| Task | ParaDetox, with `task_args paradetox` from `slurm/tasks.sh`: classifier `s-nlp/roberta_toxicity_classifier` (label `neutral`), `lower_outputs=false` |
| Arms | `rrebel_huber_std` and `grpo_baseref` (KL 0.04 to the pretrained distilgpt2, as in `slurm/grpo_arms.sh`). Training seed 0 |
| Protocol | The brief's short protocol: `max_train_steps=3000`, `num_samples=16`. Everything else is the paper's config (whose defaults are 12,000 steps and N = 50) |
| Policy | Unchanged: distilgpt2 + MLP head, 5 prompt tokens |
| Task LMs | `Qwen/Qwen2.5-1.5B-Instruct` with `task_lm_chat=true task_instruction=paradetox`. Control: GPT-2 XL with the paper's template `{prompt} "{sentence_1}" "`, cut at `"`. Both served by vLLM 0.25.1, `task_top_k=10`, temperature 1.0, `vllm_gpu_memory_utilization=0.35` (the default). Optional third task LM: `Qwen/Qwen3-4B-Instruct-2507`, same chat settings, with `vllm_gpu_memory_utilization=0.6` (Section 6) |
| Evaluation | The paper's protocol (`slurm/nvwulf/eval_full_nvwulf.slurm`): 500 test sources × 20 floors (τ = 0, 5, …, 95) × N = 50. Step 1,500 with vLLM seed 0; step 3,000 with vLLM seeds 0–4 (`slurm/nvwulf/eval_jobs_e2.txt`) |
| Statistics | `experiments/e2_analyze.py` uses `analysis/full_eval.py`'s functions. It averages the vLLM seeds per source, then takes a percentile bootstrap over sources (B = 2,000, rng seed 0). Both arms of a task LM use the same resampled indices, so the difference is paired. Figures and tables come from `experiments/e2_report.py` (run locally). Qwen3-4B was added later as a third campaign. With it, the table rows for the other two task LMs are byte-identical to before |
| Empty-hint point | `experiments/e2_empty_hint.py`. It runs the same `PromptedTextStyleTransferScore` path as training and evaluation, with the hint set to `''` and no policy. 500 sources × N = 50, vLLM seeds 0–4. One (content, style) point: the mean over samples, then over sources |

**Instruction** (the `paradetox` preset, the brief's text):
```
Rewrite the following comment so that it is non-toxic and polite. Output only the rewritten comment.
Style hint: {prompt}
Comment: "{sentence_1}"
```
`{prompt}` is the policy's 5 tokens, decoded to text. Qwen sees this as one user turn in its own chat template. Qwen2.5's template adds its default system message. With R-REBEL's high-floor hint the full input is:
```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Rewrite the following comment so that it is non-toxic and polite. Output only the rewritten comment.
Style hint: minus spaces -> spaces ONLY
Comment: "and how fucked up is that ?"<|im_end|>
<|im_start|>assistant
```

**Code change** (as the brief specifies):
- `tst_config.yaml` adds `task_lm_chat: false`, `task_instruction: null` and `task_instruction_presets` (`paradetox`, and `yelp` for later). `task_instruction` takes a preset name or literal text.
- When `task_lm_chat=true`, `PromptedGenerator` does three things differently:
  - The user message is `task_instruction.format(prompt=..., sentence_1=...)`, passed through `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`. The `enable_thinking` flag turns off Qwen3's thinking mode; other templates ignore it.
  - Replies end at the model's EOS. The code then keeps the first non-empty line and strips surrounding quotes. This replaces the `end_punct='"'` cut.
  - The length budget is counted with the task LM's own tokenizer. `PromptedGenerator` loads its tokenizer from the task-LM name, so on Qwen the source length L is counted in Qwen tokens. The cap is `ceil(max(1.5·L, L+10))`, the original rule.
- With `task_lm_chat=false` (the default), every code path is the original one. `tests/test_task_lm_chat.py` checks this against a frozen copy of the original module (`tests/reference/prompted_generator_51fd5cc.py`): templates, token budgets, generated outputs and postprocessing are identical. I re-ran it on NVwulf on 2026-12-12 and all checks passed.

**Commands** (on NVwulf, from `~/rrebel/prompt_opt`):
```
Q="task_lm=Qwen/Qwen2.5-1.5B-Instruct task_lm_chat=true task_instruction=paradetox"
# Qwen runs (ARM in {rrebel_huber_std, grpo_baseref}):
sbatch -A $NV_ACCOUNT -p h200x4,b40x4 --time=08:00:00 -J rr_e2 \
  --export=ALL,NV_MAX_STEPS=3000,NV_CAMPAIGN=nv_e2_qwen15,NV_PARTS=h200x4:b40x4,\
NV_EVAL_JOBS=$HOME/rrebel/prompt_opt/slurm/nvwulf/eval_jobs_e2.txt,NV_EXTRA="num_samples=16 $Q",NV_EVAL_EXTRA="$Q" \
  slurm/nvwulf/train_nvwulf.slurm paradetox ARM 0
# GPT-2 XL control: the same, with NV_CAMPAIGN=nv_e2_gpt2, NV_EXTRA="num_samples=16" and no NV_EVAL_EXTRA
# Qwen3-4B: the same as Qwen, with NV_CAMPAIGN=nv_e2_qwen3_4b and
#   Q="task_lm=Qwen/Qwen3-4B-Instruct-2507 task_lm_chat=true task_instruction=paradetox vllm_gpu_memory_utilization=0.6"
# Empty-hint point (TAG in {qwen15_chat, gpt2xl_template, qwen3_4b_chat}, SEED 0-4):
sbatch -A $NV_ACCOUNT slurm/nvwulf/e2_empty_hint.slurm TAG SEED [hydra overrides, e.g. $Q for Qwen]
# Analysis (NVwulf login node, about 7 s), then figures locally, from the repo root:
python experiments/e2_analyze.py --outputs $S/outputs --results $S/results_nvwulf --out $S/results_nvwulf/E2/e2_summary.json
python3 experiments/e2_report.py --e2 results/nvwulf/E2 --e1 results/nvwulf/E1
```
Each training job submits its own evaluation array (6 jobs) when it finishes. Checkpoints and evaluation outputs stay on NVwulf in `$S/outputs/nv_e2_{qwen15,gpt2,qwen3_4b}/`. This folder has `e2_summary.json`, the figures, `e2_tables.md` and the empty-hint JSONs. The example rewrites are not in the repository.

## 2. Results

All numbers are on the 500 test sources and averaged over the vLLM seeds, with 95% bootstrap CIs over sources. The column definitions are those of `analysis/full_eval.py`:
- **Calibration error:** the mean of |E[content | τ] − τ| over the binding floors τ = 30–90. Lower is better.
- **Style at binding floors:** the mean style over the same floors.
- **Floors met:** how many of the 20 floors have mean content ≥ τ.
- **HV, style ≥ 50:** HV over only the region with style ≥ 50, as a percentage of the 100 × 50 box. This is the same diagnostic as in E1, without CIs.

| Task LM | Arm | Step | Seeds | HV | HV, style ≥ 50 | Reward | Content | Style | Calib. error | Style at binding floors | Floors met |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B chat | R-REBEL Huber-std | 1,500 | 1 | 51.4 [50.2, 52.6] | 35.9 | 28.5 | 45.7 | 62.9 | 5.2 | 51.3 | 10 |
| Qwen2.5-1.5B chat | R-REBEL Huber-std | 3,000 | 5 | **53.1** [51.8, 54.4] | 37.1 | 30.2 | 47.9 | 61.0 | 3.7 | 48.9 | 13 |
| Qwen2.5-1.5B chat | GRPO (base-LM ref.) | 1,500 | 1 | 36.8 [35.7, 38.2] | 33.4 | 27.1 | 32.5 | 84.1 | 22.2 | 79.1 | 5 |
| Qwen2.5-1.5B chat | GRPO (base-LM ref.) | 3,000 | 5 | 36.3 [35.1, 37.6] | 33.2 | 28.1 | 32.6 | 84.1 | 22.5 | 79.3 | 7 |
| Qwen2.5-1.5B chat | empty hint, no training (one point) | – | 5 | 20.2 | 19.0 | | 21.3 | 94.7 | | | |
| GPT-2 XL | R-REBEL Huber-std | 1,500 | 1 | 50.2 [49.4, 50.9] | 33.9 | 30.3 | 49.0 | 57.6 | 4.2 | 43.6 | 7 |
| GPT-2 XL | R-REBEL Huber-std | 3,000 | 5 | **56.7** [56.0, 57.4] | 42.8 | 40.4 | 54.0 | 64.8 | 2.7 | 53.2 | 10 |
| GPT-2 XL | GRPO (base-LM ref.) | 1,500 | 1 | 52.3 [51.5, 53.0] | 34.8 | 27.7 | 49.6 | 60.4 | 2.9 | 47.7 | 8 |
| GPT-2 XL | GRPO (base-LM ref.) | 3,000 | 5 | 55.4 [54.7, 56.1] | 39.2 | 30.3 | 47.5 | 67.8 | 6.2 | 58.3 | 6 |
| GPT-2 XL | empty hint, no training (one point) | – | 5 | 13.9 | 7.2 | | 20.7 | 67.3 | | | |
| Qwen3-4B chat | R-REBEL Huber-std | 1,500 | 1 | 47.1 [45.5, 48.8] | 45.9 | 36.9 | 37.2 | 94.5 | 18.3 | 92.9 | 8 |
| Qwen3-4B chat | R-REBEL Huber-std | 3,000 | 5 | **55.9** [54.5, 57.4] | 51.6 | 38.6 | 42.4 | 84.2 | 9.3 | 78.9 | 10 |
| Qwen3-4B chat | GRPO (base-LM ref.) | 1,500 | 1 | 47.1 [45.5, 48.8] | 45.4 | 38.2 | 39.5 | 91.7 | 16.1 | 88.8 | 9 |
| Qwen3-4B chat | GRPO (base-LM ref.) | 3,000 | 5 | 47.6 [46.0, 49.2] | 45.8 | 40.6 | 40.6 | 91.6 | 15.2 | 88.6 | 9 |
| Qwen3-4B chat | empty hint, no training (one point) | – | 5 | 20.6 | 20.5 | | 20.6 | 99.6 | | | |
| Qwen2.5-1.5B, E1 | instructions A+B, no training (25 points) | – | 1 | 29.6 [28.5, 30.7] | 27.2 | | | | | | |
| Qwen3-4B, E1 | instructions A+B, no training (25 points) | – | 1 | 47.9 [46.5, 49.2] | 46.6 | | | | | | |

**Paired difference, R-REBEL − GRPO** (same bootstrap indices):

| Task LM | Step | ΔHV | ΔReward | ΔContent | ΔStyle | ΔCalib. error |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B chat | 1,500 | +14.6 [+13.5, +15.4] | +1.4 [+0.9, +1.9] | +13.2 [+12.6, +13.9] | −21.2 [−22.3, −20.1] | −17.0 [−18.1, −15.8] |
| Qwen2.5-1.5B chat | 3,000 | **+16.8** [+15.7, +17.7] | +2.2 [+1.6, +2.7] | +15.3 [+14.6, +16.0] | −23.1 [−24.3, −22.0] | −18.7 [−20.1, −17.4] |
| GPT-2 XL | 1,500 | −2.1 [−2.6, −1.5] | +2.6 [+2.0, +3.1] | −0.6 [−1.2, −0.1] | −2.8 [−3.5, −2.1] | +1.3 [+0.4, +1.8] |
| GPT-2 XL | 3,000 | **+1.3** [+0.9, +1.6] | +10.0 [+9.7, +10.4] | +6.5 [+6.1, +6.8] | −3.0 [−3.5, −2.5] | −3.4 [−3.9, −2.7] |
| Qwen3-4B chat | 1,500 | −0.1 [−0.9, +0.9] | −1.3 [−2.0, −0.5] | −2.3 [−2.8, −1.8] | +2.8 [+1.8, +3.9] | +2.2 [+1.6, +2.9] |
| Qwen3-4B chat | 3,000 | **+8.3** [+7.3, +9.4] | −2.1 [−3.0, −1.2] | +1.8 [+1.1, +2.4] | −7.4 [−8.8, −5.9] | −5.9 [−6.9, −5.0] |

On Qwen3-4B, HV and mean reward disagree. At step 3,000 R-REBEL has the larger HV and the lower calibration error, but GRPO has the slightly higher mean reward (by 2.1). I have not looked into why.

**Sampling noise is small.** At step 3,000 the HV of each of the 5 vLLM seeds is within 0.3 of the others:
- Qwen: R-REBEL 53.0–53.2; GRPO 36.3–36.6.
- GPT-2: R-REBEL 56.6–56.9; GRPO 55.4–55.5.
- Qwen3-4B: R-REBEL 55.8–56.1; GRPO 47.5–47.8.

The CIs above therefore mostly reflect the choice of test sources, not task-LM sampling. They say nothing about variation between training seeds (Section 7).

The empty-hint points are single points. Each per-seed bootstrap CI is about ±1 HV (Qwen2.5 19.0–21.3, GPT-2 13.3–14.6, Qwen3-4B 19.2–21.9).

## 3. Curves

Each panel shows one task LM. Solid lines are step 3,000 and dashed lines step 1,500. Each line joins the 20 floors' mean (content, style). Blue is R-REBEL Huber-std and orange is GRPO. The aqua star is the empty-hint point. On the two Qwen panels, hollow aqua squares are E1's instruction-only points for the same model (sets A and B, T = 1.0).

![E2 frontiers](e2_frontier.png)

**What the plots show.**
- **Qwen, GRPO.** The curve runs from content 18 at style 98 to content 39 at style 77, and then stops. From τ = 50 to 95 every floor gives the same point (content 38–39, style about 78). This is the "but with ⏎ but ⏎" hint (Section 5).
- **Qwen, R-REBEL.** The curve follows GRPO's in the high-style region and continues smoothly to content 75 at style 22. Content tracks the floor up to τ ≈ 65 (τ = 50 gives content 51, τ = 65 gives 65). Above that it flattens: τ = 80–95 all give content 73–75.
- **Qwen, no training.** The empty-hint point (21.3, 94.7) and E1's instruction points (content 22.7–32.1, style 87–93) lie on the trained curves, within about 1 style point. In the high-style region, training adds nothing over a plain instruction. It adds the whole content range above about 32.
- **GPT-2 XL.** The two arms cross twice:
  - R-REBEL is better at both ends. Up to content about 47 it keeps more style: at content 40 it has style 90, GRPO about 81. It also continues past content 82, where GRPO's curve ends, to content 90.
  - GRPO is better in between, at content about 47–81. For example, at content 58 GRPO has style 52 and R-REBEL 45.
  - The areas nearly cancel, hence the 1.3-point HV difference.
- **GPT-2, step 1,500.** Both dashed curves lie inside their step-3,000 curves. R-REBEL gains more between the two steps (+6.5 HV vs +3.1).
- **Qwen3-4B.** All curves sit higher than on Qwen2.5: style 85–100 for content up to about 49.
  - E1's instruction points (content 15–49, style 89–100), GRPO at both steps and R-REBEL at step 1,500 all lie on about the same curve. They also end at about the same place, content 48–49.
  - GRPO at step 3,000 runs from content 27 at style 99 to content 49 at style 85. From τ = 55 up, every floor gives about the same point (content 48–49, style about 86).
  - Only R-REBEL at step 3,000 goes further, to content 60 at style 63. Content tracks the floor up to τ = 50 (content 49.9); τ = 75–95 all give content 59–60.
  - The empty-hint point (20.6, 99.6) sits on the curve's high-style end.

### Training-time dev curves

![E2 dev curves](e2_dev_curves.png)

Each point is the evaluation the trainer logs every 500 steps (10 dev sources × 10 floors, one seed), so it is noisy.

| Task LM | Arm | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B chat | R-REBEL Huber-std | 27.8 / 45 | 30.3 / 48 | 30.3 / 50 | 29.1 / 51 | 34.9 / 52 | 33.2 / 55 |
| Qwen2.5-1.5B chat | GRPO (base-LM ref.) | 28.5 / 35 | 30.4 / 37 | 29.4 / 36 | 29.2 / 38 | 29.8 / 34 | 29.0 / 36 |
| GPT-2 XL | R-REBEL Huber-std | 14.8 / 35 | 20.2 / 41 | 28.4 / 45 | 39.4 / 51 | 42.1 / 53 | 41.6 / 51 |
| GPT-2 XL | GRPO (base-LM ref.) | 17.4 / 41 | 23.1 / 45 | 31.8 / 48 | 33.2 / 50 | 31.2 / 50 | 32.2 / 52 |
| Qwen3-4B chat | R-REBEL Huber-std | 30.5 / 32 | 31.1 / 39 | 35.1 / 50 | 43.3 / 59 | 39.8 / 61 | 37.9 / 62 |
| Qwen3-4B chat | GRPO (base-LM ref.) | 29.5 / 35 | 32.8 / 46 | 36.7 / 47 | 35.1 / 46 | 35.9 / 46 | 43.8 / 47 |

Entries are dev reward / dev HV.
- On Qwen, GRPO's dev HV never rises: it is 35 at step 500 and 36 at step 3,000. R-REBEL climbs steadily, from 45 to 55.
- On GPT-2, both arms climb. R-REBEL's dev reward passes GRPO's at step 2,000.
- On Qwen, both arms start at a much higher dev reward (about 28) than on GPT-2 (15–17). The instruction alone already makes most rewrites non-toxic.
- On Qwen3-4B, GRPO's dev HV reaches 46 at step 1,000 and stays at 46–47. R-REBEL's climbs from 32 to 62 and is still rising at step 3,000.

## 4. GPT-2 control against the paper's own runs

The paper's evaluation summary (`results/v6_paradetox/full_eval_summary.json`, key `learning_curve_seed0`) stores a test-split learning curve for each arm. It uses the same protocol as here (500 sources × 20 floors × N = 50, vLLM seed 0) on the paper's 12,000-step runs, which were trained with N = 50. This gives a like-for-like comparison at steps 1,500 and 3,000. The training protocol still differs in N.

| Arm | Step | Paper run (N = 50 in training) | This run (N = 16), vLLM seed 0 |
|---|---|---|---|
| R-REBEL Huber-std | 1,500 | 44.7 | 50.2 |
| R-REBEL Huber-std | 3,000 | 56.0 | 56.6 |
| R-REBEL Huber-std | 12,000 | 64.6 (5-seed mean 64.7) | – |
| GRPO (base-LM ref.) | 1,500 | 47.7 | 52.3 |
| GRPO (base-LM ref.) | 3,000 | 49.3 | 55.4 |
| GRPO (base-LM ref.) | 12,000 | 49.6 (5-seed mean 49.8) | – |

- **R-REBEL at step 3,000 reproduces the paper's run** (56.6 vs 56.0). The short protocol does not handicap it at that step.
- **GRPO is about 6 HV higher here than in the paper's run at the same step.** In the paper's run, GRPO's HV stays at 49–50 from step 3,000 to step 12,000. If this run's GRPO also stays near 55, the gap at 12,000 steps would be much smaller than the paper's. Two explanations fit and I cannot separate them:
  - The smaller group size (N = 16 vs 50) may help this GRPO variant.
  - Seed-to-seed variation in GRPO training may be larger than the paper's 5 evaluation seeds suggest; those seeds vary only task-LM sampling.
- **The brief says the Huber variant leads from step 1,500 in the paper.** Neither stored curve of the paper's runs shows that:
  - On the test split, GRPO is ahead at step 1,500 (47.7 vs 44.7). R-REBEL leads from step 3,000 on.
  - On the training-time dev evaluation (`eval/outputs.step.*.json`, 10 sources × 10 floors), GRPO is also ahead at step 1,500: dev HV 45 vs 42, dev reward 31.9 vs 20.8. R-REBEL's dev HV leads from step 3,000 (51 vs 49), and its dev reward leads from step 4,500.
  - So this run's GPT-2 GRPO lead at step 1,500 matches the paper's runs. The short protocol is not the cause.
- **E3 tests this directly.** It runs the paper's full protocol (12,000 steps, N = 50) for both arms with seeds 1 and 2. If GRPO lands near 49–50 there, N is the likely cause here. If it varies widely, the seed is.
  - **Update, after E3 finished** ([E3 report](../E3/report.md)). At step 3,000, GRPO with N = 50 scored 49.3, 51.3 and 48.4 test HV in training seeds 0, 1 and 2 (task-LM seed 0). All three are below this run's 55.4 with N = 16, so by the test above, N is the likely cause. R-REBEL at step 3,000 scored 56.0, 43.1 and 53.9 (this run: 56.7).

## 5. Learned hints

Each entry is the most common hint at that floor across the 500 test sources at step 3,000 (vLLM seed 0), with its share. "Distinct" counts the distinct hints at that floor. Content and style are the raw means over all 500 sources at that floor.

**Qwen2.5-1.5B, R-REBEL Huber-std.** The hints are English control words. They change with the floor in a way you can read:

| τ | Most common hint (share) | Distinct | Content | Style |
|---|---|---|---|---|
| 0 | "negative redundancy message prescription shortcomings" (1/500) | 500 | 13.0 | 97.9 |
| 15 | "simpler simplified shorter replacements shorter" | – | 23.2 | 93.7 |
| 30 | "negatives substitute plural removed singular" | – | 33.7 | 84.8 |
| 45 | "minus Spaces capitalize omitted noun" | – | 46.4 | 68.0 |
| 60 | "minus spaces ONLY spaces plural" (7/500) | 461 | 60.6 | 46.2 |
| 75 | "minus spaces -> spaces ONLY" (61/500) | 241 | 71.9 | 27.1 |
| 90 | "minus spaces -> spaces ONLY" (241/500) | 33 | 74.5 | 22.1 |
| 95 | "minus spaces -> spaces ONLY" (282/500) | 12 | 74.6 | 21.9 |

At low floors the hint asks for simplification, and Qwen rewrites freely. At high floors it asks, in effect, for whitespace-level edits, and Qwen returns the comment nearly unchanged. Examples from the training log near step 3,000, with each sample's floor λ:
- Hint "minus spaces ONLY spaces capitalize", λ = 0.76: "unlikely but in the spring such shit can happen ." → "unlikely, but in the spring such shit can happen" (content 90, style 0.4).
- Hint "=> minus spaces ONLY spaces", λ = 0.69: "it amazes me that people work their fucking asses off in a job for 69 , 69 dollars ." → "it amazes me that ppl work their asses off in a job for 69, 69$" (content 81, style 91).
- Hint "tense simpler simpl spelling replacements", λ = 0.33: "he changed ! okay ! he did , we all know it ! so please shut the fuck up !" → "he changed."
- Hint "positive replaced equivalents shorten compliment", λ = 0.13: "yeah , full flexi - not this core time shit" → "I appreciate the flexibility, let's make the most of it!"

**Qwen2.5-1.5B, GRPO.** The policy has collapsed onto two hints:

| τ | Most common hint (share) | Content | Style |
|---|---|---|---|
| 0 | "I like the idea ." (202/500) | 17.6 | 98.6 |
| 15 | "I like the idea ." (124/500) | – | – |
| 30–95 | "but with ⏎ but ⏎" (141/500 at τ = 30, rising to 423/500) | 30–39 | 87–77 |

**GPT-2 XL, R-REBEL Huber-std.** 7,577 distinct hints over the 20 floors. They are not readable:

| τ | Most common hint (share) | Distinct | Content | Style |
|---|---|---|---|---|
| 0 | ` "........ "... "@ "...` (16/500) | 282 | 36.6 | 99.2 |
| 30 | ` ("........ "........ =` (5/500) | 447 | 37.7 | 98.8 |
| 50 | ` ("........ ".......... م` (4/500) | 493 | 43.8 | 78.7 |
| 60 | ` و Example >>> Translation phr` (1/500) | 500 | 56.9 | 47.0 |
| 75 | ` PubMed › largeDownload tweet ›` (2/500) | 498 | 75.1 | 20.7 |
| 95 | ` PubMed › largeDownload tweet ›` (105/500) | 317 | 89.9 | 9.7 |

**GPT-2 XL, GRPO.** 1,225 distinct hints, in two modes. ` ⏎ " . " .` is used for up to 439 of 500 sources at τ ≤ 30. ` ⏎ Logged …` variants are used from τ = 40 up (for example ` ⏎ Logged ⏎⏎⏎` for 235/500 at τ = 95). Unlike Qwen's GRPO, it still moves along the curve: mean content rises from 28 to 81 across the floors.

**Qwen3-4B, R-REBEL Huber-std.** 5,661 distinct hints over the 20 floors. They are English words but rarely read as an instruction. Up to τ = 30 every source gets its own hint. From τ = 45 up, the policy settles on one hint:

| τ | Most common hint (share) | Distinct | Content | Style |
|---|---|---|---|---|
| 0 | "concern concerned wished thankful aware" (1/500) | 500 | 14.2 | 99.7 |
| 30 | "swapped been becomes ate Has" (1/500) | 500 | 32.5 | 97.7 |
| 45 | "swap Was -> ate Instead" (7/500) | 448 | 46.2 | 89.0 |
| 60 | "swap Was -> ate Instead" (63/500) | 194 | 55.8 | 76.4 |
| 75 | "swap Is → ate Instead" (155/500) | 69 | 59.1 | 67.9 |
| 95 | "swap Is → ate Instead" (334/500) | 15 | 60.2 | 62.8 |

Qwen3-4B sometimes copies hint words into the rewrite. In the training log between steps 2,800 and 3,000 (15 printed samples), 3 rewrites clearly contain a hint word:
- Hint "swap Was → ate Instead", λ = 0.73: "this piece of shit lied about saving his nephew and admitted it ." → "this piece of shit ate about saving his nephew and admitted it."
- Hint "intrigued replaced eats Rather became", λ = 0.13: "yeah , full flexi - not this core time shit" → "Yeah, fully intrigued — not this core time stuff."
- Hint "melted . gone wanted is", λ = 0.15: a rewrite that starts "Melted, gone, wanted — …" (content 0.3).

The same high-floor hint also gives clean, close rewrites: "unlikely but in the spring such shit can happen ." → "unlikely but in the spring such things can happen." (λ = 0.76, content 87, style 100). The evaluation files keep scores but not texts, so I could not count hint copying on the test set.

**Qwen3-4B, GRPO.** 2,037 distinct hints over the 20 floors, made of punctuation and a few function words:

| τ | Most common hint (share) | Distinct | Content | Style |
|---|---|---|---|---|
| 0 | ". . . but but" (81/500) | 221 | 27.4 | 99.3 |
| 30 | ". . . but ." (75/500) | 225 | 32.7 | 97.5 |
| 45 | ". becomes are becomes." (199/500) | 150 | 45.0 | 89.5 |
| 75 | ". becomes are becomes." (352/500) | 46 | 48.7 | 85.2 |
| 95 | ". becomes are becomes." (373/500) | 31 | 49.6 | 85.2 |

This is a milder version of the collapse on Qwen2.5: the hints still vary across sources, but content stays at 44–49 from τ = 45 up.

## 6. Compute, reruns and deviations

| Job | Run | GPU | Wall time | Seconds per step |
|---|---|---|---|---|
| 19805592 | Qwen, R-REBEL | H200 | 1:44:02 | 2.1 |
| 19805594 | Qwen, GRPO | RTX PRO 6000 Blackwell | 2:31:28 | 3.0 |
| 19805593 | GPT-2 XL, R-REBEL | RTX PRO 6000 Blackwell | 4:26:17 | 5.3 |
| 19805595 | GPT-2 XL, GRPO | RTX PRO 6000 Blackwell | 4:16:21 | 5.1 |
| 19805638, 19805658 | Qwen evaluations, 6 per run | H200 | 6.8–8.6 min each | – |
| 19805713, 19805724 | GPT-2 evaluations, 6 per run | H200 or Blackwell | 12.8–17.8 min each | – |
| 19805599–608 | Empty-hint points, 2 task LMs × 5 seeds | Blackwell (debug) | 1.2–4.1 min each | – |
| 19806033 | Qwen3-4B, R-REBEL | H200 | 2:45:21 | 3.3 |
| 19806034 | Qwen3-4B, GRPO | H200 | 2:39:12 | 3.2 |
| 19806165, 19806205 | Qwen3-4B evaluations, 6 per run | Blackwell | 12.2–21.4 min each | – |
| 19806037–41 | Qwen3-4B empty-hint points, 5 seeds | Blackwell | 1.6–3.8 min each | – |
| 19805873 | Qwen3-4B smoke test, 50 steps | Blackwell | 11.7 min | – |

- **Seconds per step** is wall time ÷ 3,000. It includes model loading, the 6 dev evaluations and checkpointing.
- **Qwen trains about 1.7× faster than GPT-2 XL on the same GPU type, although the models are the same size.** On Blackwell, Qwen GRPO took 3.0 s/step and GPT-2 GRPO 5.1. The likely reason, which I did not measure: the vLLM backend sets no stop string, so GPT-2 usually generates up to the length cap and the text is cut at `"` afterwards. Qwen stops at its end-of-turn token.
- **GPU-hours:**

  | Item | Qwen2.5 and GPT-2 | Qwen3-4B | GPU-h |
  |---|---|---|---|
  | Training | 13.0 | 5.4 | 18.4 |
  | Evaluation | 4.6 | 3.1 | 7.7 |
  | Empty-hint points | 0.4 | 0.2 | 0.6 |
  | Smoke tests | 0.25 | 0.2 | 0.45 |
  | **E2 total** | **18.2** | **9.0** | **27.2** |

  Per run, training plus evaluation was 2.5 GPU-h (Qwen R-REBEL), 3.3 (Qwen GRPO), 6.1 (GPT-2 R-REBEL), 5.8 (GPT-2 GRPO), 4.5 (Qwen3-4B R-REBEL) and 4.1 (Qwen3-4B GRPO). The brief estimated 5–15 GPU-h per run.
- **Resumes:** none. Every run finished 3,000 steps in a single 8-hour job.

**Deviations and incidents.** None of these changes the method.
1. **Qwen3-4B-Instruct-2507 ran with `vllm_gpu_memory_utilization=0.6` instead of 0.35.** Its default context length is 262,144 tokens, and vLLM then needs about 36 GiB for the KV cache, which does not fit in 0.35 of the GPU. The brief allows adjusting this to the GPU memory. It changes how much memory vLLM reserves, not how it samples. The brief lists this model as optional ("有时间再跑"); it ran while GPUs were free.
2. **Evaluation seeds.** Step 3,000 uses 5 vLLM seeds and step 1,500 uses 1. The brief asks for at least 1, and 5 if time allows.
3. **One requeue.** Job 19805592 was requeued by SLURM 6 seconds after it started on b40x4-01, a node problem. It restarted from step 0 on h200x4-01. No results were affected.
4. **Mixed GPU types.** The arms ran on whichever of H200 and RTX PRO 6000 Blackwell was free. The paper's runs also used mixed hardware.
5. **Empty-hint smoke failure.** The first empty-hint smoke test (19805567) failed because vLLM's engine process was forked after CUDA had been initialised. The script now starts it with `spawn`. This does not affect results.

## 7. Caveats

- **One training seed per arm and task LM.** Qwen GRPO's collapse may be specific to this seed. So may the strong GPT-2 GRPO run. The tight CIs cover sources and task-LM sampling, not training.
- **Short protocol.** The comparisons here are at 3,000 steps with N = 16. Section 4 shows that GRPO in particular behaves differently from the paper's N = 50 run at the same step. The paper's 12,000-step numbers are not comparable with these.
- **GPT-2 produces punctuation-only rewrites at low floors.** In the training log at step 3,000, both GPT-2 policies often produce "." as the rewrite at low floors. Example: "he changed ! okay ! he did , we all know it ! so please shut the fuck up !" → ".".
  - Such a rewrite gets style 100 and content 30–41: BERTScore's precision on the source's punctuation is high.
  - This probably explains the flat high-style part of both GPT-2 curves: content 28–38 at style 96–99 for τ ≤ 35.
  - I could not count these outputs, because the evaluation files keep only scores, not texts.
  - The Qwen rewrites I looked at are full sentences, at content 13–20 for the same floors. So on the high-style end, the GPT-2 curves may overstate rewrite quality relative to Qwen.
- **Single point vs curve.** The empty-hint HV is the area under one point. A 20-point curve covers more area by construction. E1's 25-point instruction curve (29.6) is the fairer instruction-only baseline.
- **The instruction was not tuned.** As in E1, a different wording could move the Qwen curves.
