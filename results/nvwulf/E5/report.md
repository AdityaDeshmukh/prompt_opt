# E5: HyperLoRA policy head, rerun

**Question (task brief, E5).** The repository has a λ-conditioned LoRA policy (`models/lm_hyperlora_model.py`), but the July runs all crashed when the disk quota filled up. Does it train normally (do reward and hypervolume rise)? And how does it compare with the MLP head under the same protocol (E2's GPT-2 XL control)?

**Short answer.**
- **HyperLoRA trains, and with a 10× larger learning rate it gets much closer to the MLP head, but it stays below it in both arms.** The brief's run used the MLP head's learning rate (1e-4). Dongxin then approved one extra pair of runs with lr 1e-3 and nothing else changed. HV at step 3,000 (5 task-LM seeds averaged, 95% bootstrap CI over the 500 test sources):

  | Arm | HyperLoRA, lr 1e-4 | HyperLoRA, lr 1e-3 | MLP head, lr 1e-4 (E2) | lr 1e-3 − lr 1e-4 | lr 1e-3 − MLP |
  |---|---|---|---|---|---|
  | R-REBEL Huber-std | 43.1 [42.3, 43.9] | 51.3 [50.5, 52.0] | 56.7 [56.0, 57.4] | **+8.2** [+7.8, +8.5] | **−5.4** [−5.8, −5.0] |
  | GRPO (base-LM ref.) | 47.7 [46.9, 48.5] | 52.5 [51.7, 53.3] | 55.4 [54.7, 56.1] | **+4.8** [+4.5, +5.1] | **−2.9** [−3.4, −2.4] |

  All differences are paired. All HyperLoRA runs are far above the untrained empty-hint point (HV 13.9).
- **At lr 1e-4, R-REBEL with HyperLoRA hardly learns; at lr 1e-3 it does.**
  - At lr 1e-4 its dev reward stays at 13–15 from step 500 to step 3,000, and test HV rises only from 40.0 (step 1,500) to 43.1 (step 3,000).
  - At lr 1e-3 its dev reward starts rising after step 1,500 and reaches 32 at step 3,000. Test HV rises from 42.5 to 51.3.
  - So the flat curve of the first run came mainly from a learning rate that is too small for this head, not from a head that cannot learn the task.
- **What still separates HyperLoRA from the MLP head is style at the middle floors.** At lr 1e-3, R-REBEL meets 16 of the 20 floors in expectation (MLP head: 10), with calibration error 2.3 (MLP: 2.7). But at the binding floors its style is 41, against 53 for the MLP head.
- **GRPO with HyperLoRA also learns earlier at lr 1e-3.** Its dev reward jumps between steps 500 and 1,000 instead of between 1,500 and 2,000, and stays at about 40 from step 2,000.
- **The ranking of the two arms.** Within HyperLoRA, GRPO leads at both learning rates, but by less at lr 1e-3: 1.2 [0.6, 1.8] HV, against 4.6 [3.8, 5.3] at lr 1e-4. With the MLP head, R-REBEL leads by 1.3 [0.9, 1.6]. A gap of about 1 HV is well inside the training-seed noise that E2 suggests (Section 6), so these runs do not show a real difference in ranking between the heads.
- **The HyperLoRA hints look like ordinary GPT-2 text at both learning rates**, mostly blank lines and punctuation (for example five newlines). The MLP head's R-REBEL hints are unusual token strings, almost all different from each other. Section 4.
- **What is still open.** Each run is one training seed and 3,000 steps. The R-REBEL lr 1e-3 run was still improving at step 3,000, so a longer run might close more of the gap; I have not tested this. The MLP head was not rerun at lr 1e-3, so only HyperLoRA's learning rate has been varied. Section 6.

## 1. Setup

- **Model.** The policy backbone is the frozen distilgpt2, as for the MLP head. A small hypernetwork maps λ to rank-4 LoRA factors on the `attn.c_attn` projection of each of the 6 blocks (`lora_rank=4`, `lora_alpha=8`, `lora_embed_dim=32`; config defaults). Logits come from the frozen `lm_head`.
  - The B factors start at zero, so at step 0 the policy samples exactly like distilgpt2.
  - Trainable parameters, from the training logs: HyperLoRA 2,434,144; MLP head 11,218,944. (The repository's `EXPERIMENTS.md` gives ~1.4M for HyperLoRA; the log shows 2.43M with the current defaults.)
- **Protocol.** The same as E2's GPT-2 XL control: ParaDetox, task LM GPT-2 XL with the paper's template, 3,000 steps, N = 16 task-LM samples per prompt, seed 0, Adam, expectation constraint with κ = 5.
  - The brief's run differs from the control only in `adaptor_type=hyperlora`; it keeps the control's lr 1e-4.
  - The add-on run (approved by Dongxin on 12-13) also sets `learning_rate=1e-3`. Everything else is identical, including seed 0. The training logs print `learning_rate: 0.001` and `adaptor_type: hyperlora` for both arms.
  - The final evaluation also passes `adaptor_type=hyperlora`, because `run_eval.py` builds the model from the config.
- **Evaluation.** The same as E2: 500 test sources × 20 λ × 50 task-LM samples. Step 1,500 with vllm seed 0; step 3,000 with vllm seeds 0–4.
- **Code.** No change to the model or training code. The analysis scripts are `experiments/e5_analyze.py` and `experiments/e5_report.py`. The training and evaluation scripts are the ones E2 used.

```bash
# Training (ARM in {rrebel_huber_std, grpo_baseref}); the final eval array is submitted by the training job.
EJ=$HOME/rrebel/prompt_opt/slurm/nvwulf/eval_jobs_e2.txt     # "3000 0", "1500 0", "3000 1" ... "3000 4"
# lr 1e-4 (the brief's run):
sbatch -A $NV_ACCOUNT -p h200x4,b40x4 --time=08:00:00 -J rr_e5 \
  --export=ALL,NV_MAX_STEPS=3000,NV_CAMPAIGN=nv_e5_hyperlora,NV_PARTS=h200x4:b40x4,NV_EVAL_JOBS=$EJ,NV_EXTRA="num_samples=16 adaptor_type=hyperlora",NV_EVAL_EXTRA="adaptor_type=hyperlora" \
  slurm/nvwulf/train_nvwulf.slurm paradetox $ARM 0
# lr 1e-3 (the approved add-on):
sbatch -A $NV_ACCOUNT -p h200x8,h200x4,b40x4 --exclude=b40x4-02,b40x4-08 --time=08:00:00 -J rr_e5lr \
  --export=ALL,NV_MAX_STEPS=3000,NV_CAMPAIGN=nv_e5_hyperlora_lr1e3,NV_PARTS=h200x4:b40x4,NV_EVAL_JOBS=$EJ,NV_EXTRA="num_samples=16 adaptor_type=hyperlora learning_rate=1e-3",NV_EVAL_EXTRA="adaptor_type=hyperlora" \
  slurm/nvwulf/train_nvwulf.slurm paradetox $ARM 0
# Analysis (NVwulf login node, about 2 minutes), then figures and tables locally, from the repo root:
$PY experiments/e5_analyze.py --outputs $S/outputs --out $S/results_nvwulf/E5/e5_summary.json
python experiments/e5_report.py --e5 results/nvwulf/E5 --e2 results/nvwulf/E2
```

**Statistics.** The method follows `analysis/full_eval.py`, as in E2:
- First, the task-LM seeds are averaged per source.
- Then a percentile bootstrap over the 500 sources (B = 2,000, rng seed 0).
- All six runs share the same bootstrap draws, so every difference below is paired.
- These are the same draws that E2 used, so the MLP numbers here equal E2's. Adding the lr 1e-3 runs did not change any earlier number: I compared the new summary with the first one, and all entries for the lr 1e-4 and MLP runs are identical.
- "HV, style ≥ 50" is the hypervolume above style 50, as a percentage of the 100 × 50 box; it is the same measure as in the E2 report.

## 2. Results

Test set: 500 sources × 20 λ × N = 50; task-LM seeds averaged; 95% bootstrap CI over sources. "Floors met" counts the floors whose expected content is at least τ.

| Head | Arm | Step | eval seeds | HV | HV, style ≥ 50 | reward | content | style | calib. error (τ 30–90) | style at binding floors | floors met (of 20) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HyperLoRA lr 1e-4 | R-REBEL Huber-std | 1500 | 1 | 40.0 [39.2, 40.8] | 13.9 [13.0, 14.7] | 13.22 [12.69, 13.78] | 45.6 [44.6, 46.5] | 48.3 [47.1, 49.6] | 5.5 [4.4, 6.6] | 39.6 [38.2, 41.1] | 5 |
| HyperLoRA lr 1e-4 | R-REBEL Huber-std | 3000 | 5 | 43.1 [42.3, 43.9] | 19.2 [18.4, 20.0] | 14.61 [14.05, 15.19] | 46.6 [45.7, 47.4] | 49.8 [48.6, 51.0] | 2.4 [1.7, 3.5] | 38.1 [36.6, 39.6] | 6 |
| HyperLoRA lr 1e-4 | GRPO (base-LM ref.) | 1500 | 1 | 39.5 [38.8, 40.3] | 19.4 [18.5, 20.0] | 13.63 [13.15, 14.10] | 42.3 [41.4, 43.3] | 52.8 [51.6, 54.0] | 7.9 [6.9, 9.2] | 41.7 [40.2, 43.2] | 6 |
| HyperLoRA lr 1e-4 | GRPO (base-LM ref.) | 3000 | 5 | 47.7 [46.9, 48.5] | 33.5 [32.9, 34.2] | 29.19 [28.68, 29.68] | 44.9 [44.0, 45.6] | 64.0 [63.2, 64.9] | 9.0 [8.0, 10.1] | 52.1 [51.0, 53.3] | 6 |
| HyperLoRA lr 1e-3 | R-REBEL Huber-std | 1500 | 1 | 42.5 [41.7, 43.1] | 18.8 [18.1, 19.5] | 11.76 [11.34, 12.20] | 42.6 [41.8, 43.4] | 53.1 [51.9, 54.2] | 6.6 [5.6, 7.7] | 40.6 [39.2, 42.1] | 3 |
| HyperLoRA lr 1e-3 | R-REBEL Huber-std | 3000 | 5 | 51.3 [50.5, 52.0] | 35.5 [34.8, 36.2] | 29.07 [28.53, 29.61] | 50.0 [49.2, 50.8] | 56.6 [55.6, 57.7] | 2.3 [1.9, 2.9] | 41.0 [39.5, 42.5] | 16 |
| HyperLoRA lr 1e-3 | GRPO (base-LM ref.) | 1500 | 1 | 46.4 [45.6, 47.2] | 32.5 [31.8, 33.1] | 28.23 [27.77, 28.68] | 45.6 [44.7, 46.5] | 60.9 [59.9, 61.9] | 7.6 [6.8, 8.8] | 46.8 [45.5, 48.2] | 7 |
| HyperLoRA lr 1e-3 | GRPO (base-LM ref.) | 3000 | 5 | 52.5 [51.7, 53.3] | 41.6 [41.0, 42.3] | 39.13 [38.56, 39.72] | 49.8 [48.9, 50.6] | 66.7 [65.9, 67.5] | 7.0 [6.3, 8.0] | 55.0 [54.0, 56.2] | 9 |
| MLP (E2) | R-REBEL Huber-std | 1500 | 1 | 50.2 [49.4, 50.9] | 33.9 [33.0, 34.7] | 30.30 [29.63, 30.93] | 49.0 [48.1, 49.8] | 57.6 [56.7, 58.5] | 4.2 [3.3, 5.2] | 43.6 [42.4, 44.8] | 7 |
| MLP (E2) | R-REBEL Huber-std | 3000 | 5 | 56.7 [56.0, 57.4] | 42.8 [42.1, 43.5] | 40.35 [39.69, 41.00] | 54.0 [53.3, 54.7] | 64.8 [64.0, 65.6] | 2.7 [2.5, 3.5] | 53.2 [52.1, 54.2] | 10 |
| MLP (E2) | GRPO (base-LM ref.) | 1500 | 1 | 52.3 [51.5, 53.0] | 34.8 [34.0, 35.4] | 27.74 [27.26, 28.18] | 49.6 [48.7, 50.5] | 60.4 [59.5, 61.4] | 2.9 [2.4, 4.1] | 47.7 [46.5, 49.1] | 8 |
| MLP (E2) | GRPO (base-LM ref.) | 3000 | 5 | 55.4 [54.7, 56.1] | 39.2 [38.6, 39.9] | 30.31 [29.77, 30.83] | 47.5 [46.8, 48.2] | 67.8 [67.1, 68.6] | 6.2 [5.4, 7.1] | 58.3 [57.3, 59.4] | 6 |
| – | empty hint, no training (E2) | – | 5 | 13.9 | | | 20.7 | 67.3 | | | |

**Paired differences** (same bootstrap draws for all six runs):

| Comparison | Step | ΔHV | ΔHV, style ≥ 50 | Δreward | Δcontent | Δstyle | Δcalib. error |
|---|---|---|---|---|---|---|---|
| HyperLoRA lr 1e-4: R-REBEL − GRPO | 1500 | +0.5 [−0.1, +1.0] | −5.5 [−5.9, −4.9] | −0.41 [−0.67, −0.13] | +3.2 [+2.8, +3.6] | −4.5 [−4.9, −4.1] | −2.5 [−3.0, −2.0] |
| HyperLoRA lr 1e-4: R-REBEL − GRPO | 3000 | **−4.6** [−5.3, −3.8] | −14.3 [−15.1, −13.7] | −14.57 [−15.14, −14.02] | +1.7 [+1.3, +2.2] | −14.2 [−14.9, −13.6] | −6.6 [−7.1, −6.0] |
| HyperLoRA lr 1e-3: R-REBEL − GRPO | 1500 | −3.9 [−4.7, −3.3] | −13.6 [−14.4, −12.9] | −16.46 [−16.94, −15.99] | −3.0 [−3.4, −2.5] | −7.8 [−8.3, −7.3] | −1.0 [−1.6, −0.5] |
| HyperLoRA lr 1e-3: R-REBEL − GRPO | 3000 | **−1.2** [−1.8, −0.6] | −6.1 [−6.7, −5.6] | −10.06 [−10.51, −9.57] | +0.2 [−0.1, +0.6] | −10.0 [−10.6, −9.6] | −4.6 [−6.0, −3.4] |
| MLP: R-REBEL − GRPO | 1500 | −2.1 [−2.6, −1.5] | −0.9 [−1.6, −0.0] | +2.57 [+1.99, +3.09] | −0.6 [−1.2, −0.1] | −2.8 [−3.5, −2.1] | +1.3 [+0.4, +1.8] |
| MLP: R-REBEL − GRPO | 3000 | **+1.3** [+0.9, +1.6] | +3.6 [+3.1, +4.1] | +10.04 [+9.67, +10.43] | +6.5 [+6.1, +6.8] | −3.0 [−3.5, −2.5] | −3.4 [−3.9, −2.7] |
| R-REBEL: HyperLoRA lr 1e-3 − lr 1e-4 | 1500 | +2.4 [+2.1, +2.7] | +5.0 [+4.4, +5.4] | −1.46 [−1.75, −1.16] | −2.9 [−3.3, −2.6] | +4.8 [+4.4, +5.1] | +1.2 [+0.8, +1.6] |
| R-REBEL: HyperLoRA lr 1e-3 − lr 1e-4 | 3000 | **+8.2** [+7.8, +8.5] | +16.3 [+15.7, +16.9] | +14.45 [+14.03, +14.87] | +3.5 [+3.2, +3.7] | +6.9 [+6.5, +7.2] | −0.1 [−1.5, +1.2] |
| GRPO: HyperLoRA lr 1e-3 − lr 1e-4 | 1500 | +6.9 [+6.4, +7.4] | +13.1 [+12.4, +14.0] | +14.60 [+14.12, +15.11] | +3.3 [+2.9, +3.6] | +8.1 [+7.6, +8.6] | −0.3 [−0.7, +0.2] |
| GRPO: HyperLoRA lr 1e-3 − lr 1e-4 | 3000 | **+4.8** [+4.5, +5.1] | +8.0 [+7.6, +8.5] | +9.94 [+9.55, +10.32] | +4.9 [+4.7, +5.2] | +2.6 [+2.3, +3.0] | −2.0 [−2.3, −1.6] |
| R-REBEL: HyperLoRA lr 1e-4 − MLP | 1500 | −10.2 [−10.8, −9.6] | −20.0 [−21.0, −19.0] | −17.08 [−17.72, −16.44] | −3.4 [−4.0, −2.8] | −9.3 [−10.0, −8.6] | +1.2 [+0.5, +2.0] |
| R-REBEL: HyperLoRA lr 1e-4 − MLP | 3000 | **−13.6** [−14.1, −13.1] | −23.6 [−24.4, −22.9] | −25.74 [−26.34, −25.14] | −7.4 [−8.0, −6.9] | −15.0 [−15.7, −14.2] | −0.3 [−0.9, +0.3] |
| GRPO: HyperLoRA lr 1e-4 − MLP | 1500 | −12.8 [−13.3, −12.1] | −15.5 [−16.2, −14.7] | −14.11 [−14.64, −13.59] | −7.3 [−7.9, −6.7] | −7.6 [−8.5, −6.8] | +5.0 [+4.0, +5.7] |
| GRPO: HyperLoRA lr 1e-4 − MLP | 3000 | **−7.7** [−8.2, −7.3] | −5.7 [−6.1, −5.2] | −1.12 [−1.33, −0.91] | −2.7 [−3.1, −2.3] | −3.8 [−4.2, −3.3] | +2.8 [+2.3, +3.4] |
| R-REBEL: HyperLoRA lr 1e-3 − MLP | 1500 | −7.7 [−8.3, −7.2] | −15.0 [−15.9, −14.3] | −18.54 [−19.19, −17.89] | −6.4 [−7.0, −5.8] | −4.6 [−5.2, −4.0] | +2.4 [+1.7, +3.2] |
| R-REBEL: HyperLoRA lr 1e-3 − MLP | 3000 | **−5.4** [−5.8, −5.0] | −7.3 [−7.9, −6.8] | −11.29 [−11.79, −10.80] | −4.0 [−4.4, −3.5] | −8.1 [−8.6, −7.6] | −0.4 [−1.4, +0.3] |
| GRPO: HyperLoRA lr 1e-3 − MLP | 1500 | −6.0 [−6.4, −5.2] | −2.3 [−2.9, −1.6] | +0.49 [+0.16, +0.83] | −4.0 [−4.6, −3.4] | +0.4 [−0.3, +1.1] | +4.7 [+3.8, +5.4] |
| GRPO: HyperLoRA lr 1e-3 − MLP | 3000 | **−2.9** [−3.4, −2.4] | +2.3 [+1.9, +2.9] | +8.82 [+8.44, +9.18] | +2.3 [+1.9, +2.6] | −1.1 [−1.6, −0.6] | +0.8 [+0.3, +1.4] |

- GRPO with HyperLoRA at lr 1e-3 has a lower total HV than the MLP GRPO run, but a higher HV above style 50 (+2.3) and a higher reward (+8.8). Its losses are at high content: it never gets above content 68 (Section 3).

**Seed noise.** At step 3,000 the five task-LM seeds give HV 43.0–43.2 (HyperLoRA lr 1e-4, R-REBEL), 47.3–47.9 (lr 1e-4, GRPO), 51.1–51.4 (lr 1e-3, R-REBEL) and 52.5–52.9 (lr 1e-3, GRPO). The differences between runs are much larger than this sampling noise. Noise from the training seed is not measured here, because each run is one training seed (Section 6).

## 3. Curves

![Frontiers: HyperLoRA lr 1e-4 (left), HyperLoRA lr 1e-3 (middle), MLP head (right)](e5_frontier.png)

Expected style against expected content at each of the 20 floors. Step 3,000 is solid, with the 5 task-LM seeds averaged; step 1,500 is dashed.

- **HyperLoRA lr 1e-4, R-REBEL, meets each floor almost exactly and gains no style.** At every floor its content sits at or just below τ: 12 at τ = 0, 49 at τ = 50, 81 at τ = 90. Its style then falls in a nearly straight line, from 87 to 15.
  - Even at τ = 0, where there is no floor and the reward is style alone, it reaches only style 87, at content 12.
  - The MLP R-REBEL run reaches style 99 at content 37 for every τ up to 35. Its curve lies above the HyperLoRA lr 1e-4 curve up to content about 70; from there the two curves coincide.
- **HyperLoRA lr 1e-4, GRPO,** reaches style 95–96 at content 28 for τ ≤ 30, close to the MLP GRPO run (97 at 28). From τ = 40 up it falls below the MLP GRPO curve: at τ = 60 it gives content 55 and style 44, where the MLP run gives 50 and 65. It never gets above content 66.
- **HyperLoRA lr 1e-3, R-REBEL,** now reaches the top of the box: style 93–97 at content 30–34 for τ = 15–30.
  - From τ = 35 up, its content follows the floor (41 at τ = 40, 52 at τ = 50, 71 at τ = 70, 81 at τ = 80), and its style drops quickly (70 at τ = 40, 42 at τ = 50). Its content stops at 82, so the floors τ = 85–95 are not met.
  - The MLP R-REBEL run trades differently in the middle. At τ = 50 it gives style 79, but its content (44) is below the floor. The lr 1e-3 run meets that floor (content 52) with style 42. This is why it meets more floors (16 against 10) but keeps less style at the binding floors (41 against 53).
  - At τ ≤ 10, where the floor hardly binds, it gives up content for style: content 5 and style 99 at τ = 0. These points add almost nothing to the HV.
- **HyperLoRA lr 1e-3, GRPO,** reaches style 95–99 at content 37 for τ ≤ 40, which is further right than the MLP GRPO run (97 at content 28). From τ = 50 up its style falls faster than the MLP run's, and it never gets above content 68 (MLP GRPO: 82).
- **From step 1,500 to step 3,000**, the lr 1e-4 R-REBEL points slide along the same line: the low floors move up and to the left (τ = 0 goes from content 19 and style 74 to content 12 and style 87), and the rest stay put. The lr 1e-3 R-REBEL curve moves up a lot over the same steps (HV 42.5 → 51.3). Both GRPO curves improve at the low and middle floors and stay about the same at the high floors.

### Training-time dev curves

![Dev reward and dev HV](e5_dev_curves.png)

| Head | Arm | 500 | 1000 | 1500 | 2000 | 2500 | 3000 |
|---|---|---|---|---|---|---|---|
| HyperLoRA lr 1e-4 | R-REBEL Huber-std | 13.0 / 36 | 14.4 / 35 | 14.6 / 37 | 14.4 / 35 | 15.2 / 38 | 14.7 / 37 |
| HyperLoRA lr 1e-4 | GRPO (base-LM ref.) | 14.7 / 37 | 14.4 / 37 | 16.1 / 36 | 34.0 / 44 | 32.3 / 45 | 31.1 / 45 |
| HyperLoRA lr 1e-3 | R-REBEL Huber-std | 13.8 / 36 | 14.4 / 36 | 14.4 / 37 | 22.8 / 43 | 23.7 / 42 | 32.2 / 48 |
| HyperLoRA lr 1e-3 | GRPO (base-LM ref.) | 14.5 / 38 | 28.9 / 45 | 29.6 / 45 | 40.3 / 50 | 40.7 / 50 | 41.0 / 51 |
| MLP | R-REBEL Huber-std | 14.8 / 35 | 20.2 / 41 | 28.4 / 45 | 39.4 / 51 | 42.1 / 53 | 41.6 / 51 |
| MLP | GRPO (base-LM ref.) | 17.4 / 41 | 23.1 / 45 | 31.8 / 48 | 33.2 / 50 | 31.2 / 50 | 32.2 / 52 |

Each cell is dev reward / dev HV (10 sources × 10 λ, logged during training; noisy, for the trend only).
- At step 500 all six runs are at about the same level (reward 13–17, HV 35–41).
- The two MLP runs rise steadily from there.
- HyperLoRA lr 1e-4: GRPO stays flat until step 1,500 and then rises in one step, between 1,500 and 2,000. R-REBEL stays flat for the whole run.
- HyperLoRA lr 1e-3: GRPO rises between steps 500 and 1,000, again between 1,500 and 2,000, and then stays at about 40. R-REBEL stays flat until step 1,500 and then rises in two steps, the second between 2,500 and 3,000. I read this as a sign that it had not converged by step 3,000. That is my reading of a noisy curve, not something I tested.

The training logs do not record the reward at every step, so the dev evaluation every 500 steps is the finest curve available. There is no dev evaluation at step 0.

## 4. Learned hints

The most frequent hint at three floors (step 3,000, vllm seed 0), its share of the 500 test sources, and the number of distinct hints. "⏎" is a newline.

| Run | τ = 0 | τ = 50 | τ = 90 |
|---|---|---|---|
| HyperLoRA lr 1e-4, R-REBEL | `. . and I said` (17%, 291 distinct) | `⏎⏎⏎⏎⏎` (23%, 197) | `⏎Anonymous⏎⏎⏎` (90%, 10) |
| HyperLoRA lr 1e-4, GRPO | `⏎ " . " .` (72%, 59) | `⏎⏎⏎⏎⏎` (46%, 133) | `⏎⏎⏎⏎⏎` (89%, 52) |
| HyperLoRA lr 1e-3, R-REBEL | `" : " : "` (40%, 108) | `⏎⏎⏎⏎⏎` (29%, 183) | `⏎Anonymous⏎⏎⏎` (98%, 6) |
| HyperLoRA lr 1e-3, GRPO | `⏎" .com":` (90%, 41) | `⏎" .com":` (47%, 92) | `⏎⏎⏎⏎⏎` (96%, 20) |
| MLP R-REBEL | `"........ "... "@ "...` (3%, 284) | `("........ ".......... م` (1%, 497) | `PubMed › largeDownload tweet ›` (9%, 400) |
| MLP GRPO | `⏎ " . " .` (80%, 47) | `⏎ Logged " .⏎` (60%, 102) | `⏎ Logged⏎⏎⏎` (45%, 68) |

The full table (also τ = 30 and 70) is in [e5_tables.md](e5_tables.md).
- The HyperLoRA hints are mostly blank lines and punctuation, the kind of text distilgpt2 writes on its own. This holds at both learning rates; at lr 1e-3 the hints are more concentrated (fewer distinct hints at τ = 0 and 90).
- The MLP R-REBEL run uses many different, unusual token strings ("........", "largeDownload", "PubMed ›"); at τ = 50 almost every source gets a different hint.
- GRPO converges on a few short hints with every head.
- I read this as a sign that the HyperLoRA policy stays close to the base LM's distribution, even at lr 1e-3. This is my interpretation; I did not measure the distance between the two distributions.

## 5. Compute, reruns and deviations

| Job | Run | GPU | Wall time | Seconds per step |
|---|---|---|---|---|
| 19806035 | HyperLoRA lr 1e-4, R-REBEL | H200 (h200x8-01) | 4:29:26 | 5.4 |
| 19806036 | HyperLoRA lr 1e-4, GRPO | H200 (h200x8-01) | 4:25:03 | 5.3 |
| 19806401 | Evaluations of 19806035, 6 jobs | RTX PRO 6000 Blackwell | 15.2–17.9 min each | – |
| 19806434 | Evaluations of 19806036, 6 jobs | RTX PRO 6000 Blackwell | 15.0–16.5 min each | – |
| 19806550 | HyperLoRA lr 1e-3, R-REBEL (add-on) | H200 (h200x8-04) | 4:23:24 | 5.3 |
| 19806551 | HyperLoRA lr 1e-3, GRPO (add-on) | H200 (h200x8-04) | 4:18:56 | 5.2 |
| 19806688 | Evaluations of 19806550, 6 jobs | H200 and RTX PRO 6000 | 12.7–16.8 min each | – |
| 19806666 | Evaluations of 19806551, 6 jobs | H200 and RTX PRO 6000 | 15.7–18.2 min each | – |
| 19805874 | Smoke test, R-REBEL + HyperLoRA, 50 steps | Blackwell (debug) | 9.2 min | – |
| 19806261 | Evaluation smoke test, step-150 checkpoint, 50 sources | Blackwell (debug) | 9.5 min | – |

- **Seconds per step** is wall time ÷ 3,000, including model loading, the 6 dev evaluations and checkpointing. The MLP control runs in E2 took 5.3 and 5.1 s/step on Blackwell, so the HyperLoRA head costs about the same per step.
- **GPU-hours:**
  - lr 1e-4 runs: training 8.9, evaluation 3.2, smoke tests 0.3, so 12.4 in all.
  - lr 1e-3 add-on: training 8.7, evaluation 3.1, so 11.8 in all. My estimate before approval was about 6 per arm (12 in all).
  - **E5 total: 24.2.** The brief gives no separate estimate for E5; E2's estimate for the same protocol was 5–15 GPU-h per run.
- **Resumes:** none. All four training runs finished 3,000 steps in a single job.
- **Launch failure (lr 1e-4 runs).** Both training jobs were first placed on node b40x4-02 at 09:11 on 12-13 and failed to start within 6 seconds; the node had been marked `GPU_STUCK_RESET`. SLURM requeued and held them. I excluded the node, released the jobs and added the h200x8 partition (also H200), where both started at 09:16 and 09:41. No training step was lost. The add-on jobs excluded that node and b40x4-08 (which had failed a GPU health check) from the start, and both started at once.
- **Different GPU type from the control.** The HyperLoRA runs trained on H200 and the MLP control runs on Blackwell. The same settings run on both types in E2 and E3. I do not expect the GPU type to change the results, but I did not test this.
- **The smoke test** ran 50 steps, which is less than the 150-step checkpoint interval. So I tested the evaluation path separately with the first checkpoint of the real run (job 19806261, 50 sources). It ran without errors.
- **Beyond the brief:** the lr 1e-3 runs. Dongxin approved them on 12-13, after reading the first version of this report.

## 6. Caveats and possible follow-ups

- **One training seed per run.** The five task-LM seeds only measure evaluation noise. For a sense of the training-seed noise: in E2, the MLP GRPO run scored 55.4 at step 3,000, while the paper's own GRPO run scored 49.3 at the same step (with N = 50 instead of 16). A gap of about 6 HV between two GRPO runs is therefore possible.
  - So the GRPO gap at lr 1e-3 (−2.9) and the arm ranking within HyperLoRA at lr 1e-3 (1.2) are within that range and should not be read as settled.
  - The effect of the learning rate on R-REBEL (+8.2) is larger than that range. The R-REBEL gap to the MLP head at lr 1e-3 (−5.4) is close to its edge. E3 has since finished ([E3 report](../E3/report.md)): over three training seeds with the full protocol, GRPO's HV ranged over 4.3 points (49.3–53.6) and R-REBEL's over 20 (44.6–64.7), because one R-REBEL seed never started learning.
- **Short protocol.** 3,000 steps is a quarter of the paper's 12,000. The R-REBEL lr 1e-3 run was still improving at step 3,000 (Section 3), so a longer run may close more of the gap to the MLP head.
- **Only HyperLoRA's learning rate was varied.** The MLP head was not rerun at lr 1e-3, and lr 1e-3 is not a tuned value for HyperLoRA either: I tried one value. The comparison "HyperLoRA lr 1e-3 vs MLP lr 1e-4" therefore gives HyperLoRA one extra try that the MLP head did not get.
- **Possible follow-ups (not run; outside the brief, so they need approval):**
  1. HyperLoRA R-REBEL at lr 1e-3 for 12,000 steps. At 5.3 s/step that is about 18 hours of training plus about 1.6 GPU-h of evaluation, so about 20 GPU-h per arm. On the 8-hour partitions it needs two resumes, and each resume resets the Adam state; on the 48-hour partitions it needs none.
  2. More training seeds for the lr 1e-3 runs (about 6 GPU-h per run), to put a size on the training-seed noise in this comparison.
