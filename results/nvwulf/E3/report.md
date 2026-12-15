# E3: Multi-seed replication on ParaDetox

**Question (task brief, E3).** The paper's limitations section names multi-seed replication as the most important missing experiment. Do the paper's ParaDetox results hold when the two arms are retrained with other seeds, with the code and settings unchanged?

**Short answer.**
- **Seed 2 reproduces the paper's seed 0 closely. Seed 1 does not: in that seed, R-REBEL never started learning.** Hypervolume (HV) at step 12,000, with 5 task-LM seeds averaged and a 95% bootstrap CI over the 500 test sources:

  | Training seed | R-REBEL Huber-std | GRPO (base-LM ref.) | R-REBEL − GRPO (paired) |
  |---|---|---|---|
  | 0 (the paper's run) | 64.7 [63.9, 65.4] | 49.8 [49.0, 50.6] | **+14.9** [+14.3, +15.4] |
  | 1 | 44.6 [43.7, 45.4] | 53.6 [52.9, 54.3] | **−9.0** [−9.7, −8.3] |
  | 2 | 63.7 [63.0, 64.4] | 49.3 [48.5, 50.0] | **+14.4** [+13.9, +14.9] |
  | mean ± SD over the 3 seeds | 57.7 ± 11.3 | 50.9 ± 2.3 | +6.8 ± 13.7 |

- **Seed 1 of R-REBEL stayed on its starting plateau for all 12,000 steps.**
  - Its training-time dev reward stayed at 14–16 the whole time. Its test HV rose only from 42.1 (step 1,500) to 44.6 (step 12,000).
  - Seed 2 sat on the same plateau (dev reward about 15) until step 1,500, then rose between steps 1,500 and 4,000. Seed 0 rose between steps 1,000 and 4,000. Both ended at the same level (dev reward 42–43, test HV 64–65).
  - The seed-1 config is identical to seed 2 apart from `random_seed`, and its logs contain no NaN or inf values. The stall began long before the run's only restart (step 10,500). So this is a training outcome, not a setup error.
- **GRPO is stable across seeds but lower:** HV 49.3–53.6.
- **The bootstrap CIs in the paper describe evaluation noise, not training noise.**
  - Within one run, the 95% CI on HV is about ±0.6 to ±0.9.
  - Between training seeds, R-REBEL's HV ranges over 20 points, and the sign of R-REBEL − GRPO changes.
  - With three seeds, a t-interval for the mean difference is [−27, +41]. Three seeds cannot settle whether R-REBEL's average advantage is real.
- **One result holds in all three seeds: R-REBEL tracks the content floor more closely.**
  - Its calibration error (mean |E[content | τ] − τ| over the binding floors τ = 30–90) is 3.2–4.3, against 5.1–10.3 for GRPO.
  - The paired differences are −6.0, −2.0 and −3.6, and every CI excludes 0.
  - This holds even for the stalled seed 1, which follows the floor but does not raise style (Section 4).

## 1. Setup

Everything follows the task brief, E3. No code was changed for this experiment.

| Item | Setting |
|---|---|
| Training | `slurm/train_v6.slurm`'s ParaDetox runs, ported to NVwulf in `slurm/nvwulf/train_nvwulf.slurm`: the same python command line, hyper-parameters and task arguments (`task_args paradetox`), 12,000 steps, N = 50 rewrites per (source, λ) |
| Arms | `rrebel_huber_std` and `grpo_baseref` (`grpo_beta=0.04`, reference = the base LM), `random_seed` = 1 and 2; 4 runs |
| Seed 0 | The paper's runs, read from the repository: `results/v6_paradetox/full_eval_summary.json` (step-12,000 numbers, learning curve, prompts) and `results/v6_paradetox/v6_paradetox_<arm>_seed0/eval/` (training-time dev evaluations). No seed-0 job was run here |
| Final evaluation | `eval_full.slurm`'s protocol, ported in `slurm/nvwulf/eval_full_nvwulf.slurm`: 500 test sources × 20 floors (λ = 0, 0.05, …, 0.95) × N = 50, `eval_decode=sample`, `scorer_dtype=float32`. Step 12,000 with task-LM (`vllm_seed`) seeds 0–4; steps 1,500, 3,000, …, 10,500 with task-LM seed 0, like the paper's learning curve |
| Statistics | `experiments/e3_analyze.py` uses `analysis/full_eval.py`'s functions. It averages the task-LM seeds per source, then takes a percentile bootstrap over sources (B = 2,000, rng seed 0). Within one training seed, both arms use the same resampled indices, so R-REBEL − GRPO is paired. Seed 0's numbers come from the paper's own summary, which used the same method. Across training seeds, the report gives each seed's value and their mean, SD and range |
| Figures and tables | `experiments/e3_report.py` (run locally) |

Commands. `$NV_SCRATCH` is set in `slurm/nvwulf/env.local.sh`.

```bash
# One training chain per arm and seed. The chain resubmits itself at the time limit, then submits
# its final evaluation array (12 tasks, slurm/nvwulf/eval_jobs.txt). Seed 2 started on b40x4-long.
NV_PARTS=h200x4-long:b40x4-long slurm/nvwulf/submit.sh -p h200x4-long --time=2-00:00:00 \
    slurm/nvwulf/train_nvwulf.slurm paradetox rrebel_huber_std 1
NV_PARTS=h200x4-long:b40x4-long slurm/nvwulf/submit.sh -p h200x4-long --time=2-00:00:00 \
    slurm/nvwulf/train_nvwulf.slurm paradetox grpo_baseref 1
# Analysis (a debug-partition job, 2 min 19 s), then the figures and tables locally, from the repo root:
python experiments/e3_analyze.py --outputs $NV_SCRATCH/outputs --out $NV_SCRATCH/results_nvwulf/E3/e3_summary.json
python3 experiments/e3_report.py --e3 results/nvwulf/E3
```

E3 was submitted on 12-12, before the account and paths moved into `env.local.sh`. That later change did not touch the training or evaluation command lines.

## 2. Results at step 12,000

![frontier](e3_frontier.png)

Each point is one floor τ = 100λ: the expected content and style of the policy's rewrites at that floor, averaged over the 500 sources and the 5 task-LM seeds.

| Arm | Training seed | HV | HV, style ≥ 50 | reward | content | style | calib. error | floors met (of 20) |
|---|---|---|---|---|---|---|---|---|
| R-REBEL Huber-std | 0 (paper) | 64.7 [63.9, 65.4] | 50.6 | 41.55 | 53.6 | 73.6 | 4.3 [3.6, 5.0] | 9 |
| R-REBEL Huber-std | 1 | 44.6 [43.7, 45.4] | 20.5 [19.8, 21.2] | 14.39 | 45.7 | 51.8 | 3.2 [2.3, 4.1] | 3 |
| R-REBEL Huber-std | 2 | 63.7 [63.0, 64.4] | 50.1 [49.4, 50.7] | 41.28 | 53.6 | 72.4 | 4.1 [3.4, 4.8] | 9 |
| GRPO (base-LM ref.) | 0 (paper) | 49.8 [49.0, 50.6] | 36.6 | 32.72 | 45.0 | 67.6 | 10.3 [9.4, 11.2] | 7 |
| GRPO (base-LM ref.) | 1 | 53.6 [52.9, 54.3] | 38.8 [38.2, 39.4] | 28.23 | 46.0 | 64.2 | 5.1 [4.3, 6.0] | 7 |
| GRPO (base-LM ref.) | 2 | 49.3 [48.5, 50.0] | 36.5 [35.9, 37.1] | 26.58 | 43.3 | 63.4 | 7.6 [6.7, 8.6] | 7 |

- "HV, style ≥ 50" is the hypervolume of the region with style at least 50, as a percentage of the 100 × 50 box. For seed 0 it comes from the paper's point frontier and has no CI.
- "Floors met" counts the floors where the expected content is at least τ.
- All CIs are in [`e3_tables.md`](e3_tables.md), with the content, style and feasibility columns.

**Paired differences, R-REBEL − GRPO, within each training seed:**

| Training seed | ΔHV | ΔHV, style ≥ 50 | Δcontent | Δstyle | Δcalib. error |
|---|---|---|---|---|---|
| 0 (paper) | +14.9 [+14.3, +15.4] | +14.0 | +8.5 [+8.0, +9.1] | +6.0 [+5.3, +6.8] | −6.0 [−6.7, −5.2] |
| 1 | −9.0 [−9.7, −8.3] | −18.3 [−18.9, −17.7] | −0.2 [−0.7, +0.3] | −12.4 [−13.0, −11.9] | −2.0 [−2.6, −1.4] |
| 2 | +14.4 [+13.9, +14.9] | +13.6 [+13.2, +14.0] | +10.3 [+9.7, +10.8] | +9.0 [+8.4, +9.6] | −3.6 [−4.3, −2.8] |

- For R-REBEL, seeds 0 and 2 agree to within about 1 point on HV, content and style, and their curves lie almost on top of each other.
- For GRPO, seeds 0 and 2 agree on HV (49.8 and 49.3), but seed 2's reward is 6 points lower and its style 4 points lower.
- GRPO's seed 1 is the best of its three seeds (HV 53.6). Its curve sits slightly to the right of the other two at style 40–80.
- R-REBEL's seed 1 curve is close to a straight line, from (content 10, style 94) at τ = 0 to (89, 10) at τ = 95. At every content level its style is far below seeds 0 and 2.

## 3. Across training seeds

| Quantity | R-REBEL: mean ± SD (range) | GRPO: mean ± SD (range) | R-REBEL − GRPO: mean ± SD (range) |
|---|---|---|---|
| HV | 57.7 ± 11.3 (44.6–64.7) | 50.9 ± 2.3 (49.3–53.6) | +6.8 ± 13.7 (−9.0 to +14.9) |
| HV, style ≥ 50 | 40.4 ± 17.2 (20.5–50.6) | 37.3 ± 1.3 (36.5–38.8) | +3.1 ± 18.5 (−18.3 to +14.0) |
| content | 51.0 ± 4.5 (45.7–53.6) | 44.8 ± 1.3 (43.3–46.0) | +6.2 ± 5.6 (−0.2 to +10.3) |
| calib. error | 3.8 ± 0.6 (3.2–4.3) | 7.7 ± 2.6 (5.1–10.3) | −3.8 ± 2.0 (−6.0 to −2.0) |

- With three seeds, the 95% t-interval for the mean HV difference is [−27.2, +40.7]. For the calibration difference it is [−8.8, +1.2]. Both include 0. Still, the calibration difference has the same sign in all three seeds, and each seed's own CI excludes 0.
- **The spread between training seeds is much larger than the within-run CI.**
  - The within-run bootstrap CI on HV has a half-width of 0.6–0.9 for every run.
  - The HV spread over the 5 task-LM seeds of a single run is at most 0.7 (see the per-seed table in `e3_tables.md`).
  - R-REBEL's HV differs by 20 points between training seeds.
  - The paper's CIs therefore measure how precisely one trained policy was evaluated. They do not measure how much the result depends on the training seed.

## 4. What happened in seed 1

![curves](e3_curves.png)

Left: test HV during training (500 sources × 20 λ, task-LM seed 0). Right: the dev reward that training logs every 500 steps (10 sources × 10 λ). Dev reward is noisy and is shown for trends only.

| Run | dev reward at step 500 | 1,000 | 1,500 | 2,000 | 3,000 | 4,000 | 6,000 | 12,000 |
|---|---|---|---|---|---|---|---|---|
| R-REBEL, seed 0 | 13.4 | 16.5 | 20.8 | 30.0 | 34.1 | 42.3 | 42.8 | 42.8 |
| R-REBEL, seed 1 | 14.7 | 15.2 | 15.2 | 15.3 | 15.3 | 15.2 | 15.6 | 15.7 |
| R-REBEL, seed 2 | 15.1 | 15.4 | 15.3 | 20.7 | 31.7 | 38.2 | 40.8 | 41.7 |

- **All three R-REBEL seeds start on the same plateau (dev reward about 15), and leave it at different times.** Seed 0 leaves it at about step 1,000 and seed 2 at about step 1,500. Seed 1 had not left it by step 12,000. Once a seed leaves the plateau, it reaches the same level: dev reward 42–43, test HV 64–65.
  - E5 saw the same plateau. With the HyperLoRA head at learning rate 1e-4, R-REBEL's dev reward stayed at 13–15 for 3,000 steps (E5 report).
- **Seed 1 learned to follow the floor, but not to raise style.**
  - Its expected content tracks τ closely: 28 at τ = 30, 42.5 at τ = 45, 57 at τ = 60, 72 at τ = 75, 86 at τ = 90. This gives the low calibration error of 3.2. It meets only 3 floors (τ = 0, 5, 10) because it lands 2–5 points below most of the others.
  - Its style falls almost linearly as content rises, and at every content level it is far below seeds 0 and 2.
- **Seed 1's policy never settled on a few prompts.**
  - At step 12,000 it emits a different prompt for almost every source: 500 distinct prompts for the 500 sources at τ = 30 and at τ = 50, and 479 at τ = 70.
  - Seeds 0 and 2 use 8–53 distinct prompts at the same floors.
  - At τ = 0 all three seeds concentrate on one prompt (98–100% of sources).
  - The prompts themselves are in `e3_tables.md`.
- **Checks that rule out a setup error:**
  - The seed-1 and seed-2 config dumps at the start of training are identical, except for `random_seed`, the run name and the output paths.
  - Neither log contains NaN or inf.
  - The run's only restart came at step 10,500, long after the stall began.
  - The final evaluation and the training-time dev evaluation agree: both show the stall.
- **GPU type.** Seed-1 R-REBEL ran entirely on H200 GPUs. Seeds 2 of both arms ran on RTX PRO 6000 Blackwell GPUs. Seed-1 GRPO's first cycle ran on the same H200 node type and trained normally. With one stalled run, I cannot tie the stall to the GPU type, and I cannot rule that out either.

My reading (not tested): R-REBEL Huber-std has an early plateau, and how long it stays there depends on the seed. The paper's seed 0 left it early. Estimating how often a run stays stuck for the whole budget would take more seeds (Section 7).

## 5. Compute

| Run | Cycle 1 (48 h limit) | Cycle 2 (restart from the last checkpoint) | GPU hours |
|---|---|---|---|
| R-REBEL, seed 1 | 19805501, H200, steps 0–10,500, 16.3 s/step | 19807069, H200, 10,500–12,000, 16.3 s/step | 54.5 |
| GRPO, seed 1 | 19805502, H200, 0–10,800, 15.9 s/step | 19807073, Blackwell, 10,800–12,000, 15.6 s/step | 52.9 |
| R-REBEL, seed 2 | 19805503, Blackwell, 0–11,400, 15.1 s/step | 19806996, Blackwell, 11,400–12,000, 15.1 s/step | 50.2 |
| GRPO, seed 2 | 19805504, Blackwell, 0–11,100, 15.5 s/step | 19807029, Blackwell, 11,100–12,000, 15.8 s/step | 51.6 |

- Seconds per step = wall time / checkpointed steps. This includes start-up, a dev evaluation every 500 steps, a checkpoint every 150 steps, and the few steps after the last checkpoint that were run again after the restart.
- Each run was restarted once (at the 48-hour limit).
- Final evaluations: 48 tasks (arrays 19807217, 19807250, 19807417, 19807424), 12–18 minutes each, 12.2 GPU hours in total.
- Total for E3: **about 222 GPU hours**:
  - training 209.2;
  - final evaluation 12.2;
  - the first, cancelled batch 0.3;
  - analysis 0.04.

  The brief estimated about 230.

## 6. Deviations and anomalies

1. **The first batch was cancelled.** The first E3 submission (19805491–19805494) was cancelled after about 5 minutes: a scratch cleanup had deleted part of the Python environment. The environment was rebuilt (phase-1 report), and the four runs were resubmitted from step 0.
2. **Fewer optimizer restarts than the paper's runs.**
   - The training code does not save the Adam state, so every restart begins with fresh optimizer moments (`AUDIT.md`, item 4).
   - The paper's `train_v6.slurm` uses 4-hour jobs, so its runs restarted many times. `AUDIT.md` describes each run as about 20 concatenated restarts.
   - Here each run restarted once, at step 10,500–11,400. This is the one systematic difference from seed 0. Seed 2 matches seed 0 closely despite it, and seed 1's stall began about 10,000 steps before its restart.
3. **GPU types.** Runs used H200 and RTX PRO 6000 Blackwell GPUs, and a run's two cycles were sometimes on different types. The paper's runs could also land on different GPU types: `train_v6.slurm` asks for a fast GPU only as a soft preference and accepts any GPU with at least 40 GB.
4. **Two evaluation tasks failed to launch.** Tasks 19807217_1 (on node b40x4-10) and 19807417_0 (on b40x4-03) were requeued and held by SLURM. I excluded those nodes, together with b40x4-02 and b40x4-08, which had failed earlier jobs, and released the tasks. Both then completed. This has no effect on the results.
5. **Learning-curve points use one task-LM seed.** The test HV at steps 1,500–10,500 uses task-LM seed 0 only, as the paper's learning curve does. Step 12,000 uses all 5.

## 7. Possible follow-ups (not run)

- **More R-REBEL seeds**, for example seeds 3 and 4, at about 53 GPU hours of training plus 3 of evaluation each. They would estimate how often a run stays on the plateau. Two more GRPO seeds would cost the same.
- **The Yelp multi-seed runs** (`rrebel_huber_std` and `grpo_ent`, seeds 1 and 2). The brief puts these on hold until the classifier arrives and Dongxin approves, at about 230 GPU hours.

None of these is in the brief's approved scope. Each needs approval first.

## Files

- In this folder:
  - `e3_summary.json`: every number above, including the frontiers, learning curves, dev curves and prompt statistics;
  - `e3_tables.md`: all tables with full CIs;
  - `e3_frontier.png` and `e3_curves.png`.
- On NVwulf scratch: checkpoints and evaluation outputs in `$NV_SCRATCH/outputs/nv_paradetox/`, and the training and evaluation logs in `$NV_SCRATCH/logs/` (job ids above).
- Scripts: `experiments/e3_analyze.py` (NVwulf) and `experiments/e3_report.py` (local).
