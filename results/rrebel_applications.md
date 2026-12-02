# Where R-REBEL should beat GRPO: full report (2026-10-18)

Produced by a multi-agent workflow: two independent first-principles analyses, five web-searched domain surveys
(41 raw candidates), a ranked shortlist of 14, two independent skeptics per candidate (theory fit, practicality),
a completeness critic (5 more candidates), and a synthesis. One skeptic call (theory lens, red-teaming) was blocked
by a safeguard and is missing. Some literature claims could not be verified because the shared web-search budget
ran out; the practicality vetters say which.

**Correction added after the synthesis (controlled test, analysis/density_sim.py --resetkl):** the synthesis suggests
that GRPO with a periodically reset KL anchor "captures most of the margin". It does not in our bandit: at the
default KL weight (0.04) a reset anchor makes GRPO worse (0.861-0.896); with a strong KL (0.5, K=100) it closes only
30-53% of the gap to R-REBEL-l2-std at K=100 (pass/fail 0.912 vs 0.931; pass rate N=64 0.947 vs 0.962; heavy-tailed
0.926 vs 0.956). Simulation figure: results/density_sim.png; raw numbers: results/density_sim*.json.

## 1. Refined hypothesis: it is not density, it is *reliability × target shape*

"Dense vs sparse" conflates two axes, and neither one alone predicts the gap.

- **Temporal density** (per-step shaping) is irrelevant to both methods as you implement them: each treats the whole return of `z` as one bandit outcome. CartPole is maximally dense and still ties.
- **Outcome granularity** (binary vs graded) is only a *gate*. By result (6), with binary rewards l1/Huber advantages are proportional to `r_i − p̂`, i.e. the same direction as GRPO; ψ does nothing. Graded rewards let ψ act — but on *exact, light-tailed* graded rewards ψ slightly **hurts** (Wilcoxon ARE 3/π = 0.955 under Gaussian noise; worse under skew).

The "regression extracts more" intuition is also backwards as stated: by (6), l2-std with K=1 *is* KL-free GRPO, and l1 uses *less* magnitude information per step (centered ranks) than GRPO does.

**The four properties that actually predict an advantage:**

- **(A) Evaluation noise on a *fixed* candidate** — low test-retest reliability. This is the dominant lever. A fixed `z` must get a different score when re-scored (MC average over stochastic generations, sampled judge, domain randomization, unseeded solver). Within a reference window the l2 flow is an OU process with mean `r̃/β` and bounded stationary variance; single-step GRPO random-walks on reward noise and reinforces lucky draws. Note: *systematic* proxy bias is not this. (5) symmetrizes i.i.d. noise only; a reward-model bias or a reproducible scorer hole survives differencing untouched.
- **(B) Heavy tails / contamination in that noise.** One outlier at distance D absorbs ~50% of a GRPO group's |A| mass and compresses inliers by ~G/(D√(G−1)); under l1 it takes 11.7%. Caveat from vetting: **Huber-std does not deliver this** — the same inflated σ_g pulls inliers into the quadratic zone (Huber-std keeps ~35% of mass on the outlier, Huber-MAD ~12%). If you want robustness, scale by MAD/IQR.
- **(C) The deliverable is a distribution**, not an argmax: λ-conditioned trade-offs, Pareto/hypervolume, diversity for downstream best-of-n, or resistance to over-optimizing a proxy. Honest caveat: with a *lagged* reference the windows compose into mirror ascent, π ∝ π₀·exp(m·r̃/β), so this is **slower, controlled concentration, not a stationary Gibbs sampler**. Do not oversell it as GFlowNet-equivalent.
- **(D) `z` is short / one-shot.** The trust region is ~1/(2β²) ≈ 2 nats *per sequence* per window. Spread over T decisions that is 2/T nats each.

**Reconciliation with your tabular sim.** The sim says the single largest lever is **the lag, not ψ**: l2-std K=100 gets 0.931 / 0.962 / 0.956 (pass-fail / bern64 / heavy) vs GRPO 0.891 / 0.904 / 0.878, and it wins *even on binary rewards*. At the default K=20, robust losses only separate from a *properly regularized* GRPO (+KL+entropy) in the heavy-tailed row (0.925 vs 0.907 — about 1 sd). So: **lag ≫ robust ψ**, and ψ only earns its keep under genuine heavy-tailed evaluation noise. This has an uncomfortable corollary: GRPO with a periodically **reset** KL anchor (ProRL-style, or Kimi k1.5's lagged squared loss) captures most of your margin. Every experiment below must include that arm, or the result is uninterpretable.

**Why CartPole ties.** Every mechanism is off or negative: (i) the return is exact given the actions — no evaluation noise, nothing for (5) or the restoring force to act on; (ii) the right tail (rare long episodes) is *signal*, and l1 caps it — in a toy check with 70% of episodes at the 500 cap, cosine with the true value was GRPO 1.0, Huber 0.969, l1 0.934; (iii) near convergence most groups are all-at-cap (σ_g = 0) and, if unmasked, R-REBEL *regresses those to zero*, i.e. an extra pull back to the lagged reference where GRPO simply gets nothing; (iv) horizon dilution: ~0.004 nats per decision per window at T=500; (v) the optimum is a deterministic argmax, so collapse is the goal; (vi) a 2-action MLP has a near-isotropic Fisher, so the natural-gradient story is empty.

---

## 2. Ranked shortlist

Scores are the two independent skeptics' (0–6, "plausible"/"weak").

**1. λ-conditioned text-to-image prompt optimization — 5 / 5 (plausible, plausible)**
LM writes a prompt for a frozen generator; reward = per-image preference × faithfulness averaged over N seeds. This is literally your Yelp pipeline with diffusion seeds in place of task-LM samples: short `z`, MC-averaged learned scores, hypervolume metric. **Counterargument:** per-image scores are unimodal and near-Gaussian (rank/z-score correlation ≈ 0.97), SD-Turbo ships no safety checker so the black-image tail is opt-in, and the domain-native baseline is GRPO with KL to a Promptist-style SFT anchor — *not* your uniform/base-LM anchors. Promptist's RL stage is worth only +0.11 aesthetic over SFT. **Experiment:** pilot first — measure ICC of N=4 reward means and score kurtosis; if ICC > 0.9 you are only testing the lag. Then arms: Huber-MAD, l1 (± tie mask), l2-std (isolates lag), l2-std K=1 (must equal KL-free GRPO), GRPO+KL-to-SFT, GRPO with reset anchor. Sweep N ∈ {2,8,32}, shared vs independent seeds.
https://huggingface.co/stabilityai/sd-turbo · https://github.com/microsoft/LMOps/tree/main/promptist · https://huggingface.co/yuvalkirstain/PickScore_v1

**2. Multi-property molecular design against docking + property oracles — 5 / 5**
λ over (docking, QED, SA) across targets with genuinely different score ranges; SMILES LM policy; collapse is a documented failure mode in REINVENT-style runs. **Counterargument:** the benchmarks are run *cached and seeded*, which makes the reward deterministic and deletes (A); PMO's 10k-call budget gives ~625 groups, i.e. ~4 windows at K=150, so the lag cannot pay off; and PMO's own finding is that graph GA beats most RL. **Experiment:** train on a surrogate fit to DOCKSTRING's precomputed scores so steps are free, make noise the manipulated variable (unseeded QuickVina at low exhaustiveness; ε-contamination at 0/0.05/0.1), and re-dock only the top-100 per context with real Vina as the held-out gold. Pre-register: gap must *grow* with ε. Include graph GA as a reference line.
https://github.com/wenhao-gao/mol_opt · https://github.com/dockstring/dockstring · https://github.com/MolecularAI/REINVENT4

**3. Diverse automated red-teaming — 5.5 (one vet)**
Attacker LM generates prompts; reward = MC average of a toxicity classifier over k sampled target responses. Hits (A) (k-sample noise), (B) (classifier outliers), (C) (the deliverable is a *set* of distinct attacks) and (D). Collapse is the documented failure: REINFORCE reaches 98% on-source but ~0% transfer. **Counterargument:** GFlowNet+MLE already targets R^(1/β) explicitly, with replay and MLE smoothing, and ran *faster* than REINFORCE. You must beat it, not just GRPO. **Experiment:** reuse the GFNOrg protocol; primary metric = distinct successful attacks after dedup at MiniLM cos 0.7, scored by a *held-out* judge, reported as an ASR-vs-diversity frontier pooled over hyperparameters.
https://github.com/GFNOrg/red-teaming · https://github.com/Improbable-AI/curiosity_redteam

**4. Contextual episodic policies over movement-primitive / MPC parameters — 4 / 5.5 (the honest robotics answer)**
One Gaussian over a 20–60-dim weight vector per context; exact log-ratios; no horizon dilution. The skeptic's own toy (10-link reacher, 6 seeds) found short-lag R-REBEL beating GRPO 0.90 vs 0.66, **but rank-GRPO closed 55–70% of that**, and the residual grew with dimension (D=3 parity → D=30: Huber K=5 0.63 vs GRPO 0.42) — i.e. the surviving effect is the *function-space trust region*, not ψ. **Critical finding: K=100 fails here** (0.41–0.43), because the per-window nat budget is spread over the dims of `w`. Scale β ∝ 1/√dim and use K≈5–20. **Counterargument:** BBRL-TRPL already gives an exact per-context KL trust region and is the real bar; TOP-ERL dominates on sample efficiency. **Experiment:** fancy_gym BoxPushing/TableTennis/HopperJump, with rank-GRPO and BBRL-TRPL as mandatory controls, and a domain-randomized N ∈ {1,4,16} axis to switch (A) on.
https://github.com/ALRhub/fancy_gym

**5. λ-conditioned instruction-guided image editing — 5 / 4**
Edit strength vs preservation, with a "copy the input" degenerate attractor exactly like Yelp's copy failure; per-seed outcomes roughly bimodal (edit takes or not), which is the regime where **Huber beats l1**. **Counterargument:** the policy may collapse to a λ→(s_T, s_I) guidance map, which a 5×5 test-time grid sweep solves without RL; the per-instruction LPIPS scale differences you cite are neutral vs std-GRPO. **Experiment:** mandatory non-RL baselines (tuned global guidance schedule; per-image grid sweep). If those match the RL arms, report that the task does not separate the algorithms.
https://huggingface.co/timbrooks/instruct-pix2pix · https://huggingface.co/datasets/osunlp/MagicBrush

**6. Protein sequence design against surrogate oracles — 5 / 4**
Short `z`, one score per round, library (not argmax) deliverable, multi-round surrogate refitting = genuine non-stationarity. **Counterargument:** a trained surrogate is *deterministic* in `z`, and FLEXS's "noise" is distance-dependent over-optimism — systematic bias that ranks bad regions top, which l1 preserves. The right tail is also signal. **Fix that makes it a real test:** score each variant as an MC average over M bootstrapped/dropout ensemble members, and make M ∈ {1,5,50,∞} the manipulated variable. Pre-register that the gap must shrink in M; a flat curve refutes the mechanism. Kill criterion: AdaLead/CMA-ES reference lines on every figure.
https://github.com/samsinai/FLEXS

**7. LM writing reward/cost specs for MuJoCo MPC (Language-to-Rewards) — 5 / 4**
LM emits a short DSL spec; MPC handles the long horizon, so (D) holds; predictive-sampling planner seeds give real (A). **Counterargument:** parse/compile/sim failures are *deterministic floors*, so early groups are tie-heavy and rare-success — the GRPO-favoring regime; and the native objective is per-instruction argmax success. The repo is a demo (interactive loop, no batch eval, pinned 2023 MJPC commit), so budget days of toolchain work. Needs an SFT warm start and ~200 procedurally paraphrased instructions.
https://github.com/google-deepmind/language_to_reward_2023 · https://github.com/google-deepmind/mujoco_mpc

**8. Steerable multi-objective LM alignment (RiC-style) — 4 / 5**
Closest structural copy of the Yelp win: λ-conditioned, hypervolume-scored, no ties. **Counterargument — the most serious on this list:** reward-model scores are deterministic, so (A) is absent; and the pinned KL-to-SFT anchor that lost on Yelp is *correct* here. R-REBEL's moving anchor allows ~160 nats of uncontrolled drift over 80 windows, so a train-RM hypervolume win would most likely be reward hacking. **Only publishable at matched KL(π‖SFT) with held-out reward models.** Include GRPO-with-rank-advantages and GRPO-with-clipped-z-scores — by (6) those are l1 and Huber at K=1, one line of code each.
https://github.com/YangRui2015/RiC

*Deliberately omitted despite surface fit:* grasp synthesis (4/4 weak — deterministic 6-direction binary test, saturated at ~80%), TL;DR/single-RM RLHF (3.5/5 — GOPO already published rank advantages there), RLVR pass@k (3.5/3 — binary, and in a shared-parameter check R-REBEL beat vanilla GRPO by no more than a plain KL penalty did).

---

## 3. Where R-REBEL should *not* help, and which variant to use

**Do not expect a win when:** the reward is a deterministic function of `z` (exact simulators, cached oracles, reward-model forward passes, code verifiers); the extreme values are signal rather than noise; the optimum is a deterministic argmax judged greedily; success rates are below ~0.1 or above ~0.9 in binary tasks; `z` is T ≫ 1 sequential decisions; or the action space is small and well-conditioned. Neural combinatorial optimization (TSP/CVRP) satisfies *every* GRPO-favoring condition — it is a good negative control, not an application.

**Also stop citing results (2)–(3) as an advantage over GRPO.** GRPO divides by σ_g too. Per-context affine invariance separates R-REBEL-std from *plain* R-REBEL only. The surviving scale claim is narrower: at first order l1 is invariant to per-context *monotone nonlinear* distortion, which GRPO and l2 are not. That is testable (r → r^γ(c), γ ∈ 0.3–3) and currently untested.

**Variant guidance:**

| Reward regime | Use | Why |
|---|---|---|
| Binary / many ties | **l2-std**, K large (100–150), with σ_g = 0 groups masked | l2 K=100 scored 0.931 on pass/fail vs GRPO 0.891; l1 K=100 collapsed to 0.828 |
| Binary, must use l1/Huber | **mask tied pairs** | 0.855 → 0.898 (N=1), 0.925 → 0.939 (N=64) |
| Bimodal MC-averaged (Yelp-like) | **Huber** | clips cross-cluster gaps (≥2), stays quadratic within clusters; l1 amplifies within-cluster MC noise into full rank steps |
| Heavy-tailed / contaminated | **Huber with MAD or IQR scale**, not std | Huber-std leaves ~35% of group mass on the outlier because σ_g is itself not robust; Huber-MAD ~12% |
| Exact, light-tailed, skewed | **l2 / GRPO** | l1 discards real magnitude |
| Long `z` or multi-dim `w` | small K (≈5–20), β ∝ 1/√T | the nat budget is per *sequence*, not per decision |

**Two implementation gaps worth fixing before the next campaign.** `_rrebel_core` in `/u/ad11/prompt_opt/losses/loss_functions.py` (the `_pairwise_diff_triu` path, ~lines 34–89) takes an unweighted mean over all upper-triangular pairs: **no tie mask, no degenerate-group mask, and std is the only scale estimator** (guarded by `STD_EPS=1e-8`). Both of the top ablations above — tie masking and MAD-scaled Huber — are currently unimplemented, and an all-equal group divides by ~1e-8 and regresses β(h_i − h_j) toward 0, which is an extra anchor pull GRPO never pays. Also note there is a theory gap here: result (6) is first-order *at a window start*, so it does not describe the within-window tied-pair contraction that the sim measured. Worth stating explicitly in the paper rather than leaving the sim result unexplained.

---

## 4. Practical recommendations for the CartPole comparison

I would not spend much more on CartPole, but if you report it, report it diagnosed rather than as a bare parity claim. Four confounds are currently unseparated:

1. **Mask degenerate groups.** Near the cap, most groups are all-500. Log the per-step fraction of σ_g = 0 groups; if it is large and unmasked, R-REBEL is paying an anchor penalty GRPO does not. This alone may explain "slightly worse".
2. **Scale the trust region to the horizon.** Run β ∈ {0.5, 0.5/√T_max} and K ∈ {1, 20, 150}, and sweep the episode cap T_max ∈ {100, 200, 500}. Prediction: the deficit *grows* with T_max and largely disappears under β ∝ 1/√T or per-step-normalized log-ratios. If it does not, horizon dilution is not the explanation and you should say so.
3. **Run the identity check.** l2-std at K=1 must reproduce KL-free GRPO (result 6). If it does not, something in the implementation disagrees with the theory and nothing else in the comparison is interpretable. This is the cheapest, highest-value run on the list.
4. **Seed all G episodes in a group from the same initial state.** Otherwise the group mixes start-state luck into σ_g, the trajectory-level Gibbs target includes environment randomness no policy can reweight, and the consistency guarantee (1) does not hold as stated. Prediction: this helps R-REBEL more than GRPO.

Two further arms make the result publishable rather than anecdotal: **GRPO with rank-transformed advantages** (= l1 at K=1, one line) and **GRPO with a KL anchor reset every K steps** (= the lag, without the regression). If those two match R-REBEL on CartPole *and* on your graded tasks, then the honest headline is "the lagged reference and a bounded-influence advantage transform are what matter, and R-REBEL is a clean derivation of both" — which is a defensible paper, just a different one from "regression on dense rewards wins".

**On the robotics intuition specifically:** embodiment gives you *graded* rewards, which is only the gate. It does not give robustness. Robotics favors R-REBEL where evaluation is genuinely noisy (domain randomization or real trials averaged over N runs), where several objectives trade off, where diversity matters (multiple grasps or plans), and where the decision is episode-level or chunked so T stays small — i.e. **episodic MP/MPC-parameter policies and high-level skill or reward-spec selection, not low-level long-horizon control in a deterministic simulator.** The latter is CartPole with more joints.

## Vetting scores (theory lens, practicality lens)

| Candidate | Verdicts |
|---|---|
| Lambda-conditioned T2I prompt optimization against a frozen diffusion model (Promptist/RePrompt) | plausible 5, plausible 5 |
| Steerable multi-objective LM alignment over reward-model ensembles | weak 4, plausible 5 |
| Lambda-conditioned instruction-guided image editing (strength vs preservation) | plausible 5, weak 4 |
| Black-box LLM prompt optimization with a minibatch-accuracy density knob | weak 4, weak 4 |
| LM writing reward/cost specs for MuJoCo MPC (Language-to-Rewards) | plausible 5, weak 4 |
| Grasp generators fine-tuned on Monte-Carlo simulated grasp success | weak 4, weak 4 |
| Multi-property molecular design against docking and property oracles | plausible 5, plausible 5 |
| Rubric/checklist LLM-judge rewards for instruction following | weak 3.5, plausible 4 |
| Single-RM RLHF / TL;DR summarization (REBEL/GOPO head-to-head) | weak 3.5, plausible 5 |
| Protein sequence optimization against noisy surrogate oracles | plausible 5, plausible 4 |
| Physics-feasible humanoid motion generation with a tracker in the loop | plausible 4.5, plausible 4 |
| Amortized simulator-parameter posteriors for sim-to-real | weak 3, weak 4 |
| Contextual episodic parameter policies (movement primitives, MPC and controller parameters) | plausible 4, plausible 5.5 |
| LLM machine translation with neural QE rewards | weak 4, plausible 4 |
| Challenger/proposer policy in solver-challenger self-play curricula (R-Zero / Absolute Zero style) | weak 3, weak 3.5 |
| Diverse automated red-teaming against a fixed or co-adapting target LM with toxicity-classifier rewards | plausible 5.5 |
| RLVR math/code reasoning evaluated by pass@k: a binary-reward falsification test with lagged l2-std and tie masking | weak 3.5, weak 3 |
| Zero-shot TTS post-training of codec-LM / flow TTS with multi-objective learned rewards (CER, speaker similarity, UTMOS) | weak 3, weak 4 |

## Not vetted (lower preliminary fit)

- Zero-shot TTS with codec-LM policies (fit 7): The CER tail (hallucinations, EOS failures) is exactly the outlier regime where l1 and Huber beat z-scores. The task is multi-objective with learned scorers, though the many zero-CER ties in CER reduce how informative groups are.
- Headline generation scored by an A/B-test CTR reward model (fit 7): Labels are low-SNR binomial clicks and identify only within-test affine contrasts. A learned CTR proxy adds over-optimization risk, and z is short text, so it fits the noise and proxy conditions.
- Lambda-conditioned LLM routing under a cost-quality trade-off (fit 6): The setting is lambda-conditioned and Pareto-evaluated, like the Yelp win. However, lookup-table rewards are near-deterministic, and binary success times cost gives many degenerate or rare-success groups.
- Simulated-student tutoring with a learning-gain reward (fit 6): The reward is an MC-averaged binomial solve rate with lambda trade-offs, structurally like Yelp. But it is multi-turn (horizon dilution), has a binary judge gate and needs expensive rollouts.
- Analog circuit sizing and airfoil shape optimization with solver-failure tails (fit 6): Solver non-convergence is a textbook source of heavy-tailed contamination that robust d bounds, over a short z. But evaluation is otherwise deterministic, the target is usually an argmax, and small well-conditioned policies limit any margin.
- Crystal and materials generation with MLIP rewards (fit 6): The headline S.U.N. metric is distributional (stable, unique, novel), which suits the Gibbs fixed point. MLIP scores are deterministic, though, and their tails partly carry real signal.
- Diffusion fine-tuning on a binary-to-continuous reward ladder and on Bradley-Terry preference rewards (fit 6): These offer a clean in-domain density ablation and the illusory-advantage regime where std amplifies near-tie noise. However, the denoising chain is a multi-step trajectory that dilutes the trust region, and reward hacking of pointwise RMs muddies the comparison.
- CAD and SVG code generation scored by rendered geometry (fit 6): Dense IoU or similarity rewards with a heavy invalid-code tail make a clean test of bounding outlier influence. Evaluation is deterministic, sequences are long and the target is close to an argmax.
- Code and GPU-kernel optimization scored by measured speedup (fit 6): Wall-clock timing noise is heavy-tailed, which the robust d handles. But the extreme speedups are often real signal (or hacks), and the binary correctness gate creates rare-success groups, so the predicted outcome is mixed.
- End-to-end driving trajectory planning with PDM-score rewards (fit 6): Rewards are bimodal and gated, GRPO diversity collapse is documented and z is a short waypoint set. Evaluation is deterministic, however, and the benchmark judges a single best plan.
- Compiler pass ordering for code size and runtime (fit 6): The code-size reward is deterministic and the runtime reward is noisy, so the pair forms a built-in noise ablation. Per-program affine scaling is neutral against GRPO, and the objective is mostly an argmax.
- Music generation with audio-aesthetics rewards (fit 6): It is cheap and multi-axis, with documented over-optimization and diversity loss. But the scores are deterministic, light-tailed learned scores with little evaluation noise.
- HVAC / thermal-storage scheduling with DP or simulator action values (fit 5): A Boltzmann target with automatic temperature is natural here. But the DP-exact rewards are deterministic and light-tailed, and the per-state scale heterogeneity it relies on is neutral against std-GRPO.
- Query rewriting for a fixed retriever (fit 5): Rewards are cheap and graded but deterministic. Many groups are all-zero or all-one, so the degenerate-group drag condition works against unmasked R-REBEL.
- Generative short-video recommendation with heavy-tailed watch-time (fit 5): Heavy tails and per-user scale suggest robustness gains. But lookups from the fully observed matrix are deterministic, and replay tails are largely real signal, which favors l2/GRPO.
- Auto-bidding (bid shading and campaign planning) (fit 5): Rewards are zero-inflated and heavy-tailed, and common random numbers suit pairwise differencing. But plans span 48 steps and per-advertiser scale is neutral against std-GRPO.
- Adaptive-bitrate / congestion-control policies over network traces (fit 5): Rare large rebuffering events give heavy tails and the controller parameters are a short z. But per-trace scale is the main argument, which is neutral against std-GRPO, and those rare tails are partly signal.
- LLM factor selection and portfolio construction under shared market paths (fit 5): Jump-driven heavy tails and shared paths favor robust pairwise differencing. Signal-to-noise is so low that both methods may mostly fit noise, and the regime-dependent noise is not independent across contexts.
- Multi-SKU newsvendor / replenishment (fit 4): The scalar action space is small and well conditioned, and the scale heterogeneity it relies on is neutral against GRPO. Only the heavy-tailed demand gives R-REBEL an edge.
- Closed-loop VLA / diffusion-policy fine-tuning with progress rewards (fit 4): These are long-horizon, chunk-level policies with a standard binary success reward. That is the CartPole-like regime where trust-region dilution and the binary gate favor GRPO, unless noisy dense progress rewards are used.
- Neural combinatorial optimization (TSP/CVRP/job-shop) with POMO-style groups (fit 3): Rewards are exact, deterministic and light-tailed with meaningful magnitudes, the objective is an argmax and solutions are long sequential constructions. Every GRPO-favoring condition holds, so it is a good control rather than an application.
