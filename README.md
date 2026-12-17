Repo contains code for multi-objective prompt optimization (applied on the Yelp dataset).
Algorithms developed can also be applied to multi-objective model alignment.

<img width="1006" height="442" alt="workflow" src="https://github.com/user-attachments/assets/482e32e9-b24a-4529-a81c-b16d49f52cf9" />

## Known issue: GRPO sampler mismatch (fixed 2026-12-17)

The paper's GRPO arms, `grpo_ent` and `grpo_baseref` in `slurm/grpo_arms.sh`, sample tokens from the policy's top 200 (`top_k=200`). But GRPO's policy-gradient log-probs were computed over the full ~50k-token softmax. So the gradient did not match the distribution that was actually sampled, and this badly weakened GRPO.

- **Fix.** `grpo_logp_topk` now defaults to the sampler's `top_k`, which renormalises log-probs over the sampled support. Any new `algo=grpo` run is consistent unless it explicitly sets `grpo_logp_topk=0`.
- **Reproducibility.** `grpo_ent` and `grpo_baseref` pin `grpo_logp_topk=0` so that the v3–v6 runs stay reproducible. They now print a `WARNING` at start-up. **Don't use them as the GRPO baseline in new experiments.**
- **Use `gs_trl200` instead.** It is TRL's default GRPO (no KL) on the same top-200 sampler, and it was the best of the 8 standard GRPO variants in the Yelp screen (`results/grpo_check_screen.json`).
- **Effect on Yelp** (test hypervolume, training seed 0):

  | | step 4,500 | step 12,000 |
  |---|---|---|
  | `gs_trl200` (fixed GRPO) | 50.1 | 51.2 |
  | R-REBEL Huber | 48.0 | 52.7 |

  The paper's original GRPO was about 43. At 12,000 steps R-REBEL Huber is ahead of the fixed GRPO by +1.5 HV [+1.2, +2.0] (`results/grpo_check_extension.json`).
- **What is affected:** every GRPO number from `grpo_ent` or `grpo_baseref`, including any experiment that compares against them.
- **What is not affected:** the R-REBEL arms, and `mo_llm/`, which uses TRL's GRPO.

## Style classifiers (Git LFS)

The two classifiers that aren't on the Hugging Face Hub are tracked with Git LFS (~850 MB). Install [git-lfs](https://git-lfs.com) and run `git lfs pull` after cloning.

- `style_classifiers/yelp-bert-base-uncased-train/`: the Yelp sentiment classifier released with RLPrompt (Deng et al., 2022). It uses the `bert-base-uncased` tokenizer (`style_tokenizer` in `tst_config.yaml`).
- `style_classifiers/shakespeare-xu-bert-base-cased/`: a Shakespeare-vs-modern classifier trained on the Xu et al. (2012) data with `analysis/train_style_classifier.py` (test accuracy 92.4%; see `train_report.json`). `slurm/tasks.sh` now finds it relative to the repo, so it works in any checkout.

The ParaDetox and formality classifiers are loaded from the Hugging Face Hub.
