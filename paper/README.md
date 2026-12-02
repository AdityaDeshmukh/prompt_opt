# Paper: Scale-Free Reinforcement Learning for Conditioned Multi-Objective Language Models

General draft in NeurIPS 2025 style (9-page body + appendix), rewritten
2026-12-02 from the single-task draft (commit d3801ba; `git show
d3801ba:paper/main.tex` for the old version).

## Build

```bash
cd paper && make          # pdflatex, bibtex, pdflatex x2 -> main.pdf
make results              # regenerate every table/figure/number from data, then build
make clean
```

- `neurips_2025.sty` is the official style. Default build = general draft
  (`preprint` option: authors shown, no line numbers, no checklist). For a
  NeurIPS submission set `\submissiontrue` at the top of `main.tex`: anonymous,
  line numbers, and `sections/checklist.tex` appended. `[final]` for camera-ready.
- `environ.sty` here is a **local minimal stand-in** (the cluster's TeX Live
  lacks the CTAN package, which the NeurIPS style loads for its `ack`
  environment). Delete it wherever `environ` is installed.
- Toolchain: `pdflatex` + `bibtex`; no `latexmk`, `algorithm2e`, `cleveref`,
  `pgfplots`. Check `kpsewhich <pkg>.sty` before adding a package. Preview a
  page with `gs -sDEVICE=png16m -r80 -dFirstPage=N -dLastPage=N -o p.png main.pdf`.
- Check the page limit after edits: `\newlabel{sec:conclusion}` in `main.aux`
  must be on page <= 9 and the section must end there.

## Structure

| Section | File | Evidence |
|---|---|---|
| 1 Intro (+ Fig. 1, four tasks) | `sections/intro.tex` | `analysis/multitask_summary.py` |
| 2 Problem, expectation vs per-sample floor | `sections/setup.tex` | `tst_score.py` |
| 3 R-REBEL, GRPO baseline | `sections/method.tex` | `losses/` |
| 4 Theory | `sections/theory.tex` (proofs: `appendix.tex` A-B) | `analysis/theory_checks.py`, `theory_std/checks.py` |
| 5 Experiments | `sections/experiments.tex` | `analysis/full_eval.py`, `multitask_summary.py`, diagnosis + probe scripts |
| 6 Related work | `sections/related.tex` | `refs.bib` (every entry verified) |
| 7 Limitations, conclusion | `sections/conclusion.tex` | |
| Appendix A-J | `sections/appendix.tex` | |

Theory in Section 4 merges the old draft's results with the standalone note
`theory_std/rrebel_std_theory.tex` (finite-group target, scale-free rate,
separation from REBEL, G=2 = online IPO, natural GRPO, reliability, agnostic
bound). The note remains the long-form reference.

## Where the numbers come from: nothing is typed by hand

Every result in the prose is a macro written by a script, loaded in `main.tex`.
Prefixes: `\w` Yelp/expectation floor (campaign v5), `\v` Yelp/per-sample floor
(v4), `\tox` `\frm` `\shk` ParaDetox/Formality/Shakespeare (v6), `\mt`
cross-task, `\dg` per-sample-floor diagnosis, `\sim` multiplier simulation,
`\ex` per-rewrite audit, `\s` reward-scale probe. Campaign names (v3-v6) are
internal; they must not appear in the PDF (figure titles included).

```
results/<c>/<c>_<arm>_seed0/test_full/output.step.<N>.seed<S>.json  <- slurm/eval_full.slurm
  -> analysis/full_eval.py --campaign {v4,v5,v6_paradetox,v6_formality,v6_shakespeare_xu}
       -> tables/{full_results,pairwise,prompts}_<c>.tex, tables/<c>_numbers.tex, figures/*_<c>.pdf
       (v5 also writes figures/compare_v4_v5.pdf)
  -> analysis/multitask_summary.py -> tables/multitask_main.tex, multitask_numbers.tex (\mt...),
                                      figures/multitask_frontiers.pdf, results/multitask_summary.json
results/v4/frontier_probe/*.npz -> frontier_diagnosis.py, reward_design.py, diagnosis_macros.py (\dg)
                                -> constraint_sim.py (\sim, tables/constraint_sim.tex)
results/examples/*.json         -> example_table.py (\ex, tables/{example,outcomes}.tex)
results/v4/reward_scale_probe   -> reward_scale_analysis.py (\s, figures/reward_scale.pdf)
results/v3_wandb_export.json    -> paper_results.py --tex (tables/main_results.tex, App. H)
```

Run analysis with `/u/ad11/miniconda3/envs/prompt_opt_v3/bin/python` (numpy 2.x);
the `prompt_opt` env's numpy 1.26 lacks `np.trapezoid`.

## Read this before trusting a number

1. One training run per (method, task). Test intervals cover sentences and
   evaluation seeds, not training seeds; the limitations section says so.
2. The three-seed replication (App. H) is a 10-sentence development-set
   evaluation under the per-sample floor; its checkpoints were lost to a
   scratch purge. It is supporting evidence only.
3. The per-sample-floor (v4) policies were evaluated with the legacy top-3
   decoder; the expectation-floor policies with sampled prompts. App. F
   quantifies why the comparison does not hinge on this.
4. The per-rewrite audit (Table 2) exists for Yelp only.
5. Final checkpoints of the four-task runs live in `results/v6_*/*/ckpt.latest.pth`
   (home); the copies on /scratch were purged in Nov 2026.
