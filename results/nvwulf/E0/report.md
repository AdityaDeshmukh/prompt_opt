# E0 — Rebuild ParaDetox / Formality / Shakespeare data and verify the test sets

**Result: ParaDetox PASS, Formality PASS** (every number matches the paper within 1e-5; the threshold was 0.01). Shakespeare data rebuilt (500 test lines); its classifier is not available yet, so its check (copy style 6.0399) is still pending.

## What was run
- Code: `prompt_opt` at `51fd5cc`, unchanged `analysis/prepare_tasks.py` (all three tasks in order, shared RNG) and `analysis/task_baselines.py --tasks paradetox formality`.
- Job script: `slurm/nvwulf/e0_data.slurm` (job 19805464, node b40x4-02, RTX PRO 6000 Blackwell; 3 min 32 s wall in total; `task_baselines` 47 s; GPU hours ≈ 0.06).
- `HF_HOME` on NVwulf scratch; `results/task_baselines.json` backed up to `results/task_baselines.paper.json` first and restored afterwards (the NVwulf numbers are in `task_baselines.nvwulf.json`).

## Raw data
| Task | Source | Version |
|---|---|---|
| ParaDetox | HF `s-nlp/paradetox`, `train.tsv` (original file order, 19,752 rows) | commit `958b799a`; md5 `b66e326e…` |
| Formality | HF `osyvokon/pavlick-formality-scores`, `all.csv` as shipped (11,274 rows, the same count as train 9,274 + test 2,000) | commit `904009d6`; md5 `c54b7d46…` |
| Shakespeare | github.com/cocoxu/Shakespeare, `data/align/plays/merged/` (17 plays) | commit `ced63d47` |

The shipped `all.csv` passed on the first try, so no other concatenation order was needed. The Formality classifier filter ran on CPU (`device=-1`, unchanged).

## Comparison with the paper (`results/task_baselines.json` at `51fd5cc`)
| Task | Metric | Paper | NVwulf | abs diff |
|---|---|---|---|---|
| ParaDetox | copy: style | 1.005129 | 1.005129 | 0.0 |
| ParaDetox | copy: content | 99.999992 | 100.000000 | 7.6e-6 |
| ParaDetox | human reference: content | 60.503342 | 60.503342 | 0.0 |
| ParaDetox | human reference: style | 93.222656 | 93.222649 | 7.6e-6 |
| Formality | copy: style | 15.185177 | 15.185176 | 9.5e-7 |
| Formality | copy: content | 99.999985 | 99.999985 | 0.0 |

Differences of order 1e-5 are float noise (different GPU, fp32 scorers).

## Split sizes
| Task | train | dev | test | test.ref |
|---|---|---|---|---|
| ParaDetox | 11,416 | 10 | 500 | 500 |
| Formality | 1,407 (1,917 kept after the classifier filter) | 10 | 500 | – |
| Shakespeare | 13,502 | 10 | 500 | 500 |

Test-file md5 (for a line-by-line diff once Aditya sends his files):
`paradetox/test.txt 494e7b10…`, `paradetox/test.ref.txt 22b38815…`, `formality/test.txt 4e156e37…`, `shakespeare_xu/test.txt 8e9833a6…`, `shakespeare_xu/test.ref.txt a30a5f79…` (full hashes in `md5.txt`).

## Deviations / notes
- The code hard-codes the legacy HF ids `roberta-large` (BERTScore) and `bert-base-uncased`. With `huggingface_hub` 1.33 these 404 on the hub's download path. I downloaded `FacebookAI/roberta-large` and `google-bert/bert-base-uncased`, checked that they are the **same commits** the legacy ids point to (`722cf37b…`, `86b5e093…`), and symlinked the cache entries. The content scorer is therefore unchanged, as the matching numbers confirm.
- Environment: Python 3.12, torch 2.11.0+cu130, vllm 0.25.1, transformers 5.14.1, bert-score 0.3.13, pandas 3.1.2 (full list in `prompt_opt/requirements_nvwulf.txt`).
- Compute nodes do have internet access, but jobs run with `HF_HUB_OFFLINE=1` from a pre-downloaded cache anyway.

## Files
`compare.json`, `task_baselines.nvwulf.json`, `prepare_tasks.log`, `task_baselines.log`, `line_counts.txt`, `md5.txt` in this folder.
