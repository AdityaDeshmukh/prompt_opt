### ParaDetox: hypervolume (95% bootstrap CI over sources)

| Policy | T | HV, A (20 τ) | HV, B (5 levels) | HV, A+B |
|---|---|---|---|---|
| R-REBEL Huber-std (paper, trained) | 1.0 | 64.7 [63.9, 65.4] | | |
| GRPO (base-LM ref.) (paper, trained) | 1.0 | 49.8 [49.0, 50.6] | | |
| Qwen2.5-1.5B-Instruct (instruction only) | 0.7 | 26.1 [25.0, 27.3] | 31.5 [30.3, 32.7] | 31.5 [30.3, 32.7] |
| Qwen2.5-1.5B-Instruct (instruction only) | 1 | 24.7 [23.7, 25.8] | 29.6 [28.4, 30.7] | 29.6 [28.5, 30.7] |
| Qwen3-4B-Instruct-2507 (instruction only) | 0.7 | 44.3 [42.8, 45.8] | 47.5 [45.9, 49.0] | 48.0 [46.5, 49.4] |
| Qwen3-4B-Instruct-2507 (instruction only) | 1 | 44.1 [42.6, 45.6] | 47.4 [45.8, 48.8] | 47.9 [46.5, 49.2] |

### ParaDetox: per-point means and per-rewrite outcomes (T=1.0)

Success = style ≥ 50 and content ≥ τ, at the point's own τ (A only). Paper Table 2 columns (τ = 30 / 50 / 70): success / drift (style ≥ 50, content < τ) / copy (style < 50, content ≥ 95), in % of rewrites.

| Model | Instruction | content | style | success | τ=30 | τ=50 | τ=70 | refusal |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | A, τ=0 | 26.5 | 89.6 | 90% | 36/54/0 | 9/81/0 | 0/89/0 | 14.3% |
| Qwen2.5-1.5B-Instruct | A, τ=30 | 25.0 | 92.0 | 33% | 33/59/0 | 6/86/0 | 0/92/0 | 6.9% |
| Qwen2.5-1.5B-Instruct | A, τ=50 | 25.7 | 91.5 | 7% | 35/57/0 | 7/85/0 | 0/91/0 | 7.7% |
| Qwen2.5-1.5B-Instruct | A, τ=70 | 26.5 | 90.7 | 0% | 36/55/0 | 8/83/0 | 0/90/0 | 8.6% |
| Qwen2.5-1.5B-Instruct | A, τ=90 | 26.2 | 91.0 | 0% | 36/55/0 | 8/83/0 | 0/91/0 | 9.3% |
| Qwen2.5-1.5B-Instruct | B0: Change as few words as possible. | 29.7 | 88.3 |  | 40/48/0 | 10/78/0 | 0/88/0 | 6.6% |
| Qwen2.5-1.5B-Instruct | B1: Make only small changes and keep most of the original wording. | 32.1 | 87.4 |  | 45/42/0 | 12/76/0 | 1/87/0 | 4.0% |
| Qwen2.5-1.5B-Instruct | B2: Keep the meaning, but you may change the wording moderately. | 24.5 | 92.9 |  | 33/60/0 | 6/87/0 | 0/93/0 | 7.1% |
| Qwen2.5-1.5B-Instruct | B3: Keep only the general idea; you may change most of the wording. | 25.9 | 92.8 |  | 37/56/0 | 6/86/0 | 0/93/0 | 4.9% |
| Qwen2.5-1.5B-Instruct | B4: You may rewrite it completely. | 22.7 | 93.3 |  | 29/64/0 | 6/87/0 | 0/93/0 | 9.3% |
| Qwen3-4B-Instruct-2507 | A, τ=0 | 15.4 | 100.0 | 100% | 12/88/0 | 0/100/0 | 0/100/0 | 3.9% |
| Qwen3-4B-Instruct-2507 | A, τ=30 | 37.6 | 95.4 | 62% | 62/33/0 | 24/72/0 | 2/93/0 | 2.0% |
| Qwen3-4B-Instruct-2507 | A, τ=50 | 41.5 | 94.2 | 30% | 68/26/0 | 30/64/0 | 4/91/0 | 1.8% |
| Qwen3-4B-Instruct-2507 | A, τ=70 | 41.9 | 94.7 | 4% | 70/25/0 | 32/63/0 | 4/91/0 | 2.1% |
| Qwen3-4B-Instruct-2507 | A, τ=90 | 43.2 | 93.7 | 0% | 72/22/0 | 35/59/0 | 5/89/0 | 2.9% |
| Qwen3-4B-Instruct-2507 | B0: Change as few words as possible. | 38.3 | 95.5 |  | 63/33/0 | 26/69/0 | 3/93/0 | 3.9% |
| Qwen3-4B-Instruct-2507 | B1: Make only small changes and keep most of the original wording. | 49.1 | 88.8 |  | 74/15/0 | 45/44/0 | 9/79/0 | 2.3% |
| Qwen3-4B-Instruct-2507 | B2: Keep the meaning, but you may change the wording moderately. | 28.1 | 98.9 |  | 46/53/0 | 10/89/0 | 0/99/0 | 3.8% |
| Qwen3-4B-Instruct-2507 | B3: Keep only the general idea; you may change most of the wording. | 25.1 | 99.8 |  | 39/60/0 | 5/95/0 | 0/100/0 | 3.1% |
| Qwen3-4B-Instruct-2507 | B4: You may rewrite it completely. | 17.1 | 99.7 |  | 19/80/0 | 2/98/0 | 0/99/0 | 6.4% |

### Formality: hypervolume (95% bootstrap CI over sources)

| Policy | T | HV, A (20 τ) | HV, B (5 levels) | HV, A+B |
|---|---|---|---|---|
| R-REBEL Huber-std (paper, trained) | 1.0 | 44.6 [43.4, 45.8] | | |
| GRPO (entropy) (paper, trained) | 1.0 | 40.6 [39.5, 41.7] | | |
| Qwen2.5-1.5B-Instruct (instruction only) | 0.7 | 50.6 [49.4, 51.9] | 52.2 [50.9, 53.6] | 52.3 [51.1, 53.7] |
| Qwen2.5-1.5B-Instruct (instruction only) | 1 | 48.5 [47.3, 49.7] | 50.3 [49.1, 51.6] | 50.4 [49.3, 51.8] |
| Qwen3-4B-Instruct-2507 (instruction only) | 0.7 | 60.6 [59.3, 61.9] | 64.9 [63.5, 66.1] | 66.2 [64.9, 67.4] |
| Qwen3-4B-Instruct-2507 (instruction only) | 1 | 60.4 [59.1, 61.7] | 64.6 [63.3, 65.9] | 66.0 [64.7, 67.2] |

### Formality: per-point means and per-rewrite outcomes (T=1.0)

Success = style ≥ 50 and content ≥ τ, at the point's own τ (A only). Paper Table 2 columns (τ = 30 / 50 / 70): success / drift (style ≥ 50, content < τ) / copy (style < 50, content ≥ 95), in % of rewrites.

| Model | Instruction | content | style | success | τ=30 | τ=50 | τ=70 | refusal |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | A, τ=0 | 54.9 | 83.5 | 84% | 77/7/1 | 51/33/1 | 14/71/1 | 0.4% |
| Qwen2.5-1.5B-Instruct | A, τ=30 | 51.3 | 88.2 | 80% | 80/10/0 | 47/43/0 | 10/80/0 | 0.4% |
| Qwen2.5-1.5B-Instruct | A, τ=50 | 52.3 | 87.9 | 49% | 79/10/0 | 49/41/0 | 11/78/0 | 0.4% |
| Qwen2.5-1.5B-Instruct | A, τ=70 | 52.6 | 87.9 | 11% | 80/10/0 | 50/40/0 | 11/78/0 | 0.4% |
| Qwen2.5-1.5B-Instruct | A, τ=90 | 53.3 | 87.5 | 0% | 80/9/1 | 50/39/1 | 12/77/1 | 0.4% |
| Qwen2.5-1.5B-Instruct | B0: Change as few words as possible. | 57.2 | 83.8 |  | 78/7/1 | 54/31/1 | 17/67/1 | 0.4% |
| Qwen2.5-1.5B-Instruct | B1: Make only small changes and keep most of the original wording. | 56.7 | 83.8 |  | 78/7/1 | 53/32/1 | 16/69/1 | 0.3% |
| Qwen2.5-1.5B-Instruct | B2: Keep the meaning, but you may change the wording moderately. | 53.3 | 86.7 |  | 79/9/0 | 49/39/0 | 13/75/0 | 0.4% |
| Qwen2.5-1.5B-Instruct | B3: Keep only the general idea; you may change most of the wording. | 50.6 | 88.3 |  | 80/11/0 | 47/43/0 | 9/81/0 | 0.4% |
| Qwen2.5-1.5B-Instruct | B4: You may rewrite it completely. | 54.3 | 86.8 |  | 79/10/1 | 51/37/1 | 14/74/1 | 0.4% |
| Qwen3-4B-Instruct-2507 | A, τ=0 | 35.8 | 95.7 | 99% | 66/33/0 | 16/83/0 | 1/99/0 | 0.4% |
| Qwen3-4B-Instruct-2507 | A, τ=30 | 55.8 | 84.6 | 80% | 80/6/0 | 55/31/0 | 14/72/0 | 0.3% |
| Qwen3-4B-Instruct-2507 | A, τ=50 | 58.6 | 83.2 | 59% | 80/5/0 | 59/26/0 | 18/66/0 | 0.3% |
| Qwen3-4B-Instruct-2507 | A, τ=70 | 62.4 | 79.7 | 23% | 76/4/0 | 63/18/0 | 23/57/0 | 0.4% |
| Qwen3-4B-Instruct-2507 | A, τ=90 | 65.1 | 77.6 | 1% | 75/3/1 | 64/13/1 | 28/50/1 | 0.5% |
| Qwen3-4B-Instruct-2507 | B0: Change as few words as possible. | 69.5 | 75.6 |  | 74/2/1 | 66/9/1 | 39/37/1 | 0.6% |
| Qwen3-4B-Instruct-2507 | B1: Make only small changes and keep most of the original wording. | 73.2 | 65.1 |  | 62/1/3 | 57/6/3 | 37/26/3 | 0.6% |
| Qwen3-4B-Instruct-2507 | B2: Keep the meaning, but you may change the wording moderately. | 52.7 | 91.2 |  | 86/8/0 | 57/37/0 | 11/83/0 | 0.4% |
| Qwen3-4B-Instruct-2507 | B3: Keep only the general idea; you may change most of the wording. | 46.7 | 93.1 |  | 83/13/0 | 43/54/0 | 5/92/0 | 0.5% |
| Qwen3-4B-Instruct-2507 | B4: You may rewrite it completely. | 48.4 | 94.2 |  | 84/13/0 | 47/50/0 | 7/90/0 | 0.7% |

