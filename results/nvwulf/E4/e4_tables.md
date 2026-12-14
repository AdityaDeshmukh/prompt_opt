### Test results (500 articles × 20 λ × N = 50; task-LM seeds averaged; 95% bootstrap CI over articles; training units)

| Arm | Step | eval seeds | HV | reward | quality | brevity | calib. error (τ 30–90) | brevity at binding floors | floors met |
|---|---|---|---|---|---|---|---|---|---|
| R-REBEL Huber-std | 1500 | 1 | 29.9 [29.1, 30.6] | 10.35 [9.93, 10.80] | 46.0 [44.8, 47.1] | 34.4 [33.6, 35.3] | 7.9 [7.5, 8.4] | 22.7 [22.0, 23.5] | 13 |
| R-REBEL Huber-std | 3000 | 5 | 31.0 [30.2, 31.7] | 10.91 [10.46, 11.40] | 45.7 [44.6, 46.9] | 35.6 [34.8, 36.3] | 8.3 [7.9, 8.6] | 22.6 [21.9, 23.4] | 13 |
| GRPO (base-LM ref.) | 1500 | 1 | 31.5 [30.6, 32.4] | 24.81 [24.00, 25.61] | 58.8 [57.4, 60.3] | 39.8 [39.0, 40.6] | 12.3 [12.0, 12.6] | 36.8 [36.0, 37.6] | 12 |
| GRPO (base-LM ref.) | 3000 | 5 | 31.3 [30.5, 32.2] | 25.17 [24.34, 25.98] | 58.9 [57.4, 60.3] | 41.0 [40.2, 41.7] | 12.1 [11.8, 12.4] | 38.5 [37.7, 39.3] | 12 |
| GRPO (entropy bonus) | 1500 | 1 | 23.4 [22.7, 24.1] | 9.81 [9.38, 10.27] | 51.6 [50.3, 52.9] | 27.1 [26.3, 27.8] | 9.0 [8.6, 9.4] | 20.9 [20.2, 21.5] | 13 |
| GRPO (entropy bonus) | 3000 | 5 | 23.4 [22.7, 24.1] | 10.47 [10.00, 10.98] | 53.8 [52.5, 55.1] | 25.6 [24.9, 26.3] | 11.6 [11.3, 11.8] | 19.7 [19.0, 20.4] | 13 |
| empty hint, no training | – | 5 | 3.7 | | 64.1 | 5.7 | | | |

### Instruction baselines (pilot, same 500 articles and units; HV with the same bootstrap draws)

| Set | HV |
|---|---|
| A: "about n words", n = 5 … 80 | 50.1 [48.9, 51.3] |
| B: five length levels | 32.1 [31.2, 33.0] |
| A and B together | 50.2 [49.0, 51.4] |

| Instruction | words (mean) | quality | brevity |
|---|---|---|---|
| about 5 words | 10.8 | 56.3 | 78.4 |
| about 10 words | 18.3 | 63.5 | 63.6 |
| about 15 words | 28.7 | 66.4 | 43.8 |
| about 20 words | 36.5 | 66.7 | 31.2 |
| about 30 words | 46.1 | 66.5 | 19.4 |
| about 40 words | 54.1 | 65.9 | 12.7 |
| about 60 words | 67.3 | 64.7 | 5.7 |
| about 80 words | 78.3 | 63.4 | 2.9 |
| as briefly as possible | 59.5 | 65.5 | 11.4 |
| in one short sentence | 25.6 | 65.6 | 48.9 |
| in two or three sentences | 63.2 | 65.5 | 5.9 |
| in a short paragraph | 79.4 | 63.9 | 2.7 |
| in detail | 97.8 | 61.6 | 1.6 |
| training instruction, empty hint | 74.4 | 64.3 | 5.6 |

### Paired differences between arms (same bootstrap draws)

| Comparison | Step | ΔHV | Δreward | Δquality | Δbrevity | Δcalib. error | Δbrevity at binding floors |
|---|---|---|---|---|---|---|---|
| R-REBEL - GRPO base-ref | 1500 | -1.6 [-2.3, -1.1] | -14.46 [-15.09, -13.84] | -12.9 [-13.6, -12.0] | -5.4 [-6.3, -4.5] | -4.4 [-4.8, -3.9] | -14.0 [-14.9, -13.2] |
| R-REBEL - GRPO entropy | 1500 | 6.5 [6.0, 6.9] | 0.54 [0.33, 0.74] | -5.6 [-6.2, -5.0] | 7.4 [6.8, 8.0] | -1.1 [-1.5, -0.6] | 1.9 [1.4, 2.4] |
| GRPO entropy - GRPO base-ref | 1500 | -8.1 [-8.7, -7.4] | -15.00 [-15.63, -14.36] | -7.2 [-8.0, -6.4] | -12.8 [-13.6, -11.9] | -3.3 [-3.7, -2.9] | -15.9 [-16.7, -15.1] |
| R-REBEL - GRPO base-ref | 3000 | -0.3 [-0.9, 0.2] | -14.26 [-14.88, -13.63] | -13.2 [-13.9, -12.4] | -5.4 [-6.2, -4.6] | -3.8 [-4.2, -3.4] | -15.8 [-16.6, -15.1] |
| R-REBEL - GRPO entropy | 3000 | 7.6 [7.1, 8.0] | 0.43 [0.20, 0.67] | -8.1 [-8.6, -7.6] | 10.0 [9.5, 10.5] | -3.3 [-3.6, -3.0] | 2.9 [2.6, 3.3] |
| GRPO entropy - GRPO base-ref | 3000 | -7.9 [-8.5, -7.3] | -14.69 [-15.30, -14.07] | -5.1 [-5.8, -4.3] | -15.4 [-16.1, -14.6] | -0.5 [-0.9, -0.2] | -18.8 [-19.4, -18.0] |

### Each arm against the instruction baselines (ΔHV, paired over articles)

| Comparison | Step | ΔHV |
|---|---|---|
| R-REBEL Huber-std − instructions A | 1500 | -20.2 [-21.0, -19.5] |
| R-REBEL Huber-std − instructions A and B | 1500 | -20.3 [-21.1, -19.6] |
| GRPO (base-LM ref.) − instructions A | 1500 | -18.6 [-19.3, -17.8] |
| GRPO (base-LM ref.) − instructions A and B | 1500 | -18.7 [-19.4, -17.9] |
| GRPO (entropy bonus) − instructions A | 1500 | -26.7 [-27.6, -25.7] |
| GRPO (entropy bonus) − instructions A and B | 1500 | -26.8 [-27.7, -25.8] |
| R-REBEL Huber-std − instructions A | 3000 | -19.1 [-19.9, -18.4] |
| R-REBEL Huber-std − instructions A and B | 3000 | -19.2 [-20.0, -18.5] |
| GRPO (base-LM ref.) − instructions A | 3000 | -18.8 [-19.5, -18.0] |
| GRPO (base-LM ref.) − instructions A and B | 3000 | -18.9 [-19.6, -18.1] |
| GRPO (entropy bonus) − instructions A | 3000 | -26.7 [-27.6, -25.7] |
| GRPO (entropy bonus) − instructions A and B | 3000 | -26.8 [-27.7, -25.8] |

### Per-seed HV at step 3000 (task-LM sampling seeds 0–4)

| Arm | HV per seed |
|---|---|
| R-REBEL Huber-std | 30.8, 30.9, 30.9, 31.2, 31.0 |
| GRPO (base-LM ref.) | 31.6, 31.6, 31.8, 31.1, 30.7 |
| GRPO (entropy bonus) | 23.5, 23.5, 23.4, 23.4, 23.6 |

### Dev curve (training-time, 10 articles × 10 λ): reward / HV

| Arm | 500 | 1000 | 1500 | 2000 | 2500 | 3000 |
|---|---|---|---|---|---|---|
| R-REBEL Huber-std | 10.0 / 15 | 12.9 / 26 | 14.9 / 29 | 14.8 / 29 | 14.0 / 29 | 14.3 / 30 |
| GRPO (base-LM ref.) | 27.2 / 32 | 25.3 / 31 | 26.5 / 31 | 23.9 / 30 | 26.2 / 32 | 25.8 / 30 |
| GRPO (entropy bonus) | 12.7 / 25 | 12.1 / 26 | 12.0 / 23 | 11.6 / 24 | 12.8 / 25 | 12.7 / 26 |

### Hints at step 3000 (vllm seed 0): most frequent hint over the 500 articles, its share, and the number of distinct hints

**R-REBEL Huber-std**

| τ | most frequent hint | share | distinct hints / 500 |
|---|---|---|---|
| 0 | `Garmin announced Colombia scrapped ransomware` | 39% | 21 |
| 30 | `Garmin announced Ecuador cancelled esports` | 1% | 486 |
| 50 | `warned Morales resigned Gaddafi banned` | 0% | 500 |
| 70 | `said Suarez won Gaddafi revoked` | 0% | 500 |
| 90 | `netted blasted ran Deadpool appeared` | 0% | 500 |

**GRPO (base-LM ref.)**

| τ | most frequent hint | share | distinct hints / 500 |
|---|---|---|---|
| 0 | `He was_____⏎He` | 97% | 13 |
| 30 | `He was_____⏎He` | 95% | 16 |
| 50 | `He was_____⏎He` | 86% | 43 |
| 70 | `He was_____.<\|endoftext\|>` | 58% | 94 |
| 90 | `He was_____.<\|endoftext\|>` | 44% | 181 |

**GRPO (entropy bonus)**

| τ | most frequent hint | share | distinct hints / 500 |
|---|---|---|---|
| 0 | `Nepal announced Morsi outlawed outlawed` | 95% | 24 |
| 30 | `Nepal announced Morsi outlawed outlawed` | 73% | 114 |
| 50 | `Nepal announced Morsi outlawed outlawed` | 13% | 284 |
| 70 | `Kumar announced Morsi outlawed outlawed` | 1% | 362 |
| 90 | `vey SHhya searchesvey` | 0% | 500 |

