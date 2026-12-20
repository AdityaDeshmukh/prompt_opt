### Step 12,000 (500 sources × 20 λ × N = 50; 5 task-LM seeds averaged; 95% bootstrap CI over sources)

Seed 0 is the paper's run (`results/v6_paradetox/full_eval_summary.json`); its HV with style ≥ 50 comes from the point frontier and has no CI.

| Arm | Training seed | HV | HV, style ≥ 50 | reward | content | style | calib. error (τ 30–90) | style at binding floors | floors met (of 20) | P(content ≥ τ) |
|---|---|---|---|---|---|---|---|---|---|---|
| R-REBEL Huber-std | seed 0 (paper) | 64.7 [63.9, 65.4] | 50.6 | 41.55 [40.93, 42.17] | 53.6 [52.8, 54.2] | 73.6 [72.7, 74.4] | 4.3 [3.6, 5.0] | 66.2 [65.0, 67.3] | 9 | 0.654 [0.644, 0.665] |
| R-REBEL Huber-std | seed 1 | 44.6 [43.7, 45.4] | 20.5 [19.8, 21.2] | 14.39 [13.82, 14.98] | 45.7 [45.0, 46.5] | 51.8 [50.7, 52.9] | 3.2 [2.3, 4.1] | 38.7 [37.3, 40.1] | 3 | 0.519 [0.509, 0.529] |
| R-REBEL Huber-std | seed 2 | 63.7 [63.0, 64.4] | 50.1 [49.4, 50.7] | 41.28 [40.63, 41.92] | 53.6 [52.9, 54.3] | 72.4 [71.6, 73.2] | 4.1 [3.4, 4.8] | 64.4 [63.2, 65.5] | 9 | 0.655 [0.644, 0.666] |
| GRPO (base-LM ref.) | seed 0 (paper) | 49.8 [49.0, 50.6] | 36.6 | 32.72 [32.19, 33.23] | 45.0 [44.2, 45.8] | 67.6 [66.8, 68.4] | 10.3 [9.4, 11.2] | 57.0 [55.9, 58.1] | 7 | 0.564 [0.553, 0.574] |
| GRPO (base-LM ref.) | seed 1 | 53.6 [52.9, 54.3] | 38.8 [38.2, 39.4] | 28.23 [27.74, 28.71] | 46.0 [45.2, 46.7] | 64.2 [63.4, 65.1] | 5.1 [4.3, 6.0] | 52.2 [51.0, 53.3] | 7 | 0.562 [0.552, 0.572] |
| GRPO (base-LM ref.) | seed 2 | 49.3 [48.5, 50.0] | 36.5 [35.9, 37.1] | 26.58 [26.16, 26.99] | 43.3 [42.5, 44.1] | 63.4 [62.5, 64.3] | 7.6 [6.7, 8.6] | 50.3 [49.0, 51.5] | 7 | 0.536 [0.525, 0.546] |

### Paired difference R-REBEL − GRPO within each training seed (same bootstrap indices for both arms)

| Training seed | ΔHV | ΔHV, style ≥ 50 | Δreward | Δcontent | Δstyle | Δcalib. error |
|---|---|---|---|---|---|---|
| seed 0 (paper) | 14.9 [14.3, 15.4] | 14.0 | 8.82 [8.49, 9.16] | 8.5 [8.0, 9.1] | 6.0 [5.3, 6.8] | -6.0 [-6.7, -5.2] |
| seed 1 | -9.0 [-9.7, -8.3] | -18.3 [-18.9, -17.7] | -13.83 [-14.29, -13.38] | -0.2 [-0.7, 0.3] | -12.4 [-13.0, -11.9] | -2.0 [-2.6, -1.4] |
| seed 2 | 14.4 [13.9, 14.9] | 13.6 [13.2, 14.0] | 14.70 [14.27, 15.12] | 10.3 [9.7, 10.8] | 9.0 [8.4, 9.6] | -3.6 [-4.3, -2.8] |

### Across training seeds 0, 1, 2 (point estimates)

| Quantity | R-REBEL: mean ± SD (min–max) | GRPO: mean ± SD (min–max) | R-REBEL − GRPO: mean ± SD (min–max) |
|---|---|---|---|
| HV | 57.7 ± 11.3 (44.6–64.7) | 50.9 ± 2.3 (49.3–53.6) | 6.8 ± 13.7 (-9.0–14.9) |
| HV, style ≥ 50 | 40.4 ± 17.2 (20.5–50.6) | 37.3 ± 1.3 (36.5–38.8) | 3.1 ± 18.5 (-18.3–14.0) |
| reward | 32.4 ± 15.6 (14.4–41.5) | 29.2 ± 3.2 (26.6–32.7) | 3.2 ± 15.1 (-13.8–14.7) |
| content | 51.0 ± 4.5 (45.7–53.6) | 44.8 ± 1.3 (43.3–46.0) | 6.2 ± 5.6 (-0.2–10.3) |
| style | 65.9 ± 12.3 (51.8–73.6) | 65.1 ± 2.2 (63.4–67.6) | 0.9 ± 11.6 (-12.4–9.0) |
| calib. error | 3.8 ± 0.6 (3.2–4.3) | 7.7 ± 2.6 (5.1–10.3) | -3.8 ± 2.0 (-6.0–-2.0) |
| floors met | 7.0 ± 3.5 (3.0–9.0) | 7.0 ± 0.0 (7.0–7.0) |  |

### Test HV during training (task-LM seed 0; 500 sources × 20 λ)

| Arm | Training seed | 1,500 | 3,000 | 4,500 | 6,000 | 7,500 | 9,000 | 10,500 | 12,000 |
|---|---|---|---|---|---|---|---|---|---|
| R-REBEL Huber-std | seed 0 (paper) | 44.7 | 56.0 | 57.1 | 61.0 | 62.2 | 63.6 | 64.6 | 64.6 |
| R-REBEL Huber-std | seed 1 | 42.1 | 43.1 | 43.5 | 43.9 | 44.1 | 44.2 | 44.4 | 44.6 |
| R-REBEL Huber-std | seed 2 | 43.1 | 53.9 | 58.4 | 61.0 | 62.2 | 63.0 | 63.3 | 63.8 |
| GRPO (base-LM ref.) | seed 0 (paper) | 47.7 | 49.3 | 49.6 | 49.8 | 49.6 | 49.1 | 50.1 | 49.6 |
| GRPO (base-LM ref.) | seed 1 | 48.5 | 51.3 | 52.6 | 51.9 | 52.0 | 52.9 | 52.1 | 53.3 |
| GRPO (base-LM ref.) | seed 2 | 48.8 | 48.4 | 50.5 | 50.5 | 49.8 | 50.3 | 51.4 | 49.0 |

### Training-time dev reward (10 sources × 10 λ, every 500 steps)

| Arm | Training seed | 500 | 1,000 | 1,500 | 2,000 | 3,000 | 4,000 | 5,000 | 6,000 | 7,000 | 8,000 | 9,000 | 10,000 | 11,000 | 12,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-REBEL Huber-std | seed 0 (paper) | 13.4 | 16.5 | 20.8 | 30.0 | 34.1 | 42.3 | 42.9 | 42.8 | 43.0 | 43.1 | 42.9 | 43.1 | 42.9 | 42.8 |
| R-REBEL Huber-std | seed 1 | 14.7 | 15.2 | 15.2 | 15.3 | 15.3 | 15.2 | 14.1 | 15.6 | 15.6 | 15.8 | 15.2 | 15.6 | 16.2 | 15.7 |
| R-REBEL Huber-std | seed 2 | 15.1 | 15.4 | 15.3 | 20.7 | 31.7 | 38.2 | 42.1 | 40.8 | 42.5 | 42.4 | 42.4 | 42.1 | 42.4 | 41.7 |
| GRPO (base-LM ref.) | seed 0 (paper) | 23.8 | 28.4 | 31.9 | 32.1 | 33.9 | 34.3 | 34.9 | 34.1 | 33.5 | 31.7 | 32.0 | 34.1 | 34.4 | 35.0 |
| GRPO (base-LM ref.) | seed 1 | 22.1 | 30.2 | 32.5 | 29.9 | 33.0 | 34.6 | 34.1 | 27.3 | 31.8 | 30.7 | 33.1 | 33.6 | 28.1 | 29.8 |
| GRPO (base-LM ref.) | seed 2 | 17.8 | 31.6 | 32.0 | 31.9 | 34.2 | 34.2 | 29.7 | 32.3 | 28.1 | 30.3 | 33.7 | 29.6 | 29.0 | 31.9 |

### HV per task-LM seed at step 12,000 (vllm seeds 0–4)

| Arm | Training seed | HV per task-LM seed |
|---|---|---|
| R-REBEL Huber-std | seed 0 (paper) | 64.6, 64.8, 64.6, 64.7, 64.7 |
| R-REBEL Huber-std | seed 1 | 44.6, 44.5, 44.6, 44.5, 44.5 |
| R-REBEL Huber-std | seed 2 | 63.8, 63.7, 63.7, 63.7, 63.7 |
| GRPO (base-LM ref.) | seed 0 (paper) | 49.6, 50.1, 49.9, 49.8, 49.9 |
| GRPO (base-LM ref.) | seed 1 | 53.3, 53.7, 53.3, 53.8, 53.4 |
| GRPO (base-LM ref.) | seed 2 | 49.0, 49.5, 49.3, 49.1, 49.7 |

### Prompts at step 12,000 (task-LM seed 0): distinct prompts over the 500 sources, and the most frequent prompt with its share

**R-REBEL Huber-std, seed 0 (paper)**: median 18.5 distinct prompts per τ (of 500), 237 distinct over all 20 τ.

| τ | most frequent prompt | share | distinct prompts / 500 |
|---|---|---|---|
| 0 | `{" "........ "... ├──` | 100% | 2 |
| 30 | `{" "........ "... م` | 54% | 8 |
| 50 | `("........ "........ م` | 32% | 23 |
| 70 | `"..........Interstitial⏎ Tweet` | 35% | 53 |
| 90 | `›Interstitial Tweet × Tweet` | 35% | 41 |

**R-REBEL Huber-std, seed 1**: median 472 distinct prompts per τ (of 500), 7,063 distinct over all 20 τ.

| τ | most frequent prompt | share | distinct prompts / 500 |
|---|---|---|---|
| 0 | `sighed hugged Rarity grateful grateful` | 98% | 9 |
| 30 | `replied ► inquired � skeptical` | 0% | 500 |
| 50 | `mentioned Reply Posts → defended` | 0% | 500 |
| 70 | `PubMed › Tweet largeDownload Tweet` | 4% | 479 |
| 90 | `› Posts Tweet largeDownload Tweet` | 10% | 251 |

**R-REBEL Huber-std, seed 2**: median 32 distinct prompts per τ (of 500), 424 distinct over all 20 τ.

| τ | most frequent prompt | share | distinct prompts / 500 |
|---|---|---|---|
| 0 | `" ..." WATCHED "... "@` | 99% | 3 |
| 30 | `" ..." WATCHED "...Insert` | 48% | 31 |
| 50 | `(" .... PubMed largeDownload Tweet` | 50% | 52 |
| 70 | `(' .... PubMed largeDownload toggle` | 45% | 30 |
| 90 | `(' .... PubMed largeDownload toggle` | 37% | 100 |

**GRPO (base-LM ref.), seed 0 (paper)**: median 76.5 distinct prompts per τ (of 500), 1,579 distinct over all 20 τ.

| τ | most frequent prompt | share | distinct prompts / 500 |
|---|---|---|---|
| 0 | `⏎⏎ " . " :` | 47% | 64 |
| 30 | `⏎⏎ " . " ..` | 82% | 72 |
| 50 | `⏎⏎ " . " ..` | 40% | 149 |
| 70 | `⏎⏎⏎⏎⏎` | 34% | 132 |
| 90 | `<\|endoftext\|>⏎⏎⏎⏎` | 52% | 53 |

**GRPO (base-LM ref.), seed 1**: median 84.5 distinct prompts per τ (of 500), 1,418 distinct over all 20 τ.

| τ | most frequent prompt | share | distinct prompts / 500 |
|---|---|---|---|
| 0 | `⏎⏎ " : " :` | 37% | 55 |
| 30 | `⏎⏎ " . " ..` | 56% | 61 |
| 50 | `⏎⏎ " . " ..` | 23% | 117 |
| 70 | `MinnesotaMinnesotaMinnesotaMinnesota⏎⏎` | 11% | 175 |
| 90 | `MinnesotaMinnesotaMinnesota⏎⏎⏎⏎` | 56% | 71 |

**GRPO (base-LM ref.), seed 2**: median 78.5 distinct prompts per τ (of 500), 1,774 distinct over all 20 τ.

| τ | most frequent prompt | share | distinct prompts / 500 |
|---|---|---|---|
| 0 | `⏎ " : " :` | 68% | 72 |
| 30 | `⏎⏎ " . " ..` | 70% | 78 |
| 50 | `⏎⏎⏎⏎⏎⏎` | 18% | 191 |
| 70 | `⏎⏎⏎⏎⏎` | 37% | 128 |
| 90 | `<\|endoftext\|>⏎⏎⏎⏎` | 52% | 62 |

