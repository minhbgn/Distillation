# EXP-029B+C · Full and adaptive r10 · Qwen3-VL-2B

The primary reference is fresh unpruned BF16 on the same questions and GPU as each candidate. Each pass covers 850 natural answers. Percentages count questions equally. Capped answers remain in the denominator. Interpret affected scores cautiously.

| Deployment | TempCompass | VideoMME | Perception | Comprehension | Adaptation | Correct | Overall | Δ vs BF16 (pp) | Model s | BF16 / model | Wall s | Requests/h | Peak GiB | Caps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 SFT | 60.67 | 61.00 | 38.00 | 20.00 | 42.00 | 475/850 | 55.88% | +0.00 | 14367.23 | 1.0000× | 18986.26 | 161.17 | 20.953 | 0 |
| BF16 SFT r10 | 56.17 | 54.00 | 42.00 | 24.00 | 48.00 | 448/850 | 52.71% | -3.18 | 4769.65 | 3.0122× | 11477.81 | 266.60 | 7.681 | 2 |
| QAT W8A16 | 60.50 | 61.00 | 36.00 | 14.00 | 34.00 | 466/850 | 54.82% | -1.06 | 14886.51 | 0.9651× | 19445.16 | 157.37 | 19.682 | 2 |
| QAT W8A16 r10 | 57.17 | 56.00 | 44.00 | 18.00 | 42.00 | 451/850 | 53.06% | -2.82 | 4812.92 | 2.9851× | 11627.15 | 263.18 | 6.410 | 5 |
| LightCompress W8A8 | 59.33 | 59.00 | 40.00 | 20.00 | 42.00 | 466/850 | 54.82% | -1.06 | 14508.23 | 0.9903× | 19099.75 | 160.21 | 19.643 | 0 |
| LightCompress W8A8 r10 | 55.17 | 55.00 | 38.00 | 20.00 | 42.00 | 436/850 | 51.29% | -4.59 | 4844.02 | 2.9660× | 11618.55 | 263.37 | 6.371 | 1 |

A denotes the single BF16 reference. B denotes LightCompress W8A8 and C denotes optimized QAT W8A16. D, E and F are their respective adaptive r10 deployments. Model ratios describe observed totals including output-length changes. Model time runs from vision and embeddings through synchronized generation. Wall time also includes overlapped media preparation, text decoding and drain. Both clocks exclude persistence and scoring.

## Paired timing decision

The end-to-end ratio is withheld on any output-length mismatch. The 1.02× criterion applies to both GPU halves separately. Execution order reverses across devices.

| Candidate | Order | GPU | Changed lengths | Model ratio | End-to-end ratio | Fixed-32 wall ratio | Natural criterion |
|---|---|---|---:|---:|---:|---:|---|
| D | ABCDEF | 2 | 1/425 | 3.01111× | withheld | 1.8532× | — |
| D | CBAFED | 4 | 2/425 | 3.01332× | withheld | 1.8970× | — |
| D | All | Both | 3/850 | 3.01222× | withheld | — | Misses natural criterion |
| C | ABCDEF | 2 | 4/425 | 0.96258× | withheld | 0.9645× | — |
| C | CBAFED | 4 | 7/425 | 0.96765× | withheld | 0.9497× | — |
| C | All | Both | 11/850 | 0.96512× | withheld | — | Misses natural criterion |
| F | ABCDEF | 2 | 5/425 | 2.96947× | withheld | 1.8544× | — |
| F | CBAFED | 4 | 5/425 | 3.00089× | withheld | 1.8442× | — |
| F | All | Both | 10/850 | 2.98514× | withheld | — | Misses natural criterion |
| B | ABCDEF | 2 | 1/425 | 0.98725× | withheld | 0.9898× | — |
| B | CBAFED | 4 | 0/425 | 0.99331× | 0.99595× | 0.9831× | — |
| B | All | Both | 1/850 | 0.99028× | withheld | — | Misses natural criterion |
| E | ABCDEF | 2 | 1/425 | 2.96451× | withheld | 1.8566× | — |
| E | CBAFED | 4 | 1/425 | 2.96743× | withheld | 1.7827× | — |
| E | All | Both | 2/850 | 2.96597× | withheld | — | Misses natural criterion |

## Suite breakdown

| Arm | Suite | Correct | Lost vs BF16 | Gained | Caps | Model s | Wall s | IDs | Visual slots |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | tempcompass | 364/600 | 0 | 0 | 0 | 326.62 | 355.53 | 1200 | 1629210 |
| A | videomme | 61/100 | 0 | 0 | 0 | 4031.72 | 4571.70 | 200 | 7864878 |
| A | videommmu_perception | 19/50 | 0 | 0 | 0 | 3172.51 | 5004.99 | 100 | 5428333 |
| A | videommmu_comprehension | 10/50 | 0 | 0 | 0 | 3427.18 | 4548.73 | 100 | 5757736 |
| A | videommmu_adaptation | 21/50 | 0 | 0 | 0 | 3409.21 | 4505.32 | 124 | 5708820 |
| B | tempcompass | 356/600 | 19 | 11 | 0 | 371.23 | 394.84 | 1200 | 1629210 |
| B | videomme | 59/100 | 3 | 1 | 0 | 4065.81 | 4612.97 | 200 | 7864878 |
| B | videommmu_perception | 20/50 | 1 | 2 | 0 | 3189.91 | 5030.41 | 100 | 5428333 |
| B | videommmu_comprehension | 10/50 | 0 | 0 | 0 | 3446.87 | 4546.56 | 100 | 5757736 |
| B | videommmu_adaptation | 21/50 | 1 | 1 | 0 | 3434.40 | 4514.97 | 126 | 5708820 |
| C | tempcompass | 363/600 | 29 | 28 | 0 | 375.28 | 397.98 | 1200 | 1629210 |
| C | videomme | 61/100 | 2 | 2 | 0 | 4153.84 | 4691.97 | 200 | 7864878 |
| C | videommmu_perception | 18/50 | 1 | 0 | 0 | 3261.75 | 5085.47 | 113 | 5428333 |
| C | videommmu_comprehension | 7/50 | 3 | 0 | 0 | 3541.37 | 4633.80 | 408 | 5757736 |
| C | videommmu_adaptation | 17/50 | 7 | 3 | 2 | 3554.27 | 4635.94 | 844 | 5708820 |
| D | tempcompass | 337/600 | 60 | 33 | 0 | 273.73 | 312.02 | 1200 | 1629210 |
| D | videomme | 54/100 | 13 | 6 | 0 | 1302.65 | 2119.60 | 200 | 7864878 |
| D | videommmu_perception | 21/50 | 2 | 4 | 0 | 1013.15 | 3354.09 | 100 | 5428333 |
| D | videommmu_comprehension | 12/50 | 1 | 3 | 0 | 1087.62 | 2886.95 | 100 | 5757736 |
| D | videommmu_adaptation | 24/50 | 1 | 4 | 2 | 1092.50 | 2805.15 | 612 | 5708820 |
| E | tempcompass | 331/600 | 67 | 34 | 0 | 289.64 | 324.51 | 1200 | 1629210 |
| E | videomme | 55/100 | 12 | 6 | 0 | 1319.26 | 2138.48 | 200 | 7864878 |
| E | videommmu_perception | 19/50 | 4 | 4 | 0 | 1023.38 | 3373.20 | 100 | 5428333 |
| E | videommmu_comprehension | 10/50 | 2 | 2 | 0 | 1100.34 | 2924.25 | 100 | 5757736 |
| E | videommmu_adaptation | 21/50 | 2 | 2 | 1 | 1111.41 | 2858.12 | 502 | 5708820 |
| F | tempcompass | 343/600 | 65 | 44 | 0 | 297.08 | 330.36 | 1200 | 1629210 |
| F | videomme | 56/100 | 12 | 7 | 0 | 1292.36 | 2113.26 | 200 | 7864878 |
| F | videommmu_perception | 22/50 | 3 | 6 | 0 | 1002.39 | 3339.11 | 100 | 5428333 |
| F | videommmu_comprehension | 9/50 | 3 | 2 | 0 | 1091.05 | 2951.81 | 217 | 5757736 |
| F | videommmu_adaptation | 21/50 | 6 | 6 | 5 | 1130.04 | 2892.62 | 1388 | 5708820 |

## Adaptive r10 retention and pruning effect

The 10% setting applies at each selection. Final retention includes merged tokens. Selection time is already included in prefill. This secondary table compares the same precision with and without pruning. All full passes precede r10, so session drift can affect the comparison.

| r10 | Block 2 | Block 6 | Block 15 | Selector s | Δ vs own full (pp) | Own full / r10 model |
|---|---:|---:|---:|---:|---:|---:|
| BF16 SFT r10 | 12.7960% | 1.7211% | 0.3144% | 547.59 | -3.18 | 3.0122× |
| LightCompress W8A8 r10 | 12.7960% | 1.7211% | 0.3144% | 553.44 | -3.53 | 2.9951× |
| QAT W8A16 r10 | 12.7965% | 1.7216% | 0.3149% | 537.10 | -1.76 | 3.0930× |

## Earlier EXP-029 r5 results relative to fresh full BF16

Separate sessions. Estimated r5 model seconds sum vision, staging, prefill including selection, and decode. These ratios cannot establish a matched pruning speedup.

| Pruned deployment | Correct | Accuracy | Δ vs full BF16 (pp) | Final slots | Est. BF16 / model |
|---|---:|---:|---:|---:|---:|
| BF16 for B | 418/850 | 49.18% | -6.71 | 0.1580% | ≈2.974× |
| LightCompress W8A8 | 418/850 | 49.18% | -6.71 | 0.1580% | ≈2.934× |
| BF16 for C | 418/850 | 49.18% | -6.71 | 0.1580% | ≈2.978× |
| QAT W8A16 | 417/850 | 49.06% | -6.82 | 0.1586% | ≈2.976× |

Full retention throughout EXP-029B. Supervised 16.880 h per GPU across 6 launches. Plan `2472140c05d1093529d76b5d384dc03673cff2a1152c8560df9c5597619d89f7`. All 6 rounds completed.
