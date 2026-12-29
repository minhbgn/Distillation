# Q3 · End-to-end raw Qwen3-VL Instruct video timing

S = BF16 wall / LightCompress W8A8 wall. Above 1 favors W8A8. S₈B / S₂B compares relative gains. Pooled ratios use summed wall times. A length mismatch suppresses the affected ratio. Accuracy is unscored.

Natural covers six TempCompass and three VideoMME questions. Video-MMMU 172 is excluded for 8B BF16 capacity. Fixed-32 covers two separate probes with 31 cached steps each. Both include Q2-style instrumentation and answer decoding.

| Work | Order | S₂B | S₈B | S₈B / S₂B |
|---|---|---:|---:|---:|
| Natural | Forward | 0.97786× | 1.00354× | length mismatch |
| Natural | Reverse | 0.98689× | 1.00495× | length mismatch |
| Natural | Pooled | 0.98235× | 1.00424× | length mismatch |
| Fixed-32 | Forward | 0.95190× | 1.00753× | 1.05844× |
| Fixed-32 | Reverse | 0.97086× | 1.00268× | 1.03278× |
| Fixed-32 | Pooled | 0.96138× | 1.00510× | 1.04548× |

| Work | Order | Size | Arm | Wall s | Requests/h | Generated IDs per request | Peak allocated / reserved GiB |
|---|---|---|---|---:|---:|---|---:|
| Natural | 1 | 2B | bf16 | 78.504 | 412.72 | 7, 7, 8, 5, 5, 6, 2, 2, 2 | 12.886 / 14.791 |
| Fixed-32 | 1 | 2B | bf16 | 31.823 | 226.25 | 32, 32 | 12.594 / 14.498 |
| Natural | 1 | 2B | w8a8 | 80.282 | 403.58 | 7, 7, 8, 5, 5, 6, 2, 2, 2 | 11.575 / 13.582 |
| Fixed-32 | 1 | 2B | w8a8 | 33.431 | 215.37 | 32, 32 | 11.284 / 12.742 |
| Natural | 1 | 8B | bf16 | 147.277 | 219.99 | 7, 7, 7, 5, 5, 6, 2, 2, 2 | 28.874 / 31.213 |
| Fixed-32 | 1 | 8B | bf16 | 55.546 | 129.62 | 32, 32 | 28.458 / 30.139 |
| Natural | 1 | 8B | w8a8 | 146.758 | 220.77 | 7, 7, 7, 5, 5, 6, 2, 2, 2 | 22.410 / 24.793 |
| Fixed-32 | 1 | 8B | w8a8 | 55.131 | 130.60 | 32, 32 | 21.994 / 23.973 |
| Natural | 2 | 8B | w8a8 | 146.847 | 220.64 | 7, 7, 7, 5, 5, 6, 2, 2, 2 | 22.410 / 24.793 |
| Fixed-32 | 2 | 8B | w8a8 | 55.234 | 130.35 | 32, 32 | 21.994 / 23.973 |
| Natural | 2 | 8B | bf16 | 147.574 | 219.55 | 7, 7, 7, 5, 5, 6, 2, 2, 2 | 28.874 / 31.213 |
| Fixed-32 | 2 | 8B | bf16 | 55.382 | 130.01 | 32, 32 | 28.458 / 30.139 |
| Natural | 2 | 2B | w8a8 | 79.443 | 407.84 | 7, 7, 8, 5, 5, 6, 2, 2, 2 | 11.575 / 13.582 |
| Fixed-32 | 2 | 2B | w8a8 | 33.438 | 215.32 | 32, 32 | 11.284 / 12.742 |
| Natural | 2 | 2B | bf16 | 78.401 | 413.26 | 7, 7, 8, 5, 5, 6, 2, 2, 2 | 12.886 / 14.303 |
| Fixed-32 | 2 | 2B | bf16 | 32.464 | 221.79 | 32, 32 | 12.594 / 13.873 |

## Earlier sessions

The complete 2B SFT video references below use the same nine natural cases and two fixed probes as this comparison. Each uses its own session’s BF16. Checkpoints and sessions differ from raw Q3.

| Historical 2B SFT candidate | Work | Mean BF16 s | Mean candidate s | Forward | Reverse | Pooled |
|---|---|---:|---:|---:|---:|---:|
| V3 A–C RTN W8A8 | Natural | 77.387 | 78.727 | 0.98092× | 0.98504× | 0.98298× |
| V3 A–C RTN W8A8 | Fixed-32 | 32.620 | 33.609 | 0.96903× | 0.97211× | 0.97055× |
| Q2 optimized QAT W8A16 | Natural | 77.523 | 79.516 | 0.96365× | 0.98624× | 0.97494× |
| Q2 optimized QAT W8A16 | Fixed-32 | 31.648 | 33.347 | 0.95608× | 0.94196× | 0.94904× |
| Q2 LightCompress W8A8 | Natural | 77.523 | 76.257 | 1.00615× | 1.02703× | 1.01660× |
| Q2 LightCompress W8A8 | Fixed-32 | 31.648 | 32.211 | 0.99257× | 0.97249× | 0.98252× |

Original Q3 used deterministic text IDs. These ratios use pooled median times. Each combined sample includes prefill and 32 additional cached forwards.

| Prompt | 2B prefill | 8B prefill | 2B combined | 8B combined |
|---:|---:|---:|---:|---:|
| 512 | 0.6305× | 0.7990× | 0.6092× | 0.7051× |
| 2048 | 0.6254× | 0.8914× | 0.6052× | 0.7140× |
| 8192 | 0.7000× | 1.0642× | 0.6427× | 0.8349× |

Q1 measured seven projections at 512 rows only. Compare the Q1 review with the corresponding original Q3 projection speeds below. Neither measures video latency.

| Original Q3 projection path | 2B pooled | 8B pooled |
|---|---:|---:|
| encoded | 0.7552× | 1.5943× |
| inclusive | 0.5399× | 1.4188× |

Supervised worker time was 0.4944 GPU-hours. Plan `a7bc6b6dc605d28c6905e1b565f60785d5b8847cde155ee32945ea039b8e74b9`.
