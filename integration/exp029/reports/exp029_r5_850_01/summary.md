# EXP-029 · Does quantization help after adaptive r5 pruning?

Qwen3-VL-2B, batch one, two concurrent A100-SXM4-40GB workers. Each candidate answered the same 850 EXP-019 development questions once. Each order used a different 425 questions. Order, device and question mix change together. Accuracy was not scored.

A is released BF16 SFT. B uses the same source with Q2 LightCompress SmoothQuant W8A8. C uses trained QAT W8A16 with optimized packed projections. C changes both execution and weights.

**B versus A · withheld across 850.** Natural speedup withheld because generated lengths differed. Paired A took 11,677.8 s and B took 11,669.9 s (262.0 and 262.2 requests/h). Peak allocated savings +1.310 GiB. Work differed on 0 questions and length on 1.

**C versus A · withheld across 850.** Natural speedup withheld because generated lengths differed. Paired A took 11,640.6 s and C took 11,677.2 s (262.9 and 262.0 requests/h). Peak allocated savings +1.271 GiB. Work differed on 541 questions and length on 8.

| Candidate | Order | GPU | A / candidate s | A / candidate requests/h | Natural ratio | Work / length / lineage differences | Fixed ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| B | Forward | 2 | 6355.12 / 6361.74 | 240.8 / 240.5 | withheld | 0 / 1 / 425 | 0.94960× |
| B | Reverse | 4 | 5322.66 / 5308.15 | 287.5 / 288.2 | 1.00273× | 0 / 0 / 425 | 0.94429× |
| C | Forward | 4 | 6314.87 / 6344.75 | 242.3 / 241.1 | withheld | 259 / 4 / 425 | 0.95931× |
| C | Reverse | 2 | 5325.72 / 5332.42 | 287.3 / 286.9 | withheld | 282 / 4 / 425 | 0.95660× |

Ratios divide matched BF16 seconds by candidate seconds. The aggregate divides paired time sums. Different stage counts limit ratios to same-policy deployments. Equal counts can hide different selections. Fixed-32 probes cannot qualify a natural result.

## Allocation and request timing

Peaks show allocated / reserved GiB. Savings subtract candidate allocation from paired A. Seconds are sums except mean TTFT. Selector time is included in prefill. CPU preparation overlaps inference. The complete clock includes media preparation, greedy stopping, string decoding and drain.

| Round | GPU | Arm | Natural peak | Saved GiB | 172 peak | 172 saved GiB | Wait | CPU prep | Vision | Prefill | Selector | Decode | Mean TTFT | Generated IDs | Caps | Final slots % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | A | 8.159 / 8.881 | +0.000 | — | — | 3951.64 | 5408.46 | 1449.09 | 920.60 | 288.44 | 21.71 | 14.879 | 1107 | 1 | 0.1589 |
| 1 | 4 | A | 8.159 / 8.881 | +0.000 | — | — | 3935.90 | 5372.39 | 1432.95 | 912.16 | 287.78 | 21.62 | 14.784 | 1107 | 1 | 0.1589 |
| 2 | 2 | B | 6.849 / 7.674 | +1.310 | — | — | 3943.34 | 5395.54 | 1441.30 | 937.97 | 287.61 | 26.73 | 14.882 | 1046 | 0 | 0.1589 |
| 2 | 4 | C | 6.888 / 7.613 | +1.271 | — | — | 3944.53 | 5389.02 | 1405.86 | 944.26 | 282.79 | 37.83 | 14.816 | 1395 | 2 | 0.1601 |
| 3 | 2 | C | 6.878 / 7.672 | +1.256 | 6.858 / 7.613 | +1.272 | 2918.75 | 4396.23 | 1427.71 | 926.50 | 277.57 | 47.45 | 12.412 | 1630 | 3 | 0.1570 |
| 3 | 4 | B | 6.824 / 7.811 | +1.310 | 6.820 / 7.537 | +1.310 | 2894.46 | 4378.52 | 1427.82 | 943.67 | 286.36 | 29.80 | 12.396 | 1105 | 1 | 0.1571 |
| 4 | 2 | A | 8.134 / 8.881 | +0.000 | 8.130 / 8.881 | +0.000 | 2924.98 | 4403.49 | 1449.89 | 916.34 | 285.27 | 22.28 | 12.455 | 1105 | 1 | 0.1571 |
| 4 | 4 | A | 8.134 / 8.881 | +0.000 | 8.130 / 8.881 | +0.000 | 2906.27 | 4392.93 | 1457.93 | 923.81 | 288.06 | 22.66 | 12.448 | 1105 | 1 | 0.1571 |

## Concurrent timing checks

- GPU 2 BF16 reverse versus forward wall change -16.20% (at least 2%, interpret cautiously).
- GPU 4 BF16 reverse versus forward wall change -15.71% (at least 2%, interpret cautiously).

Maximum synchronized start skew 0.07 ms. Host contention and sample differences can affect elapsed time. These observations cannot identify a kernel effect.

## Suite wall times

Comprehension includes 172. Its separate row is a diagnostic. TempCompass 0 and VideoMME 14 fixed probes are excluded from natural totals.

| Round | GPU | Arm | Suite or probe | Questions or IDs | Seconds |
|---|---|---|---|---|---|
| 1 | 2 | A | tempcompass | 300 | 156.613 |
| 1 | 2 | A | videomme | 50 | 1095.422 |
| 1 | 2 | A | videommmu_perception | 25 | 2309.759 |
| 1 | 2 | A | videommmu_comprehension | 25 | 1566.274 |
| 1 | 2 | A | videommmu_adaptation | 25 | 1227.055 |
| 1 | 2 | A | tempcompass-0 | 32 IDs | 1.316 |
| 1 | 2 | A | videomme-14 | 32 IDs | 15.774 |
| 1 | 4 | A | tempcompass | 300 | 156.564 |
| 1 | 4 | A | videomme | 50 | 1095.601 |
| 1 | 4 | A | videommmu_perception | 25 | 2293.094 |
| 1 | 4 | A | videommmu_comprehension | 25 | 1544.459 |
| 1 | 4 | A | videommmu_adaptation | 25 | 1225.150 |
| 1 | 4 | A | tempcompass-0 | 32 IDs | 1.308 |
| 1 | 4 | A | videomme-14 | 32 IDs | 15.499 |
| 2 | 2 | B | tempcompass | 300 | 159.608 |
| 2 | 2 | B | videomme | 50 | 1091.515 |
| 2 | 2 | B | videommmu_perception | 25 | 2312.346 |
| 2 | 2 | B | videommmu_comprehension | 25 | 1568.861 |
| 2 | 2 | B | videommmu_adaptation | 25 | 1229.411 |
| 2 | 2 | B | tempcompass-0 | 32 IDs | 1.668 |
| 2 | 2 | B | videomme-14 | 32 IDs | 16.329 |
| 2 | 4 | C | tempcompass | 300 | 161.431 |
| 2 | 4 | C | videomme | 50 | 1087.144 |
| 2 | 4 | C | videommmu_perception | 25 | 2312.429 |
| 2 | 4 | C | videommmu_comprehension | 25 | 1559.683 |
| 2 | 4 | C | videommmu_adaptation | 25 | 1224.063 |
| 2 | 4 | C | tempcompass-0 | 32 IDs | 1.540 |
| 2 | 4 | C | videomme-14 | 32 IDs | 15.980 |
| 3 | 2 | C | tempcompass | 300 | 163.443 |
| 3 | 2 | C | videomme | 50 | 1038.733 |
| 3 | 2 | C | videommmu_perception | 25 | 1127.943 |
| 3 | 2 | C | videommmu_comprehension | 25 | 1374.509 |
| 3 | 2 | C | videommmu_adaptation | 25 | 1627.788 |
| 3 | 2 | C | videommmu_comprehension-172 | 2 IDs | 61.789 |
| 3 | 2 | C | tempcompass-0 | 32 IDs | 1.574 |
| 3 | 2 | C | videomme-14 | 32 IDs | 15.859 |
| 3 | 4 | B | tempcompass | 300 | 160.058 |
| 3 | 4 | B | videomme | 50 | 1037.019 |
| 3 | 4 | B | videommmu_perception | 25 | 1121.940 |
| 3 | 4 | B | videommmu_comprehension | 25 | 1369.708 |
| 3 | 4 | B | videommmu_adaptation | 25 | 1619.428 |
| 3 | 4 | B | videommmu_comprehension-172 | 2 IDs | 60.308 |
| 3 | 4 | B | tempcompass-0 | 32 IDs | 1.635 |
| 3 | 4 | B | videomme-14 | 32 IDs | 16.327 |
| 4 | 2 | A | tempcompass | 300 | 155.546 |
| 4 | 2 | A | videomme | 50 | 1040.652 |
| 4 | 2 | A | videommmu_perception | 25 | 1131.253 |
| 4 | 2 | A | videommmu_comprehension | 25 | 1371.539 |
| 4 | 2 | A | videommmu_adaptation | 25 | 1626.730 |
| 4 | 2 | A | videommmu_comprehension-172 | 2 IDs | 59.986 |
| 4 | 2 | A | tempcompass-0 | 32 IDs | 1.329 |
| 4 | 2 | A | videomme-14 | 32 IDs | 15.348 |
| 4 | 4 | A | tempcompass | 300 | 155.803 |
| 4 | 4 | A | videomme | 50 | 1037.021 |
| 4 | 4 | A | videommmu_perception | 25 | 1132.154 |
| 4 | 4 | A | videommmu_comprehension | 25 | 1371.716 |
| 4 | 4 | A | videommmu_adaptation | 25 | 1625.965 |
| 4 | 4 | A | videommmu_comprehension-172 | 2 IDs | 60.041 |
| 4 | 4 | A | tempcompass-0 | 32 IDs | 1.354 |
| 4 | 4 | A | videomme-14 | 32 IDs | 15.608 |

Adaptive SparseVLM applies 0.05 at each of blocks 2, 6 and 15. B+C2+D, 2 fps, adaptive 576 cap, 512-position chunks, greedy EOS or 256 IDs. EXP-019 used different timing boundaries and retention. No historical times enter these ratios.

Supervised time per GPU 7.258 h across 4 paired launches. Plan `082900c0f0626eaeec8435fe1ce08e08847f5bc4b0c2cd082d4c1bca8244e915`. Exit 0 for all four completed rounds.
