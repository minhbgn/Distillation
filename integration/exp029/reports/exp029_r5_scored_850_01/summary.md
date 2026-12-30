# EXP-029 · Does quantization help after adaptive r5 pruning?

Qwen3-VL-2B, batch one, two concurrent A100-SXM4-40GB workers. Each candidate answered the same 850 EXP-019 development questions once. Each order used a different 425 questions. Order, device and question mix change together.

A is released BF16 SFT. B uses the same source with Q2 LightCompress SmoothQuant W8A8. C uses trained QAT W8A16 with optimized packed projections. C changes both execution and weights.

## Accuracy and complete inference time

Each row counts 850 natural questions once. A is shown separately for each paired control. The 16 fixed probes and all warmups are excluded. Caps remain in the denominator. Treat comparisons affected by caps as provisional. Timing ends before private writes and offline scoring.

| Deployment | Correct | Accuracy | Seconds | Requests/h | Peak GiB | Caps | Final slots | Changed outputs vs v1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 for B | 418/850 | 49.18% | 11771.47 | 259.95 | 8.159 | 2 | 0.1580% | 0 |
| LightCompress W8A8 | 418/850 | 49.18% | 11709.08 | 261.34 | 6.849 | 1 | 0.1580% | 0 |
| BF16 for C | 418/850 | 49.18% | 11722.48 | 261.04 | 8.159 | 2 | 0.1580% | 0 |
| QAT W8A16 | 417/850 | 49.06% | 11723.04 | 261.02 | 6.888 | 5 | 0.1586% | 0 |

## Paired correctness at r5

Lost and gained count changes relative to the BF16 control on the same GPU and questions.

| Candidate | Suite | N | BF16 | Candidate | Change (pp) | Lost | Gained |
|---|---|---:|---:|---:|---:|---:|---:|
| B | tempcompass | 600 | 53.00% | 53.50% | +0.50 | 12 | 15 |
| B | videomme | 100 | 48.00% | 47.00% | -1.00 | 4 | 3 |
| B | videommmu_perception | 50 | 38.00% | 26.00% | -12.00 | 7 | 1 |
| B | videommmu_comprehension | 50 | 20.00% | 22.00% | +2.00 | 0 | 1 |
| B | videommmu_adaptation | 50 | 46.00% | 52.00% | +6.00 | 0 | 3 |
| B | All | 850 | 49.18% | 49.18% | +0.00 | 23 | 23 |
| C | tempcompass | 600 | 53.00% | 53.17% | +0.17 | 40 | 41 |
| C | videomme | 100 | 48.00% | 53.00% | +5.00 | 5 | 10 |
| C | videommmu_perception | 50 | 38.00% | 38.00% | +0.00 | 3 | 3 |
| C | videommmu_comprehension | 50 | 20.00% | 16.00% | -4.00 | 3 | 1 |
| C | videommmu_adaptation | 50 | 46.00% | 36.00% | -10.00 | 7 | 2 |
| C | All | 850 | 49.18% | 49.06% | -0.12 | 58 | 57 |

BF16 controls differed in correctness on 0/850 questions.

## Historical context for the retention question

EXP-019 reported 466/850 full W8 and 451/850 adaptive r10. This QAT W8A16 r5 run scored 417/850, a change of -5.76 pp versus historical full W8 and -4.00 pp versus historical r10. The r5 score is 89.48% of the historical full score. The pipeline and packed execution changed. These descriptive differences cannot establish a matched degradation threshold. No full or r10 inference ran in this comparison.

## Timing decision

**B versus A · withheld across 850.** Natural speedup withheld because generated lengths differed. Paired A took 11,771.5 s and B took 11,709.1 s (260.0 and 261.3 requests/h). Peak allocated savings +1.310 GiB. Work differed on 0 questions and length on 1.

**C versus A · withheld across 850.** Natural speedup withheld because generated lengths differed. Paired A took 11,722.5 s and C took 11,723.0 s (261.0 and 261.0 requests/h). Peak allocated savings +1.271 GiB. Work differed on 541 questions and length on 8.

| Candidate | Order | GPU | A / candidate s | A / candidate requests/h | Natural ratio | Work / length / lineage differences | Fixed ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| B | Forward | 2 | 6420.44 / 6328.67 | 238.3 / 241.8 | withheld | 0 / 1 / 425 | 0.94027× |
| B | Reverse | 4 | 5351.03 / 5380.40 | 285.9 / 284.4 | 0.99454× | 0 / 0 / 425 | 0.92344× |
| C | Forward | 4 | 6372.16 / 6337.10 | 240.1 / 241.4 | withheld | 259 / 4 / 425 | 0.97960× |
| C | Reverse | 2 | 5350.32 / 5385.94 | 286.0 / 284.1 | withheld | 282 / 4 / 425 | 0.98639× |

Ratios divide matched BF16 seconds by candidate seconds. The aggregate divides paired time sums. Different stage counts limit ratios to same-policy deployments. Equal counts can hide different selections. Fixed-32 probes cannot qualify a natural result.

## Allocation and request timing

Peaks show allocated / reserved GiB. Savings subtract candidate allocation from paired A. Seconds are sums except mean TTFT. Selector time is included in prefill. CPU preparation overlaps inference. The complete clock includes media preparation, greedy stopping, string decoding and drain.

| Round | GPU | Arm | Natural peak | Saved GiB | 172 peak | 172 saved GiB | Wait | CPU prep | Vision | Prefill | Selector | Decode | Mean TTFT | Generated IDs | Caps | Final slots % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | A | 8.159 / 8.881 | +0.000 | — | — | 3987.91 | 5460.99 | 1470.33 | 927.52 | 290.52 | 22.38 | 15.031 | 1107 | 1 | 0.1589 |
| 1 | 4 | A | 8.159 / 8.881 | +0.000 | — | — | 3951.41 | 5412.93 | 1454.92 | 931.45 | 290.88 | 21.92 | 14.918 | 1107 | 1 | 0.1589 |
| 2 | 2 | B | 6.849 / 7.674 | +1.310 | — | — | 3869.23 | 5340.78 | 1475.48 | 944.58 | 291.25 | 26.89 | 14.804 | 1046 | 0 | 0.1589 |
| 2 | 4 | C | 6.888 / 7.613 | +1.271 | — | — | 3922.45 | 5372.22 | 1413.82 | 950.85 | 283.41 | 37.80 | 14.798 | 1395 | 2 | 0.1601 |
| 3 | 2 | C | 6.878 / 7.672 | +1.256 | 6.858 / 7.613 | +1.272 | 2952.14 | 4448.44 | 1429.28 | 944.97 | 284.74 | 47.34 | 12.538 | 1630 | 3 | 0.1570 |
| 3 | 4 | B | 6.824 / 7.811 | +1.310 | 6.820 / 7.537 | +1.310 | 2921.84 | 4429.97 | 1459.91 | 955.59 | 291.10 | 30.60 | 12.564 | 1105 | 1 | 0.1571 |
| 4 | 2 | A | 8.134 / 8.881 | +0.000 | 8.130 / 8.881 | +0.000 | 2924.49 | 4423.14 | 1461.09 | 930.01 | 292.34 | 22.19 | 12.514 | 1105 | 1 | 0.1571 |
| 4 | 4 | A | 8.134 / 8.881 | +0.000 | 8.130 / 8.881 | +0.000 | 2931.87 | 4425.75 | 1458.79 | 925.63 | 290.09 | 22.25 | 12.515 | 1105 | 1 | 0.1571 |

## Concurrent timing checks

- GPU 2 BF16 reverse versus forward wall change -16.67% (at least 2%, interpret cautiously).
- GPU 4 BF16 reverse versus forward wall change -16.02% (at least 2%, interpret cautiously).

Maximum synchronized start skew 0.05 ms. Host contention and sample differences can affect elapsed time. These observations cannot identify a kernel effect.

## Suite wall times

Comprehension includes 172. Its separate row is a diagnostic. TempCompass 0 and VideoMME 14 fixed probes are excluded from natural totals.

| Round | GPU | Arm | Suite or probe | Questions or IDs | Seconds |
|---|---|---|---|---|---|
| 1 | 2 | A | tempcompass | 300 | 158.985 |
| 1 | 2 | A | videomme | 50 | 1110.335 |
| 1 | 2 | A | videommmu_perception | 25 | 2366.172 |
| 1 | 2 | A | videommmu_comprehension | 25 | 1560.633 |
| 1 | 2 | A | videommmu_adaptation | 25 | 1224.314 |
| 1 | 2 | A | tempcompass-0 | 32 IDs | 1.326 |
| 1 | 2 | A | videomme-14 | 32 IDs | 15.357 |
| 1 | 4 | A | tempcompass | 300 | 159.116 |
| 1 | 4 | A | videomme | 50 | 1108.006 |
| 1 | 4 | A | videommmu_perception | 25 | 2333.207 |
| 1 | 4 | A | videommmu_comprehension | 25 | 1553.051 |
| 1 | 4 | A | videommmu_adaptation | 25 | 1218.781 |
| 1 | 4 | A | tempcompass-0 | 32 IDs | 1.309 |
| 1 | 4 | A | videomme-14 | 32 IDs | 15.505 |
| 2 | 2 | B | tempcompass | 300 | 161.877 |
| 2 | 2 | B | videomme | 50 | 1082.677 |
| 2 | 2 | B | videommmu_perception | 25 | 2306.101 |
| 2 | 2 | B | videommmu_comprehension | 25 | 1554.192 |
| 2 | 2 | B | videommmu_adaptation | 25 | 1223.826 |
| 2 | 2 | B | tempcompass-0 | 32 IDs | 1.676 |
| 2 | 2 | B | videomme-14 | 32 IDs | 16.066 |
| 2 | 4 | C | tempcompass | 300 | 164.423 |
| 2 | 4 | C | videomme | 50 | 1083.343 |
| 2 | 4 | C | videommmu_perception | 25 | 2310.006 |
| 2 | 4 | C | videommmu_comprehension | 25 | 1558.866 |
| 2 | 4 | C | videommmu_adaptation | 25 | 1220.461 |
| 2 | 4 | C | tempcompass-0 | 32 IDs | 1.547 |
| 2 | 4 | C | videomme-14 | 32 IDs | 15.618 |
| 3 | 2 | C | tempcompass | 300 | 164.131 |
| 3 | 2 | C | videomme | 50 | 1034.695 |
| 3 | 2 | C | videommmu_perception | 25 | 1141.594 |
| 3 | 2 | C | videommmu_comprehension | 25 | 1388.977 |
| 3 | 2 | C | videommmu_adaptation | 25 | 1656.547 |
| 3 | 2 | C | videommmu_comprehension-172 | 2 IDs | 61.355 |
| 3 | 2 | C | tempcompass-0 | 32 IDs | 1.532 |
| 3 | 2 | C | videomme-14 | 32 IDs | 16.024 |
| 3 | 4 | B | tempcompass | 300 | 162.782 |
| 3 | 4 | B | videomme | 50 | 1042.664 |
| 3 | 4 | B | videommmu_perception | 25 | 1142.311 |
| 3 | 4 | B | videommmu_comprehension | 25 | 1385.728 |
| 3 | 4 | B | videommmu_adaptation | 25 | 1646.920 |
| 3 | 4 | B | videommmu_comprehension-172 | 2 IDs | 60.691 |
| 3 | 4 | B | tempcompass-0 | 32 IDs | 1.675 |
| 3 | 4 | B | videomme-14 | 32 IDs | 16.733 |
| 4 | 2 | A | tempcompass | 300 | 158.578 |
| 4 | 2 | A | videomme | 50 | 1041.922 |
| 4 | 2 | A | videommmu_perception | 25 | 1133.230 |
| 4 | 2 | A | videommmu_comprehension | 25 | 1374.736 |
| 4 | 2 | A | videommmu_adaptation | 25 | 1641.853 |
| 4 | 2 | A | videommmu_comprehension-172 | 2 IDs | 59.635 |
| 4 | 2 | A | tempcompass-0 | 32 IDs | 1.325 |
| 4 | 2 | A | videomme-14 | 32 IDs | 15.992 |
| 4 | 4 | A | tempcompass | 300 | 158.514 |
| 4 | 4 | A | videomme | 50 | 1042.781 |
| 4 | 4 | A | videommmu_perception | 25 | 1136.429 |
| 4 | 4 | A | videommmu_comprehension | 25 | 1372.574 |
| 4 | 4 | A | videommmu_adaptation | 25 | 1640.734 |
| 4 | 4 | A | videommmu_comprehension-172 | 2 IDs | 59.710 |
| 4 | 4 | A | tempcompass-0 | 32 IDs | 1.302 |
| 4 | 4 | A | videomme-14 | 32 IDs | 15.696 |

Adaptive SparseVLM applies 0.05 at each of blocks 2, 6 and 15. B+C2+D, 2 fps, adaptive 576 cap, 512-position chunks, greedy EOS or 256 IDs. EXP-019 used different timing boundaries and retention. No historical times enter these ratios.

Supervised time per GPU 7.278 h across 4 paired launches. Plan `7ad3eb5eb7ab34c903b9f31310ced452983d8ae42e9882a044c1b1f33a477e22`. Exit 0 for all four completed rounds.
