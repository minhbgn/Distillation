# EXP-029 · Model speed and accuracy relative to unpruned BF16

**Qwen3-VL-2B · 850 development questions · 30 December 2026**

Both pruned BF16 runs and pruned W8A8 scored 418/850. Pruned QAT W8A16 scored 417/850. The three pruned configurations took about 4,825–4,896 model seconds. Neither quantized configuration demonstrated an additional speed advantage over its paired pruned BF16 control.

| Configuration | TempCompass | VideoMME | Perception | Comprehension | Adaptation | Overall | Δ vs BF16 (pp) | Model seconds | Model speed vs BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 unpruned | 60.67 | 61 | 38 | 20 | 42 | 55.88 | 0.00 | 15,871.18 | 1.00× |
| BF16 pruned | 53.00 | 48 | 38 | 20 | 46† | 49.18 | −6.71 | ≈4,824.92 / 4,830.27 | ≈3.29× / 3.29× |
| QAT W8A16 unpruned | 60.50 | 61 | 36 | 14 | 34† | 54.82 | −1.06 | 19,748.69 | 0.80× |
| QAT W8A16 pruned | 53.17 | 53 | 38 | 16† | 36† | 49.06 | −6.82 | ≈4,827.27 | ≈3.29× |
| LightCompress W8A8 unpruned | — | — | — | — | — | — | — | — | — |
| LightCompress W8A8 pruned | 53.50 | 47 | 26 | 22 | 52† | 49.18 | −6.71 | ≈4,896.34 | ≈3.24× |

All accuracy columns are percentages. Each question counts once. Differences use the exact counts relative to 475/850. † marks suites with answers reaching 256 generated tokens. These answers remain in the scores. The two BF16 r5 timings correspond to the W8A16 and W8A8 controls respectively. Both controls agreed on every correctness flag. Dashes indicate missing 850-question measurements.

### What the ratios measure

The [EXP-019 table](../../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md) divides total unpruned BF16 model seconds by total model seconds for each method. Its [CSV](../../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.csv) gives 15,871.18 / 6,278.08 = 2.53× for adaptive r10. Including video preparation gave 1.76× against BF16. The old 3.15× used unpruned QAT as the reference (19,748.69 / 6,278.08).

The [EXP-019 timer](../../reproduction/GRACE/evaluation/protocols/postquant_video_worker.py) spans vision and embedding through completed token generation. For [scored EXP-029](reports/exp029_r5_scored_850_01/result.json), sum `vision + staging + prefill + decode` per natural question using [the two control pairings](scored/protocol.py). [Prefill already includes selection](adapter.py). Exclude preparation, fixed probes, warmups, text conversion and scoring. The [scored worker](scored/worker.py) did not save a continuous model timer, so the estimates omit overhead between phases.

The r5 rows compare different runs and include changes to the video pipeline and packed execution. These ratios cannot isolate pruning or establish a matched throughput gain. The [original timing decision](reports/exp029_r5_scored_850_01/summary.md) still holds. Generated lengths differed on eight W8A16 and one W8A8 questions relative to the paired controls.

### Separate timing check on ten shared questions

The [EXP-025V3 Q2 pilot](../exp025v/review_de_20261229.md) timed unpruned W8A8 without scoring it. For these ten questions only, the unpruned BF16 reference is 153.37 model seconds, averaged across both orders. All deployments generated two tokens per question. The r5 estimates use those same ten question IDs from the scored run. Different sessions and concurrency limit this comparison.

| Precision | Unpruned vs unpruned BF16 | Pruned vs unpruned BF16 |
|---|---:|---:|
| BF16 | 1.00× | ≈2.84× / 2.86× |
| QAT W8A16 | 0.99× | ≈2.94× |
| LightCompress W8A8 | 1.02× | ≈2.82× |

The pilot covers six TempCompass, three VideoMME and one Video-MMMU question. Its ratios apply only to that mix.
