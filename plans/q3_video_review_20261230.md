# Q3 video results and the case for pruning-aware training

**30 December 2026** · [One-page supervisor brief](q3_video_brief_20261230.pdf) · [Verified Q3 video summary](../integration/exp025v/reports/video_size_20261229T114830_164852Z/summary.md) · [Numeric record](../integration/exp025v/reports/video_size_20261229T114830_164852Z/result.json)

## Suggested update to the supervisor

> We measured complete video inference on one A100 at batch one. With W8A8, the 8B model gained 0.42% throughput on nine natural answers and 0.51% on two fixed-length probes. The 2B model lost 1.77% and 3.86% respectively. Peak allocated memory fell by 6.46 GiB on 8B and 1.31 GiB on 2B. On 8B, processing long prompts got faster, but the gain mostly disappeared across the full video pipeline. An earlier pruning pilot showed much larger savings on long prompts and a penalty on short ones. I propose keeping 2B, comparing pruned BF16 and packed W8 on the same inputs, then testing whether training with pruning can recover accuracy at the same measured speed. Can we prioritize long-video throughput with a two-point quality budget and keep short inputs as a regression check?

## What the run establishes

The [instrumented protocol](../integration/exp025v/Q3.md#end-to-end-video-comparison) measures from before media preparation to decoded strings, queue drain and CUDA completion. It includes the Q2-style checks. One-item lookahead can overlap work inside a suite. Times below are **mean wall seconds per pass** across two opposite orders. Speedup divides summed BF16 seconds by summed W8A8 seconds for the same model and workload. These are throughput measurements. They do not estimate isolated serving latency.

| Raw Instruct | Work per pass | BF16 s | W8A8 s | Forward / reverse | Pooled | Peak allocated GiB, BF16 → W8A8 |
|---|---|---:|---:|---:|---:|---:|
| 2B | Nine natural | 78.453 | 79.862 | 0.97786 / 0.98689 | 0.98235× | 12.886 → 11.575 |
| 8B | Nine natural | 147.425 | 146.802 | 1.00354 / 1.00495 | 1.00424× | 28.874 → 22.410 |
| 2B | Two fixed-32 | 32.143 | 33.434 | 0.95190 / 0.97086 | 0.96138× | 12.594 → 11.284 |
| 8B | Two fixed-32 | 55.464 | 55.183 | 1.00753 / 1.00268 | 1.00510× | 28.458 → 21.994 |

- **Size and speed answer different questions.** With fixed work, 1.00510 / 0.96138 = **1.04548×** using full precision. This compares two speedups. The 8B gain over its own BF16 is **0.51%**. Even quantized 8B took **1.72× as long as BF16 2B** on those fixed probes. A quality advantage would have to justify the extra time. Quality was unscored.
- **Natural lengths matched within each size.** TempCompass 4 produced eight IDs at 2B and seven at 8B. The protocol withholds the natural cross-size ratio. The two fixed probes each use 32 generated IDs including the first prediction, or 31 cached forwards. Different case mixes prevent estimating an output-length crossover.
- **Memory is the clearest benefit.** Natural peak allocation fell 10.2% at 2B and 22.4% at 8B. Peak reserved fell from 14.791 to 13.582 GiB and 31.213 to 24.793 GiB respectively. The largest Q2 case, Video-MMMU 172, was excluded for every arm because of estimated 8B BF16 capacity. This run cannot establish whether W8A8 fits that case.
- **Scope.** Both 8B orders slightly favored W8A8. Neither reached 1.02× BF16. The previous 2% deployment threshold provides scale only. Q3 lacks the second W8A16 control and case 172 required by Q2. Two orders on the same inputs provide no confidence interval or general deployment claim.

### Where the time changed

Positive seconds mean that W8A8 saved time. These are differences between mean sums, BF16 minus W8A8. Preparation wait is the visible wait after overlap. Staging, queue handling and small residuals explain gaps between the component sum and wall. The shared BF16 vision path varied between arms. These differences locate elapsed time without establishing a cause.

| Size and work | Prefill | Cached decode | Vision + embeddings | Visible wait | Wall saved |
|---|---:|---:|---:|---:|---:|
| 2B natural | −1.329 | −0.547 | +0.116 | +0.333 | **−1.410** |
| 8B natural | +3.009 | −0.444 | −1.903 | −0.049 | **+0.623** |
| 2B fixed-32 | −0.349 | −0.881 | −0.071 | +0.007 | **−1.291** |
| 8B fixed-32 | +1.023 | −0.747 | +0.024 | −0.022 | **+0.282** |

**The input mix matters.** The three VideoMME questions consumed 97.2% of 8B BF16 natural wall time. On these 65,603–67,929-position prompts, 8B W8A8 saved 1.008–1.119 s of prefill on every question in both orders. The six 1,233–1,365-position TempCompass requests together lost 0.639 s end to end. The large vision differences moved from VideoMME 23 in the forward order to 14 in reverse. Do not subtract that variation to claim a larger gain.

| Suite window | 2B speedup | 8B speedup | 8B BF16 → W8A8 seconds |
|---|---:|---:|---:|
| TempCompass, six natural | 0.778× | 0.866× | 4.135 → 4.775 |
| VideoMME, three natural | 0.993× | 1.009× | 143.290 → 142.028 |
| TempCompass 0, fixed-32 | 0.709× | 0.803× | 2.151 → 2.679 |
| VideoMME 14, fixed-32 | 0.978× | 1.015× | 53.313 → 52.504 |

This split is exploratory. Suite, media, input length and natural output length vary together. Even with output length fixed, each suite has just one probe. The result supports testing a length-based policy. It does not identify a switching threshold. Output/cache digests matched across precisions for every 8B case. At 2B they differed on VideoMME 23 natural and both fixed probes in each order. Neither pattern establishes accuracy. The preflight harness scores in the console do not evaluate these arms.

## What EXP-025, Q1 and Q2 add

| Evidence | Interpretation for speed-first deployment |
|---|---|
| [EXP-025 native RTN](exp025v3_20261226.md) and [V3 A–C CUTLASS](../integration/exp025v/review_abc_20261228.md) | On the original ten natural SFT requests, native W8A8 delivered 0.985× / 0.992× BF16 and CUTLASS 0.991× / 0.991×. Changing the matrix kernel alone did not clear the speed target. |
| [Q1 partial diagnostic](../integration/exp025v/review_projection_20261228.md) | One trace of seven scaled kernels reached 1.253×. Ordinary pre-encoded calls reached 0.843× / 0.822×. Recovered measurements after the parser failure show sensitivity to invocation and allocation. Q1 has no end-to-end result. |
| [Q2 calibrated 2B SFT](../integration/exp025v/review_de_20261229.md) | LightCompress reached 1.00778× / 1.01799× BF16 and 1.02739× / 1.02713× optimized W8A16 on ten requests. BF16 vision and embeddings saved 3.378 s while decoder prefill cost 0.618 s more. The original rejection stands. On the common nine, 1.01660× natural and 0.98252× fixed-32 use SFT controls. Q3 uses raw checkpoints and different natural lengths. |
| [Q3 decoder](../integration/exp025v/reports/q3_20261229T094733_493221Z/summary.md) and [combined analysis](exp025v_supervisor_results_20261229.md) | At 8B, conversion-inclusive projections reached 1.419×. Prefill at 8,192 positions achieved 1.064×, falling to 0.835× with 32 additional cached steps. VideoMME has much longer prompts. There the prefill gain survived 31 cached steps on case 14, while TempCompass 0 slowed down. |

**Research implication.** Quantization has shown a capacity benefit. Pruning changes the sequence length and the number of projection calls, so the two speedups cannot be multiplied. Aggressive pruning could remove the long-prefill work where 8B INT8 helped most. The decisive comparison is quantized and pruned versus BF16 with the same pruning policy.

## A speed-first path to joint training

**Working hypothesis.** Can pruning-aware quantization training recover enough accuracy to let a 2B model use fewer visual tokens at a fixed quality floor? Compare the fastest configurations that meet that floor, including a pruned BF16 alternative. If the joint model reaches the same quality at a lower measured wall time than sequential pruning, training has created a practical speed benefit.

1. **Establish where pruning pays.** Reanalysis of [EXP-022](../reproduction/GRACE/experiments/video_inference_optimization/review_20261224.md) on the same nine natural inputs gives 75.60 s for BF16, 33.92 s for W8 + static FastV r10 and 34.50 s for W8 + adaptive SparseVLM r10. The adaptive comparison was 2.30× BF16 on VideoMME but 0.76× on TempCompass. These are historical cross-stage comparisons using the earlier packed backend, different checkpoints and two-ID answers. They motivate fresh controls. They cannot establish quantization's incremental value or rank selectors.
2. **Keep the agreed retention pilot small.** On frozen optimized 2B W8A16, compare full, adaptive r10 and r5 with identical video settings and reversed orders. Add a dense BF16 reference and the same selector on BF16 at the best viable budget for the speed decision. Time preparation through returned answer, isolate validation from timing as proposed in [EXP-026](exp026_028_quantized_inference.md#exp-026), and keep fixed output probes separate. Report short and long buckets, selection overhead, actual retained tokens per layer, KV, peaks and cutoffs. Compare a simple bypass on short inputs before investing in a learned routing policy.
3. **Set the decision before scoring.** Retain the [planning target](publication_sprint_20261221.md) of at least 1.20× complete throughput over matched full W8 with at most two percentage points lost. For a speed-first claim, also require a win over the fastest eligible BF16 alternative. A memory-only win supports a capacity claim. I propose requiring at least 5% extra throughput over r10 in both orders to justify r5. The supervisor should approve that new margin before measurement. The [historical 850-question screen](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md) gave adaptive r10 451/850 versus 466/850 for full W8, a 1.76-point loss with cutoff caveats. At a two-point limit that leaves only two further net errors. The adaptive 10% setting applied three times left 0.315% of visual slots. Track actual work, not the nominal label alone.
4. **Train only where accuracy limits a fast configuration.** Compare dense CE-QAT and CE-QAT with pruning active from the same released 2B SFT, matching 32,768 examples, order, seed and 256 updates. Evaluate each packed model full and pruned. The main contrast is joint versus sequential at identical deployment settings. Report full-context regression and whether the joint model tolerates a faster budget. A comparison against a different trained checkpoint tests deployment choice. Isolating arithmetic requires same-source weights. The existing static FastV 50% image pilot can validate mechanics but cannot establish transfer to adaptive video pruning. Review selector alignment, prompt-only selection, label handling and held-out video separation before training.
5. **Stop when the decision is clear.** If pruned BF16 is faster and meets the memory and quality requirements, use it for the speed-first baseline. If W8 only enables a constrained memory budget, report that trade-off separately. Defer further kernel tuning, full-engine migration and 8B training unless the target workload changes. If pruning already meets the quality floor, require a credible faster budget before spending training time.

**Proposed scope for review.** First authorize protocol design and a bounded timing pilot only. The nine-case Q2 BF16 and W8A16 natural arms took about 77.5 and 79.5 s. Five arms × two orders at roughly 80 s per arm suggests 13 minutes of natural windows alone. Two fixed probes per arm at roughly 32 s add five minutes. A provisional one-A100-hour ceiling leaves time for preflight, loads and untimed parity checks. Reassess after the first arm. No new training, full scoring or GPU work is authorized by this review.

## Verification and arithmetic

Local replay on 30 December verified the three-file [bundle](../integration/exp025v/reports/video_size_20261229T114830_164852Z/complete.json) at parent `a234696`. The 29 December operator run used parent `d708b79`, GRACE `86aa7a2`, LLMC `61c9cca`, A100-SXM4-40GB, Torch 2.5.1+cu121, Transformers 5.9.0, seed 42, batch one, B+C2+D, full retention and the retained [Q3 raw model packs](../integration/exp025v/Q3.md#matched-comparison). Exit 0, 1,780 s supervised, 88 timed requests over 32 windows. Local replay verifies transferred evidence and historical bindings. It does not independently inspect server assets, witness execution or score answers.

```bash
CUDA_VISIBLE_DEVICES='' ~/miniconda3/envs/sc4001/bin/python -B -m integration.exp025v.video_size verify \
  integration/exp025v/reports/video_size_20261229T114830_164852Z
```

For Q3, group `rows` by size, arm and order. Sum window `seconds` for indices 0+1 or 2+3. For each phase sum the corresponding nested request field over the same windows. Average the two orders and subtract W8A8 from BF16. For EXP-022 use [stages 03, 08 and 12](../reproduction/GRACE/reports/video_inference_optimization/video_adaptive_20261223T101816Z_20261223T125539_520071Z/manifest.json), restrict `evidence.rounds` to B+C2+D and the two named suites, and average each stage's summed window seconds. All 13 EXP-022 stages verified locally.
