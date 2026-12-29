# EXP-025V · What does quantization contribute to faster video inference?

**Supervisor review · 29 December 2026** · [Two-page brief](exp025v_supervisor_results_20261229.pdf) · [Original questions](exp025v_supervisor_20261228.md) · [Q3 measurements](../integration/exp025v/reports/q3_20261229T094733_493221Z/summary.md)

**Recommendation. Close the W8A8 throughput study and keep the 2B student.** The larger model benefits more from quantization during prefill. Only 8B at 8,192 positions beats its own BF16 prefill, and the gain disappears once we include 32 cached steps. The complete 2B video comparison missed the agreed speed threshold. Lower peak allocation is a consistent benefit. A workload that only fits after quantization would give that saving practical value.

**Next decision.** Test how much accuracy the frozen 2B QAT W8A16 model gives up for each additional reduction in video processing time or memory at 5% retention. The W8A16 checkpoint anchors the existing pruning study. Its speed advantage over pruned BF16 remains an open question. Keep W8A8 out of the r5 comparison so the selector and retention setting are the variables.

## Three questions, three levels of evidence

1. **Can INT8 math be faster?** [Q1, partial recovery](../integration/exp025v/review_projection_20261228.md). Seven scaled kernels reached 1.253× in one trace. With inputs already quantized, ordinary calls achieved 0.843× / 0.822× and direct calls with matched preallocation reached 1.226× / 1.297×. The earlier 1.025–1.029× advantage failed to repeat. Invocation and allocation choices can erase savings before conversion. The trace parser failed, and the shift in baseline remains unexplained. These SFT/RTN diagnostics cannot establish a production gain.
2. **Does calibration make 2B video faster enough to deploy?** [V3-A–C](../integration/exp025v/review_abc_20261228.md) measured roughly 0.991× BF16 for RTN CUTLASS. [Q2, all 18 stages verified](../integration/exp025v/review_de_20261229.md). On ten full-retention videos the best calibrated path, LightCompress, averaged 190.381 s versus 192.832 s for released BF16 SFT and 195.571 s for optimized trained W8A16. Its ratios against W8A16 were 1.02739× / 1.02713×. Against BF16 they were **1.00778× / 1.01799×**, both below the required 1.02× against each control in each order. It saved 1.310 GiB allocated on the longest request versus BF16, clearing the 1 GiB threshold, and only 39.81 MiB versus W8A16. Vision and embedding took 3.378 s less, exceeding the entire 2.451 s mean saving. Prefill took 0.618 s longer. The evidence gives no basis to credit decoder acceleration. E was skipped by rule. Quality remains unknown.
3. **Does size change the result?** [Q3, verified](../integration/exp025v/reports/q3_20261229T094733_493221Z/summary.md). Yes for relative prefill performance. There is no general latency win at either size. Both comparisons used fresh controls with the same raw weights within each size. Q2 remains the relevant deployment test. Its ten natural outputs used two tokens each. Q3 deliberately stresses cached decoding with a longer fixed continuation and excludes video.

## Q3 · Raw Qwen3-VL-Instruct results

Define **S** as median BF16 time divided by median W8A8 time at the same size and work. Above 1 means W8A8 is faster. The primary endpoint **R = S₈B / S₂B** asks whether this ratio improves with model size at 512 positions. R is dimensionless and compares two speedups.

| 512-position prefill | S₂B | S₈B | R | Observed R range |
|---|---:|---:|---:|---:|
| Forward | 0.5486 | 0.7925 | 1.4444 | 1.3874–1.5068 |
| Reverse | 0.7016 | 0.8025 | 1.1438 | 1.1052–1.1775 |
| Pooled | **0.6305** | **0.7990** | **1.2673** | **1.0882–1.5119** |

All three lower bounds exceed one, meeting the [predeclared direction rule](../integration/exp025v/Q3.md#matched-comparison). W8A8 still took **58.6% longer at 2B and 25.1% longer at 8B** at 512. The direction holds at 2,048 and 8,192 too. The size effect for decode is unresolved at every length because the reverse and pooled ranges for R include parity.

**Order sensitivity limits precision.** At 512, 2B BF16 prefill shifted from 28.82 to 36.98 ms (+28%) between the first and last arms, while W8A8 stayed near 52.5–52.7 ms. Pooling gives a median between distinct timing groups. Report both orders. The cause was unmeasured. Each S range divides the fastest BF16 sample by the slowest W8A8 sample and vice versa. R uses opposite endpoints. These describe observed variation on one device and carry no confidence level.

### What happens when we include decoding?

Each timing pair is **BF16 → W8A8** in milliseconds. The last two columns are a secondary analysis. Add the two intervals within each recorded request, then take the median for each arm. Separate phase medians need not sum to that value.

| Size | Positions | Prefill ms | S | 32 cached steps ms | S | Combined ms | S |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2B | 512 | 33.2 → 52.6 | 0.6305 | 972.9 → 1,598.8 | 0.6085 | 1,006.0 → 1,651.4 | 0.6092 |
| 2B | 2,048 | 135.5 → 216.7 | 0.6254 | 968.2 → 1,609.6 | 0.6015 | 1,104.6 → 1,825.2 | 0.6052 |
| 2B | 8,192 | 608.5 → 869.2 | 0.7000 | 988.3 → 1,606.3 | 0.6153 | 1,587.3 → 2,469.7 | 0.6427 |
| 8B | 512 | 54.5 → 68.1 | 0.7990 | 1,448.6 → 2,063.6 | 0.7020 | 1,503.1 → 2,131.7 | 0.7051 |
| 8B | 2,048 | 247.1 → 277.2 | 0.8914 | 1,434.7 → 2,075.7 | 0.6912 | 1,681.5 → 2,354.9 | 0.7140 |
| 8B | 8,192 | 1,346.5 → 1,265.3 | **1.0642** | 1,435.8 → 2,067.6 | 0.6944 | 2,782.0 → 3,332.3 | 0.8349 |

The 8B long prefill win repeated at 1.0632× / 1.0670×. It saved 81 ms, while decoding added 632 ms. Combined time increased **19.8%**. In every size and length cell, even the slowest BF16 combined sample beat the fastest W8A8 sample. This comparison cannot predict a natural two-token answer, longer video prompts or a general break-even length.

**Why the levels disagree.** At 512 rows the seven first-block projections measured 0.755× on 2B and 1.594× on 8B with pre-encoded inputs. Including four shared conversions gave 0.540× and 1.419×. Larger products plausibly spread fixed costs across more work. The isolated [projection path](../integration/exp025v/projection_worker.py) omits parts of the [deployed wrapper](../integration/exp025v/v3_backend.py), attention, cache handling and other decoder work. Multiplying this timing by depth would misattribute costs. Chunk size stayed at 512 even for longer prompts. Depth, head layout and attention geometry also differ by model. Width alone was never isolated.

**Memory.** At 8,192 positions peak allocated / reserved GiB went from 4.934 / 5.160 to 3.624 / 3.875 for 2B, and 17.624 / 17.912 to 11.160 / 11.412 for 8B. Peak allocation fell by 26.6% and 36.7%. The absolute savings stayed near 1.31 and 6.46 GiB across lengths, consistent with smaller weights and unchanged BF16 KV storage. Both models fit. Service capacity and accuracy remain untested.

## r5 · Is reducing retention again worthwhile?

[Historical development evidence](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md) puts full W8A16 at 466/850 (54.82%), adaptive SparseVLM r10 at 451 (53.06%), static FastV at 448 (52.71%) and DART at 411 (48.35%). Adaptive lost 76 and gained 61 against full W8. Its [five cutoffs](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_correctness_20261220.md) were all on adaptation. The small net loss masks 137 changed outcomes. At a proposed two percentage point limit on this pooled sample, 17 net losses would be allowed. **Adaptive already lost 15**, leaving two answers of headroom if the controls repeat. This illustrates the risk. Recompute the comparison against the new controls.

Historical adaptive model speedup was 3.15× versus full W8. Different sessions and 184 reused records on comprehension complicate rankings. Excluding comprehension put FastV ahead. The [B+C2+D ten-request check](../reproduction/GRACE/experiments/video_inference_optimization/review_20261224.md) measured 98.99 s for FastV, 100.12 s for DART and 100.22 s for adaptive at r10. This small unscored check used an earlier full W8 path. It gives little reason to assume a clear speed leader on the new stack.

### Count analysis before spending GPU time

r10 and r5 set **10% and 5% at each selection**. A visual token-layer counts one visual slot processed by one decoder block. Percentages below sum over 26,388,977 original visual slots and 28 blocks. Final counts include merged representatives. The [offline reconstruction](../integration/exp025v/supervisor_analysis.py) matched every historical layer count across 850 questions × three methods. Only the r10 columns were measured.

| Selector | Final slots r10 | Possible final slots r5 | Visual token-layers r10 | Conditional r5 | Relative reduction vs r10 |
|---|---:|---:|---:|---:|---:|
| Adaptive SparseVLM | 0.315% | 0.052–0.159% | 9.67% | 8.49–8.59% | 11.2–12.2% |
| Static FastV | 10.000% | 5.000% | 16.43% | 11.79% | 28.3% |
| DART | 10.002% | 5.001% | 16.43% | 11.79% | 28.3% |

The first two blocks alone cost 7.14% of dense visual token-layers. Adaptive selects after blocks 2, 6 and 15. At r10 the final layer retains only 83,097 slots across all questions. Even static r5 would process more visual token-layers than adaptive r10. Compare **within-method changes** first. A cross-method claim of better selection quality needs matched realized work or a measured quality–cost curve.

For r5 we hold the historical input lengths, query rater counts and DART pivot counts fixed. Follow the [selector](../reproduction/GRACE/evaluation/protocols/video_reducers.py) and [DART quota](../reproduction/GRACE/evaluation/protocols/feature_selectors.py). For adaptive, bound each priority matrix rank between zero and the smaller of its rater and visual counts. Propagate both endpoints through the drop, recycling and clustering rules. Output counts are monotone in rank and input length. These are conservative conditional bounds. They omit text, nonlinear attention cost, preprocessing, vision, selection, merging, overlap and decoding. **They cannot predict speedup, memory or accuracy.**

### Proposed sequence for review

1. **Agree on the decision first.** Test whether adaptive accuracy drops less from r10 to r5 than static FastV and DART, and whether any r5 setting gives a useful additional time or memory saving. Agree on the minimum worthwhile improvement over r10 before seeing results. The [publication planning target](publication_sprint_20261221.md) is ≥1.20× complete-request throughput or ≥20% lower peak allocation versus full W8, with ≤2 pp quality loss on a declared workload. This separate target alone cannot distinguish r5 from an equally useful r10. Keep r10 if r5 adds negligible benefit or sacrifices too much quality.
2. **Prepare a versioned GRACE protocol.** The [pipeline](../reproduction/GRACE/evaluation/protocols/video_pipeline.py#L45) and [trial runtime](../reproduction/GRACE/evaluation/protocols/video_trial_runtime.py#L249) bind reduced methods to 0.1. Carry the chosen retention through configuration, model execution, checks, cache keys and receipts. Preserve historical gates. Verify no-op logits, packed execution, short and long references, stage rounding, merged lineage, unpruned text and positions, physical sequence and KV lengths. Hold the optimized packed backend and B+C2+D fixed across arms, including device features, two Decord threads and one CPU lookahead reset at suite boundaries.
3. **Pilot before committing the budget.** After review and separate approval, measure a small matched sample across suites and length extremes with reversed timing order. Estimate cost including fresh controls, validation and export. The earlier 20 GPU-hour plan cannot be assumed sufficient. Historical timings alone suggested 17.8 request-hours for three reduced arms. Prioritize full W8 plus adaptive r10 and r5 if constrained, then add both static FastV settings, then DART. Seven arms total would mean 5,950 scored requests. Mark missing arms as partial. Defer dynamic FastV.
4. **Score only after clearance.** Freeze the same 850 development questions, preprocessing, seed, 256-token cap and scoring. Use 600 TempCompass MC, 100 short/medium VideoMME and 50 each on Video-MMMU perception, comprehension and adaptation. Use fresh controls and measurements. Keep answer import paused. Report per-suite, pooled and equal-suite scores, paired gains and losses, cap hits, output lengths and paired uncertainty clustered by source video. Flag cutoff-affected comparisons. Measure preparation through queue drain, split wait, vision, selection, prefill and decode, and record peak allocated/reserved memory and actual counts. Report how much each suite contributes to accuracy and elapsed time.
5. **Separate the next hypotheses.** If quantization's incremental deployment value remains decisive, choose one selector and compare full/pruned × BF16/W8 on identical videos and matched realized budgets. Different SFT and QAT checkpoints would compare deployments. Isolating precision requires same-source weights and controlled execution. Reopen 8B only for a specific long-prefill or capacity requirement with a quality check. Keep EXP-026 deferred unless a viable deployment shows a measured PTQ quality deficit.
6. **For training, preserve the [four-cell design](publication_sprint_20261221.md#1--isolate-training-exposure).** Compare dense CE-QAT with pruning-active CE-QAT from the same released BF16 SFT, same 32,768 examples, order, seed and 256 updates. Evaluate both full and under the same pruning rule. Require improvement over sequential pruning and check full-context regression separately. The proposed initial training rule remains static FastV at 50% after block 2. Video r5 is a development screen. Confirm held-out media disjointness, prompt-only selection, label and gradient alignment and packed export parity before training. Defer teacher and additional precision studies.

## Evidence and reproduction

[Q3 completion](../integration/exp025v/reports/q3_20261229T094733_493221Z/complete.json) · [Numeric receipt](../integration/exp025v/reports/q3_20261229T094733_493221Z/result.json) · [Historical r10 manifest](../reproduction/GRACE/reports/run_audits/INTERIM_postquant_videos_bf16_w8_r010_videommmu50_20261220T035829_977840Z/manifest.json)

- Operator parent `aee960d`, returned at `82faf11`. GRACE `86aa7a2`, LLMC `61c9cca`. Qwen3-VL-2B-Instruct `89644892e4d85e24eaac8bacfd4f463576704203` (28 × 2,048) and 8B-Instruct `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` (36 × 4,096). One A100-SXM4-40GB, Python 3.11.18, Torch 2.5.1+cu121, Transformers 5.9.0, Triton 3.1.0. Exit 0. Worker 25 min 44 s (0.4289 GPU-hours), including 378 s for timing and warmup. A–C, D and Q3 together account for about 2.30 verified GPU-hours. This subtotal excludes Q1 and earlier work.
- Independent LightCompress SmoothQuant exports, α = 0.5, same 64 ShareGPT4V images and 64 NExT-QA training videos as Q2. Matched processed receipts, distinct statistics and packs. Native vLLM row conversion and scaled CUTLASS in the same Hugging Face decoder. BF16 attention, KV cache and output head. Full model resident, one at a time. Recorded export, integer reference, launch, count, cache and repeated-output checks passed.
- Batch one, seed 42, deterministic text prefixes in 512-position chunks from empty cache, final-position head and 32 forced cached forwards. Reverse all four arms. Three warmups and five timed samples per cell per order, 120 timed requests. Local replay checks the returned records and source bindings. Weights, private inputs and GPU execution were unavailable for independent reproduction.

From the parent root with the existing Python 3.11+ analysis environment and CUDA hidden, the following command verifies Q3, prints the secondary timings and checks the historical telemetry before calculating the bounds.

```bash
CUDA_VISIBLE_DEVICES='' python -B -m integration.exp025v.supervisor_analysis
```
