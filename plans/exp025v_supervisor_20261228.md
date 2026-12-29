# EXP-025V · What does quantization add to visual token reduction?

**29 December 2026 · Q3 is next.** [Q1 partial evidence](../integration/exp025v/review_projection_20261228.md) explains how dispatch costs can erase kernel gains. [Q2 verified](../integration/exp025v/review_de_20261229.md) with no qualifying deployment. E was skipped. Proceed to the [Q3 operator manual](../integration/exp025v/Q3.md#step-by-step-operator-manual) after review. The original Q1 and Q2 designs below are retained for context. The 2B student remains the research target.

**Decision for the supervisor.** Should we include quantization in the token reduction study because it increases throughput, because it makes a useful workload fit in memory, or should we focus on token reduction alone? We need to distinguish a limitation of our implementation from a limitation of the workload before investing in training.

| Order | Question | Evidence to bring to the meeting |
|---|---|---|
| 1 | Why does INT8 barely beat BF16 when activations are already quantized? | Per-shape timings and a short account of where the measured advantage disappears |
| 2 | Does calibrated LightCompress W8A8 change the complete 2B video result? | V3-D matched throughput and memory, fidelity checklist, V3-E quality result or documented reason for stopping |
| 3 | Does the relative benefit increase from 2B to 8B? | V4 within-model BF16 versus W8A8 ratios at matched input lengths, with uncertainty |

## Evidence we already have

The [verified V3-A–C review](../integration/exp025v/review_abc_20261228.md) covers one A100-SXM4-40GB, batch one and full visual retention. For ten natural requests, mean wall times were 195.343 s for BF16, 201.514 s for optimized QAT W8A16 and 197.149 s for round-to-nearest (RTN) W8A8 CUTLASS. The last retained **99.08% of BF16 throughput** and saved **1.3104 GiB** of peak allocated memory on the longest request. Neither RTN arm qualified. Accuracy is unscored.

The CUTLASS prefill penalty was 33.18% across six short requests and 0.50% on the longest. Long prompts increase the attention work left in BF16 while each full projection still processes 512 rows. Shared attention cost could dilute the relative slowdown. The suites also differ in content and tail lengths. Operation counts alone cannot establish elapsed time.

[LLMC+ §5, Figure 3](https://arxiv.org/pdf/2508.09981v2#page=7) measured LLaVA-NeXT-7B prefill on an RTX 4090. Summing the rounded bars gives 2,902 ms originally, 1,855 ms after reducing visual tokens from 2,487 to 1,243, 1,145 ms after adding language W8A8 and 1,141 ms after adding vision INT8. **The language step gave 1.62× after pruning.** The combined result was 2.54×. Figure 3 supplies no unpruned INT8 control. V3 tests transfer to full-retention Qwen video. Keep the LLaVA V1 and V2 studies separate.

## 1. Explain the pre-encoded INT8 result

[NVIDIA's dense A100 peaks](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) are 312 TFLOPS for BF16 and 624 TOPS for INT8. The 2× ratio describes arithmetic at equal peak utilization. A scaled matrix product also moves inputs, applies scales and writes BF16 outputs.

The [original screen](../integration/exp025v/reports/v3_abc_20261227T161140_111392Z/stage-001.json) timed the first layer's seven projections at 512 rows. The summary multiplies medians by 28. It reports 12.270 ms for BF16, 11.971 / 11.922 ms for pre-encoded CUTLASS and 18.257 / 18.252 ms with matched conversion. The pre-encoded ratios are **1.025× / 1.029×**. The [screen](../integration/exp025v/v3_backend.py) reverses the INT8 paths and [reuses one BF16 measurement](../integration/exp025v/v3_evidence.py). The [scaled call](../reproduction/LLMC/experiments/exp025v/cutlass_probe.py) includes argument checks, output allocation, dispatch and rescaling. These timings cannot isolate bare Tensor Core execution or establish a precise conversion cost by subtraction.

**Original Q1 diagnostic plan, now closed.** Inspect the saved distributions and existing launch evidence. If they cannot distinguish the following explanations, prepare one small, separate diagnostic in the parent repository. Budget up to 10 minutes on one A100 after review. Stop after explaining the gap or identifying the missing evidence. Avoid kernel tuning.

1. Reuse the V3 checkpoint, runtime, extension and first-layer input capture. At 512 rows measure K×N of 2048×1024, 2048×2048, 2048×6144 and 6144×2048, then the original seven-projection group. Check signed INT8 dispatch, reference outputs, layout, scales and BF16 writes before timing. Never require quantized outputs to equal BF16.
2. Pair a fresh BF16 control with pre-encoded CUTLASS and conversion-inclusive CUTLASS in both orders. Use the [original timing method](../reproduction/GRACE/experiments/packed_w8_speed/diagnostics.py) of five warmups and seven CUDA-event samples of 20 calls. Retain raw samples, medians and spread. Show per-call measurements separately from layer-count extrapolations.
3. Outside timing, capture one short trace for kernel durations, host launch gaps and copies. Compare the normal path with preallocated outputs for both formats where supported. Report effective matrix throughput as `2 × M × K × N / elapsed seconds` and the fraction of each format's own peak. Use measured bandwidth or utilization counters only if available under current permissions.
4. If device kernels are faster but the group loses, quantify dispatch or allocation costs. If the device gap also stays small, identify affected shapes and test the width hypothesis in V4. Without counters, leave memory bandwidth, tile occupancy and epilogue costs as hypotheses. A conversion-inclusive loss cannot explain a pre-encoded loss.

## 2. Complete V3-D and resolve V3-E

**29 December outcome.** [All 18 stages verified](../integration/exp025v/review_de_20261229.md). LightCompress saved 1.3104 GiB and achieved 1.00778× / 1.01799× BF16 despite slower decoder prefill. The reduction in BF16 vision and embedding time exceeded the total gain. No candidate met both speed thresholds in both orders. Preserve the rejection and leave accuracy unscored. No further Q2 runs recommended.

The [second-run manual](../integration/exp025v/MANUAL.md#3-second-run--v3-d-and-optional-v3-e) and [worker](../integration/exp025v/v3_worker.py) already exist. Review the actual export path before preparing a launch. The first bundle passed verification and has **zero eligible RTN candidates**. Its negative speed result remains valid.

### D · Test the closest supported LightCompress adaptation

Start from the released **Qwen3-VL-2B BF16 SFT** checkpoint for BF16 and both PTQ exports. The trained W8A16 checkpoint remains the packed deployment control. Run five arms in one session and reverse the order.

| Arm | What it establishes |
|---|---|
| Fresh BF16 and optimized W8A16 | Two deployment references under the same conditions |
| Custom SmoothQuant B8 on Triton and CUTLASS | Backend comparison with identical folded weights, activation conversion and arithmetic |
| Adapted LightCompress SmoothQuant on CUTLASS | Combined effect of toolkit export and native vLLM activation conversion relative to custom B8 |

**Original fidelity checklist** · See the [review](../integration/exp025v/review_de_20261229.md#evidence-and-limits) for recorded checks and private evidence limits.

- [ ] Review the private sampling record, source identity and complete confirmation exclusions. Use 64 unique images followed by 64 unique videos, seed 42, prompts without answers. Check byte hashes against all 850 development questions and held-out media. Obtain permission for those reads even when scoring is disabled.
- [ ] Collect the same 56 RMSNorm channel maxima from unpadded BF16 forwards for both exports. Use alpha 0.5. Verify Q/K/V and gate/up consumers, 56 folds, 196 packed projections, untouched components, finite scales and fold error. Check the short and long correctness probes before timing.
- [ ] Exercise the actual [LightCompress scale search](../reproduction/LLMC/llmc/compression/quantization/smoothquant.py), norm fold, integer quantizer and vLLM packer using the [isolated CPU export bridge](../integration/exp025v/v3_export.py). Verify the reviewed interpreter and package identities. Document BF16 versus FP32 factors, rounding, signed range including −128, saturation and zero-row behavior. Require matching traces for the identical B8 export across backends.
- [ ] Disclose the Qwen-specific consumer mapping, external maxima, shared conversions, direct vLLM operators in the Hugging Face graph, BF16 vision, attention, KV cache and output head. The original Figure 3 timing script and exact calibration recipe remain unresolved.

Keep B+C2+D, full retention, batch one, seed 42, 2 fps, 576 visual-token cap per group, 512-position chunks and the same ten natural requests plus two separate fixed-32 probes. Include preparation through drain in natural wall time. Report both orders, prefill by suite, time to first token, decode, input and output lengths, peak allocated and reserved memory. Report calibration, packing and loading separately.

**Keep the existing rule.** Require matched lengths, ≥1.02× complete throughput against **both** controls and ≥1 GiB less peak allocation than BF16 on Video-MMMU 172 in **each** order. Mark unequal work as confounded. Preserve failed checks separately from valid negative results.

If LightCompress wins, identify which comparison changed and carry the successful recipe forward. If both exports miss, the shortfall persists across two quantization implementations on this graph. They share the host pipeline and parts of the backend, so a common implementation bottleneck remains possible. The comparison changes both export and activation conversion. It cannot attribute a difference to smoothing alone or refute the paper's result.

### E · Decide whether quality can be measured

The [current launcher](../integration/exp025v/v3.py) runs D and E in one invocation. Decide the scoring scope **before** starting D to avoid repeating calibration and timing. Seek approval for conditional development scoring if the aim is to finish E in that run. Freeze scorer, cutoffs, priority suites and pooled and per-suite loss tolerances in percentage points. No tolerances are assumed.

- **No qualifying candidate** — record E as skipped by the runtime rule and accuracy as unknown. Scoring a slower model for a memory objective would require a separate decision.
- **Qualified and approved** — select one implementation per eligible export by best worst-order throughput relative to BF16. Run fresh BF16 and candidate predictions on one item per suite. Stop on cutoffs, failed checks or insufficient budget.
- **Development approved** — review the projection and remaining time in the foreground. Continue only after operator confirmation. Score all 850 questions afresh. Report suite, macro and pooled accuracy, paired gains and losses, cutoffs, lengths, timing overlap and 95% intervals from 10,000 paired media-cluster draws at seed 42. Confirm any material deficit on disjoint media before proposing QAT.

**Cost planning.** A–C took 49.4 minutes for eight arm passes including setup. Scaling to ten passes suggests roughly 62 minutes before allowing for different checks, media exclusions, 128 calibration examples, CPU export and optional scoring. Estimate these from the approved inputs before setting the whole-command ceiling. The five-item pilot gives a rough scoring projection. The timer continues during review.

## 3. V4 · Does model size change the W8A8 benefit?

**29 December recipe decision.** Use the verified LightCompress adaptation for both raw models. The [manual](../integration/exp025v/Q3.md) pins the exact D manifest and original model revisions. Q3 excludes vision from timing to measure decoder execution directly. No V4 measurements yet.

[SmoothQuant §5.3](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=7) observed greater gains for larger OPT models in its PyTorch context test. [Qwen2.5 benchmarks](https://qwen.readthedocs.io/en/v2.5/benchmark/speed_benchmark.html) show that the trend depends on the inference stack. Neither establishes a size threshold for our model. Wider projections perform more arithmetic per converted activation. V4 tests whether that advantage survives complete decoder execution.

| Original instruction-tuned checkpoint | Width | Blocks | Projections | BF16 control | W8A8 candidate |
|---|---:|---:|---:|---|---|
| [Qwen3-VL-2B-Instruct](../reproduction/GRACE/models/Qwen3-VL-2B-Instruct/config.json) | 2,048 | 28 | 196 | Fresh | Quantize this same 2B checkpoint |
| [Qwen3-VL-8B-Instruct](../reproduction/GRACE/models/Qwen3-VL-8B-Instruct/config.json) | 4,096 | 36 | 252 | Fresh | Quantize this same 8B checkpoint |

**Keep the same recipe for both sizes.** Recompute statistics and scales independently for each checkpoint using the same approved calibration examples. Expect 56 and 72 folds. If that export is infeasible, decide explicitly whether to use the original quick RTN/CUTLASS design for both sizes. Label that result as RTN only. Never compare 2B RTN against 8B SmoothQuant as a size test.

1. Have the operator verify both checkpoint inventories and revisions on the asset machine. Check shapes and numerical correctness for each size. Use a separate adapter and tests for 8B. Preserve V3's fixed 196-projection checks. Load one model at a time on the same A100. Stop on fallback, memory pressure, mismatched inputs or invalid outputs.
2. Use identical deterministic token IDs valid for both models, seed 42, batch one, BF16 attention and KV, 512-position chunks and prompt lengths of 512, 2,048 and 8,192. Fix 32 decode steps with identical continuation IDs. Reset caches between requests. Exclude vision and I/O to isolate the decoder. Keep the 130k video outside this pilot because 8B BF16 fit is unverified.
3. Use three warmups and ten timed samples per cell, split evenly between forward and reverse arm order. Synchronize timing boundaries. Report pre-encoded and conversion-inclusive projection time, decoder prefill, steady decode tokens/s, peak allocated and reserved memory, medians and spread. Separate model loading and export. Target 15 minutes of timing, subject to a measured pilot. Budget calibration and export separately.
4. For each length and phase compute **S = median BF16 time / median W8A8 time** within each size, then **S₈B / S₂B**. Show both orders. Use 512-position prefill as the primary comparison to link back to step 1. Treat changes smaller than run variation or sensitive to order as unresolved.

| Observation | Supervisor interpretation |
|---|---|
| 8B gains more and exceeds parity while 2B misses | Supports a size-dependent benefit under this recipe. The 2B deployment decision stands. |
| 8B gains more but stays slower | Width helps without recovering the full cost. |
| Only pre-encoded projections improve | Check where conversion or the remaining decoder consumes the gain. |
| Both sizes behave similarly | Weak evidence for size as the main explanation. Report the shared execution path and workload. |

Two architectures differ in depth, attention geometry and embedding layout as well as width. V4 provides a controlled comparison of these two models. It cannot establish a universal crossover or an end-to-end video speedup.

## Supervisor decision and next-session handoff

Bring the three result tables, actual GPU-hours, failed checks, limits on attribution and links to verified bundles. Ask which deployment objective warrants the next experiment.

- **Speed.** If 2B qualifies and quality is acceptable, test whether quantization adds speed after pruning. At one agreed retention, compare BF16 full, W8 full, BF16 pruned and W8 pruned with the same selector, realized token counts and requests. The incremental comparison is W8 pruned versus BF16 pruned. A combined gain over full BF16 alone cannot establish a quantization benefit.
- **Capacity.** If only memory improves, identify a specific budget where saved memory enables a useful context length or concurrency level. Measure both formats under the same cap and latency constraint before claiming higher throughput.
- **Neither.** Retain the negative finding and prioritize the planned 5% token reduction comparison. An 8B win alone gives no reason to replace the 2B student or start QAT.

**Next action.** Review the [active checklist](todo_plan.md), [Q2 results](../integration/exp025v/review_de_20261229.md) and [Q3 operator steps](../integration/exp025v/Q3.md#step-by-step-operator-manual). Preserve the historical V3 sources and the returned bundles. Only the operator runs server commands after separate approval. Record actual outcomes in the [experiment journal](../experiments/log.md).
