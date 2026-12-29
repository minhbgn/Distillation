# EXP-026–028 · Optimizing quantized Qwen3-VL inference

**30 December 2026 · Deferred until supervisor review.** [EXP-029](exp029_matched_r5.md) is the only planned experiment before the meeting. It can proceed independently of the timing redesign, answer-length study and full-engine comparison. Keep these IDs reserved. The original designs below predate the [Q3 video results](q3_video_review_20261230.md).

**29 December 2026 · Designs for review.** [Supervisor update](exp025v_supervisor_update.md) · [Previous results](exp025v_supervisor_results_20261229.md) · [Literature and reasoning](exp025v_followup_20261229.md)

Use the experiment letters from the discussion below. The earlier follow-up note ordered its first two proposals differently. The [25 December plan](research_direction_20261225.md) used EXP-026 provisionally for training. That unrun proposal remains deferred as **conditional deployment-matched QAT**, without a new number. The current EXP-026 design only concerns timing. Historical protocols and results stay as recorded.

| ID | Question | Primary comparison | Decision |
|---|---|---|---|
| [EXP-026 · A](#exp-026) | Does INT8 win when only work needed to return an answer is timed? | 2B SFT video, BF16 vs LightCompress W8A8, optimized QAT W8A16 control | Establish a fair input-to-answer baseline |
| [EXP-027 · B](#exp-027) | How quickly do extra output steps use up the 8B prefill gain? | Raw 8B Instruct BF16 vs W8A8, then conditional matched video | Determine which answer lengths favor each format |
| [EXP-028 · C](#exp-028) | Does the full engine make W8A8 faster than its own BF16? | Same 2B SFT weights, both precisions on both runtimes | Separate engine improvement from quantization improvement |

If reopened, start with the EXP-026 timing contract. EXP-027 addresses model size and answer length. EXP-028 can follow EXP-026 independently if the 2B deployment decision takes priority. Keep r5 pruning separate. No new execution, installation, data access, scoring, training or synchronization is approved by these designs.

## What the existing numbers mean

**At the time of this design, only 2B had measured video input-to-answer times.** These historical windows include checks in the execution path. We cannot recover the new timings by subtracting estimated overhead. Speedup is BF16 seconds divided by candidate seconds for equal work. Above one favors the candidate. Each row uses fresh controls from its own session. Times are means across two orders, ratios use unrounded totals where available.

| 2B video study | Work per order | BF16 s | Candidate s | Relative throughput |
|---|---|---:|---:|---:|
| [EXP-023](../reproduction/GRACE/experiments/packed_w8_speed/review_20261224.md) original → optimized W8A16 | 10 natural | 192.81 | 253.31 → 200.78 | 0.761× → 0.960× |
| [EXP-024](../reproduction/GRACE/reports/packed_w8_speed/exp024_20261224T142121Z_20261224T150313_388233Z/summary.md) masked-tail W8A16 | 10 natural | 191.35 | 198.99 | 0.962× |
| [EXP-024B](../reproduction/GRACE/experiments/awq_speed/review_20261225.md) released W4 fused CUDA | 7 natural / 7 fixed-32 | 30.08 / 36.24 | 33.91 / 41.49 | 0.887× / 0.874× |
| [EXP-025-A8](exp025v3_20261226.md) native W8A8 | 10 natural | 195.54 | 197.83 | 0.988× |
| [EXP-025V3 A–C](../integration/exp025v/review_abc_20261228.md) RTN CUTLASS | 10 natural | 195.34 | 197.15 | 0.991× |
| [Q2 / V3-D](../integration/exp025v/review_de_20261229.md) optimized QAT W8A16 | 10 natural | 192.83 | 195.57 | 0.986× |
| Q2 calibrated LightCompress W8A8 | 10 natural, two tokens each | 192.83 | 190.38 | **1.013×** |
| Q2 calibrated LightCompress W8A8 | 2 fixed-32 probes | 31.65 | 32.21 | **0.983×** |

[Q1](../integration/exp025v/review_projection_20261228.md) timed seven projections. Its trace parser failed and the recovered microbenchmarks provide no end-to-end result. EXP-024 skipped the group-128 W8A8 video arm. W4 and trained W8 comparisons include checkpoint differences. Q2 beat BF16 by 0.78% and 1.80% in throughput, below 2% in each order. Vision and embedding time fell by 3.378 s, exceeding the 2.451 s wall saving. Decoder prefill increased by 0.618 s. Quality remains unscored.

**A closer look at longer answers.** For each order sum only the two windows with `fixed == 32` in the [forward BF16](../integration/exp025v/reports/v3_de_20261228T145943_138930Z/stage-008.json), [forward W8A8](../integration/exp025v/reports/v3_de_20261228T145943_138930Z/stage-012.json), [reverse BF16](../integration/exp025v/reports/v3_de_20261228T145943_138930Z/stage-017.json) and [reverse W8A8](../integration/exp025v/reports/v3_de_20261228T145943_138930Z/stage-013.json) receipts. Wall ratios were 0.9926× and 0.9725×. Across orders, TempCompass 0 gave 0.8070× and VideoMME 14 gave 0.9925×. Their combined decode-only ratio was 0.8528×. These probes force 32 generated IDs including the first, so there are 31 cached forwards. Different video mixes, queue boundaries and stopping rules prevent attributing the change from the ten natural cases entirely to output length.

### Q3 measured text decoder time

[Q3](../integration/exp025v/reports/q3_20261229T094733_493221Z/summary.md) used raw Instruct checkpoints, deterministic IDs and 32 additional cached forwards. Each total is the median of per-request prefill plus decode from the [numeric record](../integration/exp025v/reports/q3_20261229T094733_493221Z/result.json). No video, media preparation, natural stopping or answer delivery was timed.

| Input positions | 2B combined speedup | 8B prefill speedup | 8B cached step speedup over 32 steps | 8B combined BF16 → W8A8 ms | 8B combined speedup |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.6092× | 0.7990× | 0.7020× | 1,503.1 → 2,131.7 | 0.7051× |
| 2,048 | 0.6052× | 0.8914× | 0.6912× | 1,681.5 → 2,354.9 | 0.7140× |
| 8,192 | 0.6427× | **1.0642×** | 0.6944× | 2,782.0 → 3,332.3 | **0.8349×** |

**Main limitation for reporting.** Our ten natural video answers were all just two tokens. They tell us little about tasks that generate explanations. In Q3 BF16 won every 32-step combined comparison at both sizes. Each additional output step can erode an initial INT8 lead on this implementation. Longer **inputs** had a different effect. At 8B, increasing input length improved relative prefill speed and eventually favored W8A8. Longer **answers** are the concern. Neither the crossover nor these rankings generalize to all engines or tasks.

<a id="exp-026"></a>
## EXP-026 · Time only the work needed to return an answer

**Primary question.** Can 2B calibrated W8A8 meet the existing deployment target once research-only overhead is outside every timed path?

### Shared timing contract for EXP-026–028

| Boundary | Rule |
|---|---|
| Before timing | Load, pack, compile, tune and warm up each arm. Verify the pinned assets, request identities, numerical reference, dispatch, cache and output on a separate pass. Remove measurement hooks and drain prior GPU work. Start with an empty request cache and no prepared inputs from warmup. |
| Start for video | Start the monotonic wall clock when the application accepts the local video reference and question, before opening media, tokenization or preprocessing. Use the same in-process interface for all arms. |
| Include | Video reading, frame sampling, resizing, prompt preparation, transfers, vision, embeddings, all required allocation, activation quantization, scaling, matrix operations, attention, cache updates, token selection, stopping, output transfer and conversion to the returned answer string. Keep waits and synchronization required to produce that answer. |
| Stop | Stop once the final answer is available to the caller and its required GPU work has completed. Use a completion fence if needed. Do not wait for analysis, logging or unrelated asynchronous work. |
| Outside timing | Reference calculations, extra finite or shape checks for research, validation-only hooks, counters, extra argmax, cache scans, coverage checks, profiling, internal phase timers and their synchronization, token hashing, scoring, memory queries, evidence writing and logging. Run the needed checks before or after in separate passes. |

No pausing the timer around checks, subtracting estimated overhead or overlapping verification with the next measured request. Preserve the work required for safe execution, correct sharing and resource limits. If a mandatory safeguard cannot be separated, document its cost boundary and keep it identical across arms where applicable. No deployment or file guards are disabled.

**Implementation review points.** Inspect the [suite loop and first-token hook](../reproduction/GRACE/experiments/native_ptq/worker.py#L211), [cache-history hook](../reproduction/GRACE/evaluation/protocols/video_trial_runtime.py#L210), [chunked generation](../reproduction/GRACE/evaluation/protocols/video_memory_runtime.py#L136), [INT8 counters and activation conversion](../integration/exp025v/v3_backend.py#L74) and [scaled product wrapper](../reproduction/LLMC/experiments/exp025v/cutlass_probe.py#L49). Create a versioned path for new measurements. Keep the original workers replayable. Avoid copying logits, checking finite values or synchronizing after each phase for analysis. Keep any data-dependent computation needed for positions, DeepStack alignment, cache behavior or natural stopping.

**Throughput and latency.** Resolve and record [B+C2+D](../reproduction/GRACE/evaluation/protocols/video_pipeline.py#L91) once per run. For the ten-case throughput comparison, start each suite with an empty queue before its first input. Include one-item lookahead only inside the window. End at its final returned answer and reset between suites. Sum the three wall intervals. Never add overlapping per-request times. Measure isolated request latency separately with an empty queue and no prefetch before start. A feature-only replay is a decoder diagnostic.

### Study design

- **Controls.** Fresh released BF16 SFT, optimized trained W8A16 and the verified Q2 LightCompress W8A8 export of the same SFT baseline. Full retention, 2 fps, adaptive 576 cap, 512-position chunks, BF16 vision, attention, KV and head. No changes to kernels, arithmetic or output allocation policy in this experiment.
- **Pilot.** Use TempCompass 0 and VideoMME 14 individually. On BF16 and W8A8 compare the new path with a separate instrumented replay using the same inputs and output policy. Report instrumented elapsed time only as a diagnostic. Compare the effect of removing checks within each format. The historical Q2 session cannot isolate that effect. Skip the diagnostic replay if it cannot preserve the same computation.
- **Decision run after review.** Use the ten original Q2 requests and all three fresh controls, natural greedy generation to EOS with the same 256-token cap. Run BF16 → W8A16 → W8A8 and reverse. Compare identical input counts and matched output lengths. Report seconds, requests/hour and per-order throughput ratios. Collect peak allocated and reserved memory in an untimed matched pass on case 172.
- **Decision.** The original requirement remains ≥1.02× each control and ≥1 GiB lower peak allocation than BF16 on case 172 in each order. Only the full comparison can qualify. A pass allows a quality discussion. A miss ends this comparison. No repeating until a threshold is crossed.
- **Planning cost.** One engineering day and up to 45 A100 minutes for the two-case pilot if the retained export verifies. Eight arm/order combinations × eight repetitions × about 30 s for the two cases gives 32 minutes before setup and checks. Six full ten-request windows at historical means require roughly 19–20 GPU minutes for inference alone. Review the pilot before budgeting a separate full comparison, provisionally up to 60 minutes including setup, warmup and untimed checks.

<a id="exp-027"></a>
## EXP-027 · Test short and long outputs on 8B

**Primary question.** After a long input, does 8B W8A8 retain its advantage through the next cached step? Does that translate to an actual video answer?

1. **Controlled decoder test.** Pin the [Q3 raw 8B revision and calibration](../integration/exp025v/Q3.md#matched-comparison), the same 8,192-position prefix, 512-position chunks and matched forced continuation. Use fresh BF16 and verified W8A8. Start at ready token IDs and end at final logits. Time directly without intermediate barriers. Report as decoder time only.
2. **Vary only output work.** Use 1, 4, 5 and 32 additional cached forwards. One is primary, 4 and 5 bracket the estimate, 32 links to the original long-output result under the revised timing contract. A real two-token answer needs one cached forward because prefill produces the first token. Q3 saved 81.27 ms during prefill and added 631.78 ms across 32 later steps. Assuming constant cost gives 81.27 ÷ (631.78 / 32) ≈ 4.12 steps. No step-level crossover has been measured.
3. **Decision.** Report medians and the observed interval from fastest BF16 / slowest W8A8 to slowest BF16 / fastest W8A8 for each order. A clear short-answer advantage needs the entire interval above one in both orders. Report overlap as unresolved. If the sign changes, report the tested bracket. Do not assume monotonicity or a universal cutoff.
4. **Conditional video comparison.** If the short test wins and an 8B deployment matters, review a separate pilot. Preselect one real video closest to 8,192 processed positions from an approved, disjoint evaluation pool by input count alone. Freeze its identity and actual length before timing. No padding, clipping or selecting by speed. Verify fit first. Compare raw 2B and 8B Instruct, each with its own fresh BF16 and Q3 W8A8 pack, on that same video and question. Use EXP-026 input-to-answer timing. Run natural greedy generation and matched fixed 2 and 32 output tokens separately. Report any EOS or length mismatch. This supplies the missing matched video comparison on one case only. Avoid the 129,952-position case until 8B fit is established.
5. **Planning cost.** Half an engineering day and up to 20 A100 minutes for the decoder test with a verified pack. Budget the optional video pilot separately after the fit check. A speed win cannot establish quality or justify changing the student.

<a id="exp-028"></a>
## EXP-028 · Compare the current runtime with a complete inference engine

**Primary question.** Does deploying both formats in a full vLLM engine change the benefit of W8A8 on the 2B student?

| Runtime | BF16 | W8A8 |
|---|---|---|
| Current Hugging Face path with EXP-026 timing | A | B |
| Isolated, version-pinned vLLM engine | C | D |

Compare **C/D** with **A/B** using elapsed times. Report **A/C** and **B/D** for changes due to runtime within each precision. If C and D both improve equally, credit the engine. Compare D directly with C for the INT8 decision.

- **Feasibility first.** Review [the engine evidence](exp025v_followup_20261229.md#direct-evidence-and-reproducibility). Prove that the same released 2B SFT weights, quantized projection coverage, integer codes, per-channel scales, folded norms, dynamic activation convention, BF16 exclusions and KV dtype survive export. Check input tensors, visual layout, positions, DeepStack, output policy and real kernel launches. Stop on unsupported features or silent fallback. Keep the existing environments intact. This is an adaptation of the serving idea, independent of Gamer's stateful workload.
- **Pilot.** Use TempCompass 0, fixed two generated tokens, one GPU, tensor parallelism one, batch one and empty cache. Disable cross-request prefix and media reuse. Give both formats the same opportunity for graph capture and fusion. Keep chunk policy matched where supported and disclose engine-specific differences. Use the same raw input and answer boundary, including any runtime-required transfer or queue work. Record separate untimed phase and memory evidence, distinguishing live allocations from reserved engine pools.
- **Decision.** Require at least 1.02× for C/D in both orders before proposing expansion. If D trails the current deployment, explain the absolute result before recommending a change. A short pilot cannot qualify deployment. A subsequent comparison would need both fresh controls, matched workloads, comparable memory accounting and the EXP-026 decision rule. Stop if the required accounting cannot be reconciled.
- **Planning cost.** Half a day for compatibility review. If feasible, allow one to two engineering days and up to 30 A100 minutes for the pilot, subject to separate environment and GPU approval.

## Common evidence and stopping rules

Use one A100-SXM4-40GB, seed 42, batch one, one model resident at a time. For isolated pilots use three untimed warmups and five timed requests per cell in each of two opposite orders with fresh loads. For EXP-028 use A–B–C–D then D–C–B–A. Keep workload order fixed within a pass and reverse it in the second. Record individual timings, medians, ranges, output counts and order. These repetitions on one device provide descriptive ranges only.

Before implementation, pin the three Git revisions, dirty state, model and private data identities, pack digests, resolved video settings, software versions, hardware, limits and exact timing schema. Reuse only verified retained packs. Missing exports require a new cost review. Keep the Q2 SFT export separate from the Q3 raw Instruct exports.

CPU tests should inject slow diagnostics and show that measured duration is unchanged, then inject slow required preprocessing, conversion and output work and show that elapsed time increases. Test timing boundaries, queue reset, missing outputs, swapped controls and incorrect step counts. In separate untimed device checks validate the timed path against its own instrumented reference, including IDs, cache lengths, finite logits, precision and dispatch. Stop on mismatch, memory pressure, ownership changes, timeout or provenance drift. Preserve failures.

Publish a fresh reviewed numeric bundle per experiment with source and configuration identities, timing samples, phase and memory diagnostics marked separate, validation and exit records, and a locally replayable decision. Do not transfer private media, prompts, predictions, logs or weights. Review each pilot before expansion. Prepare manual commands only after implementation and review.
