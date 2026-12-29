# EXP-029 · Does quantization still help after visual pruning?

**30 December 2026 · Final planned comparison before supervisor review.** The [runner and manual handoff](../integration/exp029/README.md) are implemented locally. No experiment has run under this ID. [EXP-026–028](exp026_028_quantized_inference.md) are deferred. The wider r10 versus r5 sweep and joint training decisions can wait for the supervisor.

## Revised workload and budget · 30 December

The operator selected **850 natural questions once per candidate**, split into two balanced halves to fit a **12-hour cumulative ceiling per GPU**. The [EXP-019 development screen](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md) supplies the 850 identities. EXP-022 used ten natural cases per final comparison. Those ten remain input checks. No old answers or elapsed times enter EXP-029. Timing includes preparation, so compare the 850-question mix with EXP-019 and interpret speed against the new controls.

| Suite | Forward | Reverse | Total per candidate |
|---|---:|---:|---:|
| TempCompass MC | 300 | 300 | 600 |
| VideoMME short and medium | 50 | 50 | 100 |
| Video-MMMU perception | 25 | 25 | 50 |
| Video-MMMU comprehension | 25 | 25 | 50 |
| Video-MMMU adaptation | 25 | 25 | 50 |

Within each suite, sort by decreasing original visual count and then by case key. Pair adjacent questions and give the larger to the half with fewer visual tokens so far, breaking ties forward. Restore source order within each half. Forward has 13,197,611 visual slots and reverse has 13,191,366. **Question mix, device and order change together** for each candidate. The two halves are directional checks on different questions. Report the aggregate across 850 and both separate comparisons. The same questions are timed on both GPUs within each round.

## Decision

On **Qwen3-VL-2B**, compare **two quantized deployments against fresh pruned BF16 controls**. Use only adaptive SparseVLM at nominal r5. Run both candidates concurrently on two GPUs and swap devices for the second order. Does either improve complete video throughput enough to retain it in a speed-first training study? Report the measured memory trade-off separately.

| Arm | Source | Inference | Pruning |
|---|---|---|---|
| A | Released 2B GRACE BF16 SFT | BF16 reference | Adaptive SparseVLM r5 |
| B | Same released SFT weights, Q2 export | LightCompress SmoothQuant W8A8, native vLLM row conversion and CUTLASS scaled products | Same adaptive SparseVLM r5 |
| C | Frozen CE-only QAT W8 checkpoint initialized from released SFT | Optimized packed W8A16 from EXP-023, as used in Q2 | Same adaptive SparseVLM r5 |

**A versus B** is the primary same-source comparison. **A versus C** asks whether the existing trained deployment is competitive enough to carry into joint training. C changes the learned weights as well as execution. A speed difference between B and C cannot isolate activation precision or the effect of training.

Measure all three arms afresh. No unpruned, r10, alternative selector, 8B or training run enters the matrix. The result cannot show how much pruning alone saved, whether r5 beats r10, or whether joint training improves accuracy.

### Why these two candidates

[EXP-022](../reproduction/GRACE/experiments/video_inference_optimization/review_20261224.md) used the original packed W8A16 implementation and compared pipeline settings within each method. [EXP-023](../reproduction/GRACE/experiments/packed_w8_speed/review_20261224.md) later cut unpruned W8 time from 253.31 to 200.78 seconds per ten requests. That makes the old timings unsuitable as a current precision control. Do not apply the unpruned improvement as a correction to historical pruned times.

For the speed-first question, “best” means the **fastest measured 2B quantized candidate on the original ten natural Q2 cases in both orders**. [Q2](../integration/exp025v/review_de_20261229.md) recorded 190.381 s for LightCompress, 195.571 s for optimized trained W8A16 and 192.832 s for BF16. LightCompress missed the earlier 1.02× BF16 threshold. Its quality remains unscored. The comparison here is an open question because pruning changes the amount and shape of decoder work.

Use the **SFT-derived Q2 pack** for B, distinct from the [raw Instruct Q3 packs](q3_video_review_20261230.md). C provides the direct link to the planned QAT study. Its optimized kernel handles full 512-row chunks, so the proportion of shorter calls after pruning matters.

## What “matched r5” means

Use the existing [adaptive SparseVLM policy](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/feature_reduction.json) as the single selector, following the [supervisor priority](publication_sprint_20261221.md). Set retention to **0.05 at each selection after blocks 2, 6 and 15** (zero-based 1, 5, 14). Keep the rank tolerances, 30% recycling and 10% clustering parameters. This is a per-stage setting. The [historical r10](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md) finished at 0.315% of original visual slots. Never label r5 as 5% final retention.

All three arms process the same question, sampled frames, resized pixels, token IDs, timestamps and original positions. Run the selector independently on each model, including its cost. Quantization and learned weights can change ranks, selected anchors and merged groups. Never force one arm to reuse another's selections or truncate any answer to obtain a match.

- Record per request the original visual and text counts, rater counts, ranks, counts before and after each selection, merged representatives, per-layer visual counts, total visual token-layers, physical KV lengths and bytes, generated length and stop reason. Preserve digests for selection lineage, input tensors and outputs.
- Check actual work per request across arms. If stage counts differ, label the wall ratio a **same-policy deployment comparison** and withhold any equal-work precision claim. Equal counts can still hide different selected content. If natural output lengths differ, show raw times and lengths, withhold that matched speedup and report the predeclared fixed probes separately. No dropping cases or changing the primary endpoint.

## Two-GPU schedule

Each column is one concurrent round. GPU 1 and GPU 2 are logical worker labels. Map the first worker to physical GPU 2 and the second to physical GPU 4. Each worker runs one complete model at a time, with no model sharding or shared inference state.

| Worker | 1 · Forward control | 2 · Forward candidate | 3 · Reverse candidate | 4 · Reverse control |
|---|---|---|---|---|
| GPU 1 | A · BF16 | B · W8A8 | C · W8A16 | A · BF16 |
| GPU 2 | A · BF16 | C · W8A16 | B · W8A8 | A · BF16 |

Use the forward half in rounds 1 and 2 and the reverse half in rounds 3 and 4. Pair rounds 1 and 2 on the same device, then 3 and 4 on the same device. B uses GPU 1 forward and GPU 2 reverse. C uses GPU 2 forward and GPU 1 reverse. Every candidate gets two separate BF16 controls, one on each GPU. Each BF16 pass contributes to exactly one pair. Keep per-device results visible because order and device change together for each candidate.

Synchronize worker readiness outside the timed windows after loading and warmup. Start corresponding suite windows together, then let each worker stop its own clock independently before waiting for the next window. No cross-worker barriers within a window. Isolate CPU affinity, queues, processor state, scratch and caches. Log visible preparation waits, CPU time, start skew and changes in BF16 timing. Shared storage or host contention can affect these concurrent measurements. Flag material drift and avoid attributing it to a kernel. Report per-device throughput under this concurrent workload.

## Measurement protocol

1. **Freeze the EXP-019 sample.** Check all [ten Q2 input witnesses](../integration/exp025v/reports/v3_de_20261228T145943_138930Z/stage-008.json) outside timing and check processor tensor hashes across deployments on all 850 questions. Keep comprehension 172 as a separate reverse window inside the comprehension total. Stop on failed admission.
2. **Hold execution fixed.** Two matched A100-SXM4-40GB devices, batch one per GPU, seed 42, 2 fps, adaptive 576 visual tokens per group cap, 512-position chunks, BF16 vision, embeddings, SDPA, KV and head. Resolve [B+C2+D](../reproduction/GRACE/evaluation/protocols/video_pipeline.py) once and pin the receipt for both workers. Use GPU-resident features, two Decord threads and one-item CPU lookahead reset between suites.
3. **Follow the four rounds above.** Use fresh loads, empty request caches, untimed correctness checks and the same warmup before each pass. Keep tuning, input fingerprinting, oracle checks, profiling and evidence export outside timing. Rebuild inputs from media for every measured window. Use the same instrumented timing boundary as [Q2](../reproduction/GRACE/experiments/native_ptq/worker.py) and [Q3 video](../integration/exp025v/video_size_worker.py), documenting retained in-path checks. EXP-026's separate timing redesign stays deferred.
4. **Time complete answers.** Start a monotonic suite clock after draining prior CUDA work and before scheduling the first media read. Include preparation, transfers, vision, embeddings, selection, merging, decoder work, activation conversion where required, greedy token choice, stopping, string decoding, queue drain and CUDA completion. Sum the 46 nonoverlapping natural windows per pass. Split within suites at 64 questions or 360,000 original visual slots, whichever comes first. Reset lookahead at every window and hash the retained CPU tensors after stopping the clock. This bounds host memory and restart cost. Never add overlapped CPU time or double-count selection inside prefill.
5. **Separate natural and fixed work.** Primary is greedy to tokenizer EOS with a 256-ID cap. Secondary is one fixed-32 window each for TempCompass 0 and VideoMME 14, including the first predicted ID and 31 cached forwards. Each GPU runs four passes of 427 requests in 48 windows. Across both workers that gives **3,416 timed requests in 384 windows** (3,400 natural including both fresh control sets, and 16 fixed). Keep the fixed windows out of natural throughput. Leave quality unscored. Harness preflight scores and token agreement cannot establish accuracy.

## Readout and stopping rule

For each candidate and order report GPU, wall seconds, requests/hour (`1,530,000 / natural seconds per half`), **S = paired BF16-r5 seconds / candidate-r5 seconds**, and allocated/reserved peaks per arm, especially on 172. For each candidate divide the sum of its two paired BF16 times by the sum of its own two times. Do not pool all four controls together or divide times from different GPUs to estimate a speedup. Report peak allocated savings as paired BF16 minus candidate in GiB.

Show both orders even if they disagree. Break out short, long and singleton windows, output lengths and cutoffs, visible preparation wait, vision, prefill, selector time within prefill, decode and time to first token. Apply matching and the following rule independently to B and C. If only C clears the margin, describe a trained deployment advantage without attributing it to quantization alone.

| Proposed interpretation for supervisor review | Consequence |
|---|---|
| Matched natural work and S ≥ 1.02 in both orders | This candidate merits a quality discussion at r5. Report the margins and memory separately. |
| Below the margin in either order, or direction changes | No consistent speed case at the proposed margin. Keep BF16-r5 as the speed reference and report any capacity benefit. |
| Different realized budgets or answer lengths | Identify the mismatch and limit the claim as above. Fixed probes cannot rescue a failed or unmatched natural comparison. |
| Input drift, unsupported execution, arithmetic/cache error, OOM or exhausted budget | Preserve the incomplete attempt privately, report the failure and stop. |

The proposed 2% margin applies separately to each candidate against pruned BF16. EXP-029 cannot pass or revise Q2's full-retention gate. Two orders offer a directional check only. This timing screen does not authorize scoring, establish an accuracy budget, or choose a training recipe. Return both results to the supervisor even if negative. No automatic follow-up runs.

## Implementation and review checks

- **Ownership and provenance.** Keep joint orchestration, protocol and curated evidence in parent `integration/exp029/`. Reuse the pinned GRACE and LLMC interfaces. Inspect current Gitlinks, nested instructions and source hashes first. Preserve all earlier replay paths. The reviewed starting point is parent `a234696`, GRACE `86aa7a2`, LLMC `61c9cca`. Record actual launch commits, clean status, package/device identities, extension hash, model/data receipts, plan digest and exit status.
- **Check retained Q2 assets first.** Verify the [D manifest](../integration/exp025v/reports/v3_de_20261228T145943_138930Z/manifest.json) and [calibration receipt](../integration/exp025v/reports/v3_de_20261228T145943_138930Z/stage-001.json). On the asset machine, check the private D attempt's `llmc/output-{0..27}.safetensors` against the ordered SHA-256 digest list used by [llmc_export](../integration/exp025v/v3_calibration.py). Require pack digest `ab66d23cdffaf532bea156d3be9606f486eb1c541ad7cc5d07bbc3a792958da6`, 56 folded norms, 196 products, α = 0.5 and the original 64-image + 64-video provenance. Stop if unavailable or inconsistent. No automatic recalibration, alternate pack or RTN fallback.
- **Verify the optimized QAT arm.** Reuse Q2's `fast` checkpoint identity and passed W8 gate from the D manifest. Verify the learned group-128 sidecar, packed reconstruction and [EXP-023 tuning choices](../reproduction/GRACE/reports/packed_w8_speed/native_w8_20261224T084906Z_20261224T093106_139567Z/manifest.json) from stages 04–07 against the [EXP-025 plan](../reproduction/GRACE/reports/native_ptq/exp025_a8_20261226T031916Z_20261226T035404_737917Z/manifest.json) field `plan.winners` reused in Q2. Use the [optimized instance binding](../reproduction/GRACE/experiments/packed_w8_speed/backend.py) for all 196 decoder projections. Require every eligible 512-row call to use the optimized kernel. Count shorter tails, selector queries and decode separately on the expected packed path. Check against the original packed arithmetic outside timing. Reject missing optimized dispatch or weight drift.
- **Version the r5 adapter.** The [suite layer](../reproduction/GRACE/evaluation/protocols/video_pipeline.py), [input builder](../reproduction/GRACE/evaluation/protocols/video_trial_inputs.py) and [trial runtime](../reproduction/GRACE/evaluation/protocols/video_trial_runtime.py) assume 0.1 on reduced paths. Carry 0.05 through input adaptation, selector configuration, generation, validation, cache keys and receipts. Preserve the underlying Q2 media and processor tensor identities. The full-retention witness includes method and retention metadata, so verify those fields separately and require new, identical r5 input witnesses across arms.
- **Handle selector-only queries.** [SparseVLM global attention](../reproduction/GRACE/evaluation/protocols/video_reducers.py) calls Q alone on groups of up to eight raters against cached K. [V3 shared conversion](../integration/exp025v/v3_backend.py) expects a complete Q/K/V group. Validate a separate, counted W8A8 conversion and product for each selector-only Q call without consuming shared group state or rewriting KV. Keep four conversions for seven products per ordinary layer call. Derive expected full, tail and decode calls from actual per-layer lengths. Reject hidden BF16 fallback or unfinished groups.
- **CPU first.** Test r5 propagation and rejection of stale r10 receipts, rank/rounding/merge lineage, preserved text and M-RoPE, DeepStack alignment, physical KV lengths, selector-only dispatch, greedy/fixed stopping, suite resets, missing packs, mismatched work, corrupted bundles and reversed-order arithmetic. Preserve Q2/Q3 replay. Prepare short and long untimed parity and memory checks against independent references within each precision before timings. Compare no-op retention with the corresponding dense path. Never require cross-precision logit equality.
- **Supervise both workers together.** Use the [GRACE dual-device allocation pattern](../reproduction/GRACE/experiments/video_inference_optimization/parallel_workers.py) with one host lock and two per-device locks. Two independent [V3 launches](../integration/exp025v/v3.py) would compete for the same host lock. Check distinct idle GPU UUIDs, isolate each worker to its assigned device and record hashed device identities. Use one parent deadline. On worker failure, interrupt or timeout, release any waiting peer, stop both workers and preserve private diagnostics. Resume after an interruption or shorter session timeout only from the last verified pair of windows with the same run identity and remaining time. Never renew the cumulative allowance. Publish only after verifying all eight passes. CPU-test device swaps, pairing, missing rounds, peer failure, lock contention, deadline handling and refusal to pool incomplete pairs.
- **Resources.** One concurrent 12-hour ceiling for both devices, up to 24 GPU-hours including loading, checks, all retries and waiting. The older [EXP-019 r10 timings](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.csv) sum to 17,617 s per 850 requests. Two such workloads per device suggest 9.79 hours before gates, hashing and other costs. The backend, retention, pipeline and contention differ. Completion within budget remains uncertain. Require six disjoint CPU slots per worker, >100 GiB available host memory at admission (two 48 GiB caps plus 4 GiB headroom), and the lesser of 36 GiB or 90% allocation per GPU. Stop if even the short warmup rate projects an overrun or either device loses headroom.
- **Manual execution only.** Next session should deliver a CPU plan preview, explicit user-operated server commands, reviewed digest, fresh private attempt and offline verifier. Require separate synchronization, asset and GPU authorization. Export only reviewed numeric receipts, summary and integrity manifest. Keep raw traces, media, prompts, predictions and weights private. Verify the returned bundle locally before reporting.
