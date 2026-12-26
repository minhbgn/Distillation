# Video inference optimization before resuming evaluation

## Supervisor update · 21 December 2026

The [weekly checklist](todo_plan.md#supervisor-priorities--2127-december-2026) puts these deliverables first. The December 18–20 material below remains the engineering reference.

1. **Finish the diagnostic and implementation separately.** Follow [EXP-021 recovery](../reproduction/GRACE/experiments/video_inference_optimization/recovery_20261221.md) for the six outstanding comparisons. Verify the returned evidence, including within-suite lookahead, before selecting a change. Require the [validation checks](#validation-and-decision-to-resume) before promotion. If none qualifies, document the rejection and review whether to retain the frozen implementation.
2. **Optimize speed on the quantized path.** Profile current packed W8 against released BF16 on short and long videos. Use same-device alternating trials after warmup, with fixed-length and natural generation. Measure first-token latency, full request median and p95, fresh questions per GPU-hour and peak memory. The BF16 comparison changes both model and backend. Isolate the rule against identical W8 weights. If overhead dominates on short inputs, test bypassing an expensive selector below a measured length threshold. If packed prefill dominates, test one faster execution choice, such as a validated larger chunk. Choose by measured cost and record the crossover. The [W4/W8 review](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/w4_w8_runtime_review_20261217.md) motivates separate profiling before transferring any rule to W4.
3. **Separate changed decisions from implementation parity.** For an equivalent execution path, preserve the current numerical checks. For a rule that intentionally changes selection or precision, use a new protocol and report the accuracy cost alongside speed. If a learned rule is warranted, propose training on development-only features against measured request latency, with an agreed quality floor and memory ceiling. Compare with a simple threshold on unseen inputs. Revisit weight retraining only with evidence that a faster operating point needs quality recovery. Do not silently change the existing benchmark.
4. **Isolate retention in the 5% retest.** Use one frozen execution policy per arm at 5% and 10%. Disable any newly introduced bypass for this comparison. Retain the [EXP-019](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md) sample of 600 TempCompass, 100 short/medium VideoMME and 50 questions in each of three Video-MMMU suites. No 10% predictions may substitute for 5% predictions. Check the gate, queue, retention tags, output isolation and complete export together. The [generic runner](../reproduction/GRACE/evaluation/runners/run_postquant_images.py) accepts fractional retention but normally schedules BF16 and five W8 reducers. A three-arm screen needs explicit support and validation. Do not assume the r010 launcher or its reuse/export logic applies.

Treat 5% as the **nominal setting per selection** pending confirmation. Adaptive SparseVLM selects and recycles after blocks 2, 6 and 15. At nominal 10%, [the audit](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_correctness_20261220.md) found 0.315% final slots, 9.67% of unpruned visual token-layers, 76 lost and 61 gained answers versus full W8. Adaptive scored 451/850 versus static FastV 448/850, DART 411/850 and full W8 466/850. Test the apparent robustness by suite. Report stage counts, final slots, actual token-layers, truncation and paired correctness changes with clip-level uncertainty. A 5% **final** target would require a separate schedule and would retain more final slots than adaptive r10. Do not call nominal settings equal work.

**20 December update.** The [GRACE experiment guide](../reproduction/GRACE/experiments/video_inference_optimization/README.md) covers EXP-020 and the combined diagnostic. The original plan below records the rationale and outstanding decisions.

**18 December 2026 · Decision and work plan**

**Tonight’s priority is faster video inference within safe VRAM limits.** With limited FYP time, use available GPU memory when it improves end-to-end throughput. Choose the fastest repeatable configuration that preserves correctness and fits the existing per-worker and whole-device memory limits. Record peak VRAM alongside speed.

Keep the current memory-efficient configuration as a reference. Defer further memory tuning until we have measured and documented speed gains. Then revisit how much VRAM we can save while retaining those gains.

Keep the 10% video evaluation on hold. First measure where the current worker waits, then test whether we can give the GPU more useful work at a time. Preserve the interrupted queue and its evidence. This review changes no runtime settings and authorizes no GPU work.

[Workflow](#what-happens-from-launch-to-score) · [Measurements](#what-the-measurements-say) · [Optimization sequence](#work-order-before-the-next-evaluation) · [Resume criteria](#validation-and-decision-to-resume)

## Are we being too conservative?

**Probably in several places.** We apply the same limits to a short TempCompass example and a video with nearly 130,000 prompt tokens. The clearest avoidable serialization is that the CPU starts preparing the next clip only after the current answer finishes. The strongest candidates inside the model are the one-group vision loop and the 512-token decoder loop. Their individual costs need measurement.

The analogy to vLLM's `max_num_seqs=1` is useful for **throughput**. This launcher uses Transformers and custom PyTorch/Triton code. It has no vLLM scheduler or single concurrency switch. There are four independent limits.

| What can run together? | Current limit | First experiment | Primary benefit |
|---|---|---|---|
| CPU preparation and GPU inference | No lookahead | Prepare one future request | Questions per hour |
| Temporal groups from one video | 1 group, normally 2 frames | Compare 1, 2, 4, then 8 if safe | Vision latency |
| Prompt positions per decoder call | 512, even for a 130k prompt | Compare 512, 1,024 and 2,048 | Time to first token |
| Independent requests on one GPU | 1 worker, batch 1, no padding | Try 2 similar short requests first | Short-clip throughput |

**Do not extrapolate a 10× gain or choose a batch of 64 from text inference.** The unpruned W8 control generated just two tokens on 139 of the 150 selected Video-MMMU questions. Most of the work happens before the first answer token. A single long request already supplies substantial parallel work. On short clips the same batch-one policy deserves a direct challenge.

## What happens from launch to score

The diagram follows one worker on an ordinary fresh question after the profiling window. The GPU keeps the model resident during preparation. Each box represents a stage, with no timing scale implied.

```text
Current
CPU     [prepare A]                               [save A][prepare B]
GPU                [vision A][prefill A][decode A]                   [vision B]…

Proposed one-request lookahead
CPU     [prepare A][prepare B in background]      [save A]
GPU                [vision A][prefill A][decode A]        [vision B]…
```

The current [launcher](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/run_video_r010.sh) selects 600 TempCompass, 100 short/medium VideoMME and 50 each from Video-MMMU perception, comprehension and adaptation. The six arms are released BF16 SFT at full retention and five packed CE-only LoRA-QAT W8A16 reducers at nominal 10%. That gives **30 jobs and 5,100 scored slots** before reuse. Historical unpruned W8 and 50% comparisons come from earlier runs.

1. **Freeze inputs and check the implementation.** The [controller](../reproduction/GRACE/evaluation/runners/run_postquant_images.py#L386) verifies source, model, data, prompts and the offline harness. A missing [startup gate](../reproduction/GRACE/evaluation/tests/check_video_reducers.py#L422) runs on the first selected GPU under a separate 45-minute timeout. Its small image and TempCompass fixtures cannot establish long-video memory safety.
2. **Assign a suite and method to each GPU.** [Dispatch](../reproduction/GRACE/evaluation/runners/run_postquant_images.py#L189) launches a fresh process for each job. A [reservation helper](../reproduction/GRACE/evaluation/protocols/gpu_reservation.py#L14) holds the GPU during CPU setup. The worker loads BF16 or [reconstructs and checks packed W8](../reproduction/GRACE/evaluation/protocols/qat_w8_runtime.py#L215), transfers the model and creates the processor. Other GPUs run independent jobs. A single suite/method stays on one GPU. The five Dynamic FastV jobs wait for the other 25, so some devices can sit idle at this boundary.
3. **Resolve the next question.** Pinned lmms-eval v0.7.1 supplies prompts in frozen order. The [journal](../reproduction/GRACE/evaluation/workers/postquant_videos.py#L12) validates restored or imported answers. These skip generation unless a newly required diagnostic profile is missing. The [adapter](../reproduction/GRACE/evaluation/protocols/postquant_video_worker.py#L237) loops over fresh requests serially. Changing the harness batch argument alone would leave that loop intact.
4. **Read, sample and size the video.** [Media access](../reproduction/GRACE/evaluation/protocols/video_protocol.py#L114) uses a direct MP4 when available or copies a ZIP member to a temporary file. Decord probes frame count, FPS and dimensions. Sampling covers the clip at 2 fps. [Adaptive sizing](../reproduction/GRACE/evaluation/protocols/video_memory_runtime.py#L26) starts at up to 576 merged visual tokens per temporal group and reduces spatial size to fit 131,072 positions including exact prompt/timestamp tokens and 256 reserved output positions. This same input precedes every reducer.
5. **Build the full input on the CPU.** [The builder](../reproduction/GRACE/evaluation/protocols/video_protocol.py#L186) opens a second Decord reader. Both readers specify one decoder thread. It indexes each sampled frame, converts through NumPy, resizes where needed with antialiased bicubic interpolation, rounds to uint8, stacks frames and runs the processor. It checks the grid and token counts. [HostVideoInputs.to](../reproduction/GRACE/evaluation/protocols/video_memory_runtime.py#L18) moves IDs and other tensors to CUDA but deliberately leaves video pixels in RAM.
6. **Run diagnostics when due.** For the first three inputs per job, the [worker](../reproduction/GRACE/evaluation/protocols/postquant_video_worker.py#L267) runs one warmup and three timed generations of exactly 32 tokens each. The same prepared input is reused. Each generation repeats vision and decoder work. Across 30 jobs this is **360 additional generations**, including warmups, before accounting for restored profiles. The scored generation has its own timing.
7. **Encode vision and assemble the prompt.** [Streamed vision](../reproduction/GRACE/evaluation/protocols/video_memory_runtime.py#L80) sends one group to the GPU, returns merged and DeepStack features to RAM, concatenates them and copies them back to the GPU. [Feature preparation](../reproduction/GRACE/evaluation/protocols/token_reduction_runtime.py#L83) inserts visual embeddings and computes original multimodal rotary positions. Complete decoder features go back to RAM for chunked transfer. The full visual sequence is encoded even at 10% retention.
8. **Prefill and generate.** The decoder processes the prompt to predict the first token, then generates greedily to EOS or 256 tokens. It uses BF16 activations and SDPA. Packed W8 uses learned group-128 scales and [Triton linear layers](../reproduction/GRACE/evaluation/protocols/int8_gemm.py). The method determines when the visual sequence shrinks and whether the key/value (KV) cache survives.
9. **Save, score and verify.** The worker decodes the answer, records timings and memory, validates the trace and appends a checksummed private record. It writes telemetry and progress. After the job, the pinned harness scores all selected rows including restored ones, checks coverage and computes weighted estimates. The controller verifies completion before accepting the job. Export is separate.

### How the decoder paths differ

Layers below are zero-based. Every reducer processes the original input through layers 0 and 1. Text and timestamp positions survive selection. Each global selection needs information from the complete relevant prefix.

| Path | Prefill and selection | Subsequent answer tokens |
|---|---|---|
| [Released BF16 baseline](../reproduction/GRACE/evaluation/protocols/video_memory_runtime.py#L136) | All 28 layers on each 512-position chunk. Historical unpruned W8 used this loop too. | Extend full GPU KV by one position per step |
| [Static FastV](../reproduction/GRACE/evaluation/protocols/video_fastv_runtime.py#L195) | Score the last query against layer 1 keys globally, compact once, process layers 2–27 | Extend per-layer KV with fixed selection |
| [DART and fixed SparseVLM](../reproduction/GRACE/evaluation/protocols/video_reducers.py#L185) | Select after layer 1 using pivots or question-rater attention. Fixed SparseVLM skips diagnostic matrix rank in the current path. | Extend per-layer KV |
| [Adaptive SparseVLM](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/feature_reduction.json) | Select after layers 1, 5 and 14. Rank, clustering and recycling determine actual counts. | Extend per-layer KV |
| [Dynamic FastV](../reproduction/GRACE/evaluation/protocols/video_reducers.py#L290) | Encode vision once per generation. Run global FastV on each growing prefix and discard temporary KV after each decision. | Replay the decoder so previously dropped tokens can return |

## What the measurements say

Local review at parent `8c80092` with existing edits, clean GRACE `be4b952` and LLMC `b765ab1` at their Gitlinks. Historical hardware was A100-SXM4-40GB, CUDA 12.1, Torch 2.5.1+cu121, Transformers 5.9.0 and Triton 3.1.0, seed 42. See the [A1 evidence and source differences](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/a1_results_20261217.md#evidence-checks).

I filtered the [Static 004](../reproduction/GRACE/reports/run_audits/postquant_static_004_20261213T050159_935831Z/) and [Joint 003](../reproduction/GRACE/reports/run_audits/postquant_joint_003_20261217T030621_946564Z/) numeric shards by the [current source indices](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/videommmu50_indices.json) and checked ordered question identities across arms. Each row below averages the same 150 questions. Times are seconds per scored request. Peaks are maximum allocated GPU memory. These are historical controls. BF16 and 10% video performance remain unmeasured here.

| Historical W8 arm | Prepare | Vision + embedding | Prefill | Later tokens | Request | Prepare share | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unpruned | 53.40 | 11.44 | 74.72 | 0.61 | 141.24 | 37.8% | 17.80 |
| Static FastV 50% | 53.56 | 11.40 | 30.98 | 0.32 | 97.74 | 54.8% | 11.22 |
| DART 50% | 55.51 | 11.93 | 32.02 | 0.49 | 100.69 | 55.1% | 11.22 |
| Fixed SparseVLM 50% | 55.86 | 12.12 | 32.36 | 0.41 | 101.47 | 55.0% | 11.22 |
| Adaptive SparseVLM at nominal 50% | 55.08 | 11.78 | 20.52 | 0.26 | 88.32 | 62.4% | 7.70 |
| Dynamic FastV 50% | 58.37 | 12.60 | 31.76 | 330.33 | 433.80 | 13.5% | 11.23 |

Request time includes additional staging and output processing. It excludes the fixed profiles, job startup, journal writes after timing, final scoring and retries. Model timers include some CPU work and synchronization. **Preparation share cannot establish GPU idle percentage or disk saturation.** Runs also differed in host load. Compare old and new implementations at the same retention on the same machine.

**Short clips tell a different story.** On the 600 TempCompass W8 controls, median preparation was 0.48 s and median request time was 1.56 s. Maximum allocation was 3.91 GiB and maximum final KV was 1.11 GiB. On the 150 long controls final KV reached 13.89 GiB by itself. Three such caches would consume about 41.7 GiB before weights, attention workspace or other buffers. Two may be viable for some lengths. Measure actual BF16 and 10% peaks before admitting concurrent requests.

### A long prompt exposes overhead inside the decoder

[Comprehension source index 172](../reproduction/GRACE/reports/run_audits/postquant_static_004_20261213T050159_935831Z/qat_w8/videommmu_comprehension/baseline_r100/) had 843 temporal groups, 121,392 visual positions and 8,560 text positions. The 135.22 s request spent 29.02 s in preparation, 17.91 s in vision and embeddings, and **87.02 s in prefill**. Making preparation instantaneous would still leave about 106 s. The current loops imply 843 vision calls and 254 prefill calls. The trace recorded 49,980 packed linear calls, exactly 196 per chunk plus one subsequent token step.

The locally inspected Transformers 5.9.0 `cache_utils.py` implements `DynamicLayer.update` by concatenating old and new keys and values. The [reducer](../reproduction/GRACE/evaluation/protocols/video_fastv_runtime.py#L135) explicitly creates a DynamicCache. The native Qwen3-VL baseline creates one when caching begins. This can repeatedly copy an increasingly large prefix.

| Positions per chunk | Prefill calls | Packed linear calls during prefill | Estimated cumulative KV concatenation output |
|---:|---:|---:|---:|
| 512 | 254 | 49,784 | 1,771 GiB |
| 1,024 | 127 | 24,892 | 889 GiB |
| 2,048 | 64 | 12,544 | 455 GiB |

These are operation counts and a tensor-size estimate for **this unpruned example**. For each chunk sum the prefix length after the update, then multiply by 28 layers and 4,096 BF16 KV bytes per layer per position. The final prompt KV occupies 13.88 GiB. Cumulative output describes repeated writes over time. It is neither peak memory nor measured memory traffic. Confirm actual cache classes, copy kernels and time on the server. Larger chunks preserve the long-context attention work and can increase workspace.

Other costs to isolate in [the reducer segment loop](../reproduction/GRACE/evaluation/protocols/video_fastv_runtime.py#L155) include CUDA synchronizations around staging, CPU copies at selection boundaries and rebuilding a causal mask inside each layer. In the locally inspected Transformers 5.9.0 `integrations/sdpa_attention.py`, an explicit mask can trigger KV head expansion. Trace which kernels run and whether copies materialize. Keep offset causality for cached multi-token chunks. Simply removing the mask would change what positions can attend to.

### How much could preparing one clip ahead save?

For each suite in frozen order, subtract `min(model_seconds[i], preprocessing_seconds[i+1])` from summed request time for each adjacent pair. This leaves the first preparation and last inference exposed. It assumes perfect overlap of those parts, unchanged stage durations, zero queue overhead and no resource contention.

| Selected 150 questions | Recorded serial hours | Simulated hours | Throughput ratio |
|---|---:|---:|---:|
| Unpruned W8 | 5.88 | 4.19 | 1.40× |
| Static FastV 50% | 4.07 | 2.79 | 1.46× |
| Adaptive SparseVLM, nominal 50% | 3.68 | 2.60 | 1.41× |

These estimates exclude startup and profiling. They describe a pipeline processing many questions. The first question still waits for its own preparation. The faster the decoder becomes, the more often CPU preparation may outlast the overlap window.

### Where queue time can disappear

The [historical profile analysis](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/videommmu50_review.md) found about **11.52 summed hours** for the extra 32-token profiles in just three Dynamic FastV Video-MMMU jobs at 50%. A three-question progress counter can stay flat during substantial GPU work. Across the larger 1,305-question sample, only 25 dynamic answers exceeded two tokens, yet they consumed 65.6% of scored model time. The new first three questions and retention can differ.

Track fixed-output diagnostics separately from scored throughput. The current [validator](../reproduction/GRACE/evaluation/protocols/postquant_videos.py#L292) requires those profiles. Any proposal to move them to a separate diagnostic run needs explicit protocol review. Keep Dynamic FastV's reranking semantics. Reusing the post-pruning cache would turn it into a different method. The existing `--defer-dynamic` option changes scheduling only.

## Work order before the next evaluation

### 1. Remove serial CPU waits without changing model arithmetic

- Add **one CPU producer per worker**, with at most one future request in flight or ready. Give it its own processor because the builder mutates `video_processor.size`. Keep CUDA and journal writes on the consumer. Preserve ordering, import/profile-only decisions, exception propagation, Ctrl+C and cleanup. Bound total host RAM across GPUs. Historical worker RSS reached 26.31 GiB on VideoMME.
- Compare one reader against the current two, then 1/2/4 decoder threads, small indexed frame batches and batched resize, one change at a time. Cap aggregate CPU threads across simultaneous jobs. Decoding every source frame into memory would defeat the existing memory bound.
- If storage dominates, compare direct reads with approved server-local staging of identical files. Cache only where measured repetition justifies it. TempCompass has 345 clips for 600 selected questions, while each Video-MMMU suite has 50 distinct clips. Across arms, verify media identity, frame indices, geometry, preprocessing version and processor settings before sharing prepared pixels. Report cold and warm results separately. Keep prompts and model features request-specific.
- If frame decode or resize still dominates, evaluate hardware decoding and GPU resize in bounded chunks after dependency approval. Check CUDA-enabled decoder availability and codec coverage. Replacing the decoder device alone leaves the NumPy conversion and CPU-only pixel contract in place. Require pixel parity before treating a new path as equivalent.

### 2. Trade spare GPU memory for fewer transfers

**First experiment for pruned W8 models — keep the vision outputs on the GPU.** Keep one temporal group per vision call, 512 positions per prefill call and one request at a time. This isolates the cost of moving tensors without changing the shapes that previously affected BF16 results.

On Video-MMMU comprehension 172, [static FastV at 50%](../reproduction/GRACE/reports/run_audits/postquant_static_004_20261213T050159_935831Z/qat_w8/videommmu_comprehension/fastv_r050/) peaked at 11.22 GiB allocated and 13.05 GiB reserved. [Adaptive SparseVLM at nominal 50%](../reproduction/GRACE/reports/run_audits/postquant_joint_003_20261217T030621_946564Z/qat_w8/videommmu_comprehension/sparsevlm_r050/) peaked at 7.68 and 8.55 GiB respectively. Both still processed all 121,392 visual and 8,560 text positions before pruning. The [vision gate](../reproduction/GRACE/evaluation/protocols/postquant_videos.py#L141) checks 2,048 values per row and three DeepStack levels. Each BF16 row occupies 4,096 bytes.

| Candidate, tested separately | Tensor storage on this clip | Work it could avoid |
|---|---:|---|
| A. Write each group's pooled and three DeepStack outputs directly into four preallocated GPU buffers | 1.85 GiB total | 843 × 4 = 3,372 output copies to the CPU, host concatenation and the return transfers |
| B. Keep assembled prompt embeddings and three DeepStack tensors on GPU through prefill | 0.496 + 1.389 ≈ 1.885 GiB total | Copying prepared features to RAM and uploading slices again |
| C. Keep a full-width decoder boundary on GPU through selection and gather | Up to 0.50 GiB per full-length hidden tensor | Copying chunk outputs to RAM and sending retained rows back |

These are tensor sizes. A and B share the same DeepStack tensors, and the current implementation already materializes some buffers briefly on GPU. Measure peak **additional** allocation with lifetimes, simultaneous inputs and outputs, selector workspace and allocator reservations included. Release consumed levels promptly. Keep input pixels streamed initially.

Start with A in [stream_video_features](../reproduction/GRACE/evaluation/protocols/video_memory_runtime.py#L80). Keep the existing host handoff after feature assembly for this comparison. Then test B and C independently under a new device-aware contract. [Feature validation](../reproduction/GRACE/evaluation/protocols/video_fastv_runtime.py#L88) currently requires CPU tensors, and selection uses CPU indices. Preserve ordering, masks, numerical checks and selection semantics. Static FastV on this clip spent 18.91 s in vision and embedding, 1.17 s in initial staging and 0.42 s in timed decoder staging. Only part of those times is removable. CPU video preparation took another 28.63 s and needs the separate lookahead experiment.

**Keep the KV savings from pruning.** The KV cache already lives on GPU. For static FastV at 10% on the same prompt, provision two full layers and 26 reduced layers, each with all text and a 256-position output reserve. At 4,096 KV bytes per position per layer this gives about **3.07 GiB** versus **13.91 GiB** for all full layers. These are capacity estimates. Preallocate by actual layer length after each selection, especially for adaptive pruning. Compare append-in-place against the current growing cache before combining it with larger chunks.

For each candidate record extra peak GiB, transfer counts and bytes, time to first token and fresh questions per hour. Compare the same clip, arm and retention with identical warmup. Keep the fastest repeatable configuration that passes parity and fits the existing memory limits across the longest inputs. Report the extra memory alongside its speedup so the original compression benefit remains visible.

### 3. Increase useful work per GPU call

1. **Prefill first on long unpruned clips.** Test 512 → 1,024 → 2,048 with vision held fixed. Measure mask construction, attention, KV concatenation and packed linear time separately. If copying dominates, test per-layer preallocated KV with valid-length views, preserving compacted layer lengths and exposing no unused slots. If masks dominate, reuse a mask only for identical shape, prefix, backend and device within a segment.
2. **Vision next.** Test 1 → 2 → 4 temporal groups and consider 8 only with headroom. Compare against retaining one-group computation while buffering transfers or keeping merged outputs on GPU. Prior [cross-shape BF16 checks](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/a1_results_20261217.md#evidence-checks) differed by up to 2.84375 on embeddings. Larger batches can change selected tokens. Preserve the reference whenever parity fails.
3. **Short-clip concurrency.** Compare one and two similar-length TempCompass requests, then four only if justified. Distinguish two independent workers with duplicate weights from a true shared-model batch. The latter needs per-request grids, masks, positions, pruning decisions, KV lengths, EOS and journals. The [historical parallel controller](../reproduction/GRACE/evaluation/docs/README_parallel_video_evaluation.md) offers admission ideas but cannot replace this runner unchanged. Use aggregate memory and token budgets, including host RAM and allocator reservations. Keep concurrency timings separate from isolated latency.
4. **Only pursue measured residual costs.** Examine per-chunk barriers, repeated CPU feature scans, SparseVLM rank/clustering, the fixed Triton tile shape and reloading weights across jobs. Preserve validation and per-job isolation. Consider job ordering if devices wait at the dynamic phase boundary.

## Validation and decision to resume

- [ ] **Local CPU checks.** Cover empty/restored/imported queues, profile-only rows, bounded lookahead, cancellation and failures. Compare exact frame indices, resized pixels, processor tensors, timestamps, prompts and token counts. Test one-position tails, longer-than-one-chunk prompts, per-layer cache lengths, M-RoPE, DeepStack, selected IDs, cluster membership, dynamic re-entry and generated IDs. Extend [existing video tests](../reproduction/GRACE/evaluation/tests/test_video_reducers.py) and [reuse tests](../reproduction/GRACE/evaluation/tests/test_reuse_video_r010.py).
- [ ] **Version the candidate.** The [execution contract](../reproduction/GRACE/evaluation/protocols/video_fastv_contract.py#L10) pins host staging, one group and 512 positions. The [adapter](../reproduction/GRACE/evaluation/protocols/video_fastv_runtime.py#L124) rejects larger chunks. Update configuration, source receipts, arithmetic shapes, [gate](../reproduction/GRACE/evaluation/tests/check_video_reducers.py), validation and export together in a separate candidate protocol. Preserve the old gate, journals and default reference. Never weaken a source check to admit a candidate.
- [ ] **Proposed manual pilot, pending approval.** Start with a CPU-only input comparison. Then propose one idle A100, up to 60 minutes total for the first focused diagnostic including setup, with no automatic extension or benchmark dispatch. Use fixed short TempCompass clips, one VideoMME, and a long Video-MMMU case such as comprehension 172. Compare reference and one candidate at identical model, retention, input and output conditions. Start with BF16 and static W8 at 10%. Use short fixed outputs for kernel checks and natural EOS for throughput. Alternate order after warmup and repeat within budget. An incomplete pilot remains inconclusive. Estimate later checks from measured cost.
- [ ] **Acceptance.** Compare generated IDs, selection and cache histories, intermediate tensors and logits under the existing tolerances. Check actual SDPA dispatch and packed calls. Stop on mismatch, nonfinite values, OOM, excess host pressure, device contention, interruption or budget expiry. Preserve the current per-worker allocated limit of `min(36 GiB, 90% of device memory)` and check aggregate device headroom separately. Never silently lower resolution, FPS, context, output cap or retention.
- [ ] **Report the decision.** Compare fresh scored questions per GPU-hour, time to first token, isolated request latency, end-to-end job wall time, profile overhead, preparation wait, peak allocated/reserved VRAM and host RSS. Include sample counts, range and repeat variability. Adopt only repeatable gains that exceed timing noise on the intended workload. Check all affected methods and longest inputs before promotion. Record any numerical change as a separate protocol requiring review.
- [ ] **Resume only after review.** Reassess [answer reuse](../reproduction/GRACE/evaluation/runners/reuse_video_r010.py#L29) against the chosen source and protocol identities before staging anything. Keep reused historical timings out of fresh throughput claims. Use a fresh output namespace and matching gate for changed computation. If no candidate qualifies, document the result and decide whether to continue on the frozen reference. The [current launcher guide](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_run.md) applies to its original protocol.
