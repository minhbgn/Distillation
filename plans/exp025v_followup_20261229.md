# EXP-025V · Can quantization accelerate Qwen3-VL?

**Later design update, 29 December.** Use [EXP-026–028](exp026_028_quantized_inference.md) for the current timing rules, budgets and numbering. The discussion labels runtime timing A, answer length B and engine comparison C, reversing the first two letters in the original proposals below.

29 December 2026 · Follow-up to the [supervisor review](exp025v_supervisor_results_20261229.md). The numbering below follows the four new questions. Historical Q2 means V3-D and historical Q3 means V4. Speedup **S = reference elapsed time / quantized elapsed time** for equal work. S > 1 favors quantization.

## 1. Does timing favor BF16?

**No systematic clock bias is evident. The current INT8 implementation pays extra costs, and the ten-video test is sensitive to time spent outside the decoder.**

The [V3 worker](../integration/exp025v/v3_worker.py#L80) loads each arm, checks inputs and runs a short warmup before timing. The [inherited window](../reproduction/GRACE/experiments/native_ptq/worker.py#L211) synchronizes CUDA at both boundaries and times each suite through token decoding. It includes visible CPU preparation waits with one-item lookahead, staging, vision, decoder and bookkeeping. CPU work overlaps the GPU. Adding all CPU time would double count. Model loading, calibration, export, correctness gates and fixed-length probes are outside the primary comparison. This measures warmed serial throughput with suite resets. It says little about cold starts, concurrent serving or an isolated matrix multiply.

### Reanalysis of the existing data

[RTN CUTLASS](../integration/exp025v/review_abc_20261228.md) reached 0.99111× / 0.99057× BF16. The [calibrated LightCompress comparison](../integration/exp025v/review_de_20261229.md) used a different export and converter in another session. Both compared with fresh controls. W8A16 used trained weights and serves as a deployment alternative. Only the SFT BF16 comparison holds the starting weights fixed for PTQ.

| Calibrated 2B video · same ten requests | Forward S | Reverse S |
|---|---:|---:|
| Complete wall vs BF16 | 1.00778 | 1.01799 |
| Complete wall vs optimized QAT W8A16 | 1.02739 | 1.02713 |
| Prefill vs BF16 | 0.99221 | 0.99750 |
| Prefill + natural decode vs BF16 | 0.99166 | 0.99695 |
| Wall after subtracting each arm's recorded vision and embedding interval vs BF16 | 0.99448 | 0.99395 |

For each order, sum the three natural windows and separately sum their row intervals in [008](../integration/exp025v/reports/v3_de_20261228T145943_138930Z/stage-008.json) vs [012](../integration/exp025v/reports/v3_de_20261228T145943_138930Z/stage-012.json) and [017](../integration/exp025v/reports/v3_de_20261228T145943_138930Z/stage-017.json) vs [013](../integration/exp025v/reports/v3_de_20261228T145943_138930Z/stage-013.json). Take ratios of sums. The last row is an accounting sensitivity check. Removing vision in a live run could change overlap, memory and clock behavior.

- LightCompress saved **2.451 s** per ten on average. Vision and embedding alone saved **3.378 s**, although both paths use BF16 there. Prefill cost **0.618 s more** and decode **0.068 s more**. Prefill was slower on 19 of 20 pairs, with VideoMME 14 in reverse the exception. These are ten repeated cases. The reason shared work varied is unresolved.
- Each pass had 338,620 prompt positions and only 20 generated tokens. Four long cases consumed 118.824 of 119.460 BF16 prefill seconds. The six short cases together went from 0.636 to 0.814 s. Shared attention work grows with context while projection calls stay at 512 rows. Long prompts can dilute a projection penalty. Even free natural decoding would save only 0.374 s out of 192.832 s.
- At fixed other costs, reaching 1.02× from the mean BF16 time requires saving 3.781 s, or about 3.17% of prefill time. Even a hypothetical 1.620× gain across *all* decoder prefill gives 192.832 / (192.832 − 119.460 + 119.460 / 1.620) ≈ **1.31×** wall speed. Only part of that phase uses INT8. These calculations illustrate scope and leave the original per-order rule unchanged.

### Where the implementation can favor BF16

BF16 uses standard dense linear layers. The [INT8 path](../integration/exp025v/v3_backend.py#L73) runs Python checks, input sharing, counters and dynamic conversion. The [scaled product wrapper](../reproduction/LLMC/experiments/exp025v/cutlass_probe.py#L49) checks shapes and allocates an output on each call. For each 2B full chunk this means 28 × 4 conversions and 28 × 7 products. Using vLLM CUDA operators in Hugging Face does not bring along the serving engine's scheduling or graph optimizations. Activation conversion is real work. Some checking and dispatch costs may be avoidable. Their full-model cost is unknown.

The [partial Q1 recovery](../integration/exp025v/review_projection_20261228.md) changed the calling path on seven 2B projections. With INT8 activations ready, ordinary calls gave 0.843× / 0.822× and direct calls with matched output reuse gave 1.226× / 1.297×. Ordinary calls including conversion gave 0.530× / 0.519×. This was SFT/RTN with a failed trace parser. Do not transfer the ratios to calibrated video. The [V4 decoder clock](../integration/exp025v/q3_worker.py#L13) also synchronizes around phases. Its 2B BF16 512-position median moved from 28.82 to 36.98 ms between orders. The cause is unknown. Two orders on one GPU cannot establish equivalence or a precise sub-2% effect.

**Decision.** Retain the rejection. The rule required matched lengths, ≥1.02× against each fresh control and ≥1 GiB less peak allocation than BF16 on case 172 in each order. LightCompress saved 1.310 GiB and missed the BF16 speed requirement twice. E was skipped. Quality remains unknown.

## 2. Is 8B more effective, and can it beat its own BF16?

**Yes for relative prefill performance and peak memory savings. Only the longest 8B prefill beat BF16. No measured 32-step total did. Short-answer 8B video remains open.**

[Verified V4 samples](../integration/exp025v/reports/q3_20261229T094733_493221Z/summary.md) use raw Instruct checkpoints with independent calibration. Compare each size to its own BF16. Batch one, fresh cache, 512-position chunks and forced text continuations exclude video and natural stopping. The [protocol](../integration/exp025v/Q3.md#matched-comparison) fixes BF16 attention, KV and head. The 2B SFT video ratio cannot be multiplied by the raw-model size effect.

| Prompt positions | 2B prefill S | 8B prefill S | 2B prefill + 32 S | 8B prefill + 32 S |
|---:|---:|---:|---:|---:|
| 512 | 0.6305 | 0.7990 | 0.6092 | 0.7051 |
| 2,048 | 0.6254 | 0.8914 | 0.6052 | 0.7140 |
| 8,192 | 0.7000 | **1.0642** | 0.6427 | 0.8349 |

At 512, the ratio of speedups was 1.2673. Both individual ratios were below one. The seven first-block projections including conversion gave 0.540× on 2B and 1.419× on 8B. Larger products can spread fixed costs over more arithmetic. Depth, attention geometry and head layout change too. At 8,192 peak allocation fell by 1.31 GiB on 2B and 6.46 GiB on 8B. These are memory savings at matched context. Neither quality nor the longest video fit follows from them.

**A testable estimate.** At 8,192 the 8B prefill saved 81.27 ms (1,346.54 → 1,265.27). The 32 cached forwards added 631.78 ms (1,435.78 → 2,067.56). At a constant 19.74 ms extra per step, the lead lasts about **4.12 cached steps**. The same calculation gives 4.02 and 4.39 by order. One step would imply roughly 1.046× decoder speed. This interpolates phase medians, assumes linear cost and omits video. First-step cost can differ. V3 generated the first token during prefill, so a two-token answer corresponds to **one** cached forward. The observed combined ratios above instead use the median of each request's summed intervals.

## 3. Is Qwen3-VL the obstacle? What has actually been measured?

**Qwen3-VL can benefit from quantization. The closest INT8 result depends on the serving configuration. I found no direct replication target for 2B full-retention A100 video.**

### What LLMC+ measured

[LLMC+ v2, §5, Figure 3 and Table 10](https://arxiv.org/pdf/2508.09981v2#page=7) separate LLaVA-NeXT-7B prefill on an RTX 4090 from LLaVA-1.5 quality. I checked the labels in the [local PDF](../2508.09981v2.pdf#page=7). The rounded time bars give the following decomposition.

| Cumulative change | Visual tokens | Vision + language ms | Incremental total prefill S |
|---|---:|---:|---:|
| Original | 2,487 | 21 + 2,881 = 2,902 | — |
| Reduce tokens | 1,243 | 21 + 1,834 = 1,855 | 1.564 |
| Add language W8A8 | 1,243 | 21 + 1,124 = 1,145 | **1.620** |
| Add vision W8A8 | 1,243 | 17 + 1,124 = 1,141 | 1.004 |

The language interval alone gives 1,834 / 1,124 = **1.632×** after pruning. The full stack gives **2.54×** prefill and the paper reports **1.64×** memory reduction. I could not substantiate a 1.68× quantization-only result. The unpruned INT8 row is missing. The absolute 710 ms saving is real in that comparison, but the chart cannot separate the effects of hardware, base precision, kernels, batching, timing method or pruning interaction. The paper identifies a vLLM INT8 kernel without establishing an identical runtime to ours.

### Direct evidence and reproducibility

I searched paper full text, original reports, repositories and deployment documentation for Qwen3-VL with INT8/W8A8, BF16, prefill, decode, latency and throughput, then checked lower-bit results separately. I excluded text-only Qwen3, Qwen2.5-VL, unmatched model sizes, single-format rates and compression ratios as evidence for a paired Qwen3-VL speedup. This is a targeted review through 29 December, not a systematic census.

**Closest result.** [Gamer, Figure 19](https://mihoyo-gamer.github.io/assets/Gamer.pdf?v=20261112-paper-latest#page=43) reports mean client request latency for dense Qwen3-VL-8B on NVIDIA A800. Each ratio below holds tensor parallelism (TP) fixed.

| A800 GPUs | BF16 ms | INT8 W8A8 ms | S |
|---:|---:|---:|---:|
| 1 | 260.99 | 219.09 | **1.191** |
| 2 | 179.47 | 154.22 | **1.164** |
| 4 | 147.64 | 156.38 | **0.944** |

The sign changes within one architecture. Faster relative to TP1 BF16 also does not mean faster than the best multi-GPU BF16 setting. [Gamer §5 and Appendix C](https://arxiv.org/html/2611.18397v1) describe stateful streaming, persistent context and action generation. The reported request includes vision, prefill, generation and overhead. The sweep does not establish identical quantized layers, input lengths, output policy or cache state to V3. Its widely advertised cumulative gain concerns another backbone and several runtime changes. The [official repository](https://github.com/RainBowLuoCS/Gamer#streaming-vllm) still describes engine implementation and instructions as forthcoming. **Use this as a counterexample to an architecture-wide claim. Defer exact reproduction.**

| Other evidence | What the comparison supports | Reproduction decision |
|---|---|---|
| [Shin et al., Appendix F, Table 18](https://arxiv.org/pdf/2607.08029#page=14) · 2B Instruct on Jetson | Median time per output token was 111.1 ms for the FP16/BF16 reference, 107.5 for AWQ W4A16 (1.033×) and 173.1 for BitsAndBytes INT4 (0.642×). Different INT4 implementations gave opposite directions. | Useful warning about execution path. Different quantizers and hardware, no A100 W8A8 inference estimate. |
| [SPHQuant, Table 3](https://arxiv.org/pdf/2609.24875#page=9) · 8B Instruct on RTX A6000 | BF16 43.45 → 132.96 tokens/s for W2A16 (3.06×), using dedicated CUDA kernels within Transformers. Encoded cost is 2.25 bits/weight. | [Code](https://github.com/Pushazf/SPHQuant) is available. Extreme low-bit decode and new calibration answer a different research question. Skip. |
| [ProQuant, Appendix E.2 and E.4](https://arxiv.org/html/2611.08216v1) · 2B | W8A8 prefill 1.00–1.01×, decode 2.00×. Measured on-chip behavior is combined with simulated DRAM in a custom edge accelerator model. | Treat as phase-specific supporting context only. Exclude from measured GPU evidence. |
| [FlashRT engineering benchmark](https://github.com/flashrt-project/FlashRT/blob/main/docs/qwen3_vl_nvfp4.md) · 8B Instruct, RTX 5090 | Single-image time to first token 206 → ~100 ms. NVFP4, vision changes, GPU preprocessing, fusion and CUDA graphs change together. | Useful system example. No isolated quantization effect. Skip this hardware-specific port. |

The public [vLLM model list](https://docs.vllm.ai/en/stable/models/supported_models/) includes Qwen3-VL video, and its [quantization table](https://docs.vllm.ai/en/stable/features/quantization/) lists INT8 W8A8 on Ampere. These are separate compatibility claims. They do not validate the existing LightCompress pack, layer coverage, scale conventions or long-video handling together. A stock engine pilot would be an adaptation. The project's extracted operators alone cannot launch it.

## 4. Which experiments are worth running?

**Prioritize Qwen evidence over V1/V2. Keep the existing 2B study closed and the frozen W8A16 r5 comparison next. If a supervisor needs one extra result, choose the short 8B test.**

The following are proposals for separate review. Time limits are planning ceilings, not bookings. Only the offline analysis above was performed. No infrastructure, training, scoring or GPU change is implied.

### A. Would 8B beat BF16 for a two-token answer?

- **Value and cost.** Resolve the one observed crossover without another calibration sweep. Allow half a day for a versioned harness and CPU checks, then at most 20 A100 minutes if the private V4 pack is intact and authorized. Stop if reuse cannot be verified.
- **Design.** Same raw 8B revision, export hashes, A100, batch one, seed 42, fresh cache, 8,192 text positions, 512 chunks, final head and identical forced continuations. Compare BF16 and W8A8 at 1, 4 and 5 additional cached forwards. The one-step total is primary. Time the entire request directly with synchronization before and after. Keep phase diagnostics separate. Use three warmups and five timed requests per cell in each of two balanced AB/BA blocks with fresh loads. Report each order, paired block ratios and ranges.
- **Decision.** Claim a local decoder win only if both orders and their observed ranges exceed one on the primary endpoint. Report overlap as unresolved. Stop on loss, drift, fallback or memory pressure. A win motivates at most a matched short-video check if 8B deployment is genuinely under consideration. Do not infer video latency or change the student from this test.

### B. Could runtime overhead change the 2B decision?

- **Value and cost.** Separate instrumentation from mandatory conversion only if deployment or a report claim depends on it. Allow one engineering day and up to 20 A100 minutes with an approved retained D pack. No new engine needed.
- **Design.** Cross BF16 / calibrated W8A8 with current / reduced bookkeeping. Replay identical prepared features, positions and DeepStack inputs for one short and one long V3 request, fresh cache, through first logits and one forced cached step. Keep the same math, conversion, allocations, chunking and attention. Move redundant static checks and counters outside timing in the diagnostic version only. Run full validation before and after. Preserve all file, resource and correctness safeguards. Require identical within-format outputs, cache traces and separate untimed dispatch proof. Use balanced reversed blocks as in A. Log synchronized wall, CUDA-event span, memory, clocks and contention. Event spans can include launch gaps.
- **Decision.** Compare the change in BF16 time divided by W8A8 time between implementations and report absolute seconds. If the gap survives, stop. If it reverses consistently and could cover the 2.285 / 0.375 s forward / reverse deficits per ten, review the change before considering fresh full controls. Two cases cannot pass the deployment rule. Never subtract estimated overhead from a historical result.

### C. Is an engine-level Qwen adaptation justified?

Only if a deployment decision allows a different runtime. First cap compatibility review at half a day. Budget a further one to two days of integration and a 30-minute A100 pilot only after approval. Stop if exact codes, scales, BF16 exclusions, token counts, visual layout, positions, cache policy or kernel evidence cannot be preserved. Use an isolated pinned engine, one real short video, batch and TP one, empty cache, no cross-request prefix/multimodal reuse and two fixed output tokens. Cross engine versus existing path with BF16 versus W8A8 from the same 2B SFT weights. Give both precisions equal access to optimizations. Time matched input-to-output boundaries, record prefill, first token, decode and actual peak memory separately from any engine pool. Compare W8A8 to **its own engine BF16** before comparing engines. Stop if only the engine improves or if the within-engine advantage misses 1.02× in either order. A positive screen still needs separate review against both fresh deployment controls. This cannot reproduce Gamer's stateful stream.

### When to reopen LLaVA

Only a specific LLMC+ attribution requirement warrants [V1](../reproduction/LLMC/experiments/exp025v/MANUAL.md#three-gpu-commands). Use its existing 2 × 2 design, original versus reduced visual tokens crossed with dense versus SmoothQuant language layers. Compute the INT8 speedup at each token count and their ratio. This tests interaction with pruning. Keep vision fixed. Check actual spans, selector, dtype, cache parity, prepared-device-input boundary and both orders. A100 lacks the candidate q8 vision row. The [example](../reproduction/LLMC/experiments/exp025v/examples/v1.json) and manual allow up to 20 + 60 + 20 + 30 worker minutes for geometry, export, parity and timing before setup and review. This remains an adapted comparison. **V2** evaluates LLaVA-1.5 quality and cannot attribute a prefill speedup. Neither experiment isolates architecture across families.

### Local verification

From the parent in the existing Python 3.11+ NumPy environment, these read-only commands verify transferred evidence and reproduce the secondary V4 totals. The private media, weights and GPU traces were unavailable for independent execution.

```bash
export CUDA_VISIBLE_DEVICES=''
python -B -m integration.exp025v.v3 verify integration/exp025v/reports/v3_abc_20261227T161140_111392Z
python -B -m integration.exp025v.v3 verify integration/exp025v/reports/v3_de_20261228T145943_138930Z
python -B -c 'from integration.exp025v.supervisor_analysis import decoder_totals; decoder_totals()'
```
