# EXP-025V3-A–C · Qwen3-VL-2B video throughput and memory

**28 December 2026 · Both RTN deployments missed the agreed speed target.** CUTLASS retained 99.08% of BF16 throughput over both orders and reduced peak allocation by 6.26%. Both orders missed BF16. Keep BF16 as the speed reference and optimized W8A16 as the packed control. Defer calibration and scoring and return to the planned 5% retention work.

## Measured result

Local replay verified all 14 stages of the [returned bundle](reports/v3_abc_20261227T161140_111392Z/summary.md) and reproduced the decision. The [manifest](reports/v3_abc_20261227T161140_111392Z/manifest.json) records clean Distillation `0904458`, GRACE `86aa7a2`, LLMC `61c9cca`, reviewed plan `a2d8befd…d9198e`, A8 pack `15e0bd68…8619ae` and operator `1c9251c3…601b39`. The user-run A100-SXM4-40GB experiment took 2,966.46 s including setup and checks. Exit 0, sampled device peak 24.28 GiB, host peak 18.50 GiB. Python 3.11.18, Torch 2.5.1+cu121, Transformers 5.9.0, Triton 3.1.0, Hub 1.33.0. The earlier environment mismatch did not persist in this run.

Full retention, B+C2+D, seed 42, batch one, 2 fps, 512-position chunks. Each arm ran the same six TempCompass, three VideoMME and one Video-MMMU comprehension requests, then separate fixed-32 diagnostics, with arm order reversed for the second pass. Each natural window contained 338,620 prompt positions, 656 full chunks, ten tails and 20 generated tokens. The [worker](v3_worker.py) uses released BF16 SFT for both RTN W8A8 exports and a trained checkpoint for optimized W8A16. Only the two RTN arms isolate the backend. The calibrated LightCompress export remains untested.

| Arm | Wall s per ten, forward / reverse | Throughput vs BF16 | Throughput vs W8A16 | Mean prefill s | Peak allocated / reserved GiB on 172 |
|---|---:|---:|---:|---:|---:|
| BF16 | 195.086 / 195.601 | 1 / 1 | 1.03464 / 1.02855 | 120.342 | 20.940 / 23.758 |
| Optimized W8A16 | 201.843 / 201.186 | 0.96652 / 0.97224 | 1 / 1 | 126.312 | 19.668 / 23.057 |
| RTN Triton | 197.940 / 197.314 | 0.98558 / 0.99132 | 1.01972 / 1.01962 | 122.654 | 19.629 / 23.232 |
| RTN CUTLASS | 196.835 / 197.464 | 0.99111 / 0.99057 | 1.02544 / 1.01885 | 121.816 | 19.629 / 23.232 |

The [decision rule](v3_contract.py) requires ≥1.02× both controls and ≥1 GiB saved against BF16 on 172 in **each** order with matched lengths. CUTLASS needed another 1.749 / 1.863 s to tie BF16 and 5.575 / 5.698 s to reach the target. Its throughput relative to Triton was 1.00561× / 0.99924×. Two reversed passes on the same inputs do not establish a reliable backend winner or statistical equivalence.

**Where the time went.** Of the mean 1.806 s wall penalty, 1.475 s came from prefill. CUTLASS prefill took 121.816 s out of 197.149 s. The four long requests consumed 99.1% of that prefill. Vision took 34.681 s and visible preparation waits 39.699 s. Natural decode took only 0.551 s. Even removing it entirely would miss parity. The fixed probes also favored BF16 at 24.81 / 25.36 versus 18.72 / 18.85 tokens/s.

**What the kernel test explains.** The [real-input screen](reports/v3_abc_20261227T161140_111392Z/stage-001.json) estimated 11.97 / 11.92 ms for pre-encoded CUTLASS, 18.26 / 18.25 ms with shared A8 conversion and 16.31 / 16.36 ms with native conversion. BF16 took 12.27 ms. These seven-projection group medians multiplied by 28 include wrapper costs and omit attention. They cannot be added to wall times or subtracted to isolate a kernel. The native converter's [synthetic V0 lead](review_v0_20261227.md) did not carry over against either real-input Triton median. There is little timing evidence to justify V3-D now.

**Correctness limits.** The recorded 48 shape/row launch bindings and four two-step gates passed. The RTN backends matched all 24 paired natural and fixed traces. Both differed from BF16 on VideoMME 14 and 23 and on both fixed probes in both orders. Traces cover generated IDs and cache/selection metadata. Accuracy remains unscored. Local verification cannot reconstruct private assets or independently witness CUDA dispatch.

## Why near parity can hide a projection slowdown

Follow-up on 28 December using the same bundle. Sum `prefill` over the natural rows of each suite in stages 006–013. Average the two orders before taking ratios. Exclude fixed probes, vision, waits and decode.

| Suite | Prompt positions per request | BF16 s | RTN CUTLASS s | Extra prefill time | Estimated projection share of matrix operations |
|---|---:|---:|---:|---:|---:|
| TempCompass × 6 | 1,233–1,365 | 0.795 | 1.059 | 33.18% | 95.0% |
| VideoMME × 3 | 65,603–67,929 | 55.429 | 56.322 | 1.61% | 26.8% |
| Video-MMMU × 1 | 129,952 | 64.118 | 64.435 | 0.50% | 15.9% |

For a prompt of length T, hidden width d and P weights in the seven decoder projections per layer, count 2TP operations in those projections. Dense causal QK and attention times V together use approximately 2dT(T+1) operations over the lower triangle. Sum both counts separately across requests. At d = 2,048 and P = 50,331,648 this gives a 21.5% projection share across the ten prompts. At the 8B dimensions it would be 34.4%. This counts useful arithmetic only. It omits masked work, memory access, softmax, launch overhead and other operators. The percentages do not measure time. Suite, tail sizes and lengths vary together. The timing pattern is consistent with shared attention work diluting the relative cost of slower projections.

The [optimized W8A16 kernel](../../reproduction/GRACE/experiments/packed_w8_speed/kernel.py) reconstructs BF16 weight tiles with learned group scales before the BF16 product. [V3 RTN CUTLASS](v3_backend.py) keeps INT8 weights, [encodes](../../reproduction/GRACE/experiments/native_ptq/kernels.py) four activation groups per layer and calls scaled integer products with BF16 outputs. This means 112 activation conversions per full chunk even with reuse. [A100 dense peak rates](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) give INT8 products a 2× arithmetic advantage over BF16 at equal peak utilization. The observed 512-row pre-encoded group gained only 2.5–2.9% in throughput. Conversion and dispatch have little room before the advantage disappears. [QServe](https://arxiv.org/pdf/2405.04532#page=7) shows one way to avoid separate conversion passes. [MARLIN](https://arxiv.org/pdf/2408.11743#page=9) illustrates why the weight bandwidth advantage diminishes as more rows reuse a weight.

The [LLMC+ Figure 3](https://arxiv.org/pdf/2508.09981v2#page=7) comparison on RTX 4090 uses LLaVA-NeXT-7B. Its rounded total prefill times were 2,902 → 1,855 → 1,145 → 1,141 ms as visual tokens fell from 2,487 to 1,243, language INT8 was added, then vision INT8 was added. The language step alone saved 710 ms after pruning. The authors do not supply an unpruned INT8 timing there. V3 kept every visual token. Even an illustrative 2× gain on the entire 120.342 s of BF16 decoder prefill with other wall time unchanged would yield only 1.45× overall. Actual projection coverage is narrower.

## Is 2B too small?

Wider models can amortize activation conversion and launch costs over larger matrix products. [NVIDIA's GEMM guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html) explains the interaction of tile reuse and parallelism. Model size alone cannot predict the result. V3 keeps vision, attention, KV cache and output head in BF16. For a fixed chunk size, longer prompts grow the attention history without increasing the rows in each full projection.

- [SmoothQuant §5.3](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=7) found larger gains on larger OPT models in A100 context processing. Its O3 scheme, FP16 comparison and batch of four differ from V3.
- [Qwen2.5 benchmarks](https://qwen.readthedocs.io/en/v2.5/benchmark/speed_benchmark.html) show GPTQ-Int8 versus BF16 at about 1.10× on 1.5B and 1.45× on 7B with vLLM, yet 0.82× and 0.78× with Transformers. These batch-one A100 tests generate 2,048 tokens from one input token. V3 generates two tokens per long video request and calls operators directly in the HF graph.
- [Shin et al., Appendix F](https://arxiv.org/abs/2607.08029) report different INT4 decode outcomes for Qwen3-VL-2B on Jetson using BitsAndBytes and AWQ. This preprint offers a backend comparison under different hardware, precision and timing boundaries.

**A size comparison without another run.** Using the public [2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/main/config.json) and [8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/config.json) decoder shapes, the same seven projections per block contain 1.409B and 6.946B weights. Going from two bytes to one saves about 1.31 and 6.47 GiB respectively before scales. Both use eight KV heads of width 128. With the same 129,953 cached positions and BF16 cache, 28 versus 36 blocks would require 13.88 versus 17.85 GiB. On 8B, BF16 projection weights and this cache alone would take 30.78 GiB of the 35.45 GiB allocation limit, before embeddings, vision, features and workspace. This is a capacity estimate. No 8B timing or fit has been demonstrated.

## What an equal-memory comparison could answer

The 2B [packing rule](../../reproduction/GRACE/experiments/native_ptq/backend.py) saves one byte per decoder projection weight and adds one FP32 scale per output channel. Across 28 layers, `28 × (48 MiB − 20,480 × 4 bytes)` gives **1.31036 GiB**, matching the observed peak difference. Reserved memory fell only 0.52539 GiB. The allocation saving over optimized W8A16 was just 39.81 MiB.

| Budget | Extra allocation available to CUTLASS on 172 | Interpretation |
|---|---:|---|
| Retain V3's ≥1 GiB saving | 317.81 MiB | Small workspace or selective precision changes only. A new mixed-precision export would need fresh parity and quality checks. |
| Match the observed BF16 peak of 20.940 GiB | 1.31036 GiB | Equivalent to 12,268 BF16 KV positions at 112 KiB per position, before any other allocations. |
| Same A100 and 35.45 GiB allocation limit | Both arms have substantial slack | Both must get the same opportunity to batch. A relative win needs an actual capacity or execution advantage. |

All six short prompts total 7,785 positions. One VideoMME request needs 7.01–7.26 GiB of KV alone. The saving could help with concurrent short requests, but it cannot buy another long cache by itself. The [PagedAttention work](https://arxiv.org/abs/2309.06180) and [ACL 2025 serving benchmarks, Table 6](https://aclanthology.org/2025.acl-long.1304.pdf#page=8) show why a busy queue can make memory efficiency valuable. V3 has no continuous batching. Its one-item CPU lookahead already hides most within-suite preparation after the first request. The [previous 1,024-token prefill and two-group vision checks](../../reproduction/GRACE/experiments/video_inference_optimization/review_20261223.md) failed parity.

For a future serving decision, compare both formats under one absolute memory cap, the same arriving requests and output rules, and a common latency limit. Report sustained requests/hour, p95 time to first token, p95 completion latency, actual peak memory and quality. Allow each format its best feasible concurrency. A batch-one comparison against a batched alternative would confound precision with scheduling. This requires a separate serving study. The present result supports returning to the agreed research plan.

Replay from the parent root with CPU Python and NumPy.

```bash
python3 -B -m integration.exp025v.v3 verify integration/exp025v/reports/v3_abc_20261227T161140_111392Z
```
