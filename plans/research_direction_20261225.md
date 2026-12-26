# From GRACE reproduction to faster video inference

**SC4079 Final Year Project · Research direction · 25 December 2026**  
Qwen3-VL-2B on NVIDIA A100 40 GB · Evidence through EXP-024

**When is training worth its cost?** I want to find out whether a smaller, faster vision-language model can recover lost accuracy through training while keeping the same inference speed and memory use. I will first measure what compression achieves without further training. That gives me a fair baseline for deciding whether training adds value.

| Stage | Question | Decision |
|---|---|---|
| GRACE reproduction · complete | Does teacher supervision improve quantization-aware training? | Carry forward the simpler teacher-free control. |
| Video compression · complete pilots | Which changes save memory and which save time? | Isolate integer execution from token pruning. |
| EXP-025 · proposed | How fast and accurate is each precision without retraining? | Select a deployment format and measure its accuracy loss. |
| EXP-026 · conditional | Can training recover that loss at the same inference cost? | Keep training only where the exported model earns its cost. |
| Joint training · later | Can learning with fewer tokens preserve more correct answers? | Compare against pruning after training at the same token budget. |

## How the experiments changed the question

**1. Did a teacher improve the compressed student?** I adapted GRACE to two A100s. The shared starting point was [the authors’ released BF16 checkpoint](../reproduction/GRACE/README.md#1-bf16-sft-baseline), which they produced by supervised fine-tuning (SFT) of Qwen3-VL-2B. It already contains task adaptation. The authors document ordinary SFT for this release, with teacher distillation introduced separately in our GRACE training arm.

In [EXP-003](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md), I trained on the same 32,768 examples for 256 updates. Both arms simulated low-precision weights during training, a technique called quantization-aware training (QAT). The GRACE arm also learned from an 8B teacher.

| Seven image benchmarks, equally weighted | 8-bit weights | 4-bit weights |
|---|---:|---:|
| QAT with cross-entropy alone | **77.37%** | **75.77%** |
| QAT with GRACE distillation | 74.86% | 74.56% |

Teacher-free QAT gave the higher mean at both precisions in this single-seed adaptation. I carried it forward as the simpler control. Both arms used QAT, so this comparison leaves open how much QAT improves on quantizing an already trained model.

**2. Could processing fewer visual tokens save time?** The [twelve-suite W4 study](../reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/REPORT.md) showed that even simple resizing was competitive. I then tested content-aware pruning on the frozen W8 model. [EXP-019](have_done.md#task-043) recorded a 1.76× complete-request speedup for adaptive pruning on W8 versus full BF16. That comparison combined several changes and used timings from different sessions. It left the contribution of quantization unresolved.

On [850 development questions](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_correctness_20261220.md), adding adaptive pruning to W8 lost 76 correct answers and gained 61. The net drop from 54.82% to 53.06% hid substantial changes in which questions the model could answer. This motivates testing whether training with pruning active can reduce those losses. The sample and generation cutoffs limit generalization.

**3. How much speed came from quantization itself?** I held visual retention at 100% and used the [same video pipeline](../reproduction/GRACE/experiments/video_inference_optimization/review_20261224.md). [EXP-023](../reproduction/GRACE/experiments/packed_w8_speed/review_20261224.md) improved packed W8 throughput by 26.16% over the original implementation using the same learned weights. In [EXP-024](../reproduction/GRACE/reports/packed_w8_speed/exp024_20261224T142121Z_20261224T150313_388233Z/summary.md), the improved partial-chunk version saved **1.27 GiB** but reached only **96.16% of BF16 throughput** on ten requests in two orders. That version still multiplied 16-bit values.

A separate 8-bit integer test took 22.90 ms per chunk for decoder projections, versus 17.05 ms for optimized W8 with 16-bit activations. The controller skipped integer video timing. Converting activations and rescaling groups of 128 weights are two costs to investigate. This result applies to the implementation tested. Neither speed pilot scored accuracy.

## What I will test next

**EXP-025 · Can the released model run faster without retraining?** Starting afresh from the same BF16 SFT release, I propose post-training quantization (PTQ) at **W8A8 and W4A4**. W denotes weight bits and A denotes activation bits at the tested decoder projections. I will try one weight scale per output channel, reuse converted inputs across projections and measure the full cost of integer multiplication. Fewer scales simplify execution but can make outliers harder to represent.

[LLMC+ §5](https://arxiv.org/pdf/2508.09981v2#page=7) tested SmoothQuant W8A8 and GPTQ W4A16. Its headline acceleration combined token reduction and integer kernels in both the language and vision models. Our W8A8 study adapts that idea to full-retention video. **W4A4 extends the paper’s comparison** by also reducing activations to four bits.

**EXP-026 · Can training recover a measured loss?** I would decide separately for W8A8 and W4A4. A format qualifies if it meets the speed and memory goals and its best PTQ version loses more accuracy than agreed. The proposed teacher-free QAT would simulate that exact deployment arithmetic, including activation rounding, during training. I would compare the exported models using the same inference kernel and report training cost. If PTQ already meets the quality requirement, that is a useful result and a reason to save the training budget.

This is the link back to GRACE. The reproduction supplied the SFT checkpoint, matched training procedure and evidence for choosing a teacher-free control. The new objective adds a deployment constraint. The A100 measurements determine which numerical format the model should learn to use.

**Later · Does learning with pruning active help?** I would compare applying pruning after QAT with applying the same pruning rule during QAT. Evaluating both models with and without pruning reveals whether a gain on compressed inputs costs accuracy on full inputs. Pruned BF16 and pruned PTQ establish what the extra training buys. The separate 5% retention study will inform this choice.

## How to judge the contribution

| Question | Evidence required |
|---|---|
| Is inference faster and smaller? | At least 2% higher complete-request throughput than released BF16 in each arm order, with at least 1 GiB lower peak allocation on the long request. Report the change from the existing 1.27 GiB saving. |
| Is the accuracy loss meaningful? | Agree on overall and per-suite tolerances before scoring. Compare the same questions, report paired uncertainty and flag cutoffs. Keep the ten timing requests separate from accuracy evaluation. |
| Is training justified? | Show how much accuracy the packed QAT model recovers over the best same-format PTQ model, with measured speed, memory and training GPU-hours. A slower format calls for engineering work first. |

**Decision for supervision.** What maximum loss, in percentage points overall and on each priority suite, would be acceptable for a model meeting the runtime goal? This determines when to retain PTQ and when to invest in EXP-026.

[Project progress and evidence](have_done.md) · [EXP-025 technical handoff](../reproduction/GRACE/experiments/native_ptq/exp025_handoff_20261225.md)
