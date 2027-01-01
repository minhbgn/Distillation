# EXP-031 · Where does lower weight precision start costing video accuracy?

**30 December 2026 · Proposed for review.** Inference only. Review [EXP-029B+C](../integration/exp029b/README.md) first. Its full and r10 results are pending in this checkout. Keep its six passes unchanged. This plan authorizes no implementation, synchronization, data access, GPU work or training.

**Decision.** Test whether packed W4 makes Qwen3-VL-2B faster or lets it fit a meaningful memory limit, then measure how much accuracy it costs. The strongest reason to train with pruning active would be a useful W4 deployment that loses substantially more accuracy under pruning than it does at full context, even after ordinary quantization-aware training (QAT).

## Why test W4 again?

| Evidence | Implication for EXP-031 |
|---|---|
| [Scored EXP-029 r5](../integration/exp029/reports/exp029_r5_scored_850_01/summary.md) · BF16 and W8A8 scored 418/850, trained W8A16 scored 417/850. W8 saved 1.27–1.31 GiB. Natural lengths changed on one and eight questions respectively. | Aggregate speedups were withheld. The one-answer net QAT gap hides 58 losses and 57 gains. Pair the questions and report both directions. |
| [Earlier W4 video study](../reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/REPORT.md) · frozen QAT W4 with resizing, uniform selection and merging. | W4 already has scored evidence. The open question concerns its incremental value under the current adaptive selector and video pipeline. |
| [EXP-024B](../reproduction/GRACE/experiments/awq_speed/review_20261225.md) · seven full-context requests. BF16 took 30.08 s, released W4 took 33.91 s on fused CUDA and 92.82 s on Triton. Fused W4 saved 1.943 GiB. | Prefill accounted for the slowdown. Pruning changes projection sizes. Test fused W4 on the new workload before paying for a large evaluation. The pilot had no scores and never timed our W4 weights on fused CUDA. |

## 1. Isolate the precision comparison

Use one **released BF16 SFT** checkpoint and one post-training quantization (PTQ) rule. Keep activations at 16 bits. Changing from LightCompress W8A8 to trained W4A16 would also change activation precision, calibration and learned weights.

| Frozen deployment | Full context | Adaptive SparseVLM r10 | Purpose |
|---|---|---|---|
| BF16 SFT | B₀ | B₁ | Measure the cost of pruning alone |
| Same SFT → packed PTQ W8A16 | 8₀ | 8₁ | Measure the first drop in precision |
| Same SFT → packed PTQ W4A16 | 4₀ | 4₁ | Measure the extra cost or benefit of INT4 |

- **One pruning setting.** Use r10 because EXP-029B+C pairs it with full context. Apply 0.10 after blocks 2, 6 and 15 with the [frozen selector](../integration/exp029/contract.py). Recompute ranks and merges per model. Report actual retained slots at each stage, token-layers, selection digests and KV bytes. Keep r5 as context. If r10 already fails the resource case at review, reconsider the design before launching. Do not pick a better-looking retention after seeing W4.
- **One weight rule.** For the same 196 decoder projections, use contiguous groups of 128 along the input dimension. Freeze the [GRACE initialization rule](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/qat_modules.py) as PTQ with no updates or evaluation data. In FP32 choose the minimum weight reconstruction MSE over the same 20 scale multipliers from 0.3 to 1.2 times group max-absolute weight divided by the positive code maximum. Use nearest rounding and signed ranges [−128, 127] and [−8, 7]. Pin tie handling, zero groups, scale casting and pack hashes. No per-arm tuning.
- **Actual execution.** Target [optimized packed W8](../reproduction/GRACE/experiments/packed_w8_speed/backend.py) and [fused CUDA W4](../reproduction/GRACE/experiments/awq_speed/worker.py). W8 uses BF16 inputs and FP32 scales. W4 uses FP16 tiles and scales with offset 8 in AWQ layout. Include casts and unpacking. Compare each to its own arithmetic reference. These are deployment differences at fixed source and PTQ rule. Kernel and rounding effects remain inseparable from bit width in the measured results.
- **Reuse boundary.** EXP-029B+C trained W8 and SmoothQuant W8A8 cannot fill the PTQ W8 cells. Use verified results to size this study and identify competitive deployments. Reuse scores only for identical model, input, execution, output and scorer receipts. Time all claimed speed comparisons with fresh controls in the same session.

## 2. Spend in stages

| Stage | Proposed work | Stop or advance |
|---|---|---|
| **031A · Correctness** | Locally test signed codes, pack/unpack, scale precision, clipping, zero groups, expected dispatch, selector budgets, scoring and resume. On approved hardware check all four projection shapes at decode, partial and 512 rows, short and long prompts, no-op parity, positions, DeepStack and physical cache growth. | Require exact packed codes and stored scales, finite outputs, projection relative L2 ≤ 0.02 against each unpacked reference and audited packed calls on all 196 modules. Reject silent dense fallback, unexpected casts, stale gates or input drift. Synthetic arithmetic has no scorable answer. |
| **031B · Timing pilot** | One A100 40 GB. Use the [ten Q2 cases](../integration/exp029/contract.py) including Video-MMMU comprehension 172. Run B₀, 8₀, 4₀, B₁, 8₁, 4₁ then reverse the entire order. Score all 120 natural generations. Keep 24 fixed-32 probes separate. | Report each order separately. There are only ten distinct questions. Check repeated predictions and flag instability. Use this pilot for cost and feasibility only. |
| **031C · Paired development study** | Only after reviewing 031B. Freeze the [850 questions and balanced halves](../integration/exp029b/README.md). Run the six cells once per question, same GPU per question, opposite cell orders across the halves. Total 5,100 natural predictions, 30 scored suite cells. | Inspect both halves and the pooled results. Device, order and question mix vary together. This is a development screen. Confirm any selected setting separately on untouched data before generalizing. |

**Budget proposal.** [Q2 BF16](../integration/exp025v/review_de_20261229.md) took 192.832 s per ten requests. Twelve such passes give a rough 39 minutes of natural windows. Propose a cumulative **two-hour, one-A100 ceiling for 031A+B**, including setup, retries, probes and scoring. Re-estimate after the first passes. For 031C the [historical workload estimate](../integration/exp029b/README.md) gives roughly 40.5 GPU-hours before overhead at previous rates. Reprice by suite and context using 029B+C and 031B before requesting a separate budget. Stop on projected overrun, OOM, failed checks or incomplete evidence. Preserve verified progress.

**Expansion rule.** For W4 at either context, look for ≥1.02× complete throughput over both same-context BF16 and PTQ W8 in each order, or a measured peak below a predeclared deployment limit that the alternatives exceed. Agree on the limit before the pilot. With no real limit, report memory savings separately. If neither case holds, retain the scored pilot and stop. Changed output lengths leave the matched speed question open. Review any inconclusive result before expansion. A stopped pilot leaves the population accuracy threshold unknown.

## 3. Measure speed and accuracy together

- Follow [EXP-029B+C timing and scoring](../integration/exp029b/README.md). Pin source commits and Gitlinks, assets, model and pack identities, data and prompt hashes, scorer revision, software, extension binaries, devices and the resolved B+C2+D receipt. Use batch one, seed 42, 2 fps, adaptive 576 cap, 512-position prefill chunks, BF16 vision, embeddings, attention, KV and head. Keep greedy EOS or 256 IDs. Match input tensors on every question.
- Time media preparation through decoded answer and CUDA drain. Report total wall seconds, requests/hour, continuous model time, first-token latency, prefill, decode, output lengths, peak allocated and reserved GiB, and packed bytes including metadata. Show short and long cases. Compute throughput ratios from equal-count total times. Withhold matched wall speedup on any paired length mismatch. Label differing retained work as a same-policy comparison. Never remove changed answers. Fixed probes on TempCompass 0 and VideoMME 14 explain timing only.
- After the clock stops, checkpoint decoded text, generated IDs, question and run identities, stop reasons and hashes privately. Score these same natural answers using the pinned lmms-eval tasks. Reconcile per-question flags with native aggregates. Retain capped answers, flag cap-sensitive conclusions and report coverage, cutoffs, losses and gains by suite and pooled. Exclude warmups, synthetic checks and forced lengths. Retry failed scoring without inference. Missing scores leave the study incomplete.
- Return reviewed numeric results, verification receipts, failures and GPU-hours only. Plot accuracy against measured requests/hour with separate full and r10 series. Label peak memory and mark length mismatches. Show all measured points, including slower ones. Keep runner changes separate from the frozen EXP-029 protocols.

## 4. Decide where quality breaks

Let `A(b,r)` be percentage accuracy at precision `b` and context `r`. Give every question equal weight. Also show the five suites individually because TempCompass supplies 600 of 850 questions.

| Question | Paired accuracy contrast in percentage points |
|---|---|
| What does quantization cost at fixed retention? | `A(b,r) − A(BF16,r)` for each width. Also report W4 minus W8. |
| How much does pruning cost at each width? | `P(b) = A(b,r10) − A(b,full)` |
| Does INT4 amplify pruning loss? | Primary interaction `P(W4) − P(W8)`. Also show `P(W4) − P(BF16)`. Negative values mean a larger pruning penalty at W4. |
| Is the combined deployment useful? | Compare W4 r10 against full BF16 for total quality loss, and against BF16 r10 and W8 r10 for incremental speed and memory. Report full trained W8 separately under the [project target](publication_sprint_20261221.md) only with matched controls. |

**Proposed tolerance for review.** Use a two-percentage-point loss budget. On 850 questions this permits 17 net losses. Apply it separately to the precision comparison at each retention and to the combined deployment versus full BF16. Never add two budgets to excuse a four-point loss.

For each contrast use the [EXP-029 paired video bootstrap](../integration/exp029/review_20261230.md) with 50,000 draws, seed 42, shared video clusters across arms and original suite weights. Recompute interactions within each draw. Report exploratory 95% intervals. For candidate minus reference, a lower bound ≥ −2 pp supports acceptable loss, an upper bound < −2 pp supports a breach, and overlap is unresolved. For extra pruning sensitivity check whether the interaction interval lies below zero.

Report the **first tested width with a clear breach** in descending order at each retention. If W8 passes and W4 breaches, the transition lies between the tested settings under a monotonic interpretation. If W8 is uncertain or results reverse, report the individual comparisons. Avoid interpolation and claims of an exact threshold.

## 5. W2 and the training decision

**W2A16 is an optional stress test.** The [projection inventory](../reproduction/GRACE/experiments/packed_w8_speed/backend.py) covers 1,409,286,144 weights. Raw codes occupy 1,344 MiB at W8, 672 MiB at W4 and 336 MiB at W2. The extra W4 → W2 saving is 336 MiB before metadata. Vision, KV and activations remain. The GRACE QAT module accepts only 4 and 8 bits. No validated packed W2 path was identified for this workload.

- Reopen W2 if W4 remains within tolerance and a further speed or capacity gain would change the choice. Require a separately reviewed packed A100 backend, decoding and prefill support, a four-level reference, verified dispatch and measured storage. Repeat the same short pilot with fresh controls before adding two W2 cells. If the quantizer changes, label it as a separate deployment. Without a working backend, leave W2 speed unmeasured. No custom kernel project or simulated speedup.
- **PTQ already works.** If the faster or smaller deployment meets the quality floor, retain it. A lower bit count alone gives little reason to retrain.
- **Loss is present at full context.** First check the existing [CE-only QAT W4 checkpoint](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md) at full and r10 on the same validated fused backend. Preserve its learned scales. Compare against same-width PTQ. A gain in both contexts can reflect ordinary adaptation.
- **Loss grows under pruning.** If the useful deployment still misses the floor after sequential QAT plus inference-time pruning, quantify the residual loss and interaction. This is the case for proposing joint training. If BF16 loses as much, investigate pruning sensitivity before claiming a quantization-specific effect.
- **Separate future study.** Compare dense CE-only QAT followed by pruning with CE-only QAT trained with the same pruning active. Match SFT initialization, examples, order, seed, updates, optimizer, bit width, export, inference and actual resource use. Evaluate both full and pruned. Require a pruned gain, check full-context regression and subtract the full-context gain from the pruned gain. A claim unique to quantization needs matched BF16 training controls. EXP-031 alone cannot establish recovery.
