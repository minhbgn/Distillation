# LLMC+ reproduction and joint QAT/token-reduction proposal

Prepared 2026-10-05. **Updated by user request on 2026-10-12: proceed with the completed 576-cap / 4,096-total-token configuration, learn LLMC+, integrate token reduction with QAT W4, then choose further work from the measured results.**

**Reference-model update, 2026-11-24:** use Qwen2.5-VL-7B for the LLMC+ published-reference reproduction before the Qwen3-VL-2B port. This supersedes the earlier LLaVA-1.5-7B target. See the [detailed reproduction plan](../reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md#1-agree-on-the-experiment-we-will-reproduce) for exact paper locations and dependent setup changes. [Source preparation](../reproduction/llmc_token_only/reports/upstream_provenance.md) now uses latest verified upstream `main`, pinned to `86f564ddb1d6548b228c67a10509a4ed7264345c`, with the rebased two-file compatibility patch. The original v1.5.0 audit is preserved as a historical reference; environment setup and numerical evaluation remain pending.

This review covers the four experiment reports, the completed four-suite lmms-eval report, reference-replay diagnosis/follow-up, evaluation deviations, and saved training recipe. It does not rerun inference or independently re-audit every prediction. At the time of the initial review, no implementation, model downloads, repository clones, training, or evaluation were performed. The approved sequence is now recorded in [the active to-do plan](todo_plan.md); approval covers the planning update only.

## New evidence from the larger budget controls

**2026-10-12:** the requested 576-visual-token-ceiling / 4,096-total-token experiment is complete: four 256-update training runs and 28/28 validated local evaluation pairs. Its [completed report](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md) gives QAT W4/W8 means **75.77/77.37** and GRACE **74.56/74.86**, improvements of **2.01/1.83** and **1.95/1.52 pp** versus the old evaluation-only controls. GRACE still trails matched QAT by **1.22/2.51 pp**, particularly on MMStar, while winning on HallusionBench, ScienceQA and SEED. This strengthens the choice of QAT as the main control for the approved study.

The full training subset averages **254.64 visual tokens** (median 260; maximum 576), not a fixed 576. Only one example exceeds 2,048 total tokens; the maximum is 2,209. One training example was replaced and 99 positions changed relative to the old subset; no common conversation text changed. Both training/evaluation image budgets and the training sequence cap changed, so the quality improvement is not isolated evidence for a single mechanism. The older table below is preserved as historical evidence.

**Selected configuration:** keep minimum/maximum image area **4,096 / 589,824 pixels**, maximum merged visual count **576**, total training cap **4,096**, the saved 32,768-example manifest/order, batch **128**, **256** updates and seed **42**. Use the completed **QAT W4** checkpoint as the primary unpruned control and **QAT W8** as the quality reference. Existing GRACE checkpoints remain secondary comparisons; new KD training is conditional, not part of the first required matrix. Keep this configuration fixed through the first LLMC+ integration study; further image-budget expansion is deferred.

QAT took about **1.96 elapsed hours on two A100s**, with **9.55 GiB peak reserved per GPU**. Versus the old budget, QAT time rose **1.2–2.0%**, while reserved memory rose **12.7%** (about 1.1 GiB). GRACE time rose about **5%** and reserved memory about **4.1%**. These are adaptation measurements, not inference speedups. The next steps are toolkit learning/reproduction → inference-only QAT W4 composition → a focused joint-QAT comparison → analysis and a conditional extension or alternative method.

## Evidence from the completed experiments

Means below are descriptive, with equal benchmark weights. Read contrasts within each row: populations, processors, decoding and aggregation differ between protocols. Re-evaluations of the same checkpoints are not independent training replications.

| Experiment / protocol | SFT or BF16 reference | QAT | LoRA-GRACE | GRACE minus QAT | Interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| [Initial pilot](../reproduction/GRACE/experiments/constrained_32k_seed42/experiment_report.md), W4, seven suites | Local SFT 65.82 | 63.99 | 63.39 | -0.59 pp | SFT leads; added distillation does not improve the mean. Vanilla is 63.72. |
| [Larger-input pilot](../reproduction/GRACE/experiments/constrained_32k_b128_p100352_t2048_seed42/experiment_report.md), W4, seven suites | Local SFT 67.74 | 65.89 | 64.96 | -0.93 pp | Higher absolute scores do not resolve GRACE's relative deficit. Vanilla is 65.45. |
| [Released-BF16 initialization](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p100352_t2048_seed42/experiment_report.md), historical seven-suite W4 | Released BF16 76.09 | 74.44 | 73.32 | -1.12 pp | Better initialization produces a much larger gain than the earlier recipe change. |
| Same experiment, W8 | Released BF16 76.09 | 76.15 | 73.92 | -2.23 pp | W8 QAT largely preserves starting quality; the small positive difference from BF16 is not established as a repeatable gain. |
| [Pinned lmms-eval](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p100352_t2048_seed42/lmms_evaluation.md), four-suite W4 | Released BF16 78.94 | 77.86 | 76.84 | -1.02 pp | The mean ordering survives a substantially different evaluator. |
| Same four-suite protocol, W8 | Released BF16 78.94 | 79.35 | 77.78 | -1.58 pp | Same conclusion; deltas use unrounded scores. |
| [Historical 98-cap local native/greedy256](../reproduction/GRACE/experiments/reproduction_eval_only/experiment_report.md), seven-suite W4 | Released BF16 77.40 | 73.77 | 72.61 | -1.16 pp | Historical comparison; MMBench scores audited but completion bookkeeping remains unresolved. |
| Same 98-cap protocol, W8 | Released BF16 77.40 | 75.54 | 73.34 | -2.20 pp | QAT leads GRACE on this mean. |

**What changed across the training rounds.** The first-to-second comparison doubles image area and the training token cap, doubles global batch and halves updates. Even untrained vanilla gains 1.72 pp, so the trained models' improvements cannot be assigned entirely to training. The same 32,768 source examples were selected; only 68 retained conversations differ. The second-to-third W4 comparison keeps the manifest and core recipe fixed while adopting released BF16 initialization: QAT gains 8.54 pp and GRACE 8.35 pp. Initialization explains much of the absolute improvement, but does not reverse the incremental distillation result.

**Task trade-offs remain important.** In the historical 98-cap evaluation, GRACE beats QAT on HallusionBench, ScienceQA and SEED at both widths, and loses on MMBench, AI2D, MMMU and MMStar. MMStar deficits are 8.47 pp at W4 and 12.53 pp at W8; math-category deficits are 19.60 and 23.20 pp. These models return complete bare option letters on MMStar, so unresolved output parsing does not explain those gaps. The four-suite harness also finds negative MMStar effects: -4.31 pp, paired 95% interval [-6.22, -2.39], and -5.67 pp [-7.72, -3.59]. Those intervals concern evaluation samples, not variability from retraining. The new 576-cap results preserve the same task ordering, with MMStar deficits **7.93/13.20 pp** and math deficits **19.20/25.20 pp** at W4/W8. HallusionBench grouped consistency is a recurring measured benefit; it should remain visible rather than being lost in an average.

**The strongest supported claim:** adding GDKD/RCKA distillation to CE-only QAT has not improved overall quality under the tested constrained recipes. Both current methods start from the same released **BF16 SFT checkpoint**. The authors explicitly identify `finetune_qwen3vl_2b_bf16.slurm` as the source of that release in [Training → BF16 SFT baseline](../reproduction/GRACE/README.md#1-bf16-sft-baseline). The experimental pipeline is therefore **SFT → QAT (CE only, no distillation)** versus **SFT → GRACE (CE + GDKD + RCKA with QAT)**. The `GRACE-BF16` checkpoint name identifies the project/release, not a prior distillation objective. This corrects the earlier inference of inherited KD; it does not show that distillation is generally ineffective.

**Historical 98-cap cost correction.** The released-init GRACE runs took approximately 2.39 elapsed process hours on two GPUs, or 4.77–4.78 GPU-hours per run. QAT took approximately 1.93–1.94 hours, or 3.85–3.88 GPU-hours. GRACE used 26.07 GiB peak reserved per GPU versus QAT's 8.47 GiB. These exclude evaluation and the preceding BF16 SFT training. The reports do not establish a matched 25–30 GPU-day full-training baseline, so an end-to-end speedup against that number is currently unsupported - this number is derived from a 10-step average of ~90s per step, across a ~3189 steps run. Weight rounding is simulated/materialized in floating tensors; these accuracy measurements do not demonstrate packed W4/W8 inference savings.

**Protocol recovery is progress, not strict paper reproduction.** The native author-script replay completed 35/35 reference pairs but failed its numerical acceptance gate. BF16 agreed closely with six published columns; MMBench row versus circular aggregation explained part of the remaining mismatch. Vanilla truncation/parsing problems and low-bit MMMU deficits have different causes. The four-suite harness leaves three suites unavailable in that round and must not be spliced into a seven-suite mean. The latest local protocol fixes several interpretation problems, but comparisons to releases still mix native image budgets. Within-width QAT/GRACE comparisons have matching local processor bounds. Preserve the user's previously agreed native-processor policy and all archived results.

## A bounded baseline check before joint training

Proceed with the completed 576-cap configuration. The former historical MMBench-bookkeeping and documentation-cleanup items are removed from the active plan by user decision; their archived limitations remain recorded in the reports. The remaining checks concern integration correctness, not reopening baseline selection. LLMC+ learning and token-only reproduction can proceed independently.

1. On a small fixed development set, compare the native QAT W4 adapter/checkpoint with its merged/baked export. Native `Q(W) + delta` and exported `Q(W + delta)` need not agree. Establish the same computation for the sequential and joint-QAT comparisons; extend this check to GRACE only if a KD comparison is pursued.
2. Verify full-tensor scale/merger updates and optimizer state before interpreting learned compensation during joint QAT. Short profiles found gradients but no sampled scale change; this neither proves all scales were frozen nor confirms successful scale learning. If a correction changes the forward/training function, create matched corrected controls in a new experiment and preserve the completed baseline.
3. **Conditional on returning to KD:** diagnose controller saturation and teacher suitability without an expansive tuning sweep. Beta is capped for about 98% of the latest GRACE updates. Measure per-term gradient norms and cosines on fixed batches; large scalar losses alone do not establish gradient conflict. Do not assume lowering the controller target weakens KD: the implemented update has the opposite direction.

The no-training pruning study can use the completed exported artifacts while native training checks continue. Claims about learned compensation require the verified training/export path; KD diagnostics are not a prerequisite for CE-only QAT integration.

## Proposed sequence

### A. Learn the LLMC+ toolkit and reproduce a defined token-only slice

[LLMC+ v2](https://arxiv.org/html/2508.09981v2) is a benchmark/toolkit, not a single reducer. Its official repository is [ModelTC/LightCompress](https://github.com/ModelTC/LightCompress). Table 5 compares LLM-side methods at the fifth layer. The study already includes PTQ plus token reduction and examines detail-sensitive and multi-turn failures. The proposal below is a deliberately selected subset, not a reproduction of every paper result.

- Clone into `reproduction/LLMC/`, pin a commit compatible with the paper's configurations, and use a separate environment. Record paper version, model revisions, tokenizer/processor, datasets, prompts, scorer, attention backend, generation policy and reduction semantics. Resolve retained versus removed fractions and zero-based versus paper layer numbering before running.
- Learn the configuration and execution path: model loading → processor → token selector and insertion layer → generation/cache → evaluator. Write a short local usage guide with commands for the full-token baseline and one reducer, config fields, output locations and how to verify actual retained counts. This toolkit-learning step must distinguish token reduction from LLMC+'s quantization/calibration options; preserve our existing QAT weights when composing methods.
- First target: **Qwen2.5-VL-7B**, full-token baseline plus FastV and DART at nominal **33.3%, 22.2% and 11.1% retention**, with variable starting visual count N. Reproduce the **bottom Qwen2.5-VL-7B block of Table 5** ([PDF page 5](../2508.09981v2.pdf#page=5), Section 3.3); use **Appendix C, Table 17** ([PDF page 16](../2508.09981v2.pdf#page=16)) for individual benchmark targets and the exact aggregate definition. Seven configurations × seven suites = **49 cells**. Validate baseline plus both 33.3% configurations first (21 cells), then complete the other 28. Do not impose the later Qwen3-VL 576 cap here or average raw MME with percentage accuracies.
- Smoke-test on a fixed small set, then evaluate the seven paper suites: GQA, MMBench EN, MME, POPE, TextVQA, VizWiz and ScienceQA. If only a subset is affordable, name it a partial reproduction and keep full-table cells pending.
- Validate the uncompressed reference first. Predeclare per-suite tolerances after confirming metrics but before observing local scores. Investigate bounded discrepancies; never tune prompts or drop datasets to hit the published mean.
- Add a small detail-sensitive and paired multi-turn diagnostic before choosing a reducer for integration. Extend to full paper-specific task/model settings if claiming those tables reproduced; local Qwen2.5-VL diagnostics do not reproduce the paper's other model/task settings.

**Feasibility estimate:** a nominal 7B BF16 model's weights alone occupy about 14 GB decimal, plus vision, cache, activations and runtime overhead. Batch-one image inference is plausibly feasible on one A100 40GB; two cards can divide independent evaluations once verified. This is an analytical estimate, not a measured fit or a guarantee for all high-resolution/video settings. Two cards do not automatically provide one 80GB allocation. Profile a representative longest input and estimate evaluation time from measured seconds/example. Training-free still has potentially substantial evaluation cost. The available paper-radar estimator is calibrated to diffusion models, so it cannot certify this autoregressive VLM workload.

The [model registry at the initial inspection](https://raw.githubusercontent.com/ModelTC/LightCompress/main/llmc/models/__init__.py) included Qwen2-VL and Qwen2.5-VL, but no explicit Qwen3-VL class. Recheck the pinned version during setup. Qwen3 text-model support does not establish Qwen3-VL compatibility. Treat the latter as a separate port/validation milestone.

### B. Learn and validate LLMC+ composition with the frozen QAT W4 checkpoint

Use the completed [576-cap QAT W4 experiment](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/README.md) as the primary target. Map the chosen LLMC+ reducer onto Qwen3-VL's forward path; verify compatibility rather than assuming toolkit support. Preserve the trained W4 computation and scales; do not silently replace QAT with the toolkit's PTQ/calibration pipeline.

First verify that enabling the integration with retention **1.0** reproduces the unmodified checkpoint's outputs within a declared numerical tolerance. Check spatial merging, original multimodal positions, attention masks, cache handling, text/answer preservation and DeepStack feature injection. Document selector placement, retained-count rounding/minimum, causal behavior and backend requirements before interpreting accuracy changes.

Then screen one selected reducer at retained fractions **1.0, 0.75, 0.50 and 0.25**, with random or uniform spatial selection at matched counts. Use development data to choose the reducer, layer and budget. Keep the native **4,096 / 589,824-pixel processor bounds** and **4,096 training-token cap** fixed; no image-budget expansion is part of this first study. Actual starting visual counts vary (training mean 254.64, maximum 576); measure the evaluation distribution independently. Qwen2.5-VL-7B reproduction results do not establish equal redundancy or quality/resource behavior in Qwen3-VL-2B.

Log actual tokens before/after reduction per image/layer, text/output lengths, selection overhead, vision time, prefill, decode, end-to-end latency and peak memory. Time on a fixed device with warmup, synchronization and repeated samples; distinguish fixed-generation microbenchmarks from natural task latency. Preserve the dense FlashAttention 2 baseline and measure any required backend change: exposing full attention matrices can erase pruning gains.

Confirm selected QAT W4 comparisons on the existing seven-suite protocol plus a detail-sensitive task such as TextVQA or DocVQA, keeping new task scores separate from the established mean. QAT W8 is the quality reference; BF16 and existing GRACE sweeps are secondary analyses if needed, not a mandatory five-model grid. Preserve each reference's native processor and describe unequal-budget comparisons as checkpoint-plus-processor behavior, not a precision-only effect. Record the result even if inference-only composition does not help; use the failure diagnosis to decide whether joint QAT could reasonably compensate.

### C. Integrate token reduction into CE-only QAT W4

The core study now compares **sequential composition with joint QAT**, rather than requiring four QAT/GRACE training arms. Choose one reducer, insertion layer and retention budget on development data. Reuse the completed unpruned QAT W4 checkpoint when the verified implementation/export path is unchanged. Train the joint arm from the **same released BF16 SFT initialization**, matching the saved manifest/order, LoRA scope, optimizer, seed, batch 128 and 256 updates. The image ceiling remains 576 and the total training cap 4,096. Do not add extra adaptation to the existing QAT checkpoint and describe it as an equal-exposure comparison without a matched continuation control.

| Comparison | Pruning during training | Objective | Evaluation | Role |
| --- | --- | --- | --- | --- |
| A: completed QAT W4 | None | CE-only QAT | Full tokens and selected pruning budget | Reused unpruned control and sequential-composition baseline |
| B: joint QAT W4 + reducer | Selected budget | CE-only QAT | Selected budget; full-token diagnostic | Tests adaptation to reduced inputs |

**B versus A at the same inference retention budget** tests the benefit of joint training. Both pruned variants must also be compared with unpruned A for quality and actual resource savings. A useful sequential result remains valuable even if B offers no additional gain. First compare equal data exposure/updates and report measured GPU-hours; an equal-compute study is a separate extension, not implied by equal update counts.

Before a full run, validate finite loss, effective scale/merger updates, memory, checkpoint/export behavior and the retention-1.0 path. Keep every text/answer token, preserve original spatial identity, and make training selection causal without using future ground-truth answers. Multi-turn selection/cache behavior must match deployment. Hard top-k has no ordinary gradient through the chosen indices; QAT can adapt retained features and weights without learning the discrete selection rule. State this limitation explicitly.

**Optional later GRACE comparison:** only if results motivate a specific teacher-compensation hypothesis, add C (unpruned GRACE, reusing the completed control if valid) and D (GRACE with the same reducer), then compare D versus B. The full-resolution teacher must see the same source image/resolution; align answer logits by original supervised-token identity. For retained visual indices I, compare H_S with teacher rows H_T[I]; if merging is used, define a merge matrix M and compare with M H_T. A rectangular student/teacher Gram comparison is not valid CKA. These correspondence checks and controller diagnostics become required only for that extension. Existing GRACE deficits do not justify making new KD runs part of the first required matrix.

### D. Analyze the results against declared quality and resource targets

Answer two questions separately: **does LLMC+ token reduction give QAT W4 a useful quality/resource trade-off, and does joint QAT improve that trade-off over inference-only composition?** Before final evaluation, specify acceptable mean/task-specific quality loss, the target resource (latency, peak memory or both), a minimum useful improvement, development/confirmation splits and a total compute budget. Numerical thresholds are not yet selected; do not infer them from final test outcomes.

Report the full-token control, inference-only pruning, matched-count random/uniform control and joint QAT together. Include per-task scores, the unchanged seven-suite mean, actual retained-count distributions and measured costs. Keep MMStar math/fine-grained categories, HallusionBench grouped metrics and separate OCR/document diagnostics visible. For multi-turn diagnostics, report absolute turn accuracy alongside conditional consistency. Stratify by original visual count, text length and task so an aggregate gain cannot hide failures on small images or detail-heavy inputs.

Use paired, appropriately grouped bootstrap intervals for evaluation uncertainty, grouping repeated questions/rotations and shared images. Training-seed uncertainty requires additional training seeds. Preserve a genuinely held-out confirmation set because existing test results already informed baseline selection. Analyze selection overlap/ranking margins, activation distortion and component timing to test the hypotheses below rather than selecting an explanation only after a favorable score.

Fewer tokens or theoretical FLOPs alone do not establish faster inference. Attribute latency gains from token reduction under the current floating execution separately from packed INT4/INT8 acceleration. The existing simulated low-bit exports do not establish smaller deployed weight storage. Validate packing, supported kernels and export equivalence before claiming combined deployment compression.

### E. Let the evidence determine the next experiment

| Observed result | Next step |
| --- | --- |
| Useful quality/resource improvement; joint QAT improves on sequential composition | Expand analysis of the selected method: paired seeds, held-out/detail/multi-turn confirmation, then a bounded retention/layer sweep and QAT W8 comparison. Study which tasks, token counts and quantization errors explain the gain. |
| Inference-only pruning helps, but joint QAT adds no useful gain | Keep the simpler sequential composition as the successful result. Investigate the missing adaptation benefit with a focused diagnostic before spending more training hours. |
| Quality regresses beyond the declared limits | Inspect lost detail, token selection, causal/cache correctness and quantization sensitivity. Try one targeted change—retention, layer, an alternative pruning/merging rule, or quantization-aware selection—at a time. |
| Tokens/FLOPs fall but measured latency or memory does not improve | Profile selector, vision encoder, attention, MLP and backend overhead. Change implementation or choose a method targeting the measured bottleneck before broadening evaluation. |
| Selected token-reduction methods remain ineffective after bounded checks | Investigate an alternative pruning method or sparse attention on the same 576-cap QAT W4 control; record the negative result and its limits. |

For a sparse-attention branch, distinguish **removing tokens** from **restricting token-to-token connections**. State whether the intervention targets the vision encoder or language model. Preserve causality and compare an actual sparse kernel with the existing dense FlashAttention 2 execution; a dense mask alone is not evidence of acceleration. Evaluate whether keeping more tokens with fewer connections beats pruning at matched measured resources. Our training sequences average only about 479 total tokens, so short-sequence overhead and evaluation-length distributions must be measured before committing to this branch. Sparse attention does not by itself reduce weight storage or necessarily shrink the KV cache.

The aim is stronger combined compression at acceptable quality, not the smallest token count in isolation. Keep the 576 cap fixed for these comparisons. A future larger-image-budget study must be separately motivated by the results and recorded as a new experiment; it is not the automatic response to disappointing pruning results. Stop a branch when bounded diagnostics show no useful resource/quality benefit.

## Mathematical hypotheses to study before and during the work

The following are proposed analyses, not theorems proving that the combined method must improve accuracy.

**H1: pruning changes which weight errors matter.** For fixed retained inputs X_r and weight error E = Q(W) - W, local linear output distortion is

`||E X_r||_F^2 = tr(E X_r X_r^T E^T)`.

Thus a quantizer/adaptation optimized on full-token inputs need not minimize distortion under pruned activations. This identity provides a concrete reason to test B versus A. It conditions on a fixed selection and is local to a linear layer; it does not model all attention renormalization or end-to-end accuracy. Measure activation second moments and layer-output distortion under both input distributions. [GPTQ](https://arxiv.org/abs/2210.17323) is useful background on layer reconstruction and second-order sensitivity.

**H2: compression and selection interact.** Define accuracy a(b,r), where b is precision and r is retained fraction, under the same input protocol. The interaction

`[a(4,r) - a(4,1)] - [a(BF16,r) - a(BF16,1)]`

measures whether pruning's accuracy effect differs with quantization. A quantization-only claim needs the same starting weights and no-training quantization; trained QAT versus BF16 also includes adaptation. Existing QAT versus GRACE sweeps instead estimate method-specific pruning sensitivity. Inspect selection overlap, ranking margins and task losses. For top-k scores perturbed by at most epsilon each, a boundary margin greater than 2 epsilon is sufficient to preserve membership; this does not assert that neural quantization obeys a known epsilon bound. At a selector placed before every quantized component, weight quantization cannot directly change its scores for fixed upstream features; placement matters.

**H3 (conditional KD extension): teacher guidance can compensate for missing context, but can also conflict with CE.** A full-context teacher offers targets unavailable to a pruned student, making output and retained-relation supervision plausible. Test D versus B, gradient cosine similarities, calibration on a training-held-out set, and whether losses correlate with teacher/student disagreement. Teacher confidence is not correctness; benchmark teacher rankings alone do not establish training-token quality. Information bottleneck is a useful design language, not evidence that CE/GDKD/CKA equals an exact mutual-information optimization or that fewer weight bits necessarily gives a known reduction in representation information.

**H4: systems overhead limits the value of pruning.** For text length T, visual count N and retained fraction r, downstream attention and projection/MLP work depend on T+rN, but layers before pruning and the vision tower may still pay the full cost. Teacher computation can also remain unchanged. Predict savings by component, then compare with measurements. The best quality/latency point may differ from the smallest retained-token count.

For every hypothesis, write: assumptions → predicted observable → controlled experiment → result that would falsify it. Start this before implementation; refine it while jobs run instead of choosing an explanation only after observing a favorable curve.

## Related work and learning resources

Recommended sequence and exercises are in [the reading guide](llmc_qat_reading_guide.md). For this revision, prioritize LLMC+ configuration/selector mechanics, FastV/DART and Qwen3-VL mapping, followed by LSQ/export arithmetic and hypotheses H1/H2/H4. Study DKD/CKA correspondence if the optional KD branch is activated; study sparse attention and kernel overhead if the alternative-method branch is selected. The novelty check needs particular attention: [QAPruner](https://arxiv.org/abs/2604.02816) studies quantization-sensitive selection, [QUOTA](https://arxiv.org/abs/2604.17320) studies low-bit token allocation/calibration alignment, and [P4Q](https://arxiv.org/abs/2609.34867), submitted September 28, 2026, couples selection with pruning-aware calibration. These are verified primary-source research claims, not locally reproduced results or established guarantees. Their existence rules out treating generic quantization-plus-pruning as the novelty. Their PTQ/activation-quantized settings also must not be equated with our weight-only LoRA-QAT setup.

A potentially useful research question is: **under a small adaptation budget, when does joint weight-only QAT and visual-token reduction outperform sequential composition on the 576-cap Qwen3-VL workload?** Distillation and sparse attention are conditional extensions of this question. Whether this is sufficiently novel requires the focused related-work comparison, not just implementation of two named methods.

## Approved scope of the to-do update

The user requested this revision on **2026-10-12**. [The active to-do plan](todo_plan.md) remains the authoritative status checklist; historical results and limitations stay archived. The adopted sequence is:

- [x] Select the completed 576-cap / 4,096-total-token configuration, QAT W4 as the primary control and QAT W8 as the quality reference; defer further image expansion.
- [ ] Learn LightCompress in an isolated pinned environment and write a local usage/configuration guide.
- [ ] Reproduce the selected Qwen2.5-VL-7B / FastV / DART token-only slice (Table 5 bottom model block; Appendix C, Table 17 references) with measured quality and inference cost.
- [ ] Validate Qwen3-VL integration at retention 1.0, then test inference-only reduction on the completed QAT W4 checkpoint.
- [ ] Complete the relevant native/export and scale-update checks; specify one reducer/budget, quality/resource targets and compute allocation before joint training.
- [ ] Run the focused sequential-versus-joint CE-QAT W4 comparison, reusing the completed control when valid.
- [ ] Analyze quality, actual resource use and failure modes; expand promising findings or investigate a targeted alternative pruning/sparse-attention method according to Section E.
- [ ] Study the relevant theory during setup and job waits, maintaining a claim/evidence/falsification ledger; add KD work only if the results motivate it.

This request updates the plan; it does not launch LLMC+ installation, implementation or GPU workloads. The larger-budget training/evaluation is already complete. Survey GPU availability before later jobs. Future compute allocation and numerical quality/resource thresholds remain to be specified before execution.
