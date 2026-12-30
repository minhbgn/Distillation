# Semester 1 progress log and December follow-up · VLM compression

**4 August – 24 December 2026** · [Experiment journal](../experiments/log.md) · [Reading log](../literature_review/reading_log.md) · [Current priorities](todo_plan.md)

Could a larger vision-language model teach a smaller one to retain its accuracy after quantization? I adapted GRACE to two 40 GB GPUs using low-rank adaptation (LoRA). That let me compare quantization-aware training (QAT) with and without a teacher. The teacher-free model scored higher on average, so I used it to investigate when processing fewer visual tokens makes inference faster.

**Reporting period.** The [initial timeline](1_initialization_plan.md) placed the end of Semester 1 around 12 December. I included the follow-up through 24 December because it resolves experiments still running at that point. For a term-only account, use the dates in each entry. In particular, the final [Static 004 results](#task-034) arrived on 13 December.

**Notation.** W4 and W8 mean four- and eight-bit weights. A16 means 16-bit activations. BF16 is the 16-bit floating-point format used for the reference models. Retention is the share of visual tokens kept. A speedup of 1.5× means the baseline took 1.5 times as long on the same requests.

## Findings for the interim report

| Question | Evidence | What I concluded |
|---|---|---|
| Could I adapt GRACE to the lab hardware? | [Two-GPU training](#task-006) and [larger-input controls](#task-015) | Yes. The 32,768-example LoRA recipe fit two A100s. The smaller training scope and unresolved paper-score gaps limit this to an adapted reproduction. |
| Did teacher supervision help? | [Seven image benchmarks](#task-015) | At the largest tested image budget, adding GRACE to matched QAT lowered the mean by 1.22 percentage points at W4 and 2.51 at W8. Three suites improved at both precisions. |
| When did fewer tokens help? | [W4 spatial reduction](#task-024), [W8 images](#task-041) and [W8 video](#task-043) | Resizing before vision encoding was a strong simple control. Pruning inside the decoder saved more time on long videos than on short images. The measured gains came with accuracy losses. |
| Did smaller weights make inference faster? | [Packed W8 pilot](#task-048) | Reusing quantization scales improved W8 throughput by 26.16% on ten video requests. BF16 still led by 7.97 seconds per ten requests. W8 saved 1.27 GiB of peak allocated memory. |

## Weekly guide

| Period in 2026 | Work and decision | Tasks |
|---|---|---|
| 4–17 Aug | Frame the project, survey KD and compare four candidates | [001–002](#task-001) |
| 18–27 Aug | Choose GRACE and work through the loss terms | [003–004](#task-003) |
| By 13 Sep | Learn LoRA, budget memory and implement matched training | [005–006](#task-005) |
| 13–23 Sep | Compare vanilla and released-SFT starting points across three training recipes | [007–009](#task-007) |
| 25–29 Sep | Cross-check the harness, replay references and audit local scores | [010–012](#task-010) |
| 5–6 Oct | Test memory at two sequence lengths and complete four production runs | [013–015](#task-013) |
| 11–12 Oct | Review 28 evaluations and select QAT for the pruning study | [015–016](#task-015) |
| 17–23 Oct | Build video evaluation, find context limits and diagnose failed jobs | [017–019](#task-017) |
| 25–27 Oct | Validate the shared video harness and reconstruct the workspace | [020](#task-020) |
| 27 Oct–9 Nov | Implement packed W4 inference, resizing, uniform selection and merging | [021](#task-021) |
| 10–16 Nov | Investigate contention and design a timing sample | [022–023](#task-022) |
| 16–25 Nov | Validate timing estimates, complete the W4 matrix and compare research directions | [023–025](#task-023) |
| 24–26 Nov | Pin LLMC, repair FastV cache handling and validate Qwen2.5-VL | [026–028](#task-026) |
| 4–8 Dec | Consolidate the repositories and select frozen W8 for direct integration | [029–030](#task-029) |
| 8–13 Dec | Implement FastV, DART and SparseVLM, validate selectors and complete Static 004 | [031–038](#task-031) |
| 13–17 Dec | Recover and review all six methods, then test 10% retention on images | [039–041](#task-039) |
| 17–20 Dec | Check sampling bias, measure video pruning and try CPU lookahead | [042–044](#task-042) |
| 20–24 Dec | Plan the next study, select a video pipeline and optimize packed W8 | [045–049](#task-045) |

**How to read the record.** TASK numbers organize this retrospective. EXP numbers point to the original [journal](../experiments/log.md), which starts in October. Dates indicate documented work, reviews or completion bounds. Some tasks overlap. Where the records lack a session date, I have kept the wider period. The hypotheses summarize the questions the work addressed. “Next” records the decision at that point. The [closing questions](#supervisor-review) distinguish current priorities from earlier plans.

**Evidence and reproduction.** Run guides identify the historical procedure or a read-only way to inspect it. Commands use the GRACE root unless specified. The dated reports preserve the original settings where launchers have since changed. The historical LLMC workspace is retired. GPU results come from recorded runs, including operator-returned evidence. Local checks of transferred files cannot independently rescore private predictions or verify absent weights and data. This AI-assisted retrospective adds no runs or estimates of personal hours.

## August · Literature review and baseline selection

<a id="task-001"></a>

### TASK-001: Initial literature review and project scope

- **Date** — 4 August guidance, 14 August kickoff.
- **Documents read** — [Initial 45-week plan](1_initialization_plan.md), [KD survey notes on Xu and Shinde](../literature_review/reading_log.md) and the [candidate survey](../literature_review/candidate_papers.md).
- **Information learnt** — Knowledge distillation (KD) can match the teacher’s output probabilities, intermediate features or relationships between examples or tokens. Temperature changes how much information is visible in low-probability answers. The choice of KL divergence direction changes which discrepancies receive the most weight.
- **Implications for the project** — LLMC+ already benchmarked training-free compression. I focused on what training could add. I planned to survey widely, reproduce one method and extend it. The starting target was a 7–8B teacher and a 0.5–2B student from the same model family.

<a id="task-002"></a>

### TASK-002: Evaluate candidate papers against the GPU budget

- **Date** — 15–17 August.
- **Documents read** — [Paper-by-paper reading depth](../literature_review/reading_log.md), [comparison table](todo_plan.md#g-comparison-table) and [hardware feasibility review](../literature_review/hardware_constrained_candidates.md).
- **Work completed** — Evaluated four main candidates against the available four A100 40 GB cards and one V100 32 GB for debugging. Checked the training code, model families, released weights and reported memory problems.

| Candidate | What I learnt | Selection consequence |
|---|---|---|
| DistiLLM-2 | Contrastive distillation and a four-A100 setup looked feasible. VLMs were a secondary application. | Retained as an alternative. |
| LLaVA-MoD | A mixture-of-experts student introduced extra complexity. The issue review reported out-of-memory failures on four GPUs. | Ruled out the 16-GPU recipe. |
| LLaVA-KD | A direct VLM distillation design was attractive, but parts of the training workflow depended on unavailable local paths. | Reproduction risk was too high. |
| GRACE | Combined confidence-weighted KD, visual representation alignment and quantization-aware training (QAT), with scripts and checkpoints. | Took forward for discussion despite the hardware gap. |

- **Further reading** — Skimmed CompoDistill on compositional reasoning, Mini-InternVL on the vision encoder, Align-KD on shallow cross-modal alignment and EPIC on self-distillation for token compression. KDFlow and Vision-OPD suggested alternatives for constrained training.
- **Implications for the project** — A paper’s headline accuracy was only one selection criterion. I also needed an executable training path and a way to isolate which component helped.

<a id="task-003"></a>

### TASK-003: Select GRACE and define the reproduction target

- **Date** — 20 August.
- **Documents read** — [Discussion with the PhD advisor](../meetings/2026-08-20.md) and [GRACE reproduction plan](2_reproduction_plan.md).
- **Effort** — The [phase review](todo_plan.md#timeline) records about 20 hours for the initial survey and selection combined. Later scheduled hours are estimates.
- **Decision** — Selected *Gated Relational Alignment via Confidence-based Distillation for Efficient VLMs*. Its low-bit results and separable loss components gave me a concrete claim to test under a smaller compute budget.
- **Implications for the project** — The meeting proposed Qwen2-VL 7B → 2B. The implemented comparison used the released Qwen3-VL training path with an 8B teacher and a 2B student. The meeting’s eight-H100 reference and the later Qwen3-VL launchers specifying sixteen 80 GB A100s describe different reference setups.

<a id="task-004"></a>

### TASK-004: Work through the mathematics of GRACE

- **Date** — Started 21 August. The [reading log](../literature_review/reading_log.md) records GRACE as a deep read.
- **Documents read** — [Detailed GRACE notes](../literature_review/deep_reads/GRACE/grace.md), [short summary](../literature_review/deep_reads/grace.md) and [method breakdown](2_reproduction_plan.md). DKD, CKA, learned step-size quantization and Information Bottleneck are listed as prerequisite references. Their individual papers have no recorded full read.
- **Information learnt** — The Information Bottleneck view asks what an efficient representation must preserve for the answer. I worked through conditional entropy, Fano’s inequality and the distinction between predicting the target and learning the relative plausibility of incorrect alternatives. Renormalizing the non-target distribution lets the student learn those relationships even when the teacher strongly favors one answer.
- **Implications for the project** — I could separate supervision from quantization. A teacher-free QAT control would expose what GRACE’s extra losses contributed at the same weight precision.

| Component | Mechanism I needed to explain | Observable check |
|---|---|---|
| GDKD | Separate target versus remaining probability mass from the distribution within the remaining answers. Downweight uncertain teacher predictions using entropy. | Inspect the gated loss and its gradient. |
| RCKA | Compare pairwise visual-token relationships using centered kernel alignment. Teacher and student can have different hidden widths. | Check token correspondence and whether the loss becomes active after warmup. |
| Adaptive controller | Use a moving average of distillation loss to adjust its multiplier β within bounds. | Count how often β reaches a bound. |
| Group-wise QAT | Simulate rounding and clipping during training. Learn scales for selected weight groups and approximate gradients through rounding. | Compare the training computation with the merged export and the packed inference implementation. |

## September · Making the reproduction fit and testing it fairly

<a id="task-005"></a>

### TASK-005: Learn LoRA and locate the memory costs

- **Date** — Documented by 13 September. The notes do not date the first LoRA study session.
- **Documents read** — [LoRA memory notes](../reproduction/GRACE/qwen-vl-finetune/scripts/README_lora_memory_safe.md), [constrained recipe](../reproduction/GRACE/qwen-vl-finetune/scripts/README_constrained.md) and [trainer walkthrough](../reproduction/GRACE/experiments/constrained_32k_seed42/experiment_report.md).
- **Information learnt** — Low-rank adaptation (LoRA) freezes a large weight matrix W and learns a small update ΔW = (α/r)BA. For a 2,048 × 2,048 projection, rank 32 uses 131,072 adapter parameters versus 4,194,304 weights for a full update. This illustrative 32-fold difference applies to that projection’s trainable parameters. The base weights, activations and teacher still occupy memory.
- **Work implemented** — Targeted query, key, value and output projections with rank 32, α = 64 and dropout 0.05. Kept the vision encoder, base language weights, embeddings and output head frozen. Trained the BF16 visual merger too. The QAT arms also enabled scales in adapted layers.
- **Implications for the project** — The [saved inventory](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p100352_t2048_seed42/experiment_report.md) contains 12.85M adapter, 25.17M merger and 2.75M scale parameters, about 40.77M eligible in total. The merger accounts for 61.7%. Calling this “LoRA only” would hide most of the trainable parameters.

<a id="task-006"></a>

### TASK-006: Implement a matched training workflow on two A100s

- **Date** — 13 September.
- **Documents read** — [Implementation checklist](todo_plan.md#2026-09-13-matched-constrained-comparison), [launcher and data checks](../reproduction/GRACE/qwen-vl-finetune/scripts/README_constrained.md) and [memory controls](../reproduction/GRACE/qwen-vl-finetune/scripts/README_lora_memory_safe.md).
- **Code map** — The [trainer](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/train_qwen_grace.py) combines the objectives, [GRACE modules](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/grace_modules.py) implement teacher guidance and the [quantization modules](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/qat_modules.py) handle rounding and export.
- **Work implemented** — Shared one trainer and a fixed ShareGPT4V mix665k single-image subset across supervised fine-tuning (SFT), CE-only QAT and GRACE. CE means answer cross-entropy. Only GRACE loads the frozen 8B teacher. Fixed tokenizer length and pixel-bound propagation, checked image decoding and labels, and added profiling, checkpoint, pause and merged-export support.
- **Information learnt** — Micro-batch one limits activation memory. With two GPUs and 32 accumulation steps, 64 examples contribute to an update. ZeRO-2 partitions gradients and optimizer states. Gradient checkpointing recomputes activations, including chunks of the distillation loss. BF16, FlashAttention 2 and disabling the training key/value (KV) cache further constrain memory.
- **Validation** — 12 constrained tests and seven existing distillation/resume tests passed. Prepared and reloaded eight real examples on CPU. The 34 GiB reserved-memory and five-hour pause thresholds apply at update boundaries. A sudden allocation can still fail.
- **Implications for the project** — Keep data, trainable components and optimization comparable. Separate CPU preparation, short GPU profiles and complete training. A checkpoint written successfully does not demonstrate a distributed restart.

<a id="task-007"></a>

### TASK-007: Establish the first two-GPU SFT, QAT and GRACE comparison

- **Date** — September, after the 13 September setup and before the 23 September report. Exact run dates are absent from the [first report](../reproduction/GRACE/experiments/constrained_32k_seed42/experiment_report.md).
- **Config** — Vanilla Qwen3-VL-2B-Instruct, BF16 SFT or 4-bit weights in groups of 128 (W4G128) for QAT and GRACE. Maximum 50,176 pixels, about 49 merged visual tokens, and 1,024 total training tokens.
- **Hypothesis** — Teacher guidance could recover accuracy lost to weight rounding at a fixed adaptation budget.
- **Setup** — Two A100 40 GB GPUs, 32,768 source-stratified examples, one pass, subset seed 2026, training seed 42, effective batch 64 and 512 updates. Evaluated the three exports and vanilla reference on seven suites.
- **How to run** — Follow the [three constrained launchers](../reproduction/GRACE/qwen-vl-finetune/scripts/README_constrained.md) through dry run, subset preparation, profiles, training and evaluation. Use the original short-generation scoring policy for this comparison.
- **Result** — SFT, QAT and GRACE averaged 65.82%, 63.99% and 63.39%. They took 1.45, 1.90 and 2.37 elapsed hours with peak reserved memory of 6.59, 6.64 and 24.13 GiB per GPU.
- **Analysis** — All three fit. GRACE trailed QAT by 0.59 percentage points (pp) and used substantially more memory. The teacher-guided run was the most expensive arm. The exported rounded weights still ran in BF16 tensors.
- **Next** — Test whether the very small visual budget was hiding a benefit.

<a id="task-008"></a>

### TASK-008: Increase image size, sequence length and effective batch

- **Date** — September, second pilot completed by 23 September.
- **Config** — Same vanilla initialization and methods. Increased the caps to 100,352 pixels, about 98 visual tokens, and 2,048 total tokens. Accumulation 64, batch 128, 256 updates, RCKA warmup 25 updates.
- **Hypothesis** — More image detail and longer retained conversations might improve the visual alignment signal.
- **Setup** — Rebuilt the subset with the same quotas and seeds. Used the two-A100 recipe and evaluated each method under the new image bounds.
- **How to run** — Inspect the [larger-input preset](../reproduction/GRACE/experiments/constrained_32k_b128_p100352_t2048_seed42/README.md) with `bash qwen-vl-finetune/scripts/run_constrained_b128_p100352_t2048.sh all --dry-run`, then follow its matched procedure.
- **Result** — [SFT, QAT and GRACE means](../reproduction/GRACE/experiments/constrained_32k_b128_p100352_t2048_seed42/experiment_report.md) rose to 67.74%, 65.89% and 64.96%. GRACE improved on all seven suites but trailed QAT by 0.93 pp.
- **Analysis** — Even the untrained reference improved by 1.72 pp. Input quality, eligible examples, batch size and update count changed together. The controller logged β at its ceiling on 506/512 updates in the first pilot and 249/256 here. That observation motivates an ablation, but cannot explain the accuracy gap by itself.
- **Next** — Keep the 98-token recipe fixed and test a stronger initialization.

<a id="task-009"></a>

### TASK-009: Compare W4 and W8 from the authors’ released SFT checkpoint

- **Date** — Planned 20 September, implemented 21 September and reported 23 September. Checkpoint provenance corrected 5 October.
- **Config** — Released `Qwen3-VL-2B-GRACE-BF16` → CE-only LoRA-QAT or LoRA-GRACE at W4G128 and W8G128.
- **Hypothesis** — Starting from an already fine-tuned student might make short, low-rank adaptation more competitive.
- **Setup** — Reused identical example identities, order, conversations and token hashes from the second pilot. Four independent 256-update runs on two A100s. Evaluated ten checkpoints across seven suites.
- **How to run** — Use the [four-arm training and local evaluation guide](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p100352_t2048_seed42/README.md) with its original processor bounds and scoring.
- **Result** — [70/70 evaluations](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p100352_t2048_seed42/experiment_report.md) gave QAT 74.44% and 76.15%, versus GRACE 73.32% and 73.92% at W4 and W8. GRACE took about 2.39 hours and 26.07 GiB peak reserved per GPU per run.
- **Analysis** — The [authors’ launcher](../reproduction/GRACE/README.md#1-bf16-sft-baseline) identifies ordinary BF16 SFT as the source. It differs from my local SFT checkpoint. Both branches inherited SFT, with KD added only in GRACE. These timings exclude prior SFT. The original evaluation used short answers and per-row MMBench scores.
- **Next** — Check how the apparent advantage depends on the evaluation harness.

<a id="task-010"></a>

### TASK-010: Cross-check four benchmarks with lmms-eval

- **Date** — 25 September.
- **Config** — Ten checkpoints, pinned lmms-eval, batch one, SDPA attention, 200,704–1,605,632 image pixels.
- **Hypothesis** — The QAT lead might depend on the local prompts or answer extraction.
- **Setup** — ScienceQA-image, AI2D, SEED-Bench image and MMStar. Audited document identities, denominators, checkpoint files and category weighting.
- **How to run** — Use the [harness procedure](../reproduction/GRACE/evaluation/docs/README_lmms_constrained.md) and [four-suite audit](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p100352_t2048_seed42/lmms_evaluation.md). Keep the four-suite mean separate.
- **Result** — All 40 pairs verified. QAT W4/W8 scored 77.86/79.35%, GRACE 76.84/77.78%. The 8B teacher reached 80.45%.
- **Analysis** — The ordering persisted. This round used only image questions for ScienceQA and omitted HallusionBench, MMBench and MMMU.
- **Next** — Recover the authors’ scripts and check the published references directly.

<a id="task-011"></a>

### TASK-011: Diagnose disagreement with the GRACE paper

- **Date** — 25–26 September.
- **Config** — Five reference checkpoints × seven upstream recipes at GRACE base `b73fa9b`, with native processors and generation limits.
- **Hypothesis** — Replaying the released scripts could distinguish evaluation differences from training differences.
- **Setup** — Compared the README, launchers and [evaluator changes](../reproduction/GRACE/evaluation/docs/differences_from_org.md). Isolated the standard harness fixes for MMMU loading, open prompts and scoring from the unmodified replay.
- **How to run** — Follow the [replay guide](../reproduction/GRACE/evaluation/docs/README_paper_protocol.md) and [saved-answer diagnosis](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p100352_t2048_seed42/re_evaluation/diagnosis/diagnosis_report.md). A fresh exact replay requires the original upstream archive, recorded as absent in the [GRACE index](../reproduction/GRACE/experiments/README.md).
- **Result** — All 35 pairs completed. Released BF16 was within 0.70 pp on six of seven columns. MMBench and other reference discrepancies left the paper-agreement check unresolved.
- **Analysis** — Native pixel budgets, answer formats and scoring vary by task. Greedy generation alone could not explain the pattern. I retained the discrepant suites and limited the claim to a controlled local reproduction.
- **Next** — Freeze a development protocol and report each suite separately.

<a id="task-012"></a>

### TASK-012: Establish the local seven-suite evaluation and audit the scores

- **Date** — 26–27 September UTC runs, 29 September report.
- **Config** — `local_native_greedy256_v1`, native processors, greedy generation capped at 256 tokens, nine checkpoints.
- **Hypothesis** — A common decoding and scoring policy should give a more interpretable comparison of the trained checkpoints.
- **Setup** — HallusionBench, MMBench, ScienceQA, AI2D, MMMU, SEED-Bench image and MMStar. Circular MMBench requires every rotation of a base question to be correct. The mean weights the seven suite percentages equally.
- **How to run** — See the [local protocol](../reproduction/GRACE/evaluation/docs/README_local_development.md) and [saved-score audit](../reproduction/GRACE/experiments/reproduction_eval_only/experiment_report.md).
- **Result** — 63 result files, 264,780 prediction rows. QAT W4/W8 averaged 73.77/75.54%, GRACE 72.61/73.34%. All nine MMBench scores passed the CPU audit after normalizing JSON histogram keys in memory. Their original completion markers remain missing.
- **Analysis** — GRACE trailed matched QAT by 1.16/2.20 pp. MMStar was especially weak. These are the 98-token controls for October. Mixing in the earlier per-row means would change the comparison.
- **Next** — Raise the visual ceiling to study whether more detail helps and create room for meaningful token reduction.

## October · Larger training inputs and the move to video

<a id="task-013"></a>

### TASK-013: Stress-test a 576-token image ceiling (EXP-001)

- **Date** — 5 October.
- **Config** — Released BF16 SFT, 589,824 maximum pixels, 576 merged visual tokens, 2,048 total tokens. QAT and GRACE at W4 and W8.
- **Hypothesis** — The two-GPU recipe could accommodate a much larger image without dropping the teacher.
- **Setup** — Forced a 768 × 768 image and synthetic long answer. Three updates per arm, accumulation one, RCKA warmup one. Exercised checkpoint and export.
- **How to run** — Use the [2,048-token diagnostic settings](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t2048_seed42/memory_report.md) with that experiment’s `profile_memory.sh`.
- **Result** — All four bounded checks passed. The archived table lacks per-arm peak values.
- **Analysis** — The forced example tested memory feasibility. Its artificial answer carries no accuracy evidence.
- **Next** — Check 4,096 total tokens before fixing the production recipe.

<a id="task-014"></a>

### TASK-014: Validate the longer training sequence and reusable checks (EXP-002)

- **Date** — 5 October.
- **Config** — Same four arms, 576 visual and 4,096 total tokens, including 3,506 supervised tokens.
- **Hypothesis** — Even the longest diagnostic example would fit below the 34 GiB reserved-memory threshold.
- **Setup** — Two A100s, BF16, ZeRO-2, three updates, accumulation two and RCKA warmup one. Added reuse checks for model, data, code, configuration and output integrity.
- **How to run** — See the [4,096-token launcher](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/README.md) and its `run_memory_checks.sh`. The [dated EXP-002 entry](../experiments/log.md#exp-002-4096-token-memory-preflight-and-reusable-runner) preserves the peaks. The current memory-report copy describes the earlier 2,048-token input.
- **Result** — All four checks passed. Peak reserved memory per GPU was 13.08 GiB for QAT and 31.89 GiB for GRACE at both precisions.
- **Analysis** — A stress test gives an upper-end observation for one shape. Production has different example lengths, accumulation and warmup.
- **Next** — Prepare the real subset and train with accumulation 64 and warmup 25.

<a id="task-015"></a>

### TASK-015: Complete the 576-token QAT versus GRACE comparison (EXP-003)

- **Date** — Training 5–6 October, evaluation 11–12 October, review 12 October.
- **Config** — Released BF16 SFT, 4,096–589,824 pixels, 4,096 total-token limit, 32,768 examples, batch 128, 256 updates, seed 42.
- **Hypothesis** — With more visual information available, GRACE might close the gap to teacher-free QAT.
- **Setup** — Four matched runs on two A100 40 GB cards. Evaluated 28 model–suite pairs with the native greedy-256 protocol. Audited 91 pairs including the 63 historical references. Corrected MMBench histogram-key validation for new runs.
- **How to run** — [Training guide](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/README.md) and `bash evaluate.sh plan --workflow controls-images`. The [completed report](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md) contains per-suite comparisons and training costs.
- **Result** — All 28 pairs completed. The four adaptation launches used 17.87 GPU-hours. The following means give each image suite equal weight.

| Precision | QAT mean | GRACE mean | GRACE minus QAT | QAT time / peak reserved per GPU | GRACE time / peak reserved per GPU |
|---|---:|---:|---:|---:|---:|
| W4 | 75.77% | 74.56% | −1.22 pp | ≈1.96 h / 9.55 GiB | ≈2.50 h / 27.13 GiB |
| W8 | 77.37% | 74.86% | −2.51 pp | ≈1.96 h / 9.55 GiB | ≈2.50 h / 27.13 GiB |

- **Analysis** — Deltas use unrounded scores. The larger recipe improved 27/28 comparisons against the older controls. GRACE beat QAT on HallusionBench, ScienceQA and SEED, but lost 7.93 pp at W4 and 13.20 pp at W8 on MMStar. Even excluding MMStar, it trailed by 0.10/0.73 pp. The controller was at its upper bound for 253/256 W4 and 252/256 W8 updates. This limits how much the distillation weight varied, but the effect on accuracy is unresolved.
- **Input audit** — Mean visual count was 254.64 and maximum total length was 2,209. Only one example exceeded 2,048 tokens. One training example changed and 99 positions differed. These changes and the altered evaluation resolution limit causal attribution.
- **Next** — Keep the completed QAT models. Use W4 for the initial retention study and W8 as the quality reference. Preserve the negative KD finding as a single-seed result.

<a id="task-016"></a>

### TASK-016: Turn the training result into a compression study

- **Date** — 5–12 October.
- **Documents read** — [LLMC+/QAT proposal](3_llmc_grace_proposal.md), [reading guide](llmc_qat_reading_guide.md) and [training arithmetic audit](../reproduction/GRACE/experiments/constrained_32k_seed42/experiment_report.md).
- **Information learnt** — The native LoRA-QAT computation uses Q(W) + ΔW. Merging first and then rounding gives Q(W + ΔW). Rounding can erase small changes. The short profile showed a changed sampled LoRA-B tensor, while sampled scale and merger changes remained unresolved.
- **Implications for the project** — First freeze a checkpoint and change inference alone. If training with pruning is later tested, compare against the same training budget without pruning, check actual updates, and measure differences before and after export. Further KD runs and larger image caps became conditional.

<a id="task-017"></a>

### TASK-017: Build an offline video evaluator and count tokens (EXP-004)

- **Date** — 17 October.
- **Config** — Ten checkpoints, 2 frames/s at source resolution, no frame cap or tokenizer truncation. Native 262,144-token context with 4,096 output positions reserved.
- **Hypothesis** — The image-trained models could process longer video prompts if the inputs fit their native context.
- **Setup** — CPU input audit, then one TempCompass question per model on an A100. Added a long-input check for GRACE W4. Organized [evaluation utilities](../reproduction/GRACE/evaluation/docs/README.md) by function and preserved the old source checksums.
- **How to run** — See the [original smoke protocol](../experiments/log.md#exp-004-offline-video-evaluation-and-token-accounting) and [historical video report](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report_video.md). Later defaults differ.
- **Result** — All ten smoke runs had identical input hashes. GRACE W4 generated to end-of-sequence on 10,997 input tokens. All 1,580 TempCompass inputs fit, whereas 261/300 exceeded context on each Video-MMMU split. Six focused tests and 50 layout regression tests passed.
- **Analysis** — A training limit of 4,096 did not impose the same inference limit. Duration and spatial resolution jointly determined video workload.
- **Next** — Complete the missing VideoMME inventory and find a common feasible resolution.

<a id="task-018"></a>

### TASK-018: Audit all VideoMME inputs and choose a common resolution (EXP-005)

- **Date** — 17 October.
- **Config** — Same ten checkpoints and sampling policy. Compare source resolution with a 256-pixel longest side.
- **Hypothesis** — Reducing spatial resolution could preserve full clip duration within the context limit.
- **Setup** — Resolved the 253 missing videos. Checked metadata and first frames for 900 videos and reconstructed token counts for 2,700 questions on CPU.
- **How to run** — Reconstruct the [EXP-005 input audit](../experiments/log.md#exp-005-completed-video-mme-inventory-and-cpu-input-audit) with the archived resolution and output allowance. Keep projected counts separate from observed GPU usage.
- **Result** — Zero probe errors. At source resolution, 1,623 questions overflowed, including 723 medium and all 900 long questions. At 256 pixels, all 5,180 questions across five video suites were projected to fit.
- **Analysis** — Context feasibility says little about the GPU memory needed during prefill, when the model processes the prompt.
- **Next** — Use 2 fps and 256 pixels across the initial video matrix.

<a id="task-019"></a>

### TASK-019: Investigate incomplete video runs and improve recovery

- **Date** — 19–23 October.
- **Config** — Ten checkpoints × five video suites at 256 pixels. The low-bit research exports were loaded in BF16.
- **Hypothesis** — Startup failures and failures on very long prompts might have different causes.
- **Setup** — Inspected 50 worker logs, tested the four local low-bit checkpoints in isolation, and added per-question saves, validated resume, worker exit records and a bounded retry.
- **How to run** — Compare the [completed populations](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report_video.md), [startup diagnosis](../reproduction/GRACE/reports/sources/released_bf16_init_32k_b128_p589824_t4096_seed42/reports/video_startup_investigation_20261023.md) and [recovery design](../reproduction/GRACE/reports/sources/released_bf16_init_32k_b128_p589824_t4096_seed42/reports/video_runtime_fix_20261023.md).
- **Result** — Only 5/50 pairs completed in this matrix. TempCompass scores were 71.58% for the teacher, 65.06% for local SFT and 64.43% for vanilla 2B. Vanilla 2B also completed two Video-MMMU splits. Fifteen retry jobs received SIGKILL. All four low-bit models worked in isolation. A separate QAT W4 failure exhausted CUDA memory during prefill.
- **Analysis** — The source of SIGKILL remained unknown. No completed local QAT–GRACE video contrast was available. Retaining partial progress helped diagnose failures without treating prefixes as benchmark scores.
- **Next** — Separate harness validation from long-context memory engineering.

<a id="task-020"></a>

### TASK-020: Consolidate the video harness and recover the research workspace

- **Date** — 25–27 October.
- **Documents read** — [Video protocol](../reproduction/GRACE/evaluation/docs/README_video_evaluation.md), [26 October validation](../reproduction/GRACE/reports/sources/released_bf16_init_32k_b128_p589824_t4096_seed42/reports/lmms_video_720p_validation_20261026/validation.md) and [27 October recovery record](../reproduction/GRACE/RECOVERY_STATUS.md).
- **Work implemented** — Added video support to the shared lmms-eval controller. Defined 720p as aspect-preserving bounds of 720 on the short edge and 1,280 on the long edge, rounded to the patch grid. Checked all five suite integrations with real annotations and supplied gold answers. VideoMME used short and medium only.
- **Recovery** — After loss of the GRACE working tree, reconstructed available source, launchers, reports and the pinned harness. At recovery, 220 Python files parsed, 11 harness tests passed and 7/8 token-reduction tests passed. Missing processor files blocked the eighth.
- **Implications for the project** — The 720p checks validated plumbing. The recovery was partial. I kept reconstructed evidence, historical scores and later verified inference results distinguishable.

## November · Packed W4, visual redundancy and LLMC+

<a id="task-021"></a>

### TASK-021: Implement three simple visual reductions with packed INT4

- **Date** — Implementation present by 27 October, first results 5 November, recovery reviewed 9 November.
- **Config** — Frozen 576-cap CE-only LoRA-QAT W4. Packed W4A16 means 4-bit weights with 16-bit activations. Triton ran 196 decoder projections in groups of 128. Batch one, seed 42, greedy generation capped at 256.
- **Hypothesis** — Reducing visual redundancy could lower inference cost without retraining.
- **Setup** — One full-input control and three methods at 50%, 25% and 10% nominal retention. Resolution shrinks the grid before the vision encoder. Uniform selection takes a representative per contiguous bin. Merge averages features within each bin. The latter two still pay for full vision encoding.
- **How to run** — Inspect `bash evaluate.sh plan` and the [method definitions](../reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/reports/history/documents/experiment_report_20261116.md). The [November snapshots](../reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/reports/history/documents/experiment_report.md) preserve failed attempts.
- **Result** — On 5 November all 70 image cells and 5/50 video cells had completed. The rest had 35 CUDA memory failures and ten missing task configurations. After repairing task mapping and video execution, 87/120 cells were complete by 9 November.
- **Analysis** — Full-duration video needed streamed vision, prefill in 512-position chunks and an adaptive spatial budget within 131,072 positions. A nominal retention fraction is relative to that already resized baseline.
- **Next** — Finish the remaining videos and check whether shared GPUs distort timings.

<a id="task-022"></a>

### TASK-022: Measure video throughput under different scheduling conditions

- **Date** — 10–16 November.
- **Config** — VideoMME uniform and merge jobs, up to three workers per GPU and then one worker per GPU.
- **Hypothesis** — Slow progress might reflect resource contention, longer clips or work outside the model timer.
- **Setup** — Audited fresh answers separately from resumed answers, compared workload by clip duration and observed two workers for ten minutes.
- **How to run** — Follow the [runtime analysis](../reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/reports/history/documents/reports/runtime_analysis_20261111.md) and [single-worker measurement](../reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/reports/history/documents/reports/single_process_throughput_20261111.md).
- **Result** — Uniform 50% and 10% completed five and seven new medium-video answers in 600 seconds. Mean time outside the model clock was about 28 and 41 seconds per complete cycle. By 16 November, Video-MMMU comprehension and adaptation were still incomplete.
- **Analysis** — Contention compounded the cost of encoding the original frames. Extrapolating from short clips or summing model timers would misstate the remaining wall time.
- **Next** — Measure all ten configurations serially on the same representative requests.

<a id="task-023"></a>

### TASK-023: Test a 50-question VideoMME timing estimator (EXP-006)

- **Date** — Designed 16 November, revised 23 November, reported 25 November.
- **Config** — One exclusive A100, seed 42, 25 short and 25 medium questions from distinct videos. Five per visual-token quintile within each duration. Expansion weight 36.
- **Hypothesis** — Stratifying by duration and workload could estimate steady-state runtime for 1,800 questions.
- **Setup** — Excluded warmup and answer replay. Used 4,000 paired bootstrap draws. Rejected the first contaminated attempt and checked projections against full runs.
- **How to run** — See the [sampling guide](../reproduction/GRACE/evaluation/docs/README_videomme_timing_subset.md) and [timing workflow](../reproduction/GRACE/experiments/README.md) under `--workflow timing`.
- **Result** — Ten configurations × 50 measured requests. At 25% nominal retention, projected model hours were 15.82 for resizing, 14.81 for uniform and 15.38 for merge. Resizing projections at 25% and 10% exceeded the full reruns by 15.06% and 16.70%.
- **Analysis** — The same IDs estimated totals within 1% inside the matched full reruns. Most cross-run drift came from vision and embedding. Bootstrap intervals describe sampling variation within an execution.
- **Next** — Retain full-population accuracy and label sampled runtime estimates explicitly.

<a id="task-024"></a>

### TASK-024: Complete the twelve-suite W4 study and repair mismatched comparisons

- **Date** — Matched VideoMME reruns 23–24 November, consolidated 25 November.
- **Config** — Ten settings on each of seven image and five video suites. Full-duration video at 2 fps. VideoMME excludes long clips, subtitles and audio.
- **Hypothesis** — At similar token budgets, the point where information is removed changes the quality–cost trade-off.
- **Setup** — Replaced two unmatched VideoMME rows in the comparison with reruns using the same adaptive starting policy. Preserved the earlier results. Audited score coverage and recorded packed execution.
- **How to run** — [Twelve-suite procedure](../reproduction/GRACE/experiments/README.md) and [final report](../reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/REPORT.md). Use `bash evaluate.sh plan` for the dispatch list and the documented comparison step for fresh outputs.
- **Result** — 120/120 cells and 337,000 scored requests. Merge led five of seven image suites at 50%. Resizing led all seven at 25% and 10%. The full VideoMME results below cover 1,800 questions.

| VideoMME setting | Actual visual retention | Accuracy | Recorded model hours |
|---|---:|---:|---:|
| Frozen W4 control | 100% | 61.500% | 45.240 |
| Resize to nominal 50% | 45.660% | 61.222% | 21.971 |
| Resize to nominal 25% | 23.646% | 61.056% | 13.748 |
| Resize to nominal 10% | 8.232% | 56.833% | 7.772 |

- **Analysis** — Resizing to nominal 25% cost eight net correct answers. Uniform and merge at 25% scored 57.444% and 56.722%. Model hours exclude input preparation and vary between runs. Three Video-MMMU resize-at-10% cells used the original policy, so their deltas and speedups were withheld. The BF16 matrix remained incomplete.
- **Next** — Treat resizing as a serious control for content-aware pruning. Keep the packed W4 image mean of about 75.61% distinct from October’s BF16-loaded W4 mean of 75.77%.

<a id="task-025"></a>

### TASK-025: Compare research directions and define a testable objective

- **Date** — 23–26 November.
- **Documents reviewed** — [Adaptive compression masterplan](4_adaptive_compression_masterplan.md), [decision report](VLM_Compression_Research_Decision_Report.md), [research context](research_tool_context.md) and [revised workflow](5_research_workflows_and_next_tasks.md).
- **Information learnt** — Two problems were plausible. Limited adaptation capacity might explain weak KD results. Alternatively, quantization and pruning might remove complementary information. The existing runs cannot isolate either interaction.
- **Implications for the project** — The 26 November plan retained token reduction as the main study. A BF16/QAT × CE/KD comparison remained a diagnostic proposal. A future adaptive policy would need to outperform a fixed setting at comparable measured cost on unseen inputs.

<a id="task-026"></a>

### TASK-026: Pin LightCompress and define the LLMC+ reference study

- **Date** — 24 November.
- **Documents reviewed** — [November reference plan and later handoff](../reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md) and [updated proposal](3_llmc_grace_proposal.md).
- **Work implemented** — Examined v1.5.0 at `04eeca1`, preserved its 15-file audit and moved to upstream `86f564d`. Replayed evaluator and processor fixes, refreshed 372 source hashes and checked the CPU interface. Chose Qwen2.5-VL-7B as a reference distinct from the Qwen3-VL-2B research model.
- **Implications for the project** — The proposed 49 cells covered a full-token baseline plus FastV and DART at three retentions over seven suites. Source compatibility was the first step. Exact paper checkpoint, pixel policy and scorer agreement remained open.

<a id="task-027"></a>

### TASK-027: Repair FastV cache behavior in isolated LLMC (EXP-007)

- **Date** — 26 November.
- **Config** — Python 3.11.13, PyTorch 2.6.0+cu124, Transformers 4.51.3, qwen-vl-utils 0.0.11, lmms-eval v0.3.5 at `f7a6d6b`.
- **Hypothesis** — A reducer should support cached multi-token generation and exactly recover the baseline when pruning is disabled.
- **Setup** — Resolved PyArrow/Decord compatibility and excluded unused qtorch after an import abort. Tested tiny Qwen2.5-VL in eager and SDPA modes with baseline, FastV bypass, FastV and DART.
- **How to run** — [Historical environment checks](../experiments/log.md#exp-007-llmc-isolated-environment-and-real-cache-compatibility) used `check_environment.py` with CPU and CUDA variants. See the [handoff](../reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md) for the preserved patches and retired paths.
- **Result** — Fixed a 44-versus-22 cache/mask length mismatch by disabling writes in FastV’s extra attention probe. Eight CPU and eight A100 BF16 cases passed. Bypass logits matched exactly. The GRACE environment stayed unchanged.
- **Analysis** — A scoring probe can corrupt subsequent generation by writing the same keys twice. DART also retained 9/16 tokens at nominal 50%, making actual counts essential.
- **Next** — Exercise a pretrained model through the real evaluator.

<a id="task-028"></a>

### TASK-028: Validate Qwen2.5-VL-7B preprocessing and generation (EXP-008)

- **Date** — 26 November.
- **Config** — Qwen2.5-VL-7B-Instruct revision `cc594898`, full visual input, BF16 SDPA, one A100.
- **Hypothesis** — The model wrapper and evaluator might produce different token grids from the same image.
- **Setup** — Verified all 16 checkpoint files, tested 30 images and three boundary cases through both processor paths and ran three short pretrained generations.
- **How to run** — Follow the [processor and model inventory](../experiments/log.md#exp-008-pinned-qwen25-vl-7b-model-and-processor-validation) and Step 4 of the [historical plan](../reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md).
- **Result** — All 66 CPU cases and three GPU generations passed. One ScienceQA input gave 266 versus 285 visual tokens. The larger evaluator case used 2,014. Peak allocated/reserved memory was 16.30/17.07 GiB.
- **Analysis** — The model and evaluator had nominal ceilings of 1,280 and 2,048 merged tokens with different rounding. The smoke checks established compatibility only. No LLMC+ benchmark table was reproduced.
- **Next** — Preserve this reference for resolving implementation ambiguities and revisit the order of work with the supervisor.

## December · Moving from simple baselines to content-aware pruning

<a id="task-029"></a>

### TASK-029: Consolidate the repositories and define evidence handoff

- **Date** — 4 December, extended 10–16 December.
- **Documents reviewed** — [Workspace guide](../CODEX.md), [project checklist](todo_plan.md#reconciled-project-state-and-reuse-boundaries), [audit handoff](../reproduction/GRACE/evaluation/docs/README_run_audit_handoff.md) and [Static 004 transfer record](static_fastv_transfer_004.md).
- **Work implemented** — Kept planning in Distillation and framework work in separately pinned GRACE and LLMC repositories. Checked the historical LLMC archive’s 138 files and matched its patches against the fork. Added synchronization checks, file-size guards and a collector that finds the matching W8 validation record and exports filtered metrics and numeric traces.
- **Information learnt** — The exporting machine can verify hashes of original outputs. The receiving machine can only verify the transferred evidence. A [read-only monitor](../scripts/README_watch_postquant.md) and [interim snapshot](../reproduction/GRACE/evaluation/audits/snapshot_joint_progress.py) helped distinguish a running job from a completed evaluation.
- **Implications for the project** — Preserve the exact attempt and its failures. Use the recovered LLMC work as a reference. Keep raw data and checkpoints on the asset machine.

<a id="task-030"></a>

### TASK-030: Choose inference-only pruning on frozen W8

- **Date** — Supervisor priority recorded 4 December, roadmap 7 December, W8 selection 8 December.
- **Documents reviewed** — [Token-reduction notebook](token_reduction_research_notebook_updated.md), [integration plan](../reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md) and [implementation notes](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md).
- **Information learnt** — Pruning removes sequence positions. Sparse attention can retain positions while limiting which pairs interact. Both require actual reductions in executed work to improve speed. Static pruning commits to a subset once. Dynamic selection could recover evidence needed by later output tokens.
- **Decision** — Prioritize direct integration into GRACE. Approach A1 evaluates the existing CE-only QAT W8A16 checkpoint with frozen weights. Start with static FastV, then dynamic FastV, DART and two SparseVLM variants. The earlier W4 study supplies ideas and timing checks. Each W8 comparison needs its own unpruned control.
- **Implications for the project** — A full LLMC+ reproduction ceased to be a prerequisite. Sparse attention, training with pruning and a learned layer-wise policy remained proposals.

<a id="task-031"></a>

### TASK-031: Implement packed W8 and static FastV (EXP-009)

- **Date** — 8–10 December.
- **Config** — Signed W8, group size 128, learned scales, BF16 activations, Triton, batch one, seed 42. Rank visual tokens using the final prompt query at zero-based layer 1. Keep half before layer 2.
- **Hypothesis** — Physically shortening the prefix should reduce later decoder work while preserving all text and the original positions of retained tokens.
- **Setup** — Checked scale recovery, attention over all keys, stable ranking, multimodal rotary positions (M-RoPE), aligned DeepStack visual features and layer-specific caches. Investigated packed versus dense logits using an FP32 reference and fixed model relocation and evaluator registration issues.
- **How to run** — See the [validation history](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION_HISTORY.md), [precision diagnosis](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/server_v2_fp16_case_review_20261208.md) and [paired smoke](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/smoke_review_20261210.md).
- **Result** — In the v2 synthetic checks, BF16 passed 29/29 and FP16 passed 27/29. The subsequent BF16 protocol ran three matched MMStar inputs. Both arms scored 1/3. FastV kept 272/544 visual tokens and took 2.86% longer on the fixed-length profile.
- **Analysis** — The smoke demonstrated execution. The dense-versus-packed logit difference remained a diagnostic, FP16 stayed opt-in, and three examples could not establish speed or quality.
- **Next** — Compare static selection with a version that can revisit discarded tokens.

<a id="task-032"></a>

### TASK-032: Implement dynamic FastV and test token re-entry (EXP-010)

- **Date** — 10 December.
- **Config** — Same W8 and selection layer. Store vision embeddings once and recompute the original decoder prefix plus generated text at every decision.
- **Hypothesis** — Later queries may need visual evidence that the first query discarded.
- **Setup** — Forced the selected set to change on tiny Qwen3-VL models. Checked that discarded candidates could return with correct positions and features. Forbade stale KV reuse and counted all replayed layers.
- **How to run** — [Dynamic FastV procedure](../reproduction/GRACE/evaluation/docs/README_dynamic_fastv.md) and [CPU validation record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_dynamic_fastv_cpu_validation_20261210.json).
- **Result** — 106 CPU tests passed, including bypass, re-entry, repeated requests and output limits.
- **Analysis** — The local dynamic variant pays for repeated prefix computation. Seeing different tokens return establishes that the mechanism operates. Accuracy and runtime require separate evidence.
- **Next** — Check the static baseline across tasks before scaling the method comparison.

<a id="task-033"></a>

### TASK-033: Run a paired image pilot and study video adaptations (EXP-011)

- **Date** — 10 December.
- **Config** — Packed W8 against static FastV at 50%, seven fixed image subsets, BF16 SDPA on A100, seed 42, 256-token answer cap.
- **Hypothesis** — Half retention could preserve most short-answer accuracy while improving fixed-output speed.
- **Setup** — A ScienceQA cutoff stopped the first attempt. Reused six verified cells and completed eight more without changing the score rule. Reviewed 614 requests and tested candidate video samples against 4,280 historical W4 records.
- **How to run** — [Pilot](../reproduction/GRACE/evaluation/docs/README_static_fastv_pilot.md), [continuation](../reproduction/GRACE/evaluation/docs/README_static_fastv_followup.md) and [results with video design](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/static_pilot_review_and_video_design_20261210.md).
- **Result** — Mean across the seven subsets fell from 78.125% to 75.000%. Median fixed-32-token model speedup was 1.017×. Only two of five initial video subsets passed the historical accuracy check, although all five passed the model-time check.
- **Analysis** — A timing sample can misrepresent accuracy. The [targeted LLMC+ and FastVID reading](../literature_review/reading_log.md) also showed why temporal groups, timestamps and chunk boundaries need explicit handling. FastVID is a distinct method with a different model path.
- **Next** — Revise video sampling using metadata and rank tokens across the whole clip.

<a id="task-034"></a>

### TASK-034: Extend static FastV to chunked video and finish the paired run (EXP-012)

- **Date** — 10–13 December.
- **Config** — Full W8 and static FastV at 50%, seven supported single-image populations and five sampled video suites, 2 fps, prefill chunks of 512 positions.
- **Hypothesis** — Longer prompts should offer more opportunity to recover the cost of ranking and gathering tokens.
- **Setup** — Preserved original positions, timestamps and full caches for the first two layers. Selected globally after processing all chunks. Fixed empty-response handling, sampling metadata and attention-mask dispatch. Matched the independent reference’s computation shapes after full-prefix replay disagreed.
- **How to run** — [Static image/video run guide](../reproduction/GRACE/evaluation/docs/README_postquant_static.md) and [Static 004 review](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/static_004_review_20261213.md).
- **Result** — Both correctness checks passed. Verified 190 files, 24/24 cells and 56,600 scored requests. Each arm covered 26,995 image rows and 1,305 sampled video questions. Image scores fell 1.89–6.20 pp. Video model speedups were 1.25–1.99× and request speedups 1.17–1.53×. Maximum video allocation fell from 17.85 to 11.41 GiB.
- **Analysis** — Decoder rows fell 39.8% on images, yet total image model speedup was only 1.107× and fell to 0.990× without SEED. ScienceQA and two Video-MMMU splits had cutoffs. A correct greedy answer alone had also hidden logit differences during debugging.
- **Next** — Compare ranking mechanisms under the same frozen checkpoint and eligibility rules.

<a id="task-035"></a>

### TASK-035: Implement DART and two SparseVLM variants (EXP-013)

- **Date** — 11 December, while Static 004 was in progress.
- **Config** — Frozen W8, DART diversity selection, single-stage fixed SparseVLM and three-stage adaptive SparseVLM with recycling.
- **Hypothesis** — Feature diversity or text-conditioned relevance could preserve evidence missed by the last-query FastV score.
- **Setup** — Compared synthetic decisions against original selector fixtures. Tested pivot order, rank estimates, cluster membership, merged features, cache alignment and repeated generation.
- **How to run** — [Feature-reduction guide](../reproduction/GRACE/evaluation/docs/README_feature_reduction.md) and [CPU checks](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_feature_reduction_cpu_validation_20261211.json).
- **Result** — 94 CPU tests passed. One pinned Video-MMMU source test was skipped. A fixture exposed that sorting DART pivots changed selection, so the original iteration order was restored.
- **Analysis** — DART can add pivot tokens beyond rounded quotas. SparseVLM’s paper and released code differ on schedules and reconstruction. The fixed variant isolates ranking, while the adaptive variant changes several operations at once.
- **Next** — Test the implementation against a second calculation that can expose shared mistakes.

<a id="task-036"></a>

### TASK-036: Validate the selectors with an independent reference (EXP-014)

- **Date** — 12 December.
- **Config** — Tiny CPU models, three reducers, two attention backends, two precisions and two feature seeds.
- **Hypothesis** — A replay sharing production helpers could reproduce the same mistake and still pass.
- **Setup** — Independently reconstructed selection, recycling, attention and cached states. Injected errors in positions, rankings, feature aggregation and cache contents. Also tested a reader for returned results.
- **How to run** — The [EXP-014 record](../experiments/log.md#exp-014-cpu-bundle-review-and-independent-feature-method-oracle--12-december-2026) specifies the controls and faults. The original standalone self-check and guide are absent from this checkout. Current [feature tests](../reproduction/GRACE/evaluation/tests/test_feature_reduction.py) cover related behavior.
- **Result** — All 24 controls passed and all 12 injected faults were detected. The broader run passed 108 tests with one skip.
- **Analysis** — Two selectors can keep the same count but choose different IDs. Checking identities and subsequent logits caught errors that shape checks missed.
- **Next** — Measure how much work each method actually performs.

<a id="task-037"></a>

### TASK-037: Count decoder work across cached and replayed generation (EXP-015)

- **Date** — 12 December.
- **Config** — Six methods, one or four output decisions on CPU, plus previously returned pilot and smoke evidence.
- **Hypothesis** — Equal nominal retention may conceal different layer schedules, output lengths and repeated computation.
- **Setup** — Counted one token processed by one decoder layer as one row of work. Reconstructed prompt layers, cached decode and every repeated dynamic prefix. Tracked selector calls, time, memory and cutoffs separately.
- **How to run** — See the [historical accounting procedure](../experiments/log.md#exp-015-cpu-fair-work-comparison-and-proposed-decision-plan--12-december-2026) and [saved comparison](../reproduction/GRACE/reports/method_comparisons/static_004_20261213/comparison.md). The original standalone reader guide is absent here.
- **Result** — Layer shapes agreed for 12 controls. The test run passed 123 cases with one skip. All 14 pilot and two smoke cells reconciled.
- **Analysis** — Decoder rows omit vision, selector overhead and attention cost per row. The proposed quality and speed thresholds remained discussion points.
- **Next** — Keep paired jobs on the same GPU and evaluate actual runtime alongside counts.

<a id="task-038"></a>

### TASK-038: Make evaluation parallel and resumable (EXP-016)

- **Date** — 12 December.
- **Config** — Explicit physical GPU lists, one serial worker per GPU and a shared queue of paired suite jobs.
- **Hypothesis** — Independent pairs could run concurrently while keeping each control and candidate on the same device.
- **Setup** — Simulated uneven jobs, partial resumes, missing devices, deadline stops, concurrent writes and worker failures.
- **How to run** — Inspect the [scheduler](../reproduction/GRACE/evaluation/protocols/parallel_evaluation.py) and run `python -m unittest evaluation.tests.test_parallel_evaluation` in a compatible GRACE environment. See [EXP-016](../experiments/log.md#exp-016-parallel-qattoken-evaluation-dispatch--local-checks-12-december-2026) for the historical test scope.
- **Result** — 80 targeted tests passed with one skip. The paired scheduler preserved device assignment on resume and prevented duplicate dispatch in simulations.
- **Analysis** — Increasing GPU count changes the GPU-hour budget even if elapsed time stays fixed. CPU scheduler tests do not quantify real parallel throughput.
- **Next** — Validate every method on real inputs before the larger queue.

## December follow-up · Comparing the methods and improving video inference

<a id="task-039"></a>

### TASK-039: Validate six methods and complete the A1 comparison (EXP-017 and follow-up)

- **Date** — 13–17 December.
- **Config** — Unpruned W8, static and dynamic FastV, DART, fixed and adaptive SparseVLM. Nominal 50% retention. Frozen CE-only QAT weights, BF16 SDPA, seed 42.
- **Hypothesis** — Content-aware selection or the ability to recover discarded tokens might improve on static FastV at a useful cost.
- **Setup** — All six arms completed the [three-question smoke](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/image_smoke_review_20261213.md), each scoring 1/3. Reused the 24 Static 004 cells and evaluated 48 additional cells. Each method covered 26,995 image rows and 1,305 sampled video questions. “Joint 003” refers to image and video evaluation together. All weights stayed frozen.
- **How to run** — [Combined procedure](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/joint_run_20261213.md), [recovery checks](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/joint_recovery_003.md) and [72-cell results](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/a1_results_20261217.md).
- **Failures and recovery** — Streamed and whole-clip BF16 vision features disagreed. Each matched native execution at its own shape and the FP32 cross-shape check passed. Used the same streamed policy throughout. A later SparseVLM matrix exceeded the 256 MiB guard. Verified the recovery computation and reused validated journal entries. Excluding both affected questions changed no reported direction.
- **Result** — 72/72 cells, 169,800 scored requests **including** the 56,600 Static 004 requests. Reduced models lost 33/35 image comparisons. Adaptive SparseVLM gained 10 correct answers on 270 perception questions at 1.63× request speedup, but lost 13 on 600 TempCompass questions at 0.289×. Dynamic FastV tied static on all five raw video scores and took 4.99 times its video model time.
- **Analysis** — First selections matched for both FastV variants on all 28,300 inputs. Later membership changed often, but short answers offered little opportunity to benefit. Runtime varied by session. The [video scores](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_accuracy_20261217.md) flag cutoffs and distinguish sample outcomes from population estimates.
- **Next** — Investigate why selectors with similar token counts differ so much in runtime before testing more aggressive pruning.

<a id="task-040"></a>

### TASK-040: Trace the implementations and optimize image selection

- **Date** — 15–17 December.
- **Documents reviewed** — [A1 decision guide](a1_review_and_next_steps_20261215.md), [FastV, DART and SparseVLM code review](../literature_review/reading_log.md), [runtime study](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/w4_w8_runtime_review_20261217.md) and [optimization checks](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/retention_runtime_20261217.md).
- **Information learnt** — Reconciled 337,000 scored W4 requests and 500 timing records. On four shared image populations, full W4 and W8 averaged 538.5 and 177.2 ms. The kernels, attention backends and sessions differed. Even within W8, static FastV and fixed SparseVLM had identical layer sizes but averaged 155.6 and 238.2 ms.
- **Work implemented** — Gathered singleton features in bulk, reused layer keys, skipped unnecessary rank computation in fixed SparseVLM and simplified nearest-distance selection. On a tiny 28-layer BF16 CPU model, all five image paths matched the earlier logits, selected indices and output tokens at both 10% and 50%.
- **Implications for the project** — Count selection and data movement as part of model time. The [trace workbook](../learning/README.md) provides exercises for explaining one request through the model. Exercise completion is unrecorded.

<a id="task-041"></a>

### TASK-041: Test optimized image pruning at 10% retention (EXP-018)

- **Date** — 17 December.
- **Config** — Released BF16 and five packed W8 reducers at nominal 10%, seven image suites, four A100 40 GB devices. Matched historical unpruned W8 and 50% results.
- **Hypothesis** — More aggressive compaction and cheaper selectors might deliver speedups that half retention did not.
- **Setup** — 26,995 supported single-image rows per new arm. Compared actual layer counts, model time, allocated memory and score changes by suite.
- **How to run** — Use the [image runner](../reproduction/GRACE/evaluation/runners/run_postquant_images.py) with `plan --retention 0.10` in image-only mode. See the [42-cell review](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/image_r010_results_20261217.md).
- **Result** — Verified 161,970 traces. All 35 reduced scores fell below both full W8 and the corresponding 50% result. DART was fastest among reducers at 177.2 ms versus 181.4 ms for historical W8 and 136.8 ms for released BF16. Reduced W8 peaked at 2.81–2.84 GiB versus 4.17 GiB for BF16.
- **Analysis** — Static pruning helped large images and slowed small ones. Adaptive SparseVLM retained 6.34% of final slots in aggregate yet took 193.9 ms. Six ScienceQA cutoffs complicate interpretation. The BF16 comparison also changes checkpoint and backend.
- **Next** — Focus on long video inputs where prefill occupies more of the request.

<a id="task-042"></a>

### TASK-042: Build a smaller video development sample and check its bias

- **Date** — 17–18 December.
- **Config** — Retain 600 TempCompass and 100 short/medium VideoMME questions. Use 50 questions from each Video-MMMU split, for 850 per method.
- **Hypothesis** — Stratifying by question type and workload could preserve useful coverage while reducing iteration time.
- **Setup** — Selected nested subsets by metadata and seed 42. Matched to historical controls. Separately checked dynamic FastV’s selection rule on 32 synthetic decisions and five BF16 steps across a 512-token boundary.
- **How to run** — See the [sampling procedure and CPU checks](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/videommmu50_review.md) and [video launcher](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_run.md).
- **Result** — Historical W8 request time for the three Video-MMMU subsets dropped from 23.60 to 5.88 summed hours. Perception accuracy moved from 49.26% to 36%, comprehension from 27.37% to 14%. Adaptation was unchanged.
- **Analysis** — One answer moves a 50-question score by two points. The sample is useful for engineering, but even a method ranking can change. Selection did not use known answers to improve agreement.
- **Next** — Freeze these questions for a development screen and identify fresh versus imported responses.

<a id="task-043"></a>

### TASK-043: Measure video pruning, accuracy and memory at 10% (EXP-019)

- **Date** — 20 December.
- **Config** — Released BF16, four packed W8 reducers and matched historical unpruned W8. Batch one, 2 fps, 512-position prefill, greedy decoding capped at 256. Dynamic FastV deferred.
- **Hypothesis** — Aggressive pruning could shorten complete video requests even after paying for frame preparation, vision encoding and selection.
- **Setup** — 25 completed jobs with 4,250 scored requests including imports. Matched each arm to the same 850 development questions. Pooled accuracy counts each question once. Request time includes input preparation, while model time excludes it.
- **How to run** — [Video-only procedure](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_run.md), [per-suite results](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md) and [paired correctness audit](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_correctness_20261220.md).
- **Result** — BF16 scored 55.88%, full W8 54.82%, static FastV 52.71%, DART 48.35%, fixed SparseVLM 52.24% and adaptive SparseVLM 53.06%. Adaptive achieved 1.76× request speedup over BF16 and 1.77× over W8. Peak allocation was 19.07 GiB for BF16, 17.80 GiB for W8 and 5.61–6.42 GiB across reduced methods.
- **Analysis** — Adaptive changed correctness on 137 questions, losing 76 and gaining 61 against W8. Its three stages retained 12.80%, 1.72% and 0.315% of original visual slots. The vision encoder and first two decoder blocks still saw all input. Merged features and text could carry visual information forward. The final slot count cannot measure all the information used.
- **Limitations** — All 184 imported answers and their timings were in comprehension. Excluding those 50 questions put static FastV first on summed time. Cutoffs, host load and cross-session measurements make the ranking provisional.
- **Next** — Separate input preparation from model execution and optimize each before retesting retention.

<a id="task-044"></a>

### TASK-044: Overlap CPU video preparation with GPU inference (EXP-020)

- **Date** — Designed 18 December, pilot 20 December, bundle reviewed 23 December.
- **Config** — Released BF16 and static W8 FastV at 10%, four fixed requests, two paired repeats, one A100.
- **Hypothesis** — Preparing one future clip while the GPU processes the current request could reduce idle time.
- **Setup** — Built a separate unscored trial with one CPU producer. Checked eight input pairs, preserved request order and generated fresh responses.
- **How to run** — `python -B -m evaluation.runners.run_video_trial plan lookahead` and the [pilot procedure](../reproduction/GRACE/experiments/video_inference_optimization/video_trial_20261218.md).
- **Result** — Throughput rose 18.6% for BF16 and 13.1% for FastV. Peak allocation stayed at 19.06 and 5.99 GiB respectively.
- **Analysis** — About 96% of each saving came from preparing the last clip during the previous VideoMME request. The order of this four-question pilot could exaggerate the gain.
- **Next** — Reset lookahead at suite boundaries and compare independent pipeline changes.

<a id="task-045"></a>

### TASK-045: Review competing work and prepare the supervisor timeline

- **Date** — 21–24 December.
- **Documents reviewed** — [Abstract-level reading log](../literature_review/reading_log.md), [publication proposal](publication_sprint_20261221.md), [video plan](video_inference_optimization.md) and [supervisor priorities](todo_plan.md#supervisor-priorities--2127-december-2026).
- **Information learnt** — P4Q, QUOTA and QAPruner connect token selection with quantization or calibration. *Rescuing Your Pruning* and DUET-VLM raised the question of how much existing adaptation already covers. LearnPrunerV2 suggests a fixed-schedule control. SmoothQuant motivated measuring the activation-quantization cost of W8A8. These were abstract reviews. Novelty and compatibility remain open.
- **Work completed** — Drafted an eleven-week plan targeting preliminary results on 21 January and a demonstration on 7 March. Built an [offline planner](publication-planner.html) and [CSV tracker](publication_sprint_tracker.csv) covering 70 jobs and 14 milestones, with ordering, reminders, private backups and [15/30-minute reading exercises](independent_readings.md). Checked migration, ordering, filters and backup restoration with synthetic progress.
- **Implications for the project** — Supervisor priorities put video optimization, quantized inference speed and the proposed 5% retest first. The training study and effort budgets remain proposals. The tracker separates personal work from GPU-hours.

<a id="task-046"></a>

### TASK-046: Screen pipeline changes and reject failed parity checks (EXP-021)

- **Date** — 20–21 December runs, 23 December evidence review.
- **Config** — Two A100s, paired comparisons on the same device, BF16 and static W8 FastV at 10%, unscored.
- **Hypothesis** — GPU-resident features, video decoding threads, cache updates, mask reuse or larger chunks could increase throughput without changing outputs.
- **Setup** — Scheduled 16 comparisons. Recovered ten after the timing check ignored device work with zero reported CPU time. Corrected the profiler to keep CPU and CUDA records separate.
- **How to run** — [Parallel trial procedure](../reproduction/GRACE/experiments/video_inference_optimization/README.md), [recovery sequence](../reproduction/GRACE/experiments/video_inference_optimization/recovery_20261221.md) and [candidate review](../reproduction/GRACE/experiments/video_inference_optimization/review_20261223.md).
- **Result** — Verified 12/16 new comparisons, plus the separate lookahead pilot. GPU-resident features improved FastV throughput by 13.75–14.87% at 0.94 GiB more peak allocation. Four Decord threads improved it by 9.67–9.77%. Both 1,024-token prefill and two-group vision failed BF16 parity before timing. The final pair did not run.
- **Analysis** — Larger chunks changed numerical outputs. Concurrent timings also share host resources. Kept one vision group and 512-token prefill. The profiler correction reproduced all 52 historical timing rows.
- **Next** — Confirm the most promising changes incrementally on one GPU.

<a id="task-047"></a>

### TASK-047: Select a shared video pipeline (EXP-022)

- **Date** — 23–24 December.
- **Config** — B keeps prompt and DeepStack features on GPU. C2 uses two Decord threads. D prepares one request ahead within each suite. A is the previous execution path.
- **Hypothesis** — Combining these changes could improve throughput across full and pruned models while preserving features and logits.
- **Setup** — One A100, two orders, ten requests per final round. Required at least 2% throughput improvement in both rounds to retain each change. Searched with BF16 and FastV, then checked the finalist on W8, DART and adaptive SparseVLM.
- **How to run** — `python -B -m experiments.video_inference_optimization.run_adaptive plan`. See the [decision rules](../reproduction/GRACE/experiments/video_inference_optimization/adaptive_20261223.md) and [13-stage review](../reproduction/GRACE/experiments/video_inference_optimization/review_20261224.md).
- **Result** — 2.61 GPU-hours. All 58 fixed comparisons had zero maximum feature and logit differences. Relative to each method’s own A, B+C2+D raised unscored throughput by 21.57% for BF16, 15.25% for W8, 49.89% for FastV, 38.44% for DART and 39.07% for adaptive SparseVLM.
- **Analysis** — Peak allocation rose 0.83–1.88 GiB. All timed responses were two tokens. These gains apply to this request mix. Unpruned W8 prefill accounted for 59.85 of its 65.03 extra seconds versus BF16 per ten requests.
- **Next** — Adopt [B+C2+D for new GRACE video studies](../reproduction/GRACE/evaluation/protocols/video_defaults.json), preserve historical scoring and profile unpruned W8 first.

<a id="task-048"></a>

### TASK-048: Tune the packed W8A16 prefill kernel (EXP-023)

- **Date** — 24 December.
- **Config** — Full retention, B+C2+D, one A100 40 GB, PyTorch 2.5.1+cu121, Triton 3.1.0, BF16 activations, seed 42. Released BF16, original packed W8 and optimized packed W8.
- **Hypothesis** — Reusing each learned scale across 128 weights and processing more rows together could remove enough repeated conversion work for W8 to beat BF16.
- **Setup** — Tested 12 Triton layouts for each of four projection shapes at 512 rows. Kept W8 weights and scales fixed. Used ten natural requests in two reversed orders and two fixed-32-token probes.
- **How to run** — `python -B -m experiments.packed_w8_speed.run plan`. See the [pilot design](../reproduction/GRACE/experiments/packed_w8_speed/pilot_20261224.md), [kernel](../reproduction/GRACE/experiments/packed_w8_speed/kernel.py) and [returned results](../reproduction/GRACE/experiments/packed_w8_speed/review_20261224.md).
- **Result** — All 16 stages verified in a 0.70 GPU-hour pilot. Both W8 versions matched on 24 output/cache comparisons. Mean seconds per ten requests were 253.31 for original W8, 200.78 for optimized W8 and 192.81 for BF16. W8 prefill fell from 178.82 to 126.46 seconds.
- **Analysis** — Optimized W8 gained 26.16% throughput over original W8 and saved 1.27 GiB peak allocation versus BF16. Throughput remained 3.97% below BF16. Nearly all the time saved came from prefill. Natural answers lasted two tokens, so the study says little about long decoding. Accuracy was unscored.
- **Next** — Account for the remaining 7.97 seconds, including partial chunks, vision and decode. Measure the complete cost of W8A8 before considering retraining. The optimized backend remains a candidate.

<a id="task-049"></a>

### TASK-049 · Test group-128 W8A8 and W8A16 partial chunks (EXP-024)

**24 December 2026.** All 11 stages of the [user-run A100 pilot](../reproduction/GRACE/reports/packed_w8_speed/exp024_20261224T142121Z_20261224T150313_388233Z/summary.md) verified locally. Group-128 W8A8 projections took 34.3% longer than optimized W8A16, so A8 video inference was skipped. Masked W8A16 tails reached 96.16% of BF16 throughput while saving 1.27 GiB. The next design question is whether per-channel integer execution can beat BF16 after activation conversion. Accuracy remains unscored.

## Supervisor review

**What I would keep.** The most useful control was CE-only QAT from the same SFT checkpoint, at the same precision and training budget. It changed the research direction when the expected KD advantage failed to appear. The next most useful checks were counting actual tokens at each layer and measuring complete requests. Both exposed costs hidden by nominal compression ratios.

**What I would change.** Before a large run, freeze the comparison population, scoring policy, allowable accuracy loss and timing boundary. Include a simple resizing control and repeat timing in reversed order on the same device. Separate development samples used to choose methods from untouched evaluation data. For future training, verify effective parameter updates and quantify the native-to-export difference before interpreting losses.

| Question for the supervisor | Evidence motivating it | Decision needed |
|---|---|---|
| Should the next milestone prioritize memory, throughput or a maximum accuracy loss? | W8 saved memory but still trailed BF16 on the ten-request pilot. Adaptive SparseVLM lost 15 net correct answers versus W8 on the 850-question sample. | Set the primary metric and acceptable quality loss by suite before choosing a winner. |
| Is the stronger contribution a video inference study or training to recover lost accuracy? | The image results weakened with more pruning. Long videos offered larger measured savings. Existing A1 results cover frozen inference only. | Decide whether a matched pruning-aware training comparison merits the next compute budget. |
| How much more GRACE diagnosis is useful? | The teacher helped on three suites. Controller saturation, effective scale updates and export rounding remain possible explanations for the overall deficit. | Decide whether to fund a bounded diagnostic or retain the current result as an adapted baseline. |

**Still open on 24 December** — The [active checklist](todo_plan.md) prioritizes the remaining W8 speed gap and a separately approved 5% video screen on the same 850 development questions. Scoring and answer import remain on hold. No completed 5% result, W8A8 retraining, joint pruning-aware QAT, learned routing policy or strict GRACE/LLMC+ paper reproduction is claimed.

<a id="task-050"></a>

### TASK-050 · 25 December addendum · Compare local and released W4 deployments (EXP-023B and EXP-024B)

The [eight-stage A100 review](../reproduction/GRACE/experiments/awq_speed/review_20261225.md) found nearly identical times for both W4 checkpoints on Triton. Fused CUDA improved the release’s natural throughput 2.74× over Triton. It saved 1.94 GiB and trailed BF16 throughput by 11.29%. Proceed to per-channel W8A8 PTQ design review. The pilot did not score video accuracy.

<a id="task-051"></a>

### TASK-051 · 25 December addendum · Native W8A8 PTQ and LLMC+ comparison design

Implemented the [GRACE Triton pilot](../reproduction/GRACE/evaluation/docs/README_exp025_native_ptq.md) locally and prepared the [required LightCompress follow-up](../reproduction/LLMC/experiments/exp025v/README.md). The [comparison plan](exp025_comparison_20261225.md) separates LLaVA prefill and accuracy reproduction from the matched Qwen QAT decision. CPU and offline compiler checks passed. GPU speed, accuracy and the choice of deployment for training remain open.

<a id="task-052"></a>

### TASK-052 · 26 December addendum · Review EXP-025-A8 and plan the Qwen comparison

Verified [nine returned stages](../reproduction/GRACE/reports/native_ptq/exp025_a8_20261226T031916Z_20261226T035404_737917Z/summary.md). A8 saved 1.31 GiB on the longest request and remained slower than BF16 in both orders. The [V3 discussion draft](exp025v3_20261226.md) isolates the backend change before calibration and scoring. EXP-026 remains conditional.

<a id="task-053"></a>

### TASK-053 · 26 December addendum · Implement EXP-025V3 in two phases

The [parent workflow](../integration/exp025v/MANUAL.md) compares identical RTN exports on Triton and CUTLASS before a separate calibrated comparison and conditional scoring. All 101 local CPU tests passed across the three repositories. Extension compatibility, V0 and Qwen GPU results remain open.

<a id="task-054"></a>

### TASK-054 · 29 December addendum · Review EXP-025V and prepare the r5 decision

[Supervisor brief](exp025v_supervisor_results_20261229.pdf) · [Detailed review](exp025v_supervisor_results_20261229.md). Recovered partial Q1 evidence and verified the Q2 and Q3 bundles. Calibrated 2B video missed the speed threshold. Only 8B long prefill beat BF16 in Q3. Adding 32 cached forwards erased that gain. Reconstructed historical retention counts for three selectors on 850 questions. Recommend a matched 2B W8A16 retention study after protocol and budget review.

[Follow-up review](exp025v_followup_20261229.md) checked timing boundaries, LLMC+ Figure 3 and published Qwen3-VL speedups. The 8B short-answer crossover remains an estimate.

### TASK-055 · 29 December · Design the quantized inference follow-up

[EXP-026–028](exp026_028_quantized_inference.md) cover input-to-answer timing, longer answers and a full inference engine. Compared historical video and decoder measurements and prepared a [short supervisor update](exp025v_supervisor_update.md). Design only.

### TASK-056 · 30 December · Review Q3 video timing and the case for joint training

[Supervisor brief](q3_video_brief_20261230.pdf) · [Analysis](q3_video_review_20261230.md). Verified the Q3 video bundle. On nine natural answers W8A8 gained 0.42% throughput on 8B and lost 1.77% on 2B. Rechecked the earlier pruning pilot on the common short and long windows. Proposed measuring pruning against BF16 at matched budgets before deciding on joint training.

### TASK-057 · 30 December · Define the final comparison before supervisor review

[EXP-029](exp029_matched_r5.md) compares Q2 LightCompress W8A8 and optimized QAT W8A16 against fresh 2B BF16 controls at adaptive SparseVLM r5. Documented concurrent execution on two GPUs, the device swap, matching checks, timing boundary and next-session handoff. Deferred EXP-026–028. Design only.

### TASK-058 · 30 December · Implement the 850-question EXP-029 runner

[Manual handoff](../integration/exp029/README.md). Each candidate gets a fresh same-GPU BF16 comparison on two balanced 425-question halves. Paired windows resume within a 12-hour cumulative ceiling per GPU. Local CPU checks passed. No EXP-029 measurements yet.

### TASK-059 · 30 December · Review the returned EXP-029 comparison

[Two-page brief](../integration/exp029/brief_20261230.pdf) · [Analysis](../integration/exp029/review_20261230.md). Verified 3,416 timed requests. Quantization saved 1.27–1.31 GiB at r5 without establishing the 2% throughput gain. Separated historical full-versus-r10 accuracy from the unscored r5 run and identified the matched comparison needed to test pruning exposure during QAT.

### TASK-060 · 30 December · Prepare EXP-029 to score the timed r5 answers

[Scored runner and recovery commands](../integration/exp029/scored/README.md). The operator selected the original three deployments. Added private prediction checkpoints, a separate CPU scorer and numeric speed and accuracy reports. Updated the project guide to require accuracy for new benchmark experiments. Local CPU checks passed. Server execution and live scores remain pending.
