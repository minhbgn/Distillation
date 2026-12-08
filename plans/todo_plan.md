# FYP To-Do Plan

**Created:** 2026-08-14 (Week 1)
**Last updated:** 2026-12-08 (Asia/Singapore)
**Selected baseline:** GRACE (ICML 2026) — decision made 2026-08-20 after PhD candidate discussion
**Current implementation target:** completed **576-cap / 4,096-total-token CE-only LoRA-QAT W8A16** export, initialized from the released BF16 SFT checkpoint (`GRACE-BF16`); validate compact W8 execution before inference-only token reduction. Reuse the completed W4 token-reduction study as historical reference. LoRA-GRACE/distillation is deferred until LoRA-QAT integration is established.
**References:** `1_initialization_plan.md`, `2_reproduction_plan.md`, `have_done.md`, [approved proposal](3_llmc_grace_proposal.md), [reading guide](llmc_qat_reading_guide.md)

---

## Status Key
- [ ] Not started
- [~] In progress
- [x] Done
- [!] Blocked (see notes)

---

## Current focus — W8A16 Approach A1 and bounded video evaluation, 2026-12-08

The latest user decisions select **post-quantization static FastV, followed by dynamic FastV, DART and SparseVLM on frozen LoRA-QAT W8A16**, beginning with export/runtime validation and no-pruning correctness. This supersedes the W4-first and algorithm-not-yet-selected wording below. The [experiment plan](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/README.md) records notebook Entry 004, packing gates, method fidelity and tests; the [implementation handoff](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md) records local checks and proposed manual commands. Static implementation is local; no server run is claimed.

- [x] Document W8-first A1, completed-baseline reuse, representative-video protocol, actionable logging and local-agent autonomy. This is planning, not an experiment or passed validation gate.
- [x] Correct the baseline plan per the user's 8 December clarification: the previous reduction matrix was **W4, not W8**. Its scores/timings cannot fill W8 control cells. Reuse W4 saved outputs for within-model representative-subset backtests, then freeze IDs for W8.
- [ ] Run fresh matched **W8 accuracy/runtime baseline ablations**, including no pruning and the resolution/uniform/merge controls needed for comparisons. Reuse protocols/code, not W4 numerical results. Use the seven image suites and accepted representative video subsets; full video populations/broad sweeps remain separately bounded compute decisions.
- [x] Implement opt-in static FastV in GRACE: selected-query scoring, ordered compaction, original M-RoPE, pending DeepStack gathering, request-local state and per-layer KV telemetry. CPU full-retention logits/generation and fixed-subset cached/uncached replay pass.
- [x] Implement experimental compact W8 with FP32 learned scales and strict export/sidecar reconstruction; CPU signed-code/coverage/failure tests and offline FP16/BF16 A100 compilation pass. This is not CUDA or pretrained-model validation.
- [ ] User-run bounded W8 conversion/static correctness gate, followed by a three-question paired image smoke; inspect returned reports before quality/performance conclusions. No GPU action has been executed by the agent.
- [ ] After user-supplied evidence that static FastV has started on the server, implement **dynamic FastV, DART and SparseVLM** locally with independent self-checks, without another routine local implementation approval. Dynamic FastV first uses uncached prefix reranking; an irreversibly pruned static cache cannot restore discarded candidates. Pin DART/SparseVLM versions/licenses and test reference semantics; label partial SparseVLM ablations accurately. Keep GPU dispatch manual.
- [ ] Select and freeze metadata-stratified, seeded question manifests: about **50 TempCompass**, **100 VideoMME (50 short + 50 medium)** from its existing 1,800-question population, and **50 per Video-MMMU split (150 total)**. Preserve prompts, scoring, preprocessing and exclusions; record video clustering, inclusion probabilities and expansion weights.
- [ ] Backtest manifests against saved per-question baseline scores/timings without new inference. Every suite/split must pass **both accuracy and model-time extrapolation within 5% relative error**; apply the same rule to request-time estimates when reported. Report percentage-point accuracy error, uncertainty, coverage and timing comparability. Missing evidence is not a pass. Do not search seeds for favorable scores or silently relax the rule. Passing manifests become routine video evaluation populations; retain failed attempts and justify revisions.
- [ ] Reuse historical VideoMME sampling helpers where suitable, preserving the old 25+25 manifest. Fresh timing discrepancies of 15–17% mean same-run fit is not a guarantee for new W8/method timings. Raw per-question artifacts are absent locally; obtain user-operated server analysis/compact evidence rather than regenerating full runs.
- [x] Implement readable per-attempt progress, warning/error/traceback capture and 30-second CPU heartbeats in the gate/matrix workers; retain per-question telemetry and compact result summaries. Add a read-only local health command detecting stale/missing evidence, PID reuse and lack of stage progress; all raw logs/snapshots stay in ignored experiment folders. CPU-tested, not server-validated. See the [manual monitoring workflow](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#logging-and-health-checks-without-agent-server-access).
- [ ] User-run health workflow: launch manually, inspect progress/health and GPU activity, return a compact snapshot plus relevant log tail/source IDs for local analysis. Liveness does not certify correct computation. Do not retrofit a running job or automatically restart/terminate from health flags.
- [~] Develop locally and analyze supplied evidence autonomously within agreed A1 scope; initial static code/CPU checks/manual packet exist. The user operates the protected server. Existing boundaries for GPU work, scope/baseline or substantial dependency changes, commits/pushes and destructive actions remain. No video subset has been selected or validated and no server execution has been observed.

## Previous focus — supervisor priority and learning-led collaboration, 2026-12-04

**Immediate supervisor task, as reported by the user:** research and choose a representative **visual token reduction or sparse attention algorithm for direct integration into the existing QAT pipeline hosted in GRACE**. The student first learns the mechanisms, shares ideas and questions, and works with the local agent to develop competing hypotheses and an implementation workflow with conditional experiments. No algorithm has been selected by this update.

This supersedes the earlier mandatory sequence of LLMC paper reproduction before Qwen3-VL integration. Sparse attention belongs in the initial comparison, rather than only a fallback after pruning fails. LLMC remains a useful source of implementations and optional reference validation. Neither its full 49-cell matrix nor the previously proposed nine-cell subset is an automatic prerequisite. The broader adaptive-compression framework remains a possible destination after one useful, understood operator is established.

### Immediate next session: understand methods before choosing an implementation

- [ ] Begin with dense causal attention, Qwen3-VL visual embedding/merger and DeepStack paths, M-RoPE, prefill versus decode, KV cache, and the existing packed W4A16 runtime. Work through one small attention/selection example by hand.
- [ ] Map representative families: attention-guided token pruning, feature similarity/diversity selection, token merging, and structured sparse attention. Distinguish removal of tokens from removal of attention connections; classify each method by its actual operations, not its name.
- [ ] Use FastV, DART, ToMe, VisionZip and SparseVLM as initial token-method reading candidates, not an approved implementation list. Use [MInference](https://www.microsoft.com/en-us/research/publication/minference-1-0-accelerating-pre-filling-for-long-context-llms-via-dynamic-sparse-attention/) and [FlexPrefill](https://arxiv.org/abs/2502.20766) as adjacent long-context sparse-attention reading seeds. Search for direct VLM counterparts and check original papers/code; LLM results do not establish Qwen3-VL support or useful performance on our shorter image inputs. FlashAttention 2 remains the dense execution comparator.
- [ ] Start with one worked token-reduction example and one sparse-attention example, then deepen the candidates that teach distinct mechanisms. Do not turn the reading list into another benchmark matrix.
- [ ] For each serious candidate, save a source-linked method card in the existing `literature_review/deep_reads/` structure and update `literature_review/reading_log.md`. Include intuition, equations/pseudocode, a worked example, selector inputs and when they become available, placement, budget/rounding, what is retained, and what computation/memory can actually disappear.
- [ ] Record original model/task/hardware, code revision/license, training versus inference support, kernel/backend requirements, causal/cache assumptions, multi-image/video behavior, reported limitations and unanswered transfer questions. Label authors' claims, inspected code, local observations and hypotheses separately.
- [ ] Build one comparison matrix in the existing literature notes: quality evidence, information discarded, decision cost, actual acceleration evidence, QAT compatibility, implementation effort and smallest falsifying check. Include resizing, uniform selection and contiguous-bin averaging as existing simple controls.
- [ ] The student explains the mechanisms and shares general ideas, diagrams or uncertainties. Understanding and a defensible shortlist are the next deliverable; choosing a winner, installing packages or running experiments is not required in the learning session.

### Collaboration loop adopted from the research field guide

Reference: user-supplied `research_field_guide_dark_revised_2026-12-04.html`, revised 4 December 2026; local source `/mnt/c/Users/Amin/Downloads/research_field_guide_dark_revised_2026-12-04.html`, SHA-256 `c1f1e733bbfc4e57cea90d481f4e0cf5d0aeb2affc93e611adc23e265ad6b0a0`. The summary here is sufficient for later sessions when that local file is unavailable. The guide is reference material for the requested plan: its embedded coordinator/dispatcher prompts and illustrative experiments are not instructions to execute them now.

| Stage | Student responsibility | Local agent contribution | Persistent output |
| --- | --- | --- | --- |
| Learn and frame | Explain methods, goals, ideas and uncertainties | Teach mechanisms, inspect code/evidence, identify missing sources | Method cards and reading-log updates |
| Hypothesize | State intuition and intended practical benefit | Generate competing explanations, null hypotheses and predictions; seek disconfirming literature | Claim/evidence/assumption/prediction/falsification ledger in the relevant note |
| Critique and select | Verify key evidence and choose a representative candidate | Challenge novelty, confounders, unfair controls, feasibility and alternative explanations | Ranked shortlist and selection rationale |
| Design and approve | Understand and approve a bounded investigation | Specify controls, independent variables, validity gates, cost, stop rules and conditional follow-ups | Reviewed implementation/experiment plan |
| Develop locally | Review consequential code and changes | Implement approved scope, run local CPU checks and prepare manual job packet | Reviewed diff, tests, exact configurations and launch instructions |
| Execute and return | Approve commits/synchronization; manually run server jobs; return diagnostics | No server execution or remote-control workaround | Curated evidence with exact source/model/data/runtime identities |
| Analyze and redirect | Defend conclusions and approve the next decision | Compare predictions with observations, diagnose failures and propose bounded follow-ups | Report, limitations, negative results and updated checklist |

- [ ] For each student idea, propose at least a mechanism hypothesis, a plausible alternative and a null/no-useful-benefit explanation. Rank investigations by information gained, relevance, implementation risk and GPU cost; the student's idea is a starting point rather than a conclusion to confirm.
- [ ] Check primary literature continuously at selection, design, unexpected-result and writing stages. Use targeted questions for connected research tools or user-supplied source-linked findings; do not assume access to another application's conversations. Absence of retrieved work does not establish novelty.
- [ ] Before implementation, specify question, predictions and falsification, variables, matched controls, development/held-out populations, metrics, quality/resource thresholds, runtime/memory estimates, dependencies, approval state, stopping rules and conditional branches. Keep unchosen branches as proposals.
- [ ] Include five oral-defense questions with each serious method/design review. The student should be able to explain the problem, mathematics, consequential code, controls and limitations without AI. Record AI contributions and human verification in the relevant planning/report note; this documentation update is AI-assisted planning, not an experiment.

### Reconciled project state and reuse boundaries

- [x] Local development / manual remote-GPU workflow established. At the 4 December inspection: parent `95148ceff597a6b3a213defaabc3247f961b15c9` on `main`; GRACE `73f9826cbd4e6a73162f798d2d5e83e1be73af1c` on `qat-int4-token-reduction`; LLMC `b765ab119b8001699ab9cb78c6914ea139488833` on `fyp-integration`. Child Gitlinks match; both children were clean; hooks enabled; sync scripts passed shell syntax checks. Remote/server equality was not reverified by the agent. Recheck live state each session.
- [x] Historical archive located outside the active tree at `../historical_reference/`; archive hash matches `CODEX.md`, all 138 extracted files match, and the recorded evidence/historical-snapshot checksums pass. It remains reference-only.
- [x] LLMC's upstream base `86f564ddb1d6548b228c67a10509a4ed7264345c` is retained in fork history. The two archived patches already match committed changes in `eval_vqa.py`, `qwen2_5vl.py` and `fastv.py`; local patch replay/reversal and dependency-free API contract checks passed. Do not reapply patches or recreate a checkout.
- [x] Record prior LLMC preparation accurately: eight CPU/eight A100 tiny-model cases, 66 processor cases and three pretrained 7B full-token generations were reported complete in November. Current account/path/environment viability and benchmark scoring remain unverified; no GPU checks were repeated during familiarization.
- [x] Retain the completed [576-cap adaptation controls](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md): QAT W4/W8 means 75.77/77.37; GRACE 74.56/74.86. Shared initialization is BF16 SFT without inherited KD; strict paper-level reproduction remains unestablished.
- [x] Recognize the newer [120/120 frozen-QAT token-reduction configurations and timing study](../reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/REPORT.md), including packed W4A16, completed Video-MMMU coverage and matched VideoMME reruns. Curated metrics/audits are local; selected raw-output directories were absent locally. This is previously reported/audited evidence, not a fresh inference or raw-artifact audit.
- [ ] Reuse a control only after matching computation, source/model identities, processor, populations, prompts/scorers and execution. The newer packed image r100 mean is about 75.61, distinct from the older 75.77 control; do not silently substitute them. Preserve policy-unmatched Video-MMMU r10 rows, answer-cap limits and timing caveats.

### Choose the smallest implementation route that answers the question

| Route | When justified | Required boundary |
| --- | --- | --- |
| Direct Qwen3-VL/QAT integration | Candidate mechanics and an architecture-specific correctness contract can be established without a separate 7B benchmark | Call it method transfer/adaptation; verify bypass, semantics and measured cost against matched local controls |
| Bounded original-model/LLMC reference | A specific algorithm, cache, layer or scorer ambiguity needs an original supported implementation | Consolidate only needed helpers inside LLMC; freeze a small protocol and stop once that ambiguity is resolved |
| Broader published-table reproduction | Paper agreement or unresolved cross-task behavior becomes necessary to the research claim | Review measured pilot cost and approve scope separately; nine, 21 and 49 cells are optional levels, not automatic spending commitments |

- [ ] Choose one representative algorithm using the method matrix and student discussion. Explain why it is informative, transferable and feasible; keep a simple fallback. Do not preselect DART/FastV simply because preparation exists, or choose sparse attention solely because long-context speedups were reported elsewhere.
- [ ] For token reduction, preserve visual identity, text/boundaries, original multimodal positions, DeepStack and actual per-layer/cache counts. For sparse attention, specify vision versus decoder scope, causal connectivity, pattern construction, real sparse-kernel execution and whether KV storage changes. A dense masked implementation is a correctness diagnostic, not evidence of sparse acceleration.
- [ ] Implement cross-framework orchestration/adapters and joint protocols in parent `integration/` only when needed. Keep independent LLMC work in LLMC and framework-specific QAT changes in GRACE; use minimal child changes and preserve exact pins/upstream provenance. Do not merge their environments or replace learned QAT scales with LLMC PTQ/calibration.
- [ ] Validate no-op/dense equivalence, task parsing, finite outputs, repeated-request state, multi-token decode, actual token/connectivity telemetry and a representative/longest-input memory path before quality claims. Begin the port with images; global late-layer selection under 512-token video chunks is a separate design problem.
- [ ] Before joint training, quantify native `Q(W) + delta` versus baked `Q(W + delta)`, verify effective LoRA/scale/merger updates and optimizer state, and prevent future-answer leakage. A changed training/export computation needs separately matched controls. Cache-based inference hooks are not automatically compatible with checkpointed, cache-disabled training.

### Conditional experiments after selection and scientific approval

| Observation / uncertainty | Smallest useful next investigation | Expand or stop |
| --- | --- | --- |
| Method semantics or no-op parity fail | Local contract tests, then a bounded manual GPU smoke if needed | Stop quality evaluation until valid; retain diagnostics |
| Selector/pattern is valid but quality drops | Paired development examples stratified by detail, visual/text length and task; inspect lost information, placement and budget | Change one justified factor; reject after the agreed diagnosis budget |
| Tokens/connections decrease without useful savings | Measure vision, selector/pattern, attention/MLP, prefill, decode and request cost on one controlled device | Address the measured bottleneck or stop; do not expand merely for smaller FLOPs |
| Frozen W4 integration offers a useful tradeoff | Held-out confirmation against dense W4 and resizing/uniform/merge; match actual counts and separately measured cost | Confirm before broadening retention/layer/task coverage |
| Evidence motivates adaptation to the intervention | Joint CE-only QAT from the same SFT initialization versus sequential composition, matched data/order/updates and inference setting | Reuse unpruned control only if valid; report GPU-hours; equal updates are not equal compute |
| Claim concerns quantization-specific sensitivity | Matched precision/training controls and paired intervention effects | Existing QAT-versus-BF16 differences alone do not isolate precision |
| Specific teacher-compensation question remains | Separately reviewed KD/loss study with correct token/representation alignment | New GRACE training is optional and does not gate the immediate supervisor task |

All numerical thresholds, task counts and compute allocations remain to be chosen before confirmation. The earlier proposed 4 GPU-hour pilot / 24 GPU-hour reference ceilings are review starting points, not allocated compute. Estimate `sum(examples * measured request seconds) / 3600` plus loading/scoring overhead; the earlier 1.96-hour/two-A100 unpruned QAT run is a historical training anchor, not a joint-run prediction. Preserve development/confirmation separation and report negative findings.

### Manual execution packets and sustainable research rhythm

- [ ] Maintain GPU, CPU and thinking queues in existing notes/checklists. Prepare a few valuable, approved job packets when useful; batch independent approved variants, and keep dependent decisions separate. No automatic adaptive dispatch or infrastructure project is authorized here.
- [ ] Each GPU packet must contain experiment ID, question/prediction, approved variants and controls, parent/child source IDs, environment/model/data identities, exact manual preflight/launch/collection commands, GPU count/memory, time/GPU-hour/retry limits, validity/stop criteria, output paths and a compact return report. Request missing server diagnostics through the user. Old paths and illustrative commands are not executable contracts.
- [ ] After reviewed commits and explicit synchronization approval, preview/apply with the existing sync scripts; the user manually pulls pinned code and launches on the server. No local agent may operate that server via SSH, remote shell, services or another agent. Validate the reverse report workflow with the first reviewed server-generated compact result; preserve raw evidence server-side.
- [ ] Follow the guide's preferred rhythm as planning context: roughly 40 habitual weekday hours, up to five optional weekend hours shared across the weekend, normally protected Sunday and no waking or delaying sleep for GPUs. These are adjustable preferences, not experiment deadlines or a quota. Record early handoff overhead and failed GPU-hours before adding infrastructure.
- [ ] Use the guide's approximate 16-week arc only after checking actual supervisor/university deadlines: learning/selection and exploratory pilots first; one primary question by approximately week 5, mechanism evidence by approximately week 9, and final weeks reserved for confirmation/writing/defense. New method or policy development depends on evidence rather than the calendar alone.

**Next-session entry point:** learn one token-reduction mechanism and one sparse-attention mechanism with the student; produce source-linked worked examples and questions. Then use the student's ideas to prepare the shortlist, competing hypotheses and conditional plan for review. This update authorizes documentation only, not algorithm implementation, dependency changes or GPU execution. The [LLMC README](../reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md) records the reusable consolidation route and optional reproduction scope.

---

## Model-location maintenance — user request, 2026-12-08

- [x] Prepare a preview-first, non-overwriting Bash relocation script for the completed 576-cap CE-only LoRA-QAT and LoRA-GRACE W8 exports into `GRACE/models/Qwen3-VL-2B-LoRA-{QAT,GRACE}-W8A16`. Update the shared evaluation loader for both current config files, preserving W4, older experiments, training configs and historical evidence. CPU fixture checks passed; the real exports are absent locally, so the actual move remains a manual action on the machine holding the weights. [Commands and validation record](../reproduction/GRACE/evaluation/docs/README_w8_model_locations.md).
- [ ] Manually preview/apply the relocation and inspect generated evaluation model/processor paths on the asset machine. No server or GPU execution was performed by the agent; existing provenance guards require fresh outputs for future evaluations.

---

## Historical focus — 2026-10-12 through November; superseded where the December plan differs

The following dated checklist is preserved for evidence and earlier decisions. Its unchecked tasks, legacy workbench paths, mandatory reproduction sequence and fallback-only framing of sparse attention do not override the current focus above.

The adopted sequence is **keep the completed 576-cap configuration → learn LLMC+ and reproduce a token-only slice → incorporate a selected reducer with QAT W4 at inference → test joint CE-only QAT → analyze and branch on the results**. Positive results lead to deeper analysis and confirmation; mixed or negative results lead to a bounded diagnosis and, if needed, alternative pruning or sparse attention. The original four-arm joint-training requirement is superseded by the focused QAT comparison; new GRACE training is optional. Further image-budget expansion is deferred.

This update changes the plan, not the completed experiments. It does not launch installations or GPU jobs. The historical MMBench-bookkeeping and configuration-cleanup tasks are removed from active prerequisites as requested; their report limitations remain archived. Future compute allocation and numerical quality/resource thresholds remain to be specified before execution.

Earlier week-based checklists and dated sections below are historical. Their pending statuses do not override the evidence and priorities here. Full original-scale GRACE retraining is not a prerequisite for this approved sequence. Detailed rationale and hypotheses: [approved proposal](3_llmc_grace_proposal.md).

### Completed evidence and interpretation

- [x] Complete initial and larger-input matched SFT/QAT/GRACE pilots on two A100 40GB GPUs: [first report](../reproduction/GRACE/experiments/constrained_32k_seed42/experiment_report.md), [second report](../reproduction/GRACE/experiments/constrained_32k_b128_p100352_t2048_seed42/experiment_report.md).
- [x] Complete released-BF16-initialized W4/W8 QAT and GRACE runs and historical seven-suite evaluation: [training report](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p100352_t2048_seed42/experiment_report.md).
- [x] Complete the four-suite pinned lmms-eval comparison: [harness report](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p100352_t2048_seed42/lmms_evaluation.md). This round does not supply the remaining three suites.
- [x] Complete 35/35 native reference-replay pairs and diagnose discrepancies: [diagnosis](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p100352_t2048_seed42/re_evaluation/diagnosis/diagnosis_report.md). The paper-agreement gate remains blocked; strict reproduction is not established.
- [x] Complete fresh local inference for nine models × seven suites and review the saved-score audit: [latest report](../reproduction/GRACE/experiments/reproduction_eval_only/experiment_report.md). Formal MMBench completion bookkeeping remains pending.
- [x] Review all experiment reports and approve the next-stage design and staged reading guide.

The historical 98-token-control GRACE−QAT means are −1.16 pp at W4 and −2.20 pp at W8, with large MMStar regressions and measured gains on HallusionBench, ScienceQA and SEED. These are single-training-seed findings. Both methods start from the released BF16 SFT checkpoint, as specified in the [authors' training README](../reproduction/GRACE/README.md#1-bf16-sft-baseline). The contrast is SFT → CE-only QAT (no distillation) versus SFT → GRACE (QAT + GDKD/RCKA); the shared initialization is not a prior KD stage. Approximately 2.39 elapsed hours on two GPUs is 4.78 GPU-hours, excluding evaluation and the preceding SFT stage. Floating-point research exports do not establish packed low-bit deployment savings.

### Completed larger-budget controls and selected configuration

- [x] Create an isolated [576-token-ceiling experiment](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/README.md), preserving the released SFT initialization, W4/W8 QAT/GRACE arms, batch 128, 256 updates and 2,048 total tokens. Change maximum image area from 100,352 to 589,824 pixels.
- [x] Validate the maximum-token training/export memory path on two free A100s; document measured limits in the experiment's memory report. All four three-update checks passed at 576 visual / 2,048 total tokens; see the memory report for measured peaks and diagnostic-versus-production settings. Bounded diagnostic runs are separate from production training.
- [x] Connect the new exports to the latest seven-suite `local_native_greedy256_v1` evaluation in a fresh output tree; fix MMBench JSON histogram-key validation with regression coverage. Recovery of historical completion artifacts remains separate.
- [x] User increased the total sequence limit to **4,096** before production preparation. Added `run_memory_checks.sh`; all four 576-visual/4,096-total-token training/export checks passed (GRACE W4/W8: **31.89 GiB**, QAT W4/W8: **13.08 GiB** peak reserved per GPU). Diagnostic accumulation=2, RCKA warmup=1; production stays 64/25. Prior 2,048-token evidence is archived. The subsequent production runs and evaluation are now complete; production measurements are in the completed report.
- [x] Prepare/audit the shared 32,768-example subset: 32,767 identities shared with the old subset, one replacement, no changed conversations among common records, 99 positions changed. Mean visual count 254.64, median 260, maximum 576; total maximum 2,209, with only one example above 2,048.
- [x] Complete all four W4/W8 QAT/GRACE runs (256 updates each) and 28/28 latest local evaluation pairs. Compile the [comprehensive comparison and supervisor summary](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md): means QAT W4/W8 **75.77/77.37**, GRACE **74.56/74.86**; all improve versus old controls, but GRACE trails matched QAT by **1.22/2.51 pp**. Total adaptation launch cost **17.87 GPU-hours**; no token pruning yet.
- [x] Adopt the completed 576-cap / 4,096-total-token recipe as the next-study baseline: QAT W4 primary, QAT W8 quality reference, existing GRACE secondary. Preserve the saved manifest/order, batch 128, 256 updates and seed 42. Keep MMStar regressions visible in analysis; new KD diagnostics are conditional.

The selected native processor bounds are **4,096 / 589,824 pixels**. The ceiling is not a fixed 576-token input or proof of redundancy. Keep the processor fixed within each retention sweep and measure evaluation token distributions separately. QAT took about **1.96 hours on two A100s**, using **9.55 GiB peak reserved per GPU**: time increased **1.2–2.0%**, memory **12.7%** versus the old controls. These are training measurements, not measured inference savings.

### Video evaluation — user request 2026-10-17

- [x] Reorganize shared evaluation code by role and centralize project READMEs under `evaluation/docs/`. Preserve a checksummed source snapshot, update imports/launchers/documentation links, and retain historical experiment manifests/results. The video runner uses v2 outputs; the current image launcher uses `local_development_layout2/`. All 50 CPU regression tests passed. [Tool index and migration policy](../reproduction/GRACE/evaluation/docs/README.md).

- [x] Implement evaluation only for all ten checkpoints on local TempCompass, Video-MME and all three Video-MMMU sets. User subsequently selected **one default for every suite: 2 fps / 256 px longest side**, including TempCompass. No maximum frame count, fixed per-video token cap or tokenizer truncation. Higher resolutions use an explicit `--longest-side`; `0` explicitly selects source resolution. One `run --gpu N` command selects all 50 pairs. [Guide](../reproduction/GRACE/evaluation/docs/README_video_evaluation.md).
- [x] Validate source/checkpoint coverage, six focused tests and one-question GPU smoke runs for all ten checkpoints on one A100 40GB. Exact input hashes match across models. A separate LoRA-GRACE W4 10,997-token inference check passed beyond the saved 4,096-token training setting. No training launched. [Evidence](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/reports/video_evaluation_validation.json).
- [x] Audit the full available input populations on CPU: TempCompass mean 2,875.36 visual tokens, maximum 10,752, all 1,580 fit context.
- [x] Preserve the historical source-resolution Video-MMMU audit (261/300 overflow per set). The newly selected 256 px default projects zero context overflows; historical manifests remain unchanged.
- [x] Verify the completed/extracted Video-MME inventory: all 900 referenced videos and 2,700 questions are present; CPU checkpoint validation passed for all ten models. Updated guides and explicit `--suites videomme` commands with a fresh output base. The former 253-video gap is resolved.
- [x] Preserve the completed-data source-resolution Video-MME audit (1,623/2,700 overflows, zero first-frame/metadata probe errors). At the new 256 px default, projections across all 5,180 questions show zero context overflows, with maximum input 152,914 tokens. [Source audit](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/reports/videomme_input_audit_20261017.json), [resolution projections](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/reports/video_resolution_feasibility_20261017.json).
- [ ] Validate worst-case vanilla-8B GPU memory, then run the full five-task / ten-model matrix at the shared 256 px default. Current GPU evidence is historical smoke validation only.

### Next-session evaluation follow-up — user request 2026-10-25

Start the next evaluation session with these two requested follow-ups: **try a higher-resolution video configuration targeting 720 × 720 pixels**, and **consolidate the image/video evaluation code around lmms-eval**. This is a planning reminder; it does not change the current 256 px configuration or launch workloads. The approved LLMC+/QAT research plan remains in place.

- [ ] **720 × 720 video trial:** define the requested geometry explicitly. The user called this “720p (720px 720px)”; retain the square target as the recorded request and distinguish it from conventional 1280 × 720 video. Decide how aspect ratio and padding are handled, and record the actual dimensions after the processor's 32-pixel grid alignment rather than assuming a `720` setting produces exactly 720 × 720.
- [ ] Keep 2 fps, temporal patching and the current suite populations fixed for the resolution comparison, including the exclusion of VideoMME's 900 long questions. Recompute full-population visual/text token and native-context estimates on CPU, then check representative and largest inputs for GPU memory before expanding the run. Higher resolution is a separate protocol/output directory; retain the existing 256 px results as the baseline.
- [ ] Compare the 256 px and higher-resolution profiles using accuracy, visual tokens per sampled frame and per question, text-input tokens including timestamps, peak memory and elapsed time. Image/video token-count comparisons must state their different spatial and temporal policies. Use the [master suite table](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/reports/master_suite_tokens.md) and [latest completed/partial video audit](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/reports/video_token_rates_20261023.md) as the starting evidence.
- [ ] **lmms-eval consolidation:** inventory the existing pinned harness, model adapter and available image/video tasks, then choose and pin the migration target. Reuse lmms-eval's task definitions, dataset loading, prompt construction, evaluation and result aggregation where compatible. Aim for one clear evaluation entry point and shared configuration for suites, models, GPU, resolution and population selection, reducing duplicated wrappers and bespoke evaluator code.
- [ ] Validate the harness migration against a bounded sample of the existing 256 px protocol first: compare question IDs/splits, prompts, frame selection, processed grids, input-token counts, scoring/metrics and saved outputs. Document intentional differences instead of silently adopting harness defaults. Preserve useful recovery and audit behavior: skip certified completions, resume validated predictions, record failures, and retain source/model/protocol provenance and token accounting.
- [ ] After the shared lmms-eval path is validated, retire redundant active code and update commands/documentation while keeping frozen historical implementations and results reproducible. Keep the harness migration and the 720 × 720 resolution change separately identifiable in reports.

### 1. Complete bounded integration checks alongside toolkit learning

- [ ] Compare the native QAT W4 checkpoint and merged/baked export on fixed development inputs; measure logits, CE and predictions so sequential and joint comparisons use the same verified computation.
- [ ] Verify full-tensor scale/merger updates and optimizer state before interpreting joint-QAT compensation. If a correction changes computation, create matched corrected controls separately and preserve the completed baseline.
- [ ] **Only if returning to KD:** extend export checks to GRACE and inspect CE/GDKD/RCKA gradients, beta saturation and teacher suitability before selecting one loss diagnostic.

LLMC+ learning/reproduction and inference-only composition can proceed independently of native training checks. Historical bookkeeping recovery and documentation cleanup are no longer active prerequisites; KD diagnostics do not block CE-only QAT.

### 2. Learn LLMC+ and reproduce a selected token-only slice

**2026-11-24 decision:** use Qwen2.5-VL-7B as the published reference before porting to Qwen3-VL-2B, replacing the LLaVA proposal. Exact table/page locations and execution details are in [Step 1 of the reproduction plan](../reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md#1-agree-on-the-experiment-we-will-reproduce). Source/environment preparation and tiny CPU/A100 smoke validation are complete as of 2026-11-26; pretrained 7B smoke checks are also complete; dataset/scorer contracts and benchmark workloads remain pending.

- [x] Inspect the user-supplied [LightCompress](https://github.com/ModelTC/LightCompress) clone and pin the working checkout to latest upstream `main` observed on 2026-11-24, **`86f564ddb1d6548b228c67a10509a4ed7264345c`**. Preserve the original v1.5.0 (`04eeca15ce0e89a95fc8548fa4d33ff2fefb54ba`) audit as a [frozen historical reference](../reproduction/llmc_token_only/historical/README.md). [History/config evidence](../reproduction/llmc_token_only/reports/upstream_provenance.md) establishes provenance; exact author experiment identity remains unconfirmed.
- [x] Rebase/save/apply the same two-file Qwen2.5 evaluator/processor compatibility fixes and refresh the patch SHA256 plus all 372 active parent-tree source hashes. [Manifest](../reproduction/llmc_token_only/manifests/software.json). Source integrity, patch replay, historical-snapshot and CPU contract checks passed; core reducer algorithms/configs are unchanged and real inference remains untested.
- [x] **2026-11-26:** Built and locked isolated **`conda activate llmc`** (Python 3.11.13, torch 2.6.0+cu124, Transformers 4.51.3, qwen-vl-utils 0.0.11, evaluator v0.3.5 at full Git commit; package metadata says 0.3.4). `pip check`, full LLMC/seven-suite utility imports, eight CPU and eight A100 BF16 eager/SDPA model/cache cases pass. Added a cache-safe FastV probe patch, compatible PyArrow pin and reproducible Decord metadata correction; excluded unused qtorch after an import-stack abort. Source/patch integrity and unchanged `grace` package lists verified. [Environment report, lock and rebuild instructions](../reproduction/llmc_token_only/reports/environment.md). The model follow-up is recorded below; dataset/scorer contracts and paper reproduction remain pending.
- [x] **2026-11-26 model follow-up:** Staged and SHA-verified Qwen2.5-VL-7B-Instruct revision `cc594898137f460bfe9f0759e9844b3ce807cfb5` under `llmc_token_only/model/`; actual LLMC wrapper/evaluator use the same local checkpoint. Three A100 BF16 full-token generations pass (285/2014 evaluator visual tokens; 266 on the model input path), with exact CPU-grid agreement and 16.30 GiB peak allocated memory for these smoke cases. Saved pre-download cache/disk inventory, all model/tokenizer/processor/template identities, 66 processor cases and provisional 256–2048 evaluation policy. Exact author checkpoint/pixel settings remain unresolved as M1/P1; dataset/scorer contracts and benchmarks remain pending. [Model setup and evidence](../reproduction/llmc_token_only/model/README.md).
- [ ] Learn the model/configuration/selector/evaluation path and write a local usage guide with full-token and reducer commands, configuration fields, output locations, insertion-layer numbering, and retained-versus-removed fractions.
- [ ] Distinguish token reduction from the toolkit's quantization/calibration path; preserve our existing QAT weights and scales during later composition.
- [ ] Freeze the reproduction manifest: LLMC+ v2, Qwen2.5-VL-7B checkpoint/processor and paper-compatible image limits, datasets, metrics, prompts, decoding, attention backend and exact pruning semantics. Resolve Qwen2.5-specific dependency/evaluator requirements in the isolated environment.
- [ ] Survey GPU availability, profile batch-one representative/longest inputs and estimate evaluation GPU-hours before expanding. Repeat the availability survey before later GPU workloads.
- [ ] Validate the variable-token Qwen2.5-VL-7B reference, then FastV and DART at nominal 33.3%, 22.2% and 11.1% retention: seven configurations targeting **Table 5's bottom model block** ([PDF page 5](../2508.09981v2.pdf#page=5)); individual references are in **Appendix C, Table 17** ([PDF page 16](../2508.09981v2.pdf#page=16)). Preserve the paper's fifth-layer placement after resolving hook numbering, and report actual K/N. Do not apply our later Qwen3-VL 576 cap to this reference.
- [ ] Complete the **49-cell** selected reproduction: seven baseline cells plus both 33.3% configurations first (**21 cells**), then both 22.2% and 11.1% configurations (**28 more**). Re-estimate costs from Qwen2.5-VL pilot measurements; a 21-cell stopping point remains partial.
- [ ] Evaluate GQA, MMBench EN, MME, POPE, TextVQA, VizWiz and ScienceQA with the paper's definitions. Label reduced coverage as partial reproduction; predeclare per-suite tolerances before observing results.
- [ ] Record scores, actual tokens, latency and memory, plus bounded detail/multi-turn diagnostics. Explain the selected method before porting it to Qwen3-VL.

### 3. Incorporate LLMC+ token reduction with the completed QAT W4 checkpoint

- [ ] Recheck toolkit support at the pinned commit; map the reducer onto Qwen3-VL spatial merging, multimodal positions, masks, cache handling and DeepStack injection.
- [ ] Verify retention **1.0** matches the original QAT W4 outputs within a declared numerical tolerance; preserve the existing quantized computation rather than substituting PTQ.
- [ ] Screen one reducer at retained fractions **1.0, 0.75, 0.50 and 0.25**, with random or uniform spatial selection at matched counts. Choose the reducer/layer/budget on development data.
- [ ] Keep the **576 visual ceiling / 4,096 training-token cap** and native processor fixed. Log actual before/after counts, selection overhead, vision/prefill/decode/end-to-end time and memory against the dense FlashAttention 2 baseline.
- [ ] Confirm selected comparisons on all seven existing suites plus separate OCR/document diagnostics; preserve the existing seven-suite mean and evaluation policy.
- [ ] Analyze inference-only viability before a full joint run. Use QAT W8 as the quality reference; BF16 and existing GRACE sweeps are optional targeted comparisons, not a required five-model matrix. Unequal native processor budgets do not isolate precision effects.

### 4. Test sequential composition against joint CE-only QAT W4

- [ ] Finalize falsifiable hypotheses, development/held-out splits, one reducer/layer/budget, quality-loss/task guardrails, a minimum useful measured resource gain and total GPU-hour allocation.
- [ ] Validate causal selection without future-answer leakage, text/answer preservation, original positions/cache, finite losses, memory, scale/merger updates and export behavior.
- [ ] Train B from the same released BF16 SFT initialization with matched saved data/order, seed, trainable scope, optimizer, batch 128 and 256 updates; reuse completed A if computation/protocol is unchanged. Any extra continuation training requires a matched continuation control.

| Arm | Training tokens | Objective | Evaluation |
| --- | --- | --- | --- |
| A: completed QAT W4 | Full | CE-only QAT | Full and selected pruning budget |
| B: joint QAT W4 + reducer | Pruned | CE-only QAT | Selected budget; full-token diagnostic |

- [ ] Compare B versus inference-pruned A at the same retention budget for adaptation benefit; compare both with full-token A for the quality/resource trade-off. Equal updates establish equal exposure, not equal compute; report measured GPU-hours.
- [ ] Add new GRACE arms only if a specific hypothesis motivates them after this study. Then validate teacher/student answer identity and retained-token RCKA correspondence and compare pruned GRACE directly with B.

### 5. Analyze results and choose the next branch

- [ ] Compile unpruned A, inference-pruned A, matched-count random/uniform selection and B in one report: task scores, seven-suite mean, separate detail/multi-turn diagnostics, actual token distributions, latency components and peak memory.
- [ ] Preserve MMStar categories and HallusionBench grouped metrics; stratify by original visual count and text length. Use grouped paired evaluation uncertainty and distinguish it from training-seed variation.
- [ ] **If the quality/resource trade-off improves:** expand analysis and held-out confirmation; prioritize paired seeds, detail/multi-turn robustness, a bounded layer/retention sweep and then QAT W8. Connect observed gains to activation distortion, selection stability and measured bottlenecks.
- [ ] **If only inference-only composition helps:** retain that simpler result; investigate the absence of joint-training gain with one focused diagnostic.
- [ ] **If quality deteriorates:** diagnose lost detail, selection, placement and quantization sensitivity; change one factor or test one alternative pruning/merging rule at a time.
- [ ] **If theoretical savings do not yield actual savings:** profile selector/backend, vision, attention and MLP costs before expanding methods or training.
- [ ] **If bounded token-reduction attempts remain ineffective:** assess an alternative pruning method or sparse attention on the same QAT W4/576-cap control. Specify vision-encoder versus language-model scope, preserve causality and compare actual sparse execution with dense FlashAttention 2 at matched measured resources.
- [ ] Retain negative results, stop branches without useful benefit, and keep image-budget expansion separate and conditional on evidence.
- [ ] Validate export equivalence, packing and supported low-bit kernels before claiming deployed weight-storage savings or combined low-bit acceleration; token and attention sparsity alone do not establish those claims.

### 6. Study theory before implementation and during job waits

- [ ] Follow the [reading guide](llmc_qat_reading_guide.md), prioritizing LLMC+/FastV/DART mechanics, Qwen3-VL integration, LSQ/export arithmetic and pruning/quantization interaction (H1/H2/H4 in the proposal).
- [ ] Compare the already identified related work with our weight-only LoRA-QAT setting before asserting novelty; distinguish authors' findings from local evidence.
- [ ] Produce the reproduction manifest, toolkit usage guide, QAT/reducer integration map and quantization/export arithmetic note before joint training.
- [ ] Study DKD/CKA correspondence and gradient interaction only as required for the optional KD extension; study sparse connectivity, causal patterns and kernel overhead for the alternative-attention branch.
- [ ] Maintain a claim/assumption/prediction/falsification ledger and connect each analysis to a hypothesis.

---

## A. Foundation (Before Deep Reads)

> Goal: Build KD vocabulary so deep reads go faster.
> Refer to: `initialization_plan.md` Section 3.1 Topic A

- [X] Skim one KD survey for vocabulary grounding (pick one):
  - Option A: Xu et al. 2024 "A Survey on Knowledge Distillation of LLMs" (arXiv:2402.13116) — most comprehensive LLM KD survey
  - Option B: Shinde et al. 2025 "A Survey on Efficient Vision-Language Models" (arXiv:2504.09724) — has dedicated VLM KD section
  - Focus on: logit-based vs feature-based vs relation-based KD, temperature scaling, on-policy vs off-policy, forward vs reverse KL
  - Time budget: ~2-3 hours

---

## B. Deep Reads (Priority Order, ~3-4 Hours Each)

> Goal: Evaluate Tier 1 candidates using the Section 4.2 rubric.
> For each paper: read paper, check repo, fill one row of the comparison table (Section G below).
> Refer to: `initialization_plan.md` Sections 4.1-4.5, `literature_review/candidate_papers.md` Tier 1

### B1. DistiLLM-2 (ICML 2025 Oral, top 1%)
- [X] Read paper: https://arxiv.org/abs/2503.07067
- [X] Check repo: https://github.com/jongwooko/distillm-2
  - [X] Verify 4xA100 training configs exist
  - [X] Check VLM distillation scripts (LLaVA-7B -> TinyLLaVA)
  - [!] Review open/closed issues for reproduction problems (Issues section does not exist)
  - [X] Check dependencies (requirements.txt / setup.py)
- [~] Fill extraction template (Section 4.5) in `literature_review/deep_reads/distillm2.md`
- [X] Fill comparison table row (Section G below)
- **Why first:** Hardware confirmed (4xA100 explicit), ICML Oral, VLM tested

### B2. LLaVA-MoD (ICLR 2025)
- [X] Read paper: https://arxiv.org/abs/2408.15881
- [X] Check repo: https://github.com/shufangxun/LLaVA-MoD
  - [!] Search Issues for "GPU", "A100", "4" to find community GPU reports -- Need 16 GPUs to run, 4 GPU will return OOM error.
  - [!] Check TRAIN_EVAL.md for GPU requirements
  - [X] Verify teacher-student configs (Qwen-1.5-7B -> 0.5B/1.8B)
  - [X] Check training data requirements and accessibility
- [~] Fill extraction template in `literature_review/deep_reads/llava_mod.md`
- [X] Fill comparison table row
- **Why second:** Highest VLM-KD stars (227), Qwen family, ICLR 2025

### B3. GRACE (ICML 2026)
- [~] Read paper: https://arxiv.org/abs/2601.22709
- [X] Check repo: https://github.com/ForeverBlue816/GRACE
  - [X] Check if 16xA100 can be reduced (DeepSpeed configs, batch size args)
  - [X] Verify Qwen2-VL-7B -> Qwen2-VL-2B scripts
  - [X] Check QAT integration (relevant to Phase 4 compression-during-distillation)
- [~] Fill extraction template in `literature_review/deep_reads/grace.md`
- [X] Fill comparison table row
- **Why third:** KD+QAT unified — directly aligns with Phase 4 vision. Most recent top venue.

### B4. LLaVA-KD (ICCV 2025)
- [X] **First:** Check if training code has been released at https://github.com/Fantasyele/LLaVA-KD
  - If YES -> proceed with deep read
  - If NO -> skim paper only, note as blocked, revisit in Week 3
- [~] Read paper: https://arxiv.org/abs/2410.16236
- [X] Check repo (if code available):
  - [!] Verify training scripts for Qwen 7B -> 0.5B/1.5B
  - [!] Check GPU requirements (paper used 8x L40s)
  - [!] Review 13 open issues for reproduction problems
- [X] Fill extraction template in `literature_review/deep_reads/llava_kd.md`
- [X] Fill comparison table row
- **Why fourth:** Most "textbook" VLM-KD, but training code availability is uncertain

### B5-B8. Remaining Tier 1 (Only If Top 4 Don't Yield 2-3 Strong Candidates)
- [X] CompoDistill (ICLR 2026) — https://arxiv.org/abs/2510.12184 / https://github.com/ptkjw1997/CompoDistill
(Skip for now)
- [/] Mini-InternVL — https://arxiv.org/abs/2410.16261 / https://github.com/OpenGVLab/InternVL
- [/] Align-KD (CVPR 2025) — https://arxiv.org/abs/2412.01282 / https://github.com/fqhank/Align-KD
- [/] EPIC (NeurIPS 2025) — https://arxiv.org/abs/2510.00515 / https://github.com/ZichenWen1/EPIC

---

## C. Scoring and Comparison

> Refer to: `initialization_plan.md` Section 4.2 Step 2

- [X] Complete comparison table (Section G) for all deep-read candidates
- [X] Calculate weighted scores:
  - Community traction (stars + citations + forks): **x3**
  - Repo reproducibility (code + configs + weights + README): **x3**
  - Setup adaptability (supports 7-8B -> 0.5-2B): **x2**
  - Compute fit (runs on 4xA100): **x2**
  - Recency + venue: **x1**
  - Benchmark breadth: **x1**
- [X] Rank candidates by total score
- [X] Identify top 2-3 for smoke test

---

## D. Smoke Tests — SUPERSEDED

> Baseline selected as GRACE after PhD candidate discussion (2026-08-20).
> Smoke testing will be done on GRACE only, as part of Phase 2 (see Immediate Steps below).

## E. Mentor Deliverable — COMPLETE

- [x] Discussed candidates with PhD candidate (2026-08-20)
- [x] GRACE selected as baseline — rationale documented in `have_done.md`

---

## F. Tracking Artifacts

> Refer to: `initialization_plan.md` Sections 4.4-4.5, Section 6

- [ ] Create `literature_review/reading_log.md` — one entry per paper with triage decision
- [ ] Create `literature_review/deep_reads/` folder with one .md per deep-read paper (Section 4.5 template)
- [ ] Start `literature_review/taxonomy.md` — categorize methods encountered:
  - Logit-based (forward KL, reverse KL, skew KL, JSD)
  - Feature-based (intermediate layer alignment, MDist)
  - Relation-based (RDist, attention alignment)
  - Architectural (MoE injection, cross-modal)
  - Combined (KD + QAT, KD + pruning)
  - Self-distillation vs teacher-student

---

## G. Comparison Table

| Metric | <span style="color:green"> DistiLLM-2 | <span style="color:red">~~LLaVA-MoD~~</span> | <span style="color:lime"> GRACE | <span style="color:yellow">LLaVA-KD</span> | <span style="color:yellow"> ComboDistill | TinyLlaVa | <span style="color:orange">KDFlow (AI-filled)</span> |
|--------|:----------:|:---------:|:-----:|:-----:|:----:|:----:|:----:|
| Reported GPU usage in paper | <span style="color:yellow"> 4xA100 (80GB) | <span style="color:red"> 16xA100 (80GB) | <span style="color:red"> 16xA100 (64GB) | <span style="color:red"> Not available | <span style="color:red"> 8xL40S (48GB) |Not specified| <span style="color:red"> 8xH20 (paper); scripts assume 8 GPUs. Colocate mode may reduce count but untested on 4 GPUs.</span> |
| Fits on 4xA100 (40GB each)? | DistiLLM-1 <span style="color:green">CONFIRMED</span> fits - <span style="color:lime">SHOULD FIT</span> for DistiLLM-2 | <span style="color:red">**NO**</span> - from Issue page | <span style="color:yellow">**UNCONFIRMED**</span>. There might be configurations that support 4xA100, trade-off for runtime and possible performance disrepencies | <span style="color:yellow">**UNCONFIRMED**</span>. There might be configurations that support 4xA100 | <span style="color:yellow">**UNCONFIRMED**</span>. There might be configurations that support 4x100 |Customizable| <span style="color:red">?</span> Scripts assume 8 GPUs. Colocate mode swaps teacher/student on GPU (time-sharing), so VRAM per model is lower, but **no 4-GPU example exists**. The MoE teacher (3B active) + 4B student is small enough per-model, but framework overhead (SGLang server + FSDP) is unknown on 4 GPUs.|
| GitHub stars |70|227|214|134|9|1000+|236|
| Last commit date |Jun 10 2025|Oct 23 2024|15 Aug 2026|14 Oct 2025|4 Jul 2026|26 Mar 2026|Jul 2026|
| Open/total issues | Blocked |3/27|0/1|13/14|2/2|109/186|0/8 (all closed)|
| Forks |8|17|5|9|0|103|17|
| Venue + year | ICML 2025 Oral | ICLR 2025 | ICML 2026 | ICCV 2025 | ICLR 2026 |Arxiv|arXiv 2026 (no venue)|
| Citations |62|65|6 (Just released a month ago)|57|10|268|Low (preprint)|
| Training scripts? | Yes | Yes | Yes | Yes (with Issues) |Yes|Yes|Yes|
| Teacher-student configs? |Llava-7B -> TinyLlava-1.5B|Qwen1.5-7B -> Llava-MoD-2B|Qwen3-VL-8B -> Qwen3-VL-2B |<span style="color:red">?</span>|Qwen1.5-4B -> Qwen1.5-1.8B |Foundational Code for Small-scale VLMs, not entirely for KD|Qwen3-VL-30B-A3B -> Qwen3-VL-4B (only VLM config; user in issue #9 ran 8B->2B unofficially)|
| Pre-trained weights? |No|Yes|Yes|Yes|Yes|Yes|No|
| Supports 7-8B -> 0.5-2B? |Yes|Yes|Yes|Student: 0.5-1.5B, Unknown teacher|Original supports 4B->1.5B|Yes(?)|Not in examples (only 30B-A3B->4B). User-reported 8B->2B in issues.|
| Dependencies reasonable? |Yes|Yes|Many irregular libraries|Yes|Yes|Yes|Reasonable but fragile — SGLang version-sensitive (v0.5.9 causes silent VLM training failure, must use >=0.5.10)|
| Training data accessible? |Yes|Yes|Yes|No|Yes|Yes|Yes (lmms-lab/llava-critic-113k on HuggingFace)|
| Number of benchmarks |2|7|13|10|8+|8+|1 (AlpacaEval 2.0 in paper; 0 VLM benchmarks)|
| README quality |Excellent|Excellent|Excellent|Decent|Decent|Excellent|Good setup/install docs, but weak on evaluation results and VLM documentation. No benchmark tables.|
| Known reproduction issues? |Unknown|Minor|No (Very new)|Training code references local path that was not found in the repo|Sequence length mismatches |Many open issue|**CRITICAL:** Issue #9 — Qwen3-VL trains "blind" (no vision) with sglang 0.5.9, producing garbage output with normal-looking loss curves. Fixed in sglang >=0.5.10. Also: CUDA 12.4 install issues (#6), multimodal dataset crash (#12).|

### Weighted Scores (1-5 each, multiply by weight)
zdml,
| Criterion | Weight | DistiLLM-2 | LLaVA-MoD | GRACE | LLaVA-KD | _Candidate 5_ |
|-----------|:------:|:----------:|:---------:|:-----:|:--------:|:--------------:|
| Community traction | x3 | | | | | |
| Repo reproducibility | x3 | | | | | |
| Setup adaptability | x2 | | | | | |
| Compute fit | x2 | | | | | |
| Recency + venue | x1 | | | | | |
| Benchmark breadth | x1 | | | | | |
| **Total** | | | | | | |

---

## Timeline

### Phase 1 (COMPLETE): Literature Review + Baseline Selection — Weeks 1-2, ~20 hours actual
### Phase 2 (CURRENT): GRACE Analysis + Reproduction — Weeks 2-8

| Task | Target Week | Hours Est. |
|------|:-----------:|:----------:|
| 2.1 GRACE paper deep analysis | Week 2 | ~6-8 |
| 2.2 Codebase understanding | Week 2 | ~6-8 |
| 2.3 Environment setup + smoke test | Week 2-3 | ~5-8 |
| 2.4 Gaps & takeaways | Week 2-3 | ~2 |
| Abbreviated training run | Week 3 | ~8-12 (mostly GPU) |
| Full reproduction | Week 4-5 | ~16-24 (mostly GPU) |
| Ablation verification | Week 5-6 | ~12-16 (mostly GPU) |
| Results analysis + documentation | Week 6-7 | ~4-6 |
| **Total Phase 2** | **Weeks 2-7** | **~60-86** |

See `2_reproduction_plan.md` for full technical detail on each step.

---

## Historical focus: Week 2 (Aug 21-27)

**Phase 2: GRACE Analysis & Reproduction.** See `2_reproduction_plan.md` for full technical detail.

> PhD advisor guidance (Week 0): Select one baseline, reproduce thoroughly. Do not study every paper in depth.
> Week 2 goal: Analyse GRACE in detail (both KD and QAT paths), understand the codebase, begin reproduction.

### 2.1 GRACE Paper Deep Analysis (~6-8 hours)

> Goal: Understand how GRACE works end-to-end, both paths, well enough to read and modify the code.

- [ ] **Path A: Knowledge Distillation only** (BF16 student)
  - [ ] Understand GDKD: DKD decomposition (TCKD + NCKD) + confidence gating
  - [ ] Understand RCKA: visual token Gram matrices → CKA alignment
  - [ ] Understand adaptive IB controller: dual ascent, EMA smoothing, β dynamics
  - [ ] Understand total loss: L_total = L_CE + β·L_GDKD + ω·L_RCKA
- [ ] **Path B: KD + QAT** (INT4/INT8 student)
  - [ ] Understand group-wise LSQ: scale initialization, fake quant, STE
  - [ ] Which layers quantized (LLM linear) vs. BF16 (vision encoder, projector, LM head)
  - [ ] How QAT loss interacts with KD components
- [ ] **Prerequisite concepts** (skim as needed, not full deep reads):
  - [ ] DKD (Zhao et al., CVPR 2022) — TCKD/NCKD decomposition, why β_DKD > α
  - [ ] CKA (Kornblith et al., ICML 2019) — HSIC, why it works across different hidden dims
  - [ ] LSQ (Esser et al., 2019) — learned step sizes, STE gradient flow
  - [ ] Information Bottleneck (Tishby et al., 2000) — IB framing basics
- [ ] Summarize findings in `literature_review/deep_reads/grace.md`

### 2.2 GRACE Codebase Understanding (~6-8 hours)

> Goal: Map every component in the code to the paper's equations. Know what to change for our hardware.

- [ ] Read `grace_modules.py` — GDKD, RCKA, IB controller (map to eqs 1-13, 20)
- [ ] Read `qat_modules.py` — LSQ fake-quant, save hooks (map to eqs 14-17)
- [ ] Read `train_qwen_grace.py` — training loop, loss combination, optimizer setup
- [ ] Read SLURM scripts — env vars, DeepSpeed config, hardware assumptions
- [ ] Read data loading code — ShareGPT4V format, image paths
- [ ] Identify all changes needed for 4xA100 40GB

### 2.3 Environment Setup & Smoke Test (~5-8 hours)

> Goal: Working environment that can load models and run 1 training step.
> If full setup is blocked by hardware, apply memory-saving techniques or reduce model sizes.

- [ ] Clone repo, create conda env, install dependencies
- [ ] Download models: Qwen3-VL-2B (student, ~4GB) + Qwen3-VL-8B (teacher, ~16GB)
- [ ] Download ShareGPT4V data — **check storage first** (hundreds of GB for images)
- [ ] Adapt SLURM scripts to local 4xA100 setup (remove module loads, fix paths)
- [ ] Create DeepSpeed config for 4xA100 40GB (ZeRO-2, gradient checkpointing)
- [ ] Run 1-step smoke test — does it start? What's the GPU memory usage?
- [ ] If OOM, apply in order:
  1. Gradient checkpointing
  2. Batch size = 1 per GPU
  3. ZeRO-3
  4. Teacher CPU offloading
  5. Smaller teacher (Qwen2-VL-7B or even 2B self-distill)
- [ ] Verify all loss components produce non-zero values
- [ ] Document working configuration: batch size, ZeRO stage, memory per GPU

### 2.4 Gaps & Takeaways (~2 hours)

> Goal: Capture early observations for thesis writing and Phase 3-4 planning.

- [ ] Note discrepancies between paper description and code implementation
- [ ] Note potential improvement directions
- [ ] Document hardware adaptation decisions and their expected impact

---

## UPCOMING: Week 3+ (Reproduction Runs)

> These activate once Week 2 setup is confirmed working. Detailed plan in `2_reproduction_plan.md` Phases 2C-2E.

- [ ] **Abbreviated run**: ~10% data, few hundred steps — validate loss curves, β trajectory, training stability
- [ ] **Full reproduction**: Qwen2-VL 7B→2B, BF16 (KD only) + INT4 (KD+QAT), 3 epochs each
- [ ] **Evaluation**: 8 benchmarks from paper Table 5 — compare with paper's numbers
- [ ] **Ablation verification**: Table 3 component ablation on at least 3 benchmarks

---

## Phase 1 Status: COMPLETE

Phase 1 (Literature Review + Baseline Selection) is now complete as of 2026-08-20.
- **Selected baseline:** GRACE (ICML 2026)
- **All comparison table rows filled** (Section G above)
- **Decision documented** in `have_done.md`
- Smoke tests (Section D) and mentor deliverable (Section E) are superseded by the GRACE decision

## 2026-09-13: Matched constrained comparison

> Historical checkpoint. Training/evaluation subsequently completed; see the current-focus section revised 2026-10-12. Unverified items such as distributed-resume validation are not automatically marked complete.

The current user-approved development candidate uses Qwen3-VL-8B → 2B on
two A100 40GB GPUs. This dated scope supplements the older setup checklist.

- [x] Create matched SFT/QAT/GRACE LoRA launchers: 32,768 examples, one epoch,
  micro-batch 1, global batch 64, 1,024 total tokens, 50,176 maximum pixels.
- [x] Share adapter/projector training, optimizer groups, subset manifest and
  recipe checks; implement teacher-free CE baselines in the shared trainer.
- [x] Fix processor tokenizer limits and Transformers `SizeDict` pixel updates.
- [x] Add CPU data preflight, profile mode, native checkpoint/resume state,
  memory/time budget pauses and final merged exports.
- [x] Pass 12 constrained CPU tests plus 7 existing DKD/resume tests; validate
  preparation and reload of eight real ShareGPT4V examples without GPUs.
- [ ] Prepare the full fixed subset and profile all three methods on two GPUs.
- [ ] Verify distributed resume, peak memory, finite losses and runtime budget.
- [ ] Run the three matched experiments and evaluate the same held-out tasks.
- [ ] Decide whether this configuration is a useful development baseline before
  attempting LLMC+ integration; no performance ranking has been established.

Commands, deviations and evaluation protocol:
[constrained run guide](../reproduction/GRACE/qwen-vl-finetune/scripts/README_constrained.md).

## 2026-09-25: Recover GRACE evaluation protocol

> Historical checkpoint. Native reference replay and fresh local inference subsequently completed, with paper-agreement and artifact-completion limitations recorded above. Live standard-protocol judging remains separate pending work.

- [x] Audit arXiv v5 Table 6 / D.4 and archive exact upstream commit/source.
- [x] Add all-seven author-script replay without training pixel caps.
- [x] Add isolated standardized protocol; fix MMMU second-import credentials, open-question prompt and typed open-answer scoring.
- [x] Add per-suite ±3/±5/±8 pp acceptance checks, provenance and CPU regression coverage.
- [ ] Run GPU smoke/full reference evaluations; launch was declined this session.
- [ ] Configure and execute live HallusionBench/MMBench judges for the standard protocol.
- [ ] Resolve author README/script conflict and verify all five reference rows against Table 6.

Evidence and commands: [protocol recovery guide](../reproduction/GRACE/evaluation/docs/README_paper_protocol.md).
