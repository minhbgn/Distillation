# FYP To-Do Plan

**Created:** 2026-08-14 (Week 1)
**Last updated:** 2027-01-01 (Asia/Singapore)

**1 January · EXP-029D overnight r5 rerun prepared.** [Comparison contract and manual handoff](../integration/exp029d/README.md). The user accepts a separate session and a 6–7 hour budget to match the EXP-029C runtime at r5.

- [x] Added explicit per-stage retention, the same C schedule, shared DeepStack release behavior, paired BF16 probes on TempCompass 0 and comprehension 224, runtime breakdowns, both clocks and scored reporting. Passed 53 local CPU tests, preview and launcher checks. Added the future comparison rule to [AGENTS.md](../AGENTS.md).
- [ ] After approved synchronization and operator resource checks, run the three pruned deployments on GPUs 2 and 4 within seven cumulative hours. The C rounds alone took about 6 h 50 min. Preserve checkpoints if time runs out.
- [ ] Verify all 2,550 natural answers, 15 score cells and paired probes. Compare accuracy, model and wall time, retention, peak memory and KV against C. Review any differences from the old r5 outputs before publication.

**1 January · EXP-029B+C results reviewed.** [Analysis and replay](../integration/exp029b/review/README.md) · [Six-pass report](../integration/exp029b/reports/exp029bc_full_r10_850_01/summary.md). Closes the combined evaluation and the r5 threshold review below.

- [x] Verified both scored bundles locally. All 5,100 B+C predictions and 30 score cells are accounted for. Full → r10 → earlier r5 correct counts were 475 → 448 → 418 for BF16, 466 → 451 → 417 for QAT W8A16 and 466 → 436 → 418 for W8A8. Only r5 clearly exceeded the proposed two-point loss versus each own full control across all three deployments.
- [x] Reviewed the apparent r10 advantage over r5. Extra selection cost offsets much of the r5 decoder saving. Preparation wait and vision dominate the remaining cross-session difference. Keep BF16 r10 as the uniform pruned speed reference and QAT r10 as the sequential research control. No matched aggregate throughput claim.
- [ ] Discuss the quality floor, memory constraint and next priority with the supervisor. A post-hoc short-full / long-r10 split recovers 27 BF16 and 20 QAT answers versus uniform r10, but perfectly separates suites here. Consider an untouched-video length test before training, or the conditional EXP-031 pilot if W4 is the priority. No new execution or training approved.

**30 December · EXP-031 quantization threshold proposed.** [Design and decision rules](exp031_quantization_threshold.md). Keep EXP-029B+C first and unchanged.

- [x] Design the same-source BF16, PTQ W8A16 and PTQ W4A16 comparison at full context and adaptive r10. Separate the extra pruning loss at W4 from the loss already present at full context.
- [ ] Review EXP-029B+C, the proposed two-point tolerance, deployment constraints and ten-question pilot budget before implementation. Require a measured speed or capacity benefit before scaling. W2, the frozen QAT W4 comparison and joint training remain conditional. No new execution approved.

**30 December · EXP-029B + C combined evaluation.** [Launch and validation](../integration/exp029b/README.md). This supersedes the standalone launch below for the six-way comparison. Keep the completed EXP-029 r5 evidence separate.

- [x] Prepare a single resumable 24-hour run covering BF16, optimized QAT W8A16 and retained LightCompress SmoothQuant W8A8 at full context and adaptive r10. Report model speed and accuracy differences against fresh BF16 and the pruning effect within each precision. Local checks passed for 46 CPU tests, both previews and both synthetic reports.
- [ ] Review and synchronize after approval. Keep B+C2+D fixed across all six passes. If a new video scheduler is intended for these measurements, review the EXP-030 CPU pilot and validate any change before launching. Avoid running the pilot concurrently.
- [x] Combined run returned at `04e8c29`. Verified 5,100 natural predictions, 30 score cells and the numeric bundle. Reviewed length changes, actual retention, accuracy loss and speed on 1 January.

**30 December · EXP-029B revised to three unpruned evaluations.** [Launch and validation](../integration/exp029b/README.md). One fresh BF16 SFT pass supplies both comparisons. The historical model checkpoint is unchanged but video execution changed.

- [x] Prepare one pass each for BF16, optimized QAT W8A16 and LightCompress W8A8. Each GPU handles the same 425 questions across models. Measure continuous model time and wall time, then score the 2,550 natural answers. Local preview, 32 CPU tests and synthetic bundle verification passed.
- [ ] Review source synchronization, data use and the proposed 18-hour cumulative limit per GPU before manual execution. Verify the returned report. Keep cross-session r5 model ratios labeled as estimates.

**30 December · EXP-029 scored r5 review complete.** [Results table](../experiments/log.md#exp-029-v2-scored-results) · [Scored report](../integration/exp029/reports/exp029_r5_scored_850_01/summary.md).

- [x] Verified the returned numeric bundle locally. Both matched pruned BF16 controls and LightCompress W8A8 scored 418/850 (49.18%). QAT W8A16 scored 417/850 (49.06%). Output lengths differed, so both aggregate speedups remain withheld.
- [ ] Discuss the 4.00 percentage point gap between QAT r5 and historical EXP-019 adaptive r10. The pipeline changed and the matched degradation threshold remains open.

**30 December · EXP-030 video preparation and EXP-029 in progress.** The operator reports that scored EXP-029 is running normally. Keep the server checkout and resources unchanged through scoring. Review the returned bundle before drawing any r5 accuracy conclusion.

- [x] Implement [EXP-030 paired CPU preparation](../integration/exp030/README.md) in the parent. Compare the original one-ahead schedule with two independent preparation workers per consumer, then share the prepared input within a pair. Replay 3,400 historical timings and test the CPU pilot and verifier locally. No answer generation or live speed claim.
- [ ] After EXP-029 completes and separate review, synchronization and data/CPU authorization, evaluate the 78-question pilot in both orders. Check every processor digest, time, host memory and CPU work. Review any candidate before a scored deployment comparison. Report cycle time separately from single-deployment pruning gains.
- [ ] For discussion pending supervisor feedback, prioritize the [EXP-026 two-case timing pilot](exp026_028_quantized_inference.md#exp-026) among the deferred options. Preserve the original Qwen2B full-retention comparison and score all natural answers. Reassess before a larger run. No additional GPU study, retention sweep or training approved.

**30 December · EXP-029 scored rerun ready for local review.** [v2 handoff and commands](../integration/exp029/scored/README.md). The user selected the original three deployments at adaptive r5. Keep full and r10 as historical context. Do not launch a retention sweep.

- [x] Add joint timing and accuracy reporting for BF16, LightCompress W8A8 and QAT W8A16. Preserve both BF16 pairings. Save natural predictions privately for CPU-only scoring retries. Keep fixed probes separate. Updated the project-wide [accuracy convention](../CODEX.md#working-conventions).
- [x] Passed 24 local EXP-029 CPU tests, including the synthetic scored handoff, interrupted windows, missing or corrupt evidence, scorer failure and recovery. The scored preview and original timing bundle replay passed. No private assets or real scoring were exercised locally.
- [ ] Review changes and synchronize only after authorization. After separate GPU and data approval, the operator can run the scored handoff. Verify the returned bundle and review accuracy, timing, cap counts and historical comparisons. A matched degradation threshold remains open.

**30 December · EXP-029 matched r5 video inference reviewed.** [Two-page brief](../integration/exp029/brief_20261230.pdf) · [Runtime, historical accuracy and joint training discussion](../integration/exp029/review_20261230.md) · [Frozen protocol](exp029_matched_r5.md). The original timing-only run is complete. The scored follow-up above supersedes the earlier stopping point. [EXP-026–028](exp026_028_quantized_inference.md), the full/r10 comparison and joint training are deferred.

- [x] Document three 2B arms with adaptive SparseVLM r5 only. Compare Q2 LightCompress W8A8 and optimized QAT W8A16 concurrently against fresh same-device BF16 controls. Swap candidates between two GPUs for the reverse order. EXP-022 supplies no timing control.
- [x] Implement the [EXP-029 runner and manual handoff](../integration/exp029/README.md). The operator selected the EXP-019 development sample once per candidate, balanced across two 425-question halves. GPU 2 runs A/B/C/A and GPU 4 runs A/C/B/A with fresh matched controls. Preserve the cumulative 12-hour ceiling per GPU across resumptions. Order, GPU and question mix change together.
- [x] Local preview and CPU tests cover r5, rank and merge budgets, selector-only calls, cache lengths, projected dispatch counts, paired window recovery, failure handling and offline replay.
- [x] Verified the [returned bundle](../integration/exp029/reports/exp029_r5_850_01/summary.md) locally. All four rounds completed in 7.258 h per GPU. W8A8 and QAT W8A16 saved 1.310 and 1.271 GiB versus pruned BF16. Neither established a 1.02× gain in both orders. Generated lengths differed on 1 and 8 questions, so both aggregate ratios are withheld. No r5 accuracy or full control. Historical r10 retained 451/466 of the full W8 score and preserved 390/466 previously correct answers.
- [ ] **Supervisor follow-up requested 30 December.** Report r5 accuracy and identify the first tested retention with clear degradation. [Recovery check and proposed comparison](../integration/exp029/review_20261230.md#4--at-what-retention-does-accuracy-clearly-degrade) found that the standard runner discards predictions. The historical r50 and r10 paired intervals include zero. The selected scored rerun covers r5 only. Assess the suitability of historical comparisons explicitly.
- [ ] Discuss the speed and memory decision with the supervisor. Keep BF16-r5 as the speed reference. Decide whether accuracy recovery under a measured resource constraint warrants a matched training study. No additional sweep or training.

**30 December · Q3 video reviewed.** [Supervisor brief](q3_video_brief_20261230.pdf) · [Analysis and speed-first training proposal](q3_video_review_20261230.md). This closes the video follow-up below. Keep the completed Q2 decision intact.

- [x] Verified [88 end-to-end requests](../integration/exp025v/reports/video_size_20261229T114830_164852Z/summary.md). W8A8 achieved 0.98235× / 0.96138× at 2B and 1.00424× / 1.00510× at 8B for natural / fixed-32. Natural peak allocation fell 1.31 / 6.46 GiB. No quality result.
- [x] Narrowed EXP-029 to r5 with one selector and two quantized candidates against pruned BF16. Defer the incremental r5 versus r10 question.

**29 December · Q3 end-to-end video follow-up.** [Implementation and manual handoff](../integration/exp025v/Q3.md#end-to-end-video-comparison). The user requested an instrumented video comparison alongside the completed decoder study. Keep the original results, EXP-026–028 proposals and r5 decisions separate.

- [x] Implement raw 2B and 8B BF16 versus retained Q3 LightCompress W8A8 on nine natural requests and both fixed-32 probes. Recompute V3 A–C and Q2 on those exact windows. Exclude Video-MMMU 172 from every arm because estimated 8B BF16 storage exceeds the existing device cap.
- [x] The operator returned the video bundle at `a234696`. Local replay checked the recorded pack, workload and supervision receipts. Worker time was 29 min 40 s.

**29 December · Quantized inference follow-up for supervisor review.** [Eight-sentence update](exp025v_supervisor_update.md) · [EXP-026–028 designs and historical timing comparison](exp026_028_quantized_inference.md). These are proposed experiments. Keep the EXP-025V result and separate r5 plan intact. No runs or environment changes approved.

- [x] Document EXP-026 input-to-answer timing, EXP-027 answer length and 8B video comparison, and EXP-028 full-engine comparison. The earlier conditional QAT proposal is deferred without an assigned experiment number.
- [ ] Deferred until after EXP-029 and supervisor review. Revisit the deployment question, timing contract and costs before selecting any EXP-026–028 pilot.

**29 December · Q1–Q3 reviewed.** [Supervisor brief](exp025v_supervisor_results_20261229.pdf) · [Analysis and next decisions](exp025v_supervisor_results_20261229.md). Close the current W8A8 throughput study. Keep the frozen 2B QAT W8A16 checkpoint for the r5 pruning comparison. No additional runs or training approved by this review.

- [x] [Follow-up on timing, 8B short answers, Qwen3-VL literature and V1/V2](exp025v_followup_20261229.md). Reviewed existing measurements and proposed conditional tests. Defer LLaVA work. No change to the r5 priority.

- [x] Explain the small pre-encoded INT8 advantage. [Q1 partial recovery and supervisor interpretation](../integration/exp025v/review_projection_20261228.md) reviewed. The original 1.025–1.029× gain did not repeat. Scaled kernels reached 1.253× in one trace, normal encoded calls 0.843× / 0.822× and matched preallocation 1.226× / 1.297×. Calling overhead can erase a shape-dependent benefit. The historical baseline shift remains unresolved. Stop this diagnostic with the worker failure recorded and the V3 video rejection intact.
- [x] [Q2 / V3-D review](../integration/exp025v/review_de_20261229.md) verified all 18 stages. LightCompress saved 1.3104 GiB and beat W8A16 by 2.74% / 2.71%, but achieved only 1.00778× / 1.01799× BF16. Prefill slowed in both orders. The BF16 vision and embedding time difference exceeded the total gain. Close D with the rejection intact. E skipped under the rule, quality unknown. No repeat or extra scoring.
- [x] [Q3 / V4 verified](../integration/exp025v/reports/q3_20261229T094733_493221Z/summary.md). At 512 positions, the 8B/2B ratio of prefill speedups was 1.2673, with both below BF16 parity. Only 8B prefill at 8,192 positions won (1.0642×). All six combined workloads lost with 32 cached steps. Peak allocated savings were 1.31 / 6.46 GiB.
- [ ] Deferred beyond the next supervisor meeting. Revisit the broader [r5 decision and budget](exp025v_supervisor_results_20261229.md#proposed-sequence-for-review) only if a fresh full W8, r10 and r5 comparison is still useful after EXP-029.

**28 December · EXP-025V3-A–C reviewed earlier.** [All 14 stages verified](../integration/exp025v/review_abc_20261228.md). CUTLASS achieved 0.99111× / 0.99057× BF16 throughput and saved 1.3104 GiB on 172. Neither RTN deployment qualified. The extension and runtime checks passed in the returned run. The initial recommendation was to defer D–E, scoring, larger models and batching studies. No training decision.

**28 December · V3-A Hub mismatch identified.** The user reported Hub 1.5.0 in both environments. GRACE smoke and A8 recorded 1.33.0. [Check the clone's constraints and preview the single-package repair](../integration/exp025v/MANUAL.md#hub-mismatch-reported-on-28-december) before retrying inspection. Preserve the original environment. Extension loading and GPU work remain pending.

**27 December · V3-A inspection stopped before extension loading.** The operator extracted the vLLM 0.6.6 extension and reported `Restore the EXP-025 runtime`. [Compare the clone and original against A8](../integration/exp025v/MANUAL.md#troubleshooting-the-exp-025-runtime-check) before any package changes. Repeat inspection before planning or GPU work.

**27 December · V3 launch review.** [Manual setup and A–C commands](../integration/exp025v/MANUAL.md) now use the returned V0 group. The local fix pins the two live GRACE publication hashes and checks the six-argument scaled MM and four-argument converter. 21 CPU tests passed. Review and synchronize the parent changes before use. The isolated GRACE runtime, actual extension inspection and fresh plan digest remain outstanding. A–C requires separate GPU approval. Stop after its first verified bundle.

**27 December · EXP-025V0 complete.** [Local review of both workers](../integration/exp025v/review_v0_20261227.md) supersedes the earlier V0 retry notes. At 512 rows, CUTLASS took 10–14% longer than Triton with identical shared conversion. Switching to vLLM conversion put CUTLASS 13–15% below Triton in elapsed time, with different arithmetic. Recommend [V3-A–C](../integration/exp025v/MANUAL.md) next for Qwen, subject to extension review, synchronization and separate GPU approval. V1/V2 remain independent LLaVA studies. Review the first Qwen bundle before considering the adapted LightCompress export, calibration or scoring.

**27 December · EXP-025 report workflow.** [V0–V2](../reproduction/LLMC/experiments/exp025v/MANUAL.md#handoff), [native PTQ](../reproduction/GRACE/evaluation/docs/README_exp025_native_ptq.md#evidence) and [V3](../integration/exp025v/MANUAL.md) now keep failures private and publish only verified final decisions per phase. Local CPU checks passed. Review and synchronize changes before using the revised launchers. The next V0 attempt needs a fresh group and digest. GPU work and synchronization remain subject to approval.

**27 December · EXP-025V stopped at the first V0-B launch trace.** The second A100 attempt confirms the first FP16 bias correction (0 mismatches versus 14 previously). The operator matched exactly one of 32 signed symbols with the PyTorch demangler. Both failed receipts verified locally. [Local fix and CPU replay](../reproduction/LLMC/experiments/exp025v/MANUAL.md#v0-b-launch-name-check-on-27-december) await reviewed synchronization. Preserve both attempts. A fresh V0 group requires separate GPU approval. V0-C and downstream work remain pending.

**27 December · First V0-B attempt.** Both prefixes passed launcher preflight. The first FP16 bias check failed before any completed row. [Failure and recovery](../reproduction/LLMC/experiments/exp025v/MANUAL.md#v0-b-bias-check-on-27-december) document the reference correction.

**27 December · Earlier EXP-025V preflight.** The user reported an empty runtime inventory error list followed by `decord 0.6.0 is not supported on this platform` from `vllm085` pip check. No group or GPU worker started. The export check was never reached in this launch. [Wheel metadata recovery](../reproduction/LLMC/experiments/exp025v/environments/DECORD.md) remains available for that specific error.

**26 December update.** [EXP-025-A8 review](exp025v3_20261226.md) · Nine stages verified locally at GRACE `462bb89`. A8 saved 1.3104 GiB on 172 and missed the throughput target in both orders. Accuracy remains unscored. [EXP-025V through V2-C](../reproduction/LLMC/experiments/exp025v/MANUAL.md) and [the parent V3-A–E workflow](../integration/exp025v/MANUAL.md) have local code and CPU checks. V0–V2 await GPU evidence. Review the V0 group and a GRACE-compatible extension before the first Qwen run. V1 and V2 use LLaVA independently. The A100 vision row remains unsupported with the candidate q8 build. Review A–C before D–E. No new GPU work, synchronization, dependencies, data access or scoring approved.

**EXP-025V operator update.** [One foreground command per phase](../reproduction/LLMC/experiments/exp025v/MANUAL.md#three-gpu-commands) now covers V0, V1 and V2 with verified progress and manual review points. Ensure the parent `integration/exp025v/operator_comparison.py` is included in any separately approved handoff. Group orchestration has synthetic CPU coverage only.

**Selected baseline:** GRACE (ICML 2026) — decision made 2026-08-20 after PhD candidate discussion
**Current priority, 25 December.** Review the [local EXP-025-A8 implementation and manual packet](../reproduction/GRACE/evaluation/docs/README_exp025_native_ptq.md) from released BF16 SFT, then the required [EXP-025V LightCompress follow-up](../reproduction/LLMC/experiments/exp025v/README.md). Compare PTQ and vLLM CUTLASS on [matched inputs and arithmetic](exp025_comparison_20261225.md). Keep B+C2+D, full retention and the optimized W8A16 control. Native W4A4 requires its own backend. Calibration data, GPU work, scoring and any EXP-026 retraining require separate review. Keep 5% retention and joint training separate.

**Start here** · [Research direction for supervisor review](research_direction_20261225.md) · [EXP-025 next-session prompt and technical handoff](../reproduction/GRACE/experiments/native_ptq/exp025_handoff_20261225.md)
**References:** `1_initialization_plan.md`, `2_reproduction_plan.md`, `have_done.md`, [approved proposal](3_llmc_grace_proposal.md), [reading guide](llmc_qat_reading_guide.md)

---

## Status Key
- [ ] Not started
- [~] In progress
- [x] Done
- [!] Blocked (see notes)

---

## Supervisor priorities · 21–27 December 2026

Track actuals in the [interactive planner](publication-planner.html) or [CSV](publication_sprint_tracker.csv). See the [weekly budget and fallback](publication_sprint_20261221.md#supervisor-week--2127-december) and [technical plan](video_inference_optimization.md). This order supersedes the original one-day video time limit. Existing scoring and answer-import holds remain in effect pending review.

### 1. Complete video inference experiments and implementation · Dec 21–23

- [x] On 23 December, synchronized and verified the [EXP-021 review bundle](../reproduction/GRACE/reports/video_inference_optimization/video_opt_tail_20261221T020531Z_20261221T024644_612921Z/manifest.json) locally. It covers six pairs (12/16 comparisons) and the separate EXP-020 lookahead result. Pair 7 failed BF16 parity for both `prefill-1024` and `vision-2`. Pair 8 remains blocked. The pair 6 recovery is complete.
- [x] On 23 December, [reviewed EXP-021 and the EXP-020 pilot](../reproduction/GRACE/experiments/video_inference_optimization/review_20261223.md). Prioritize GPU-resident features and a matched Decord thread comparison. Validate lookahead within suites. Limit append-KV investigation to dense BF16. No combination has been tested.
- [x] On 23 December, reviewed and implemented the [EXP-022 adaptive A–D controller](../reproduction/GRACE/experiments/video_inference_optimization/adaptive_20261223.md) locally. The plan and 51 CPU tests passed. Each method retains changes that improve fresh throughput by at least 2% in both rounds. The single launch prints decisions and exports one verified bundle.
- [x] On 24 December, [verified and reviewed EXP-022](../reproduction/GRACE/experiments/video_inference_optimization/review_20261224.md). All 13 stages passed in 2.61 GPU-hours. Close the pipeline search. Recommend B+C2+D for subsequent unscored comparisons with A retained as fallback. The scoring path still needs a versioned integration, matching gate and separate review before use.

### 2. Redesign quantized inference for speed · Dec 23–25

- [x] On 24 December, implemented the [native W8A16 prefill pilot](../reproduction/GRACE/experiments/packed_w8_speed/pilot_20261224.md) locally. B+C2+D and the original W8 gate remain intact. The controller profiles released BF16, dense QAT and packed W8, conditionally tunes 12 configurations for each of four 512-row projection shapes, checks parity and compares reversed orders. Sixteen CPU tests passed. Local Triton 3.7.1 compiled all 48 SM80 variants offline. The server uses Triton 3.1.0. No GPU or quality result yet.
- [x] On 24 December, [reviewed EXP-023](../reproduction/GRACE/experiments/packed_w8_speed/review_20261224.md). All 16 stages verified. Optimized packed W8 improved throughput by 26.16% over original W8 and saved 1.27 GiB versus BF16. It remained 3.97% below BF16 throughput on the ten requests. The pilot took 0.70 GPU-hours. No scoring or backend promotion.
- [x] On 24 December, reviewed the remaining 7.97 s per ten requests. The 2% throughput target requires 11.75 s additional savings at the EXP-023 means. Investigate integer full chunks, vision precision guards and W8A16 tails. Defer dedicated decode work for longer answers.
- [x] Implemented [EXP-024 locally](../reproduction/GRACE/experiments/packed_w8_speed/exp024/pilot_20261224.md). 27 CPU tests passed. Offline SM80 compilation and CPU interpreter checks passed. No CUDA result.
- [x] On 24 December, locally verified the [11-stage EXP-024 bundle](../reproduction/GRACE/reports/packed_w8_speed/exp024_20261224T142121Z_20261224T150313_388233Z/summary.md) from the user-run A100 pilot. Group-128 W8A8 cost 22.898 versus 17.051 ms per full chunk in the projection screen. The controller skipped A8 video inference. Masked W8A16 tails reached 96.16% of BF16 throughput and saved 1.27 GiB. Keep optimized W8A16 as the packed control.
- [x] On 25 December, documented the [research direction](research_direction_20261225.md) and [EXP-025 handoff](../reproduction/GRACE/experiments/native_ptq/exp025_handoff_20261225.md). LLMC+ §5 uses W8A8 and W4A16. Native W4A4 on Qwen3-VL is an extension.
- [x] On 25 December, compared upstream and local packing and prepared [EXP-023B and EXP-024B](../reproduction/GRACE/experiments/awq_speed/README.md). Local W4 already uses the authors’ AWQ layout. W8 uses signed bytes and FP32 group scales. Both plan previews and 15 CPU tests passed.
- [x] On 25 December, the user verified all 10 files of the pinned AWQ revision against the Hub after the reported EXP-023B digest mismatch. The local fix distinguishes the repository LFS hash from the shared Xet filename. Both updated plans and 16 CPU tests passed.
- [x] On 25 December, the user reported that the EXP-023B offline asset check passed.
- [x] The first launch stopped at the digest check. The subsequent fused run `awq_w4_20261225T044503Z` passed dispatch and the user’s server log reports `Verified 8 stages continue_EXP025`. Confirm the recorded plan and measured ratios when reviewing the bundle.
- [x] On 25 December, [verified all eight stages locally](../reproduction/GRACE/experiments/awq_speed/review_20261225.md). Fused CUDA improved natural throughput 2.74× over Triton on identical release weights. It saved 1.943 GiB versus BF16 but reached only 88.71% of BF16 throughput with matched lengths, below the 102% target. Proceed to EXP-025 design review. Accuracy remains unscored.
- [x] 25 December · Implemented [EXP-025-A8 locally](../reproduction/GRACE/evaluation/docs/README_exp025_native_ptq.md). Direct per-channel RTN, activation reuse, signed Triton INT8, matched video controls and replay. 46 CPU tests, offline SM80 compilation and 48 interpreter tile cases passed. EXP-024 still verifies. B8 can consume separately reviewed statistics. A4 packing and reference only.
- [x] 25 December · Designed [required EXP-025V](../reproduction/LLMC/experiments/exp025v/README.md) in LightCompress. Separate LLMC+ Figure 3 prefill, Table 10 quality and the matched Qwen comparison. The offline preview reports published targets only.
- [x] 26 December · Verified the [returned A8 pilot](../reproduction/GRACE/reports/native_ptq/exp025_a8_20261226T031916Z_20261226T035404_737917Z/summary.md), plan digest and 112 source hashes. Shared conversion passed the projection screen. Complete throughput reached 0.98487× and 0.99202× BF16. No quality decision.
- [x] 26 December · Implemented [V3-A through V3-E](../integration/exp025v/MANUAL.md) locally with two foreground launches and numeric replay. 18 V3 tests and 83 existing child tests passed. The operator build and GPU path remain unvalidated.
- [x] 27 December · Verified [V0-B/C](../integration/exp025v/review_v0_20261227.md) and V3 source checks locally. All 114 probe cases and 192 synthetic timing rows were present. No V0 rerun needed.
- [x] 28 December · Reviewed the GRACE-compatible extension and [A–C runtime comparison](../integration/exp025v/reports/v3_abc_20261227T161140_111392Z/summary.md). Both matched RTN arms missed the target. Any future D–E work requires separate review of B8 and LightCompress calibration exclusions, numerical equivalence, budget and scoring tolerances.
- [ ] Consider deployment-matched QAT (provisional EXP-026 in the 25 December plan) only for a precision with a viable runtime and a confirmed PTQ accuracy deficit. Measure recovery against the best same-format PTQ control before proposing joint pruning-aware training.

- [x] On 24 December, set B+C2+D as the [shared default for new GRACE video experiments](../reproduction/GRACE/evaluation/protocols/video_defaults.json). The [native packed W8 initializer](../reproduction/GRACE/experiments/packed_w8_speed/README.md) verified EXP-022 and pinned the matched full-retention BF16 and W8 controls locally. Six CPU tests passed. No GPU launch or change to scoring.

- [x] Fixed the [video trial profiler](../reproduction/GRACE/experiments/video_inference_optimization/README.md#reading-operator-times-in-v3) locally on 23 December. The v3 launchers retain separate CPU and CUDA rows. The historical review still produces the same 52 timing comparisons.
- [x] Reviewed the EXP-022 TempCompass 21 FastV profile. Positive CPU durations for 94 KV updates, 659 packed calls matching the model counter and 66 mask calls. Reviewed CUDA attribution separately. No operator timing was added to the unprofiled windows.
- [x] Confirmed the EXP-022 prefill finding under reversed orders. With B+C2+D, original W8 prefill took 178.82 s versus BF16 at 120.30 s per ten requests in EXP-023.
- [x] Compared full-retention W8 with BF16 under matched conditions. Measured preparation, vision, packed prefill, decode, memory and output parity. No selection applies at full retention. Scored quality, concurrency and W4 remain separate.
- [x] Implemented and benchmarked one group-aware prefill rule on short and long inputs. Recovered 52.53 s per ten requests with the same W8 weights. Retraining remains conditional on a measured A8 runtime case and separate review of the latency objective, matched control, quality tolerance and budget.

### 3. Retest video at 5% retention · Dec 25–27

- [ ] Prepare a fresh 5% protocol for adaptive SparseVLM, static FastV and DART on the same 850 development questions. Verify the setting and realized counts by stage before dispatch. Start with adaptive if constrained. Keep Dynamic FastV deferred.
- [ ] After optimization review, scoring clearance and approval, validate and run the matched screen. Compare to 10% and unpruned W8 by suite. Record paired losses/gains, cutoffs, token counts, throughput and memory. Mark any subset or missing arm as partial.
- [ ] By Dec 27, deliver one supervisor summary with evidence links, actual time and GPU use, failed checks, unresolved decisions and carryover. Protect the publication hypothesis and holdout inventory. Move unfinished literature and training traces to Dec 28–29 before scaling training.

## Daily workflow · 23 December 2026

Use **Weekly plan → Work queue** in the [planner](publication-planner.html). The three supervisor priorities above still govern the order of work. Mark a job ready once its inputs and decisions are in place. Track coding, monitoring and interpretation separately.

Drag a task by its six-dot handle to reorder the visible checklist or its job type in the work queue. Moving across priority levels switches that queue to manual order. Choose **Restore priority order** to sort by urgency again.

1. **Implementation.** Discuss one ready design first. Agree on the objective, files, constraints and acceptance tests. Start a 30–45 minute reminder at handoff. Review changes before moving the job to GPU Monitor.
2. **GPU Monitor.** Manually launch ready, approved jobs on the server when resources permit. Start a separate local reminder per run. Check pilots and dry runs every 20 minutes and full runs every 60, 90 or 120 minutes. Use **Checked** to reset the interval. On interruption, preserve the evidence and use **Report issue** to prioritize the fix in Implementation. Recheck the cause and restart conditions before retrying.
3. **Readings and Understanding.** Use **Work queue → Read now** or **Read while waiting** for the [independent exercises and source links](independent_readings.md). Choose a 15-minute task between pilot checks or a 30-minute task during a coding handoff. Pin one before starting. Capture one finding or question in the weekly log. Count overlapping personal time once and record occupied GPU-hours separately.

**Follow-ups / other** keeps readings that may depend on new code or results, such as ranking W8 bottlenecks and comparing 5% with 10% retention. Review these after their inputs arrive. Use **All readings** to see both lists. The reading dropdown lets you change which jobs are independent. The original weekly time and compute budgets still apply.

The offline reminders depend on the open planner. They do not contact the server, start jobs or establish experiment completion.

## Earlier focus — W8A16 Approach A1 and bounded video evaluation, 2026-12-08

**21 December · Publication planning**

- [x] Drafted the [publication timeline](publication_sprint_20261221.md) and [weekly tracker](publication_sprint_tracker.csv) for preliminary results by 21 January and a demonstration by 7 March. Joint training and extensions remain proposals. The EXP-021 handoff and video scoring hold below are unchanged.
- [x] Built the [offline publication planner](publication-planner.html). Use **Save a copy** to keep a private HTML snapshot with weekly notes, revised goals and actual hours. The original timeline and research approvals stay unchanged.

**21 December · EXP-021 stopped before pair 6**

- [x] The operator reported five verified pairs (10/16 new comparisons) on GPUs 2 and 4. The admission check ignored measured device time for 94 KV updates because reported CPU time was zero. The v2 controllers check calls and both clocks separately. The [recovery guide](../reproduction/GRACE/experiments/video_inference_optimization/recovery_20261221.md) covers the old bundle, source and receipt checks, and continuation in a fresh directory.
- [ ] Verify the private prefix on the asset machine. After approval, continue pairs 6–8 with the same physical devices and return the combined bundle. No KV, mask, larger prefill or grouped vision results yet. Keep scoring and answer import on hold.

**20 December · Combined video inference validation**

- [x] Moved EXP-020 into the separate [GRACE optimization experiment](../reproduction/GRACE/experiments/video_inference_optimization/README.md). The new launcher runs 16 paired comparisons under a shared time limit and can include the existing lookahead receipt in one verified return bundle. The original trial sources and scoring path are unchanged. All 40 focused CPU tests passed.
- [x] Added the [two-GPU option](../reproduction/GRACE/experiments/video_inference_optimization/README.md#two-gpu-run-on-the-asset-machine). Eight pairs of independent comparisons keep each control and candidate on the same GPU. Local CPU stand-ins verified concurrent dispatch, cancellation and evidence handling.
- [ ] Review the allocation before manual execution. Check completeness, parity, GPU process overlap, memory and timing variation on the returned evidence. Shared host resources can distort timings. Eight vision groups require review of the four-group run. Keep multiple clips per GPU, combinations, scoring and answer import on hold.

**20 December · Lookahead input and GPU checks**

- [x] The [user-provided trial output](../reproduction/GRACE/experiments/video_inference_optimization/video_trial_20261218.md#20-december-2026--user-provided-terminal-output) reports eight matching CPU input pairs across four clips and two model paths.
- [x] [EXP-020 GPU summary](../reproduction/GRACE/experiments/video_inference_optimization/video_trial_20261218.md) reports a successful pilot. Lookahead increased fresh unscored throughput by 18.6% for BF16 and 13.1% for static W8 FastV, with unchanged peak allocated and reserved VRAM in both paired comparisons.
- [ ] Review the existing diagnostic export before promotion. About 96% of the time saved came from the last clip after a cross-suite transition. Check within-suite behavior and all affected methods before extrapolating to evaluation.

**20 December · Pre-optimization r010 video report**

- [x] User reports the Video-MMMU 50 screen finished with Dynamic FastV deferred
  until after optimization. Added a [25-job interim export](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_run.md)
  for the remaining methods. Local CPU fixtures passed with the original evaluator
  and full export checks unchanged.
- [x] Verified the returned 4,250 scored requests and matched historical controls
  for the [EXP-019 supervisor report](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md).
  Video preparation took 64–68% of pruned request time. The fastest method changed
  when excluding comprehension, the only suite with reused timings. Dynamic FastV
  remains deferred. The proposed video pipeline optimizations remain unmeasured.
- [x] [Checked r10 and r50 retention](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md#visual-retention-check--20-december-2026)
  on 850 matched questions. The single-stage methods reached about 10% and 50%.
  Adaptive SparseVLM applied each setting three times and ended at 0.315% and
  13.756%. Report its final budget separately.
- [x] [Audited EXP-019 pruning and scoring](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_correctness_20261220.md).
  Adaptive r10 lost 76 and gained 61 correct answers versus full W8. Physical
  compaction is supported. The contribution of the selection rule remains
  unisolated. No new benchmark inference or change to the optimization plan.

**18 December · Optimize inference before continuing video evaluation**

- [x] [Trace the full workflow and review conservative runtime limits](video_inference_optimization.md).
  Historical controls show substantial preparation waits and up to 254 prefill
  chunks on the selected Video-MMMU questions. No new GPU measurements.
- [x] Implemented the isolated [GRACE video diagnostic and manual handoff](../reproduction/GRACE/experiments/video_inference_optimization/video_trial_20261218.md).
  CPU fixtures cover one-ahead preparation, frame batching, device staging paths,
  larger chunks, grouped vision, KV capacity, causal masks and paired evidence.
  The existing gate, scoring worker, source checks and import path remain unchanged.
- [x] Real input comparison and initial A100 lookahead pilot reported complete
  on 20 December. See EXP-020 above. Concurrent clips remain untested.
- [~] **Hold video evaluation and answer staging** while we review the interrupted
  BF16 attempt, measure stage costs and test bounded CPU lookahead, decoder
  chunk sizes, vision grouping and short-clip concurrency.
- [ ] Review parity, memory and measured throughput under an approved pilot.
  Choose the execution protocol and reassess source-bound answer reuse before
  returning to the launch steps below. Preserve prior queues and evidence.

**18 December · Video-MMMU development sample**

- [x] At the user's request, supersede the larger video queue for method development.
  [Review and fixed indices](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/videommmu50_review.md)
  cover 50 questions per Video-MMMU suite. TempCompass and VideoMME stay at 600 and 100.
  Historical unpruned W8 request time on Video-MMMU falls from 23.60 to 5.88 summed hours.
  Perception and comprehension scores shift by about 13 points. Use for early screening only.
- [x] Verified the 5,100-request plan and projected historical controls on the exact rows.
  Local CPU checks passed with one pinned parser test skipped. No new GPU measurements.
- [x] Added [r010 answer reuse](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_run.md#reuse-the-original-r010-answers-before-starting)
  for matching completed and interrupted private journals. Verified selection, integrity
  checks, resume and profile-only work on synthetic CPU fixtures.
- [ ] After optimization review, if the original protocol remains applicable,
  preview with `bash "$video" reuse` before startup and stage verified matches
  with `bash "$video" reuse --apply` on the server while idle. Actual overlap is unknown.
- [ ] After approved synchronization while idle, use the [new launcher guide](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_run.md)
  for a fresh gate and separate output. Preserve the old queue and review its failure
  before allocating further GPU time. Do not resume it with the new sources.

**18 December · Shared GPU interruption and resume**

- [x] The user reported stopping the 10% video queue. The supplied traceback
  identifies a failed BF16 Video-MMMU comprehension attempt blocking automatic
  resume. The worker failure cause remains unverified.
- [x] Updated the [video launcher and recovery guide](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_run.md)
  for foreground Ctrl+C, explicit GPU lists and reviewed retries. Local CPU
  tests covered gate and worker interruption, changing GPUs and failed exits.
  The frozen evaluator sources and existing evidence were left unchanged.
- [~] Larger queue paused. See the subsequent development sample decision above.

**17 December · Lower retention follow-up**

- [x] Integrated [optimized prefill and sparse selection](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/retention_runtime_20261217.md).
  The 10% plan verified 72 jobs. On CPU, 99 tests passed and the pinned
  Video-MMMU parser test was skipped. The new gate compares old and new W8
  implementations at the same retention before dispatch.
- [x] Updated the [existing joint launcher](../reproduction/GRACE/evaluation/runners/run_postquant_images.py)
  for an unpruned released BF16 reference and five packed W8 reducers at
  configurable nominal retention, default 10%. The matched plan covers
  26,995 images and 1,305 sampled video questions per arm. Keep Static 004
  and Joint 003 for within-W8 unpruned and 50% comparisons.
- [x] Reviewed the [returned 10% images](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/image_r010_results_20261217.md).
  All 161,970 traces passed. Every W8 reducer lost score versus 50%.
  Model speedups versus historical unpruned W8 ranged from 0.935× to 1.023×.
- [x] User chose the [full matched video queue](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_run.md)
  without another pilot. Revalidated uncached Dynamic FastV, reduced host
  copies and verified 30 video jobs with the five dynamic jobs last.
- [~] Dispatch began. See the 18 December interruption and recovery entry above.

**17 December · W4 and W8 runtime comparison**

- [x] [Reviewed the shared image populations and adapter implementations](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/w4_w8_runtime_review_20261217.md).
  W4 prefill cost 4.07 times as much at equal baseline token-layer counts.
  Within W8, static FastV and fixed SparseVLM have identical layer counts
  across 23,150 requests but differ by 82.6 ms per request on average.
- [x] Prepared a [catalog-based W4 collection and local review procedure](../reproduction/GRACE/evaluation/docs/README_w4_audit_handoff.md).
  Local inventory and synthetic tests passed. The procedure needs no new inference.
- [x] Verified all 833 W4 payloads and reconciled 337,000 scored requests and
  500 additional timings. Checked ordered geometry and latency by input size
  across four shared image suites. At nominal 10% W4 resolution, uniform
  and merge gave 2.22×, 2.13× and 2.13× model speedup over W4 respectively.

**17 December · Joint 003 returned for separate results review**

- [x] User reports completion. Local manifest checks passed for 674 Joint 003
  and 190 Static 004 payloads. The final export supersedes the interim snapshot.
- [x] Completed the [results-only handoff](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#results-only-handoff).
  The [local audit and findings](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/a1_results_20261217.md)
  cover 24 controls and 48 follow-ups, including 111,644 requests from Joint 002
  and 1,556 from Joint 003. The two oversized questions changed no comparison
  direction. The final evidence supersedes the interim and launch checklists
  below. Private predictions and model/data bytes remain outside local verification.
  Save the
  [design decisions and supervisor preparation](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/a1_design_and_supervisor_review.md)
  for after that review.

**16 December · Interim review while joint 003 runs**

- [x] Prepared a [standalone diagnostic](../reproduction/GRACE/evaluation/audits/snapshot_joint_progress.py)
  using the existing health snapshots, marker checks and numeric collectors.
  Reverified all 190 local Static 004 files and 24 cells. All 19 focused CPU
  tests passed. The active runner and frozen dependencies are unchanged.
- [ ] Review the returned interim comparison across six arms. Separate
  checksummed saved prefixes from scored cells. Preserve full coverage for
  final joint export and sensitivity analysis. No new joint results or
  completion percentage have been verified locally yet.

**15 December joint 003 recovery.** [Run and audit guide](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/joint_recovery_003.md)

- [x] Investigated the reported joint 002 SparseVLM priority size failure.
  Preserved the existing FP32 arithmetic and added direct writes above
  256 MiB, a separate 003 gate, verified 002 completion and prefix reuse,
  and matched video failure sensitivity statistics. All 22 focused CPU
  tests passed, including an above-limit rank calculation and mixed export.
- [ ] After reviewed synchronization, verify the actual 002 inventory and
  failed indices, then review the approved 003 GPU gate before resuming
  unsaved questions. Audit the combined 48 cells, including changes in
  accuracy gaps and time savings when excluding flagged questions.
  GPU feasibility, actual coverage and significance remain unknown.

**14 December joint monitoring.** [Attach the ntfy watcher](../scripts/README_watch_postquant.md)
- [x] Added exit-only monitoring and silent resume detection for joint 002.
  Moved the monitor, tests and guide to the parent `scripts/` directory.
  All 26 parent script tests passed, including 11 watcher tests. Deployment
  and live ntfy delivery have not been tested on the server.

**13 December joint evaluation update.** [Joint image and video run guide](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/joint_run_20261213.md)

- [x] Implemented global video selection, temporary prefix replay for dynamic
  FastV, cached DART and both SparseVLM variants, recovery and joint export.
  Verified the two Static 004 controls across all 1,305 sampled questions.
- [x] Reproduced the server preflight failure locally and separated the parsed
  W8 report from the optional video gate path. Added a regression test for
  initial check, missing gate, launch preparation and resume.
- [x] Investigated the 13 December step 2 embedding failure before reducer
  execution. Added independent matched-shape BF16 vision controls, an FP32
  check and native layer diagnostics. The server cause remains unconfirmed.
- [x] Reviewed the user-run [joint 002 gate](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/joint_run_20261213.md#vision-checks-for-the-second-attempt).
  The terminal reported all four methods and a pass. The supplied vision
  JSON passed local validation. Native BF16 shapes diverge from block 0,
  including with reduced-precision reductions disabled. Matched shapes agree
  exactly. Retain the Static 004 single-group protocol and preserve joint 001.
- [ ] Evaluate 28 image and 20 video cells in one queue. Review 113,200
  requests, realized retention, replay cost, memory, cutoffs and weighted
  estimates. The image-only launch below is superseded for this joint run.

**13 December image smoke reviewed and full image run prepared.**
[Evidence, commands and restart procedure](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/image_smoke_review_20261213.md)

- [x] Verified 51 payloads, both matching passed GPU gates, 6/6 cells and 18
  scored MMStar requests. Three rows per arm are insufficient for quality claims.
- [x] Prepared a separate full-image controller for the four new methods.
  The user chose matched static 004 controls. Local CPU tests covered
  interruption, changed GPU count, scored-prefix restore and lossless audit.
- [ ] After reviewed synchronization and GPU budget approval, check server
  assets, then launch 28 cells on the available matching A100s. Start with
  0,1,2,4 if available. Stop and resume on the remaining devices as needed.
  Review all 107,980 requests, cutoffs and cross-run timing limitations.

**13 December static FastV 004 review.** [Results and proposed GPU packet](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/static_004_review_20261213.md)

- [x] Verified 190 transferred payloads, 24 completed cells, 12 matched pairs
  and 56,600 packed requests. All 49 frozen sources match the export and
  GRACE `9d9d6b9`. Only the matrix runner differs at review HEAD.
  Parent BF16 and static video gates passed. Raw predictions remain server-side.
- [x] Static r50 loses 1.89–6.20 pp on every supported image suite. SEED-Bench
  image accounts for more than the entire net image time saving. Sampled
  video model speedups are 1.25–1.99×. Review ScienceQA and Video-MMMU
  comprehension/adaptation cap hits before quality claims.
- [x] After budget approval, run a fresh dynamic-inclusive W8 gate, the
  supplemental feature gate bound to it, then a six-cell MMStar smoke on
  one A100. Review the curated return before any expansion. Compare actual
  selection, recomputation, length, memory and timing.
- [x] After image review, [design video adapters for DART and SparseVLM](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#next-implementation-work-for-video).
  Test global DART pivots and quotas, then fixed SparseVLM ranking and
  adaptive pruning with recycling across streamed prefill chunks.
- [ ] Validate each video method with reference fixtures and a separate
  correctness gate before any video benchmark. Include dynamic video replay.

**Earlier 13 December static FastV export:** user terminal evidence for
`postquant_static_004_20261213T050159_935831Z` records 24 completed cells,
190 verified payloads and 58 MiB on disk. Preserve this export. The server
reported verification of the original completion hashes. Local receipt,
full source comparison, quality and speed analysis remain pending.
The [handoff](../reproduction/GRACE/evaluation/docs/README_run_audit_handoff.md#full-static-image-and-video-results)
now covers binary telemetry and staged-byte checks. Resolve pending local
GRACE work and coordinate synchronization before transferring the reviewed
bundle. No new inference is needed.

**12 December multi-GPU dispatch:** checked all implemented QAT/token methods.
The general matrix already supports `--gpus 0,4`; the full static image/video
packet was single-GPU and now supports explicit GPU lists / `GPUS`, one
baseline/FastV suite pair per device, longer estimated pairs first and shared
pending work. This balances whole jobs, without per-question sharding or an
exact equal-runtime guarantee. Added matched-device metadata checks, partial
pair resume affinity, serialized completion/summary writes, failure cancellation
of owned workers and fresh-output override; historical pilot protocols stay
single-GPU. **81 targeted CPU tests: 80 passed / one existing pinned Video-MMMU
test skipped (35.069 s)**. Shell syntax/CPU plans and unchanged ten W8-critical
hashes pass. [Guide/current CPU plans](../reproduction/GRACE/evaluation/docs/README_token_reduction_parallel.md),
[source-hashed receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_parallel_evaluation_cpu_validation_20261212.json).
Two GPUs multiply the wall-budget GPU-hour upper bound; no extra GPU budget/run
or synchronization is requested here. Keep active server checkout/evidence
intact; new packet sources require fresh protocol/output after results review.
No server execution, GPU tests, commit, sync or Gitlink change was performed.

**12 December final two CPU preparations:** implemented the requested fair-work
comparison and hypotheses/decision criteria. A standalone standard-library
reader reconciles actual per-layer token counts and total decoder work,
including every dynamic prefix; reports selector seconds/calls, length-bin
timing, quality/cutoffs and paired actual/fixed-output/memory ratios; and marks
missing methods/evidence. Equal-work checks require per-question layer vectors
and output lengths to agree. A hashed proposed plan records four hypotheses,
fixed original-input bins and two explicitly unapproved tradeoff screening
profiles. Screens require all seven image suites and preserved numerical
prerequisites; no pooled quality decision, winner, gate promotion or new GPU
authorization. Historical and already-running results are not retrospectively
preregistered. **124 targeted CPU tests run: 123 passed / one existing pinned
Video-MMMU harness test skipped (41.394 s)**, including observed decoder-shape
accounting for all six methods. Three historical bundles exercise the new
reader without changing their evidence; current server results remain pending.
[Current command and limitations](../reproduction/GRACE/evaluation/docs/README_method_comparison.md),
[source-hashed CPU receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_method_comparison_cpu_validation_20261212.json).
No runtime/gate/dependency, LLMC, server checkout or Gitlink changes, server/GPU
execution, commit or synchronization occurred in this task.

**12 December local review and reference validation:** completed the user's two
requested follow-ups while server FastV results remain pending. Added a
standard-library audit-bundle reviewer with paired per-suite scores/cutoffs,
actual budgets, latency components, equal-output profiles, peak-memory ratios
and explicit evidence gaps. It verifies transferred integrity and suppresses
unsupported pairing; historical failed/pending cells remain diagnostic.
Added a separate tiny-model reference with independent selectors, rank,
recycling, decoder assembly, M-RoPE/group/DeepStack tracking and all-layer K/V.
Automatic meta-validation passes **24 clean controls** (three methods,
eager/SDPA, FP32/BF16, feature seeds 42/81) and detects **all 12 exercised
faults**, including corruption of the reference itself against native controls.
An isolation test disables production decoder/layer/attention forwards,
selectors, grouping, DeepStack helper and DynamicCache. **109 targeted tests
run: 108 passed and one existing pinned Video-MMMU harness test skipped,
42.125 s**. Three historical bundles were reviewed locally without inference;
these do not represent new server results. See the
[current commands/scope](../reproduction/GRACE/evaluation/docs/README_cpu_review_and_reference.md)
and [saved self-validation](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_feature_reference_self_validation_20261212.json).
This supplies bounded CPU correctness/fault-sensitivity evidence, not a proof
of all possible faults, pretrained CUDA validation or a quality/performance
pass. Production runtime/gates, LLMC, server checkout and exact Gitlinks were
not changed by this task; the pre-existing GRACE HEAD is ahead of the parent
pin. No server/GPU execution, commit, synchronization or new GPU request occurred.

**Latest user signal, 11 December:** step 3 implementation is complete and the
FastV server run is in progress, awaiting results review. The user explicitly
authorizes local DART/SparseVLM implementation during this wait, superseding
earlier step-4 implementation pauses below. Added independent `dart`,
`sparsevlm_fixed` ranking ablation and `sparsevlm` rank-adaptive successive
pruning/recycling paths in GRACE, plus explicit method settings, supplemental
gate, matrix dispatch and numeric audit handoff. Pinned original authors'
commits/licenses and synthetic reference outputs; documented paper/code and
Qwen3-VL transfer differences and actual versus nominal budgets.
**95 targeted CPU tests: 94 passed, one existing pinned Video-MMMU harness test
skipped (35.372 s)**, using random models including BF16/eager/SDPA. All ten
existing W8 gate-critical files match HEAD; no new production dependency,
kernel, export, training or LLMC changes. Matrix runner/collector hashes do
change; keep active server checkouts and historical protocols intact.
[Method guide and current CPU plan command](../reproduction/GRACE/evaluation/docs/README_feature_reduction.md).
[Source-hashed local receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_feature_reduction_cpu_validation_20261211.json).
New-method pretrained CUDA correctness, quality and performance remain pending
after FastV results review and manual packet/budget approval. No server/GPU
execution, synchronization, commits or scientific pass is claimed.

**Current correction, 10 December independent reference v2:** the returned
`_003` report shows zero error in all six prepared tensors and passed native/r100
parity, but all 16 full-prefix replays fail and global selected IDs differ.
The old reference changes 512/512/143 prefill into a 1,167-row operation, one-token
decode into growing full-prefix passes, and contiguous cached K/V into transposed
uncached views. The new explicit reference contract independently reconstructs
every query's prefix with matching shapes/layout and original positions/DeepStack;
it uses no production decoder/layer forward, DynamicCache, adapter mask helper or
selector. Exact global IDs, eight greedy outputs and `.03/.03` logit replay remain
blocking. Old full-prefix results stay visible as nonblocking cross-shape
diagnostics; old failed reports are not promoted. Reader/export require v2 proof,
reference query shapes, complete features and matching selection bitsets.
**204 available CPU tests pass in 39.010 s**, including both retentions at seven
lengths, returned 1,080-visual/87-text geometry, actual SDPA shapes/strides/masks/GQA,
bitwise eight-step CPU logits, matched final normalization rows, FP32 full-prefix graph equivalence and injected
failure/missing-proof checks. Two real pinned-harness tests are unavailable.
[Preserved failure](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/server_video_reference_failure_20261210_141157.json),
[v2 validation receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_reference_v2_cpu_validation_20261210.json).
After reviewed synchronization, the combined launcher now selects fresh `_004`
with the user's existing 72-hour ceiling and two-hour video gate. Preserve all
three earlier failed packets; original parent-critical sources and runtime
baseline/precision are unchanged, so no routine W8 gate/image-pilot repetition.
Actual CUDA v2-reference agreement, individual old-error contributions, video
speedup and quality remain unverified. No agent server execution or synchronization.

**Historical hold, 10 December, 22:12 SGT:** the next user run passes fixture 0's
full-retention comparison and fails its grouped independent feature/selection/
replay check. Requested the existing report's numerical branches without another
GPU invocation. Do not infer its cause or relax thresholds from the traceback.
Local thorough review adds actual gate-function BF16 video-encoder/replay tests,
missing-DeepStack and injected-step failure checks, complete six-tensor feature
proof and explicit component/step diagnostics. Current numerical failure remains
unresolved until the saved evidence arrives; hold previous retry advice, preserve
the failed `_003` protocol and select a fresh source-bound output after diagnosis.
Final local review: **202 available CPU tests pass in 51.509 s**; two real pinned
harness tests are unavailable. [Review receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_independent_review_cpu_validation_20261210.json).

**Latest video gate status, 10 December:** user-supplied `_002` attempt
`20261210T132859_536017Z` fails at fixture 0 with eight matching greedy tokens
but 16.45–59.79% failing BF16 logit elements at the unchanged `.01/.01`
tolerance. Preserve the [numeric excerpt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/server_video_noop_failure_20261210_132859.json)
and failed protocol/bundle. Local tracing confirms that additive masks changed
SDPA/GQA dispatch relative to native Qwen3-VL. Adapter masks now follow the
pinned native helper at each layer's physical cache offset; independent full-prefix
and scoring references also match native unpadded dispatch. **55 focused CPU
tests pass**, including regressions that fail before correction and actual
SDPA/GQA comparisons at six real chunk boundaries. Random-model CPU BF16
eight-step traces are bitwise equal after correction; server causal isolation,
CUDA/pretrained equivalence, performance and quality are still unvalidated.
[Source-hashed receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_sdpa_dispatch_fix_cpu_validation_20261210.json).
The unchanged combined launcher now targets fresh `postquant_static_003` after
reviewed synchronization; preserve `_001`/`_002`. No original W8 gate-critical
source, numerical tolerance, baseline or dependency changed, so the parent W8
gate/image pilot need no routine repetition. The separate video gate must pass
before dispatch. The user has selected the 72-hour ceiling in repeated manual
commands; historical pending-budget language below is superseded by that choice.

The latest user decisions select **post-quantization static FastV, followed by dynamic FastV, DART and SparseVLM on frozen LoRA-QAT W8A16**, beginning with export/runtime validation and no-pruning correctness. This supersedes the W4-first and algorithm-not-yet-selected wording below. The [experiment plan](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/README.md) records notebook Entry 004, packing gates, method fidelity and tests; the [implementation handoff](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md) records local checks and proposed manual commands. **10 December: reviewed supplied smoke `comparison.json` and `protocol.json`.** Both paired three-question MMStar rows report completion, zero cutoffs and exact r50 aggregate pruning; all 32 listed source hashes match locally. Fixed 32-token profiles average 1.129542/1.161887 seconds (baseline/FastV), so this smoke shows no speedup. Raw attempts/full gate remain absent; no benchmark quality/deployment claim follows. [Detailed review](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/smoke_review_20261210.md). Earlier failures remain historical evidence. No agent-operated server execution occurred. **Latest continue signal, 10 December:** the user supplied the partial-pilot comparison/protocol/health snapshot and authorized local implementation through the next meaningful human-validation point, minimizing GPU rounds and transfers. The [reviewed continuation packet](../reproduction/GRACE/evaluation/docs/README_static_fastv_followup.md) reuses six completed cells, evaluates eight pending image cells once, prepares representative-video evidence on CPU and returns one bundle for review. Full/video GPU evaluation and step-4 methods are not launched automatically. This sequencing supersedes earlier autonomous follow-on wording.

- [x] **10 December smoke review:** inspected supplied `logs/comparison.json` and `logs/protocol.json`, checked 32/32 source hashes and timing semantics, and recorded completion/pruning/cutoff/timing evidence plus missing raw telemetry/gate/model/device audit limits. Preserve the existing gate/output/environment; do not rerun the smoke to satisfy the implementation trigger. The user's step 2 continue signal has now been received; local implementation evidence is recorded below.
- [x] **10 December result-handoff QoL:** implemented a stdlib-only, user-run completed-matrix collector in GRACE, exporting curated numerical audit bundles to `reports/run_audits/UNIQUE_NAME/`. It verifies all completion-listed raw hashes, exact gate identity, summary/job/population/coverage binding; retains full available selector/cache/layer/fused-call telemetry and compact progress/request timing; filters sample content and private paths; refuses overwrite and oversized bundles. Added local transfer verification, stable Git line endings, exact current-smoke command, manual child-commit/parent-sync guide and root `AGENTS.md` workflow. **21 focused CPU checks pass** (18 exporter cases + 3 existing matrix-plan cases); no runtime/gate-critical source or dependencies changed.
- [x] **10 December command simplification:** the collector now accepts just `python evaluation/audits/export_run_audit.py RUN_FOLDER`, resolves a single `smoke_N`/`full` child, finds the gate by exact saved hash in the surrounding output tree, generates a timestamped report name and verifies the written bundle. Ambiguous children stop explicitly; moved gates/custom names retain optional overrides and old command syntax remains supported. Updated current commands, plain-language explanation and root `AGENTS.md`. **27 focused CPU checks pass** (24 exporter cases + 3 matrix-plan cases); actual server export remains unverified and no numerical-runtime source changed.
- [x] **10 December returned smoke bundle:** `reports/run_audits/paired_sdpa_bf16_v3_002_smoke_3_20261210T030214_924645Z/` verifies locally (22 transferred payloads). Reviewed packed-call evidence: 392/control and 394/FastV per question, all positive; no missing static FastV telemetry fields. Curated historical passed v3 gate records A100-SXM4-40GB. Preserve the observed 0.972162x fixed-profile ratio and equal 33.33% scores. Transfer verification is not an independent rehash of raw server artifacts/assets, rescoring or a new scientific gate. No smoke rerun or server execution was performed locally.
- [x] **10 December, step 2 dynamic FastV:** user continue signal received. Implemented independently selectable `dynamic_fastv` with uncached full-prefix reranking, full original candidate pool, preserved M-RoPE/DeepStack, per-step selection/re-entry, total token-layer recomputation and selector/assembly telemetry. **106 CPU checks pass in 23.151 s**, including native 100% parity, forced re-entry/alignment, EOS/fixed-cap/request state, no KV writes, shared W8/static regressions, dynamic gate rejection and curated export. [Current method guide and proposed manual packet](../reproduction/GRACE/evaluation/docs/README_dynamic_fastv.md); [source-hashed CPU record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_dynamic_fastv_cpu_validation_20261210.json). No training/export/kernel/server dependency changes. Old gate/results preserved; exact-source guards require a fresh v3 gate with `--check-dynamic-fastv` before dynamic GPU use. No GPU/remote execution or scientific quality/performance claim. Stop after step 2 for review; static pilot and DART/SparseVLM remain separate next-step signals.
- [x] **10 December validation-file cleanup:** removed ten superseded individual CPU receipt files from the experiment root after consolidating all original fields/filenames/hashes into [one historical archive](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/archive/local_cpu_validation_history.json). Retained the current dynamic FastV receipt and all server failure/diagnosis evidence unchanged; updated 18 existing links and added navigation pointers. Archive payloads and original-file hashes verified against Git; no runtime, gate, source identity, experiment or validation status changed.
- [~] **10 December, step 3 authorized:** prepared the [bounded static FastV pilot](../reproduction/GRACE/evaluation/docs/README_static_fastv_pilot.md) and one current `run_static_pilot.sh` launcher. Default 32 seeded single-image units per suite, all seven image suites, complete MMBench rotations, paired actual packed-W8 no-pruning and static r50/score-layer-1 cells. Freeze source indices/identities; require positive W8 calls and exact layer budgets; compare per-suite task-score deltas, actual generation latency and fixed-output runtime, preserving negative results. Proposed manual bounds: one A100, at most 640 scored requests + 168 profiling generations, 2-hour matrix timeout; stop dispatch on failure/cutoff. GPU work remains manual and requires the normal packet/budget review; no full sweep or video is authorized by this preparation. **131 CPU checks pass in 26.145 s**, including all seven evaluator mains with fake generation/non-prefix subsets, circular scoring, packed/pruning guards and report/export regressions; [source-hashed receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_static_pilot_cpu_validation_20261210.json). Two pinned scorer files and existing import dependencies were restored only under `/tmp`; no production source guard or server dependency recipe changed. All 10 gate-critical files match step 2. Quality/runtime results remain pending.

- [x] Document W8-first A1, completed-baseline reuse, representative-video protocol, actionable logging and local-agent autonomy. This is planning, not an experiment or passed validation gate.
- [x] **10 December returned-pilot review:** six cells complete, eight pending; all 35 recorded source hashes match. HallusionBench delta 0 pp, MMBench −3.125 pp, ScienceQA −9.375 pp with one truncated/unresolved FastV answer. No worker errors; health snapshot is not a benchmark wall-time measure. Raw attempts/full original gate remain absent locally; exact cause awaits numerical/raw verification on the asset machine.
- [x] **10 December minimal-run continuation implementation:** prepared a separate-output controller with immutable source/control import, original gate/environment/model/data/source guards, six reused cells and only eight new cells (256 scored + 96 profile generations; one 2-hour packet). Generation/scoring stay unchanged; explicit `record_and_continue` scheduling keeps cutoffs visible and quality pending. CPU-only five-suite video preparation verifies catalog references, selects seed-42 metadata/workload video clusters with inclusion weights, reconstructs Video-MMMU correctness from exact pinned helpers and backtests accuracy/model/request times at 5% without seed search. Failed/missing checks remain explicit; no video GPU readiness is inferred. Automatic complete-bundle export includes quality/video evidence and reuse receipts. **159 CPU tests pass in 29.905 s** plus six actual pinned scalar-helper checks. [Source-hashed receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_static_followup_cpu_validation_20261210.json). No original source/gate-critical/kernel/training/server dependency change or remote/GPU execution.
- [x] **10 December completed continuation returned/reviewed:** 114 payloads verify; all 40 recorded source hashes match locally. All 14 cells / 614 scored requests completed with six reused/eight new; positive packed-W8 calls, exact layer budgets and all 876 pruned cache-step records pass independent numeric checks. Descriptive image macro score 78.125→75.000% (−3.125 pp), median fixed-32 speedup 1.017x, five suites lose accuracy and two tie; the one ScienceQA cutoff remains. All five video backtests recompute from 4,280 transferred numeric records: only VideoMME and Adaptation pass both historical W4 accuracy/model-time checks. No request-time evidence or W8 video acceptance. [Review and source-hashed numeric receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/static_pilot_review_and_video_design_20261210.md). No pilot rerun is needed.
- [x] **10 December video adapter validation design:** proposed global layer-1 selection across chunked prefill, original M-RoPE/DeepStack, per-layer physical caches, shared adaptive spatial baseline and BF16 guards. User-requested LLMC inspiration is grounded in pinned model/reducer/evaluator sources and targeted LLMC+/FastVID reading; explicit phases avoid misclassifying one-token prefill tails. Proposed six engineering fixtures / one A100 / 2-hour packet, 34 generation passes plus small replay/vision/arithmetic checks; one curated return bundle. No video adapter code, toolkit integration, new GPU dispatch or scope expansion was implemented.
- [x] **10 December user-authorized implementation:** user selected **static FastV first** and **one predetermined larger metadata-only video-subset revision**. Implemented global chunked video selection, per-layer physical KV caches, original M-RoPE/DeepStack and BF16 guards; paired deployed W8 r100/r50 across full supported single-image populations and five representative video suites. Revised TempCompass/Perception/Comprehension counts 600/270/285; original VideoMME/Adaptation 100/50 unchanged. All five historical 5% point backtests pass; original failures remain. Total 1,305 video questions/arm; historical paired W4 model cost 52.03 h is not a W8 forecast. [Current packet](../reproduction/GRACE/evaluation/docs/README_postquant_static.md) requires an explicit user GPU budget, runs one two-hour source-bound video gate before dispatch, stops for review on inconsistent medium-fixture speedup, reuses exact completed evidence and exports one lossless numeric bundle on completion/failure/budget stop. No repeated image pilot, remote/GPU execution, dependency/kernel/model change, commit or synchronization was performed. Local validation and unavailable pinned-harness checks are recorded in [the current CPU receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_static_cpu_validation_20261210.json).
- [ ] Manually review/synchronize the static packet and choose its GPU wall budget; run the bounded engineering gate or combined gate/full packet, return its entire curated bundle, then review numerical correctness, video subset uncertainty, accuracy loss/cutoffs and actual/fixed-output/model/request runtime before quality acceptance or further methods. Real pinned harness requests/scorers are exercised during CPU server preflight before CUDA; local fixtures alone cannot establish CUDA/pretrained-model correctness. The proposed 72-hour command is a reviewable ceiling, not an approved allocation or promised runtime.
- [x] **10 December user-run CPU-preflight failure corrected locally:** TempCompass 600 and VideoMME 100 preflights completed; Video-MMMU Perception processed 270 requests but excluded all synthetic empty responses as `API Error`, then the strict scalar guard stopped before protocol freezing/GPU dispatch. Fixed only synthetic replies to nonempty `A`, retained invalid-score rejection with numeric failing doc IDs, and added the exact pinned parser/aggregate regression through a simulated harness API. **30 focused CPU checks pass in 8.740 s**. [Correction receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_preflight_fix_cpu_validation_20261210.json). Same-command retry after reviewed synchronization; no output deletion, dependency/kernel change, GPU rerun or old gate replacement is required by this failure. Actual server harness retry and GPU evidence remain pending.
- [x] **10 December next user-run policy error corrected locally:** all five synthetic harness preflights now complete (600/100/270/285/50); fixture preparation fails on missing `video_fps` inherited from an image-only pilot policy. Explicitly freeze 2 fps in the current spec and validate execution-policy inputs before harness/geometry work. Integrated CPU preparation now reaches all six fixture geometries and frozen job/protocol writes, then exercises the worker's actual adaptive input adapter with simulated assets, checking frame/grid pairing and context reserve. **62 focused CPU tests pass in 12.216 s**. [Policy correction receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_video_policy_fix_cpu_validation_20261210.json). This failure still precedes protocol freezing/GPU dispatch; same-command retry preserves output and gate evidence. Real GPU numerical/performance/quality validation remains pending.
- [x] **10 December gate initialization failure reviewed/corrected locally:** user supplied the child exception after `load_w8` returned: parent device/runtime identity fails before any fixture generation. Live capability is a tuple while saved JSON is a list; direct equality falsely rejects equivalent values. Shared worker/reader/export validation normalizes only that representation, records six field comparisons and still rejects actual GPU/capability/version drift with explicit values. **53 focused CPU tests pass in 16.902 s**, including simulated worker initialization and real-drift rejection through completion reading/export. [Correction receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_environment_fix_cpu_validation_20261210.json). Failed `_001` attempt/protocol/bundle stay intact; current spec targets fresh `_002` under the same launcher. Ten original gate-critical sources are unchanged. A documented read-only saved-environment check can identify additional genuine differences without another model load; fresh GPU video gate and full benchmark results remain pending.

- [~] **10 December, 12:39 SGT user-run pilot stop:** ScienceQA `fastv_r050` worker reports exit 0; the matrix stops intentionally on positive output-cutoff evidence. Exact count, cause and accuracy/runtime impact await comparison/protocol and health diagnostics. The completed-matrix exporter rejects this partial run; documented the [existing health/diagnostic transfer route and full/video prerequisites](../reproduction/GRACE/evaluation/docs/README_static_fastv_pilot.md#pilot-stopped-for-cutoff-review). Same-command resume reencounters the recorded cutoff. Preserve results; no cap/stop-rule changes, GPU rerun, video manifest acceptance or broader execution occurred. Full native image populations include unsupported multi-image MMMU rows; FastV video/chunked-prefill support and representative accuracy/time backtests remain separate required work.
- [x] Correct the baseline plan per the user's 8 December clarification: the previous reduction matrix was **W4, not W8**. Its scores/timings cannot fill W8 control cells. Reuse W4 saved outputs for within-model representative-subset backtests, then freeze IDs for W8.
- [ ] Run fresh matched **W8 accuracy/runtime baseline ablations**, including no pruning and the resolution/uniform/merge controls needed for comparisons. Reuse protocols/code, not W4 numerical results. Use the seven image suites and accepted representative video subsets; full video populations/broad sweeps remain separately bounded compute decisions.
- [x] Implement opt-in static FastV in GRACE: selected-query scoring, ordered compaction, original M-RoPE, pending DeepStack gathering, request-local state and per-layer KV telemetry. CPU full-retention logits/generation and fixed-subset cached/uncached replay pass.
- [x] Implement experimental compact W8 with FP32 learned scales and strict export/sidecar reconstruction; CPU signed-code/coverage/failure tests and offline FP16/BF16 A100 compilation pass. This is not CUDA or pretrained-model validation.
- [~] User-run bounded W8 conversion/static correctness gate, followed by a three-question paired image smoke. First diagnostic at 13:22 SGT on 8 December reached packing and failed `Expected one FP32 learned log_scale per group`. Local fix accepts saved FP16/BF16/FP32 logs and computes `exp(log_scale.float())` as the trainer does, retaining exact reconstruction and module coverage guards. 52 CPU tests pass, including real-exporter dtype regressions; a fresh manual server retry remains required. No GPU action was executed by the agent.
- [~] User-reported second SDPA attempt, clean GRACE `8fcadd4`, failed at **13:35:53 SGT**, before pruning: 25,660/151,936 full-model logits fail the `.03/.03` comparison (max absolute error .34375). All 18 synthetic kernel and 14 sampled real-linear checks passed; reference no-pruning RMS is .000338. The completed W4 gate checks FP16 kernel arithmetic, not this whole-model BF16 contract. Preserve the [curated failure](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/server_sdpa_failure_20261208_053553.json). Failed-metric persistence, same-feature native/static, per-layer, actual-activation shadow-linear and precision-control diagnostics are implemented locally; **59 CPU tests pass**. Original threshold and failed status remain. Follow the [bounded diagnostic retry](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#full-model-sdpa-parity-failure--8-december-1335-sgt); no confirmed packed-kernel/SDPA root cause or passed W8 gate yet.
- [x] Review the supplied third diagnostic at **16:18:43 SGT**, source hashes matching GRACE `e59a127`: all 196 CUDA reconstructed weights, same-feature packed native/static outputs and roundtrip features are bitwise exact; eight greedy tokens match. Dense default/full-accumulation logits themselves fail `.03/.03` (RMS .076689); packed/default RMS is .067270 and packed/full-accumulation remains failing at .071093. All five retained actual-activation probes pass against full accumulation, while nine linears fail against default dense reduction. This identifies a large BF16 reduction contribution, not a passed gate or complete all-196 arithmetic proof. Preserve the [curated diagnosis](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/server_sdpa_diagnosis_20261208_081843.json).
- [x] User approved and local code implements [FP32-oracle v2](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#approved-fp32-oracle-v2-implementation): independent FP32 references for every real packed-linear invocation at prefill/decode, unchanged local tolerances, strict same-backend FastV/cache checks, separate dense/packed drift and explicit unevaluated quality status. Synthetic cases add actual decoder dimensions, zero/cancellation and ragged/decode/prefill shapes. **66 CPU tests pass in 19.866 s**; [source-hashed record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/archive/local_cpu_validation_history.json). Matrix guards require the v2 contract and matching precision settings; original failed reports remain untouched and ineligible. No retraining, re-export, kernel or dependency changes.
- [~] User-run v2 gate at **17:24:24 SGT**, source `7bbf1c0`, passes **196 real modules / 1,764 actual linear calls** and all adapter checks: bitwise native/static and three pruned cache replays, eight matching greedy tokens, feature roundtrip and repeat state. Static FastV executes at 45/90 retained visual tokens after layer 1. **Only synthetic kernel checks block acceptance**; their per-case details were omitted by the compact exporter. Preserve the [curated failure](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/server_v2_synthetic_failure_20261208_092424.json). Exporter fixed locally; 25 targeted CPU tests pass. Extract failed `kernel_checks` from the existing full server report using the [JSON-only command](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#v2-synthetic-kernel-failure-review--8-december-1724-sgt); **no new GPU run yet**. Classify dtype/shape/pattern/error before any kernel/test correction. Packed matrix acceptance remains blocked; independent preparation can continue. No retraining indicated.
- [x] Classify the same 17:24 SGT failure using the subsequently supplied full report: **56/58 synthetic cases pass; both failures are FP16 random 6,144→2,048 tests**, M=33/577 with 1/67,584 and 3/1,181,696 mismatches at `.002/.002`. All 29 BF16 synthetic cases and 1,764 real BF16 calls pass. See the [full-report review](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/server_v2_fp16_case_review_20261208.md). The current loader uses BF16; a separately enforced/versioned BF16-only contract is proposed, not approved or implemented. Exact FP16 numerical cause and quality impact remain unproven. Gate stays failed; no new inference, threshold change or retraining indicated.
- [x] User approved the BF16-default scope with explicit `--allow-fp16` opt-in. Implemented `w8_fp32_oracle_v3_dtype_scope`: default false rejects FP16 activations/autocast/exports; gate and matrix persist/match the precision policy. Opt-in permits FP16 and requires both synthetic suites, preserving all failures. Model loading remains BF16. **73 CPU tests pass in 27.728 s**; [validation record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/archive/local_cpu_validation_history.json). The [current packet](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#current-bf16-default-v3-packet--8-december) supersedes earlier v2 commands. Fresh user-run v3 GPU gate must pass before paired static smoke; no GPU run, threshold relaxation, GEMM arithmetic change, retraining or re-export occurred. Old reports remain failed.
- [~] User-supplied **18:05 SGT** smoke traceback passes v3 gate/model validation and dataset checks, then fails `Wrong training initialization` before any matrix worker. The validator compares saved/current absolute initialization paths; the curated W8 recipe records the old account root. Local fix accepts relocation only with matching configured/recorded initialization SHA256 **and actual current initialization weight hash**, returning/storing a provenance receipt. All other guards remain. **81 CPU tests pass in 25.285 s**; [record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/archive/local_cpu_validation_history.json). Follow the [CPU check and fresh smoke retry](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#export-initialization-preflight-fix--8-december-1805-sgt). Actual server recipe/hash verification remains pending; full v3 metrics were not supplied. Existing matching gate is reusable because no gate-critical source/model/precision changed. No GPU execution or metadata rewriting occurred; static-worker start trigger remains unsatisfied by controller preflight alone.
- [~] Subsequent user traceback reaches matrix environment recording after source/export preflight, then fails `PackageNotFoundError: lmms-eval`. The pinned source import was already checked; the active Python lacks distribution metadata. Documented [targeted editable-registration repair and CPU metadata check](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#lmms-eval-metadata-repair-after-migration--8-december) using the existing checkout, no dependency resolution or numerical-runtime change. Server repair remains user-operated/unverified; no agent installation, GPU run or new runtime code. Static worker has still not been shown to start.
- [x] User reported missing `qwen-vl-utils` metadata and requested one user-run automatic package-repair sweep. Implemented [Bash entry point and guide](../reproduction/GRACE/evaluation/docs/README_migration_packages.md): inventory all runner metadata/core imports, repair missing/moved editable registrations or pinned distributions with `--no-deps`, recover known import/gate versions, preserve registered versions, and aggregate failures into ignored reports. `--check` is read-only; `--all-requirements` includes the wider snapshot. **92 CPU tests pass in 17.242 s**, including 11 mocked-install policy tests; local real `--check` made no installations/version changes. Server repair remains manual/unverified. No file/model/dataset migration audit, GPU validation or gate-critical source change is claimed.
- [ ] After shared runtime correctness is resolved and user-supplied evidence confirms static FastV has started on the server, implement **dynamic FastV, DART and SparseVLM** locally with independent self-checks, without another routine local implementation approval. Dynamic FastV first uses uncached prefix reranking; an irreversibly pruned static cache cannot restore discarded candidates. Pin DART/SparseVLM versions/licenses and test reference semantics; label partial SparseVLM ablations accurately. Keep GPU dispatch manual.
- [x] **10 December frozen candidates returned:** metadata/workload-stratified seed-42 manifests contain **50 TempCompass**, **100 VideoMME (50 short + 50 medium)** from 1,800 questions, and **50 per Video-MMMU split (150 total)**, with video clustering, question inclusion probabilities and expansion weights. Selection is complete; routine W8 acceptance is pending.
- [~] **10 December backtests executed/recomputed:** all five model-time estimates pass 5%; accuracy passes only VideoMME (+0.813% relative error) and Adaptation (+2.963%). TempCompass +11.920%, Perception −17.088% and Comprehension −40.728% fail. Every suite/split must pass **both accuracy and model-time extrapolation within 5% relative error**; request-time estimates remain unassessed because none were recorded. Preserve percentage-point errors, conditional uncertainty/coverage limitations and W4-to-W8 timing boundaries. Do not search seeds or relax thresholds. Retain all failed candidates; human acceptance and a video adapter gate are required before routine W8 evaluation.
- [ ] Reuse historical VideoMME sampling helpers where suitable, preserving the old 25+25 manifest. Fresh timing discrepancies of 15–17% mean same-run fit is not a guarantee for new W8/method timings. Raw per-question artifacts are absent locally; obtain user-operated server analysis/compact evidence rather than regenerating full runs.
- [x] Implement readable per-attempt progress, warning/error/traceback capture and 30-second CPU heartbeats in the gate/matrix workers; retain per-question telemetry and compact result summaries. Add a read-only local health command detecting stale/missing evidence, PID reuse and lack of stage progress; all raw logs/snapshots stay in ignored experiment folders. CPU-tested, not server-validated. See the [manual monitoring workflow](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#logging-and-health-checks-without-agent-server-access).
- [ ] User-run health workflow: launch manually, inspect progress/health and GPU activity, return a compact snapshot plus relevant log tail/source IDs for local analysis. Liveness does not certify correct computation. Do not retrofit a running job or automatically restart/terminate from health flags.
- [~] Develop locally and analyze supplied evidence autonomously within agreed A1 scope. The BF16 W8 gate and completed static image pilot now have returned audit evidence; dynamic FastV GPU validation and DART/SparseVLM remain pending. The user operates the protected server. Existing boundaries for GPU work, scope/baseline or substantial dependency changes, commits/pushes and destructive actions remain. Five video subset candidates are frozen; two pass historical W4 backtests, none has W8/video adapter acceptance.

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
