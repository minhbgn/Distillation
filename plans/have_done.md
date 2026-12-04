# FYP Progress Log

**Purpose:** Brief weekly index pointing to detailed records. This is the map, not the journal.
**Last updated:** 2026-11-26

---

## Phase 1: Literature Review & Baseline Selection (Weeks 1-2) — COMPLETE

### Week 1 (Aug 14-17): Project Kickoff & Literature Survey

- Created full 45-week project plan → [1_initialization_plan.md](1_initialization_plan.md)
- Defined methodology: survey → select ONE baseline → reproduce → extend
- Established hardware: 4xA100 (40GB), 1xV100 (32GB). Target: 7-8B teacher → 0.5-2B student
- Skimmed KD surveys, evaluated 4 Tier 1 + skimmed 4 Tier 2 candidates → [reading_log.md](../literature_review/reading_log.md)
- Completed comparison table → [todo_plan.md Section G](todo_plan.md#g-comparison-table)
- Hardware-constrained search for 4xA100-compatible papers → [hardware_constrained_candidates.md](../literature_review/hardware_constrained_candidates.md)

**Key decisions:**
| Decision | Date | Rationale |
|----------|------|-----------|
| LLaVA-MoD eliminated | Aug 17 | Requires 16 GPUs, OOM on 4 GPUs per Issues page |
| LLaVA-KD deprioritized | Aug 17 | Training code references local paths not in repo; 13 open issues |

### Week 2 (Aug 18-20): Baseline Selection

- GRACE selected as baseline after PhD candidate discussion → [meeting notes](../meetings/2026-08-20.md)
- Created reproduction plan → [2_reproduction_plan.md](2_reproduction_plan.md)

---

## Phase 2: GRACE Analysis & Reproduction (Weeks 2+) — IN PROGRESS

### Week 2 (Aug 21-27): GRACE Deep Analysis & Setup

Current tasks tracked in → [todo_plan.md Section 2.1-2.4](todo_plan.md#-current-focus-week-2-aug-21-27)

- [ ] GRACE paper deep analysis (both KD and QAT paths) → notes in [deep_reads/grace.md](../literature_review/deep_reads/grace.md)
- [ ] Codebase understanding — map code to paper equations
- [ ] Environment setup & smoke test on 4xA100
- [ ] Gap analysis & takeaways

---

## File Index

2026-11-24 (LLMC+ latest-main upgrade): By user request, moved the working
checkout to latest upstream `main`, verified via GitHub and pinned to
`86f564ddb1d6548b228c67a10509a4ed7264345c`. Preserved the original v1.5.0
workbench audit as a checksummed 15-file historical snapshot, rebased the same
two evaluator/processor fixes, and refreshed all 372 parent-tree source hashes.
Source integrity, fresh patch replay, historical snapshot and CPU contract
checks passed; no dependency installation or model inference.
[Active audit](../reproduction/llmc_token_only/reports/upstream_provenance.md).

2026-11-24 (LLMC+ source preparation): Inspected the user-supplied LightCompress
clone, selected v1.5.0 at `04eeca15ce0e89a95fc8548fa4d33ff2fefb54ba`,
and checked it out with a saved two-file Qwen2.5 evaluator/processor patch.
Recorded patch/source hashes, paper/repository/history links, generic-config
gaps and the distinction between a justified reference revision and the exact
author experiment. Source-integrity and CPU contract checks passed; no real
dependency installation or model inference. [Audit and verification commands](../reproduction/llmc_token_only/reports/upstream_provenance.md).

2026-10-17 (unified video default): User selected **2 fps / 256 px longest side
for every video suite**, including TempCompass. Updated the CLI default and
guide to use one full-run command for all ten models × five tasks; later
resolution experiments pass `--longest-side` explicitly. Earlier source-resolution
audits remain archived. No inference or training launched for this change.
[Run command](../reproduction/GRACE/evaluation/docs/README_video_evaluation.md#commands).

2026-10-17 (Video-MME download completion): Verified all 900 extracted videos
and 2,700 questions, and checked all ten checkpoints. Full CPU input preflight
at 2 fps/source resolution found zero first-frame/metadata probe errors but
1,623 context overflows (short 0, medium 723, long 900). Updated guides and
explicit suite/output commands; no GPU inference or training was launched.
[Audit](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/reports/videomme_input_audit_20261017.json).

2026-10-17 (evaluation layout): Grouped shared evaluation scripts by role and
centralized project READMEs in `evaluation/docs/`, with a master tool index.
Preserved pre-layout sources and original checksums, updated entry points and
links, and kept old experiment manifests/results unchanged. All 50 CPU tests
passed; no inference or training. [Index and migration policy](../reproduction/GRACE/evaluation/docs/README.md).

2026-10-17: Implemented the ten-model offline video evaluation matrix with
user-selected 2 fps/source-resolution inputs and exact visual/text token
telemetry. Six focused tests and all ten one-question GPU smoke checks passed;
LoRA-GRACE W4 also completed inference on a 10,997-token input without truncation.
Full CPU audit: all TempCompass questions fit context, but 261/300 questions per
Video-MMMU set overflow; Video-MME lacks 253 videos. Full GPU scores remain
pending. No training. [Guide](../reproduction/GRACE/evaluation/docs/README_video_evaluation.md)
and [EXP-004](../experiments/log.md#exp-004-offline-video-evaluation-and-token-accounting).

2026-09-13: Added matched two-A100 SFT/QAT/GRACE LoRA recipes, strict shared
subset preparation, profile/budget controls and checkpoint exports. Corrected
tokenizer and image pixel-limit propagation. CPU regression checks and an
eight-example real-data preflight passed; GPU profiling, distributed restart
and benchmark comparison remain pending. See the
[run guide](../reproduction/GRACE/qwen-vl-finetune/scripts/README_constrained.md)
and the dated checklist in [todo_plan.md](todo_plan.md).

| File | Purpose |
|------|---------|
| **Plans** ||
| [1_initialization_plan.md](1_initialization_plan.md) | Full 45-week project plan, phases, hour budgets |
| [2_reproduction_plan.md](2_reproduction_plan.md) | GRACE technical analysis + step-by-step reproduction guide |
| [todo_plan.md](todo_plan.md) | Active task list + comparison table |
| [have_done.md](have_done.md) | This file — weekly progress index |
| **Literature** ||
| [reading_log.md](../literature_review/reading_log.md) | Master list of all papers read/skimmed |
| [candidate_papers.md](../literature_review/candidate_papers.md) | Initial Tier 1-4 paper survey |
| [hardware_constrained_candidates.md](../literature_review/hardware_constrained_candidates.md) | 4xA100 feasibility search |
| [deep_reads/grace.md](../literature_review/deep_reads/grace.md) | Detailed GRACE paper notes |
| **Meetings** ||
| [2026-08-20.md](../meetings/2026-08-20.md) | PhD candidate discussion — GRACE selection |
| **Experiments** ||
| [experiments/log.md](../experiments/log.md) | Chronological experiment journal (empty, starts Week 2-3) |

2026-09-25: Recovered the seven published GRACE evaluation script recipes,
recorded the README/harness conflict and differing released processor bounds,
and added an isolated standard protocol with MMMU runtime/prompt/scoring fixes.
CPU preflight and regression tests passed; GPU scoring and live judging remain
pending. [Audit and commands](../reproduction/GRACE/evaluation/docs/README_paper_protocol.md).

2026-10-05: Prepared isolated released-SFT QAT/GRACE W4/W8 controls with a 589,824-pixel (up to 576 merged visual tokens) ceiling and the latest seven-suite evaluation wrapper. All four bounded maximum-token memory/export checks passed on two A100 40GB GPUs. CPU token-count preview confirms increased headroom; full preparation/training/evaluation remain for the user to launch. Fixed MMBench JSON histogram-key validation with regression coverage. [Run guide](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/README.md) and [memory evidence](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/memory_report.md).

2026-10-05 (sequence-budget revision): User raised the new experiment to **4,096 total tokens**. Added a recipe-aware `run_memory_checks.sh` that regenerates reports and reuses only validated matching checks. All four GPU stress/export checks passed: GRACE 31.89 GiB and QAT 13.08 GiB peak reserved per GPU at both W4/W8. Full training/evaluation remain unstarted. [Current evidence](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/memory_report.md).

2026-10-12: Audited the completed larger-budget QAT/GRACE experiment against the evaluation-only baseline: 28/28 new pairs complete, all 91 saved comparison pairs validated on CPU. New means QAT W4/W8 75.77/77.37, GRACE 74.56/74.86. Added per-task/category comparisons, token/subset audit, actual training costs, CSV and PNG/PDF figure. Historical MMBench scores were validated without rewriting their missing completion markers. [Completed report](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md).

2026-10-12 (next-stage plan revision): Adopted the completed 576-cap / 4,096-total-token QAT W4 configuration, with QAT W8 as the quality reference. Next: learn/reproduce LLMC+ token reduction, validate inference-only composition, then compare sequential and joint CE-only QAT. Expand useful findings or investigate alternative pruning/sparse attention based on measured quality and resources; new GRACE training and image-budget expansion are conditional. Removed the two historical cleanup prerequisites and synchronized the checklist, reading priorities and project guide. Planning only; no new workloads launched. [Revised proposal](3_llmc_grace_proposal.md) and [active checklist](todo_plan.md).

2026-11-26: Completed LLMC+ reproduction Step 3 in isolated **`conda activate llmc`**. Locked the Qwen2.5-VL dependency stack and exact evaluator Git commit; resolved PyArrow/Decord compatibility and excluded unused qtorch after a native import-stack abort. Added a cache-safe FastV attention probe patch. `pip check`, full imports, eight CPU and eight A100 BF16 eager/SDPA prefill/decode cases (including exact no-op parity) pass; `grace` package lists match before/after. [Environment setup, locks and rebuild evidence](../reproduction/llmc_token_only/reports/environment.md). Pretrained model/data setup and benchmark reproduction remain pending.

2026-11-26 (model follow-up): Pinned and downloaded Qwen2.5-VL-7B-Instruct `cc594898...` under `llmc_token_only/model/`, after cache/disk inventory and verified reuse. All files, 66 processor cases and three actual LLMC/evaluator A100 BF16 full-token generations pass; evaluator inputs include 2014 visual tokens and reuse the same 7B model/tokenizer/processor. Measured the model/evaluator 1280/2048 pixel-cap mismatch and a small-image rounding difference, then saved the provisional source-derived evaluation policy with explicit M1/P1 paper uncertainties. Runtime package freeze remains unchanged. [Model setup, checks and contract](../reproduction/llmc_token_only/model/README.md). Dataset/scorer contracts and benchmark reproduction remain pending; source/workbench layout is preserved.
