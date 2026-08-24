# Codex Project Guide — LLM-Distillation FYP

## Purpose and current state

This is an NTU FYP on **training-based compression of vision-language models (VLMs)**. The intended research arc is:

1. Survey VLM/LLM knowledge-distillation (KD) methods.
2. Reproduce one strong, publicly released baseline.
3. Analyze its weaknesses and extend it with adaptive compression **during** distillation.

The repository is presently a **planning, literature-review, and experiment-record workspace**. It does not yet contain a cloned GRACE codebase, environment files, datasets, checkpoints, or experiment outputs. Do not assume a standard Python package structure exists yet.

## Non-negotiable project decisions

- **Selected baseline:** GRACE — *Gated Relational Alignment via Confidence-based Distillation for Efficient VLMs* (ICML 2026).
- **Selection date/rationale:** 2026-08-20, following a discussion with the PhD candidate advisor; details are in `meetings/2026-08-20.md`.
- **Target reproduction:** primarily Qwen2-VL 7B → Qwen2-VL 2B, with GRACE's BF16 KD and INT4 KD+QAT paths. The GRACE repo also has Qwen3-VL 8B → 2B support.
- **Available hardware:** 4×A100 with 40GB each (primary) and 1×V100 with 32GB (secondary/debugging). Paper-scale configurations using 8–16 large GPUs cannot be assumed to run unchanged.
- **Methodological constraint:** focus on reproducing GRACE well before broadening the literature survey or implementing a new compression method. LLMC+'s training-free methods are future integration work, not the current baseline task.
- **Success expectation:** hardware adaptations may prevent exact paper numbers; first aim for stable completion, coherent outputs, and comparable relative trends.

## Current priority

Phase 1 (baseline selection) is complete. Phase 2 is active: **GRACE deep analysis, codebase mapping, local environment setup, and a one-step smoke test**.

Before starting an abbreviated or full run, establish:

- a mapped GRACE codebase (paper equations → modules/training loop),
- a local 4-GPU DeepSpeed setup,
- model/data paths and storage feasibility,
- a one-step run with non-zero CE, GDKD, and RCKA losses, and
- recorded GPU memory use and configuration choices.

For the authoritative checklists, use `plans/todo_plan.md` sections 2.1–2.4. For the detailed technical procedure, use `plans/2_reproduction_plan.md`.

## Repository map

| Path | Role | When to update/read |
|---|---|---|
| `plans/1_initialization_plan.md` | Master 45-week FYP strategy, scope, milestones, and phase/hour budgets. | Read for project-level decisions and schedule changes. |
| `plans/2_reproduction_plan.md` | GRACE method breakdown, expected upstream repo layout, hardware adaptation, staged reproduction, fallbacks, and success criteria. | Primary technical guide for GRACE work. |
| `plans/todo_plan.md` | Active and historical task checklist; Section G contains baseline comparison evidence. | **Source of truth for the current task status.** Mark completed/blocked work here. |
| `plans/have_done.md` | Short weekly progress index and document directory. | Update after meaningful milestones; keep it brief. |
| `literature_review/reading_log.md` | Canonical one-row-per-paper reading/triage log. | Add/update whenever a paper is skimmed, evaluated, deeply read, selected, or eliminated. |
| `literature_review/candidate_papers.md` | Initial multi-tier candidate survey. | Historical selection context; do not treat it as the active task list. |
| `literature_review/hardware_constrained_candidates.md` | Assessment of papers/frameworks plausible on 4×A100 40GB. | Consult for fallback infrastructure/candidates if GRACE is blocked. |
| `literature_review/deep_reads/GRACE/grace.md` | Detailed personal GRACE notes and prerequisite concepts. | Extend while reading; `plans/2_reproduction_plan.md` remains the more structured implementation guide. |
| `meetings/` | Decision records from advisor/PhD candidate discussions. | Preserve decisions verbatim; add dated meeting notes. |
| `experiments/log.md` | Chronological experiment journal, currently a template only. | Create an `EXP-###` entry for every substantive smoke/abbreviated/full/ablation run, including config, data, commit, metrics, memory, and outcome. |
| `2508.09981v2.pdf` | Local paper/reference PDF. | Inspect only when needed; avoid duplicating its contents across notes. |

## GRACE quick reference

GRACE uses three KD components plus optional quantization-aware training (QAT):

- **GDKD:** confidence-gated decoupled logit KD. Teacher entropy downweights uncertain token supervision.
- **RCKA:** relational CKA alignment on visual-token representations, allowing teacher and student hidden dimensions to differ.
- **Adaptive IB controller:** dynamically adjusts the KD weight `β` using an EMA-smoothed, dual-ascent-style feedback mechanism.
- **Path A — KD only:** BF16 student with `L_total = L_CE + β·L_GDKD + ω·L_RCKA`.
- **Path B — KD + QAT:** adds group-wise LSQ fake quantization (INT4/INT8); quantizes LLM linear layers while the vision encoder and LM head stay BF16 (projector is trained in BF16).

The expected external GRACE repository has its main Qwen training code under `qwen-vl-finetune/qwenvl/train/`, notably `train_qwen_grace.py`, `grace_modules.py`, and `qat_modules.py`. Confirm this against the cloned revision before editing—this workspace does not yet vendor that repo.

## Working conventions

- Treat `plans/` as the authoritative project documentation; resolve any apparent conflict in favor of the most recent explicit status/meeting decision.
- Keep the division of records clean: plans/checklists in `plans/`, paper notes in `literature_review/`, decisions in `meetings/`, and empirical run records in `experiments/log.md`.
- Use dated filenames for new meeting notes and stable, descriptive filenames for literature notes.
- Record hardware adaptations precisely: GPU count/VRAM, precision, DeepSpeed ZeRO stage, per-device batch size, gradient accumulation, sequence/image-token settings, checkpointing/offload choices, dataset subset, seed, and observed peak memory.
- Do not silently overwrite research records. Prefer additive updates and document changed assumptions.
- The worktree already includes intentional uncommitted documentation additions and a deletion of the old root `initialization_plan.md`; preserve unrelated changes. The current canonical initialization plan is `plans/1_initialization_plan.md`.

## Useful next actions

1. Clone/audit GRACE outside this repository or in a clearly named subdirectory, then map actual files to the plan.
2. Prepare a minimal 4×A100 40GB configuration (start with gradient checkpointing, per-GPU batch size 1, and appropriate DeepSpeed; escalate to ZeRO-3/offloading only if required).
3. Run and document a one-step smoke test before downloading/running a full training workload.
4. Update `plans/todo_plan.md`, `plans/have_done.md`, and `experiments/log.md` with evidence as each milestone is reached.
