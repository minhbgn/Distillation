# Codex Project Guide — LLM-Distillation FYP

## BF16 checkpoint provenance — corrected 2026-10-05

The authors' [Training → BF16 SFT baseline](reproduction/GRACE/README.md#1-bf16-sft-baseline) explicitly identifies `finetune_qwen3vl_2b_bf16.slurm` as the source of the released `Qwen3-VL-2B-GRACE-BF16` checkpoint. That launcher calls the ordinary SFT trainer. Treat the release as **BF16 SFT, without GDKD/RCKA**, regardless of the GRACE project name or generic model-card wording.

- Current QAT branch: vanilla 2B → authors' SFT → CE-only LoRA-QAT, with no distillation in these adaptation stages.
- Current GRACE branch: the same SFT initialization → LoRA-QAT + GDKD + RCKA.
- The released SFT checkpoint differs from our earlier local vanilla-initialized `sft_2b` checkpoint. Do not substitute one for the other.
- A BF16 KD-only configuration is a separate possible method, not the documented source of this release.
- The current evidence favors QAT over matched GRACE on the reported mean. Do not qualify this by claiming the QAT initialization was already distilled. The cost of the preceding SFT stage still belongs in end-to-end cost accounting.

This corrects earlier interpretations of the checkpoint name as inherited distillation. Preserve upstream source/provenance snapshots; correct our analytical notes instead.

## Purpose and current state

This is an NTU FYP on **training-based compression of vision-language models (VLMs)**. The intended research arc is:

1. Survey VLM/LLM knowledge-distillation (KD) methods.
2. Reproduce one strong, publicly released baseline.
3. Analyze its weaknesses and extend it with adaptive compression **during** distillation.

The repository contains planning and literature notes plus the cloned GRACE codebase, environments, datasets, checkpoints and experiment outputs under `reproduction/GRACE/`. Current status and the approved LLMC+/QAT study are in [plans/todo_plan.md](plans/todo_plan.md).

## Non-negotiable project decisions

- **Selected baseline:** GRACE — *Gated Relational Alignment via Confidence-based Distillation for Efficient VLMs* (ICML 2026).
- **Selection date/rationale:** 2026-08-20, following a discussion with the PhD candidate advisor; details are in `meetings/2026-08-20.md`.
- **Current experimental backbone:** Qwen3-VL 8B teacher → 2B student; latest QAT/GRACE runs initialize from the authors' released BF16 SFT checkpoint. Earlier Qwen2-VL plans are historical.
- **Available hardware:** 4×A100 with 40GB each (primary) and 1×V100 with 32GB (secondary/debugging). Paper-scale configurations using 8–16 large GPUs cannot be assumed to run unchanged.
- **Current direction (revised by user 2026-10-12):** keep the completed 576-cap / 4,096-total-token recipe; learn LLMC+, reproduce a token-only slice, compose with QAT W4, then compare sequential pruning with joint CE-only QAT. Expand useful results or investigate alternative pruning/sparse attention after bounded failure analysis. QAT W8 is the quality reference; new GRACE/KD training and further image expansion are conditional. See [the approved proposal](plans/3_llmc_grace_proposal.md).
- **Success expectation:** hardware adaptations may prevent exact paper numbers; first aim for stable completion, coherent outputs, and comparable relative trends.

## Current priority

Constrained GRACE/QAT experiments are complete on **two A100 40GB GPUs**. Use the dated current-focus section of [plans/todo_plan.md](plans/todo_plan.md), rather than historical checklists. The selected baseline is `released_bf16_init_32k_b128_p589824_t4096_seed42`: maximum 589,824 pixels (576 merged visual tokens), minimum 4,096 pixels, 4,096 total training tokens, 32,768 saved examples, batch 128, 256 updates, seed 42. The experiment directory was previously named `..._t2048_seed42`; use the current `t4096` path for navigation without rewriting archived provenance.

All four training runs and 28/28 latest local evaluation pairs are complete and CPU-audited. QAT W4/W8 means are **75.77/77.37**, GRACE **74.56/74.86**, with GRACE−QAT **−1.22/−2.51 pp**. Average visual count is **254.64**, maximum total length **2,209**; one example was replaced and 99 positions changed relative to the old subset. QAT costs about 1.96 elapsed hours and 9.55 GiB peak reserved per GPU; its time rose 1.2–2.0% and reserved memory 12.7% versus old controls. GRACE costs about 2.50 hours and 27.13 GiB. These are training measurements, not inference speedups.

The user chose QAT W4 for the first LLMC+ integration study, with QAT W8 as the quality reference. Reuse completed controls when the verified computation/protocol is unchanged. The required joint study is unpruned/sequential QAT versus joint CE-only QAT; new GRACE training is optional. Historical MMBench bookkeeping recovery and old-report configuration cleanup are removed from active prerequisites by explicit user request; historical scores pass audit, while their missing markers remain recorded. Keep native/export and effective-update checks relevant to joint-training interpretation; defer teacher/controller checks unless returning to KD. Do not rerun completed work, expand the image cap by default, or claim the shared SFT initialization was distilled. No LLMC+ implementation or workloads have been launched by the planning revision.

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

The cloned GRACE repository has its main Qwen training code under `reproduction/GRACE/qwen-vl-finetune/qwenvl/train/`, notably `train_qwen_grace.py`, `grace_modules.py`, and `qat_modules.py`. The BF16 SFT launcher calls `train_qwen.py`; the KD-only path above must not be confused with the released SFT baseline.

## Working conventions

- Treat `plans/` as the authoritative project documentation; resolve any apparent conflict in favor of the most recent explicit status/meeting decision.
- Keep the division of records clean: plans/checklists in `plans/`, paper notes in `literature_review/`, decisions in `meetings/`, and empirical run records in `experiments/log.md`.
- Use dated filenames for new meeting notes and stable, descriptive filenames for literature notes.
- Record hardware adaptations precisely: GPU count/VRAM, precision, DeepSpeed ZeRO stage, per-device batch size, gradient accumulation, sequence/image-token settings, checkpointing/offload choices, dataset subset, seed, and observed peak memory.
- Do not silently overwrite research records. Prefer additive updates and document changed assumptions.
- Evaluation code is organized under `reproduction/GRACE/evaluation/{runners,workers,protocols,audits,data_tools}`; start at [the documentation index](reproduction/GRACE/evaluation/docs/README.md). Keep new READMEs in `evaluation/docs/`. The pre-layout sources are snapshotted in `evaluation/provenance/layout_20261017/`; retain old experiment hashes and use fresh output directories when source provenance changes.
- The worktree already includes intentional uncommitted documentation additions and a deletion of the old root `initialization_plan.md`; preserve unrelated changes. The current canonical initialization plan is `plans/1_initialization_plan.md`.

## Useful next actions

**Next evaluation session — user reminder, 2026-10-25:** revisit the [next-session evaluation follow-up](plans/todo_plan.md#next-session-evaluation-follow-up--user-request-2026-10-25). The user wants to try a **720 × 720 video-resolution configuration** (their wording: “720p (720px 720px)”) and to **streamline the image/video evaluators around lmms-eval**, replacing duplicated evaluation plumbing with a clean shared entry point. Resolve square-versus-standard-720p geometry and patch-grid alignment before implementation. Preserve the current 256 px / 2 fps baseline, VideoMME long-question exclusion, validated completion/resume behavior and historical artifacts. Validate harness parity and higher-resolution feasibility as separate changes. This update records the plan; resolution changes, migration and GPU jobs remain pending.

Follow [the current-focus checklist](plans/todo_plan.md): learn LightCompress and reproduce the selected token-only slice, validate inference-only composition on the frozen QAT W4/576-cap control, then run the focused sequential-versus-joint QAT comparison. Analyze measured quality and resource use before broadening successful findings or considering alternative pruning/sparse attention. Preserve the existing native evaluation policy, historical results and shared SFT initialization. A planning update alone does not launch workloads.
