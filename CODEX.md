# Codex Project Guide — VLM Compression FYP

**Workflow revision: 2026-12-04.** Read the root `AGENTS.md` for operating rules. This guide retains scientific decisions and historical measurements; current research task status belongs in `plans/todo_plan.md`.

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
3. Analyze its weaknesses and investigate adaptive compression, including visual-token reduction and QAT; distillation is a conditional extension, not a required ingredient of every experiment.

The parent Distillation repository owns planning, literature, meetings, and joint GRACE–LLMC research. GRACE and LightCompress (LLMC) are independent Git submodules with their own reproduction code, experiments and curated reports. Local WSL holds lightweight versioned files; models, datasets, environments, checkpoints and bulk outputs remain on the GPU server. Current status and the approved LLMC+/QAT study are in [plans/todo_plan.md](plans/todo_plan.md).

## Non-negotiable project decisions

- **Selected baseline:** GRACE — *Gated Relational Alignment via Confidence-based Distillation for Efficient VLMs* (ICML 2026).
- **Selection date/rationale:** 2026-08-20, following a discussion with the PhD candidate advisor; details are in `meetings/2026-08-20.md`.
- **Current experimental backbone:** Qwen3-VL 8B teacher → 2B student; latest QAT/GRACE runs initialize from the authors' released BF16 SFT checkpoint. Earlier Qwen2-VL plans are historical.
- **Available hardware:** 4×A100 with 40GB each (primary) and 1×V100 with 32GB (secondary/debugging). Paper-scale configurations using 8–16 large GPUs cannot be assumed to run unchanged.
- **Current direction (revised by user 2026-10-12):** keep the completed 576-cap / 4,096-total-token recipe; learn LLMC+, reproduce a token-only slice, compose with QAT W4, then compare sequential pruning with joint CE-only QAT. Expand useful results or investigate alternative pruning/sparse attention after bounded failure analysis. QAT W8 is the quality reference; new GRACE/KD training and further image expansion are conditional. See [the approved proposal](plans/3_llmc_grace_proposal.md).
- **Success expectation:** establish a matched local baseline and validated correctness first; distinguish hardware effects on latency/memory from protocol differences affecting quality. Report exact agreement, adapted reproduction, partial coverage or unmatched results honestly. Do not imply hardware differences excuse unexplained numerical discrepancies.

## Current priority

Constrained GRACE/QAT experiments are complete on **two A100 40GB GPUs**. Use the dated current-focus section of [plans/todo_plan.md](plans/todo_plan.md), rather than historical checklists. The selected baseline is `released_bf16_init_32k_b128_p589824_t4096_seed42`: maximum 589,824 pixels (576 merged visual tokens), minimum 4,096 pixels, 4,096 total training tokens, 32,768 saved examples, batch 128, 256 updates, seed 42. The experiment directory was previously named `..._t2048_seed42`; use the current `t4096` path for navigation without rewriting archived provenance.

All four training runs and 28/28 latest local evaluation pairs are complete and CPU-audited. QAT W4/W8 means are **75.77/77.37**, GRACE **74.56/74.86**, with GRACE−QAT **−1.22/−2.51 pp**. Average visual count is **254.64**, maximum total length **2,209**; one example was replaced and 99 positions changed relative to the old subset. QAT costs about 1.96 elapsed hours and 9.55 GiB peak reserved per GPU; its time rose 1.2–2.0% and reserved memory 12.7% versus old controls. GRACE costs about 2.50 hours and 27.13 GiB. These are training measurements, not inference speedups.

The user chose QAT W4 for the first LLMC+ integration study, with QAT W8 as the quality reference. Reuse completed controls when the verified computation/protocol is unchanged. The required joint study is unpruned/sequential QAT versus joint CE-only QAT; new GRACE training is optional. Historical MMBench bookkeeping recovery and old-report configuration cleanup are removed from active prerequisites by explicit user request; historical scores pass audit, while their missing markers remain recorded. Keep native/export and effective-update checks relevant to joint-training interpretation; defer teacher/controller checks unless returning to KD. Do not rerun completed work, expand the image cap by default, or claim the shared SFT initialization was distilled. The final sentence of the October planning status is superseded: LLMC source compatibility, environment and model smoke validation were subsequently reported complete, but full numerical benchmark reproduction and joint QAT remain pending. See the December transition below.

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
| `experiments/log.md` | Chronological experiment journal; inspect its latest entries before updating. | Create an `EXP-###` entry for every substantive smoke/abbreviated/full/ablation run, including config, data, commit, metrics, memory, and outcome. |
| `reproduction/GRACE/` | GRACE fork; independent QAT/KD reproduction and reports. | Keep GRACE-only code and empirical records here. |
| `reproduction/LLMC/` | LightCompress fork; independent token-reduction reproduction. | Keep LLMC-only experiments, manifests and reports here. |
| `reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md` | November token-only plan and historical evidence index. | Read before consolidation; legacy paths are historical and may not resolve locally. |
| `integration/` (proposed) | Parent-owned cross-framework adapters and joint experiments. | Create only when needed; agree on layout after inspecting code. |
| `scripts/sync_{push,pull,common}.sh` | Branch-preserving multi-repository synchronization. | Read before altering Git workflow. |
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

- **Accuracy and speed together, 30 December 2026 onward.** Every new experiment that generates benchmark answers must score accuracy, including timing studies and negative speed results. Use the same natural generations for timing and the pinned suite scorer. Stop the inference clock before persistence and scoring. Save the decoded predictions, generated token IDs, question identities, model and protocol identities, stopping reasons and integrity receipts privately on the asset machine. Checkpoint progress and support retrying scoring without regenerating answers. Verify complete coverage, per-question correctness and agreement with the native aggregate. Return only reviewed, non-sensitive numeric evidence, with per-suite and pooled accuracy, cutoffs, actual retention and timing. A scoring failure leaves the experiment incomplete. Do not silently exclude difficult cases. Keep warmups, fixed-length diagnostics and synthetic checks separate. Document why accuracy is inapplicable to tasks that produce no scorable answers. Preserve earlier timing-only evidence as recorded. This convention does not grant GPU, data, synchronization or release approval.

- **New GRACE video studies, 24 December 2026 onward.** Resolve the [shared video defaults](reproduction/GRACE/evaluation/protocols/video_defaults.json) via [video_pipeline.resolve()](reproduction/GRACE/evaluation/protocols/video_pipeline.py) once per new run. The selected configuration is B+C2+D. Pin the resolved receipt, reset lookahead at suite boundaries and document explicit overrides. Preserve historical controls and scored protocols. For a new retention or backend, carry these settings into its versioned adapter and validate before scoring. See the [packed W8 handoff](reproduction/GRACE/experiments/packed_w8_speed/README.md).

- Treat `plans/` as the authoritative project documentation; resolve any apparent conflict in favor of the most recent explicit status/meeting decision.
- Keep the division of records clean: plans/checklists in `plans/`, paper notes in `literature_review/`, decisions in `meetings/`, and empirical run records in `experiments/log.md`.
- Use dated filenames for new meeting notes and stable, descriptive filenames for literature notes.
- Record hardware adaptations precisely: GPU count/VRAM, precision, DeepSpeed ZeRO stage, per-device batch size, gradient accumulation, sequence/image-token settings, checkpointing/offload choices, dataset subset, seed, and observed peak memory.
- Do not silently overwrite research records. Prefer additive updates and document changed assumptions.
- Evaluation code is organized under `reproduction/GRACE/evaluation/{runners,workers,protocols,audits,data_tools}`; start at [the documentation index](reproduction/GRACE/evaluation/docs/README.md). Keep new READMEs in `evaluation/docs/`. The pre-layout sources are snapshotted in `evaluation/provenance/layout_20261017/`; retain old experiment hashes and use fresh output directories when source provenance changes.
- Preserve unrelated worktree changes. At the December migration verification, the local PDF `literature_review/deep_reads/GRACE/GRACE_paper.pdf` was modified and `literature_review/deep_reads/GRACE/Grace Paper Summary.docx` and `literature_review/deep_reads/grace.md` were untracked. Recheck live status; do not stage, overwrite or delete these without authorization. The canonical initialization plan is `plans/1_initialization_plan.md`.

## Historical follow-ups and next research actions

**Historical follow-up — user reminder, 2026-10-25 (recheck status before prioritizing):** revisit the [next-session evaluation follow-up](plans/todo_plan.md#next-session-evaluation-follow-up--user-request-2026-10-25). The user wants to try a **720 × 720 video-resolution configuration** (their wording: “720p (720px 720px)”) and to **streamline the image/video evaluators around lmms-eval**, replacing duplicated evaluation plumbing with a clean shared entry point. Resolve square-versus-standard-720p geometry and patch-grid alignment before implementation. Preserve the current 256 px / 2 fps baseline, VideoMME long-question exclusion, validated completion/resume behavior and historical artifacts. Validate harness parity and higher-resolution feasibility as separate changes. This October update recorded a plan, not evidence of execution. Check the current checklist and reports before treating these items as pending or active; do not interrupt LLMC consolidation for this work without a reason.

Follow [the current-focus checklist](plans/todo_plan.md): learn LightCompress and reproduce the selected token-only slice, validate inference-only composition on the frozen QAT W4/576-cap control, then run the focused sequential-versus-joint QAT comparison. Analyze measured quality and resource use before broadening successful findings or considering alternative pruning/sparse attention. Preserve the existing native evaluation policy, historical results and shared SFT initialization. A planning update alone does not launch workloads.


## December 2026 transition — active architecture and workflow

### Repository ownership and synchronized baseline

| Repository / path | Origin (our GitHub) | Upstream (original) | Active branch |
|---|---|---|---|
| Distillation (root) | `https://github.com/minhbgn/Distillation.git` | None | `main` |
| `reproduction/GRACE` | `https://github.com/minhbgn/GRACE.git` | `https://github.com/ForeverBlue816/GRACE.git` | `qat-int4-token-reduction` |
| `reproduction/LLMC` | `https://github.com/minhbgn/LightCompress.git` | `https://github.com/ModelTC/LightCompress.git` | `fyp-integration` |

Last explicitly compared migration commits (not permanent pins): parent `f2258dd402cb476c67c2ad90732dd759005ed535`, GRACE `73f9826cbd4e6a73162f798d2d5e83e1be73af1c`, LLMC `b765ab119b8001699ab9cb78c6914ea139488833`. Synchronization scripts were subsequently installed according to the user; check live HEADs and remote refs instead of expecting these hashes forever. The parent Gitlinks pin the exact child commits. Keep existing branch checkouts; the nested LLMC `lm-evaluation-harness` is deliberately uninitialized until its necessity and provenance are verified.

- Put independent GRACE work in GRACE; independent LLMC work in LLMC. Put cross-framework orchestration, adapters where practical, joint experiment protocols and combined results in Distillation. If integration requires changes inside a child, make the smallest justified, tested child change and record the corresponding parent pin.
- Do not recreate `reproduction/llmc_token_only` as an active repository or workbench. It is an ignored historical server workspace; the original `distillation_sandbox` was retired by the user. Do not resurrect either from Git history.
- Local root (WSL): `/mnt/d/Documents-NTU/09. Y4S1/SC4079 FYP/Distillation`. Server root: `/raid/bgnminh/Distillation`. Prefer repo-relative paths and configurable external asset roots over embedded machine-specific paths.

### LLMC reproduction handoff

The November plan (`reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md`) reports the following prior evidence, which must be checked against the actual files before reuse:

- Original LightCompress base `86f564ddb1d6548b228c67a10509a4ed7264345c`; the fork includes compatibility changes in `fastv.py`, `eval_vqa.py` and `qwen2_5vl.py`. Preserve the upstream base, patch identities and old validation evidence. The FastV cache-safe attention probe prevents double-writing to KV cache. Do not assume new code has passed the old tests.
- Qwen2.5-VL-7B-Instruct reference candidate at `cc594898137f460bfe9f0759e9844b3ce807cfb5`; the exact authors' checkpoint and image policy remain unresolved. Python 3.11.13, Torch 2.6.0+cu124, Transformers 4.51.3, qwen-vl-utils 0.0.11 and lmms-eval tag v0.3.5 (commit `f7a6d6bf6b1622e08ebf5336a48f98e69d503ea6`) were reported as the validated reference environment. Recheck paths/permissions and environment viability following account migration. Do not install these dependencies into GRACE's environment.
- Reported CPU/A100 tiny-model checks and pretrained 7B generation checks passed; no full benchmark reproduction is claimed. The legacy workspace may still contain usable weights and environments, but the new implementation must not depend on its scripts as the active project. Reuse assets via configurable paths, with a plan to retire old paths only after verification.
- Reference experiment: LLMC+ arXiv:2508.09981v2, Table 5 Qwen2.5-VL-7B slice and Appendix C Table 17, full-token baseline plus FastV and DART at nominal 33.3%, 22.2%, 11.1% retention across seven suites. The 49-cell design is a prior plan, not an obligation to spend compute without review. Reassess a smaller justified scope before full evaluation; label partial/adapted work accurately.
- Verify reduction layer/index, visual-span detection, realized token counts/rounding, no-op parity, preserved positions, cache lengths and multi-token decoding, and scorer/split/pixel contracts. Use matched baselines, a bounded pilot and a measured cost estimate before expansion. Do not transfer Qwen3-VL's fixed 576-cap protocol to the variable-token Qwen2.5-VL reproduction.
- Then propose the Qwen3-VL-2B port and inference-only composition with frozen CE-only QAT W4, followed by sequential versus joint CE-only QAT. Preserve learned scales, packed inference, native/export parity, positions/DeepStack and cache semantics; resolve video chunked-prefill issues before video expansion. QAT W8 remains the quality reference. Do not assume a reduction in token count implies a latency speedup.

Historical lightweight archive (staged files only, not a complete physical backup): `/raid/bgnminh/distillation-migration.rHH1Lc/llmc_token_only_reference.tar.gz`, SHA-256 `4df7f4a9c3d2da00ec7fb99f9e346de1aa19c079837e4a9ec4a1c2d8cdb11ec1`. User should review for sensitive content, transfer if approved, verify hash and extract outside the active Git tree; provide the local reference path to Codex. Do not assume the archive has already been transferred. Do not commit the archive or copy model weights/Conda caches to the laptop. Do not delete the server legacy directory until its valuable artifacts and asset dependencies are accounted for and the user approves.

### Development and synchronization contract

All coding agents run **only on the local machine**. Server access is for user-operated execution; do not use SSH, remote shells, remote agent sessions, or other mechanisms to run commands on the server on behalf of the agent. Prepare commands for the user to execute manually. Local CPU/unit/static tests are not substitutes for GPU validation; clearly label unexecuted tests and request the user-run logs. Never assume GPU availability or stop another user's job. Respect the existing GPU ownership workflow, approved compute budgets and admin policies.

Before development, inspect `git status --short` in all three repositories, `git submodule status`, active branches and the current task plan. Before a new round of edits, the user should synchronize incoming work. Make changes locally in the owning repository, review exact diffs and stage only intended paths. Commits, pushes and pulls that change checkouts require user authorization; prepare commands and previews first. Never use broad `git add .`, force pushes, hard resets, recursive checkout, destructive cleanup, or bypass guards to resolve a conflict. Do not auto-initialize nested submodules. Work in one direction at a time; do not edit the same research code concurrently on both machines.

From the parent root, after reviewed changes have been explicitly committed in each owning repository:

```bash
bash scripts/sync_push.sh          # preview, fetches remote refs
bash scripts/sync_push.sh --apply  # push children first, commit changed Gitlinks, push parent last
```

On the receiving machine, manually run from the parent root:

```bash
bash scripts/sync_pull.sh          # preview incoming parent and pinned child commits
bash scripts/sync_pull.sh --apply  # fast-forward parent and existing child branches to pins
```

Use the same process in reverse for curated server results. The scripts do not stage source/results automatically; only changed parent Gitlinks receive an automatic commit. The scripts require initialized child repositories on the expected branches/remotes, enabled executable `.githooks/pre-commit` hooks, no staged changes and clean child worktrees. Unrelated unstaged parent files may remain if they do not conflict with incoming changes. Parent `.gitmodules` must not drift. Preview fetches remote refs but does not change checked-out files. Verify `git submodule status` (space-prefixed hashes) and each repo's HEAD/status. Use `git -C reproduction/GRACE status` and `git -C reproduction/LLMC status` to inspect children. Stop on divergence, missing pins, unexpected remotes, file conflicts or oversized blobs; report the log from `/tmp/`, not force a recovery. Multi-repository sync is not atomic: after interruption, inspect all repo states and preview before retrying. Do not pull while a GPU job depends on the checked-out code.

The parent and children use a 50 MiB per-file staged-blob guard and outgoing-history size checks in the sync scripts. Hooks must be activated per checkout (`git config --local core.hooksPath .githooks`); they are not absolute protection. Respect ignore rules and keep model weights, dataset downloads, environments, caches, raw predictions, large logs and credentials off GitHub. Curated metrics, configs, source, manifests, reproducible small test fixtures and reports may be tracked only after size, confidentiality and redistribution checks. Small files can still contain secrets or restricted data. Avoid adding private research to public forks or other destinations without lab approval.

### Agent scope, approval gates and evidence

- Within an approved task, independently inspect source and reports, plan small changes, implement local code and docs, run safe local tests, diagnose failures and propose next steps. Keep changes focused and explain assumptions, alternatives, test coverage and remaining limitations. Avoid creating new frameworks or repeatedly rewriting validated components without measured need.
- Seek explicit user approval before changing research scope or baseline, modifying historical evidence, changing repository topology/dependencies substantially, committing or pushing, deploying or running GPU work, downloading large assets, or deleting legacy files. Present planned GPU commands, inputs, expected artifacts, stopping criteria, budget and a verification method. Do not claim execution or results that were not observed.
- Record exact parent/child source identities (and dirty state if applicable), model/data revisions, config, dependency/runtime versions, device/precision, seeds, scoring and normalization, sample counts, token counts, timing boundaries, memory, failures and evidence. Use fresh attempt directories when computation changes. Preserve completed results; reuse only when protocol and identities justify it. Use the current research checklist and experiment journal rather than treating this guide's historical figures as a live task tracker.

### Handoff checklist — as of 2026-12-04

- [x] GRACE and LLMC forks connected; parent Distillation has two initialized submodules on both machines.
- [x] Retired legacy LLMC workspace from Git, preserved reference archive; retired early sandbox.
- [x] Three large-file guards configured; matching commits and local-to-server synchronization verified.
- [x] Sync scripts installed (user-reported); actual current hashes should be rechecked.
- [ ] Review and install the revised `CODEX.md` and root `AGENTS.md`; commit on local, preview/push, preview/pull manually on server, verify hashes.
- [ ] Transfer approved historical archive to local reference directory, verify checksum and extract; tell Codex the location. Do not restore it as an active repo.
- [ ] Open Distillation root in a fresh local Codex session, confirm it reads the guide, inspect nested instructions and repo state; compare current `plans/todo_plan.md` with this transition and update it after review.
- [ ] First Codex deliverable: source-grounded consolidation plan for LLMC (existing evidence, reusable patches/configs, target file layout, minimal implementation, validation, staged compute budget and unknowns). Obtain approval before implementation.
- [ ] Implement LLMC-only reproduction within LLMC; validate local CPU checks, user-run GPU smoke/pilot and scoring. Test real server-to-local result synchronization on first reviewed compact report.
- [ ] Continue integration research only after appropriate validation and scope review.
