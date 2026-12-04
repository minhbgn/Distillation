# Distillation — agent operating instructions

Read `CODEX.md` at the root before substantive work. It is the detailed scientific and technical guide, including the December 2026 architecture, historical evidence and handoff checklist. Read the latest `plans/todo_plan.md` and relevant experiment reports before planning; do not assume historical statements are current. Follow applicable nested AGENTS.md instructions within each child repository; report conflicts with the following project rules before changing anything.

## Mandatory boundaries

- Coding agents operate only on the local machine. Never execute commands on the GPU server via SSH, remote shell, remote agent or other remote execution mechanism. Prepare explicit commands and validation instructions for the user to run manually. Do not claim remote tests were run unless the user provides evidence.
- Distillation (`main`) owns project planning and joint GRACE–LLMC work. `reproduction/GRACE` (`qat-int4-token-reduction`) and `reproduction/LLMC` (`fyp-integration`) are independent Git submodules; put framework-specific experiments and reports in the owning child. Preserve exact Gitlinks and upstream provenance. Do not recreate `llmc_token_only` or the retired sandbox as active projects.
- Preserve existing user changes, checkpoints and historical results. Do not overwrite or delete evidence, force-push, hard-reset, run destructive Git cleanup, automatically initialize nested submodules or bypass file guards. Do not run blanket `git add .`.
- Keep model weights, datasets, environments, caches, raw artifacts and secrets off GitHub and off the laptop when intended for server storage. Review small files for confidentiality and redistribution too. A 50 MiB guard is not a confidentiality check. Respect lab policy and approved destinations.

## Work and synchronization

- Start by checking all three Git statuses, branches, submodule pins, relevant source/docs and the current plan. Work locally on one approved task at a time. Safe local inspection, implementation and CPU tests within approved scope can proceed autonomously. Report assumptions, evidence, failures and limitations. Ask before expanding scientific scope, changing baseline/infrastructure or dependencies substantially, committing/pushing, deploying, requesting GPU work or deleting assets.
- Review exact files and commit changes in the owning repo only with authorization. From the parent root, use `bash scripts/sync_push.sh` for preview and `bash scripts/sync_push.sh --apply` after user approval. The script pushes children before updating parent Gitlinks and pushing the parent; it does not commit research files automatically. On the receiving machine the user runs `bash scripts/sync_pull.sh` then `bash scripts/sync_pull.sh --apply`, preserving branches and exact pins. Do not pull during dependent GPU jobs. Stop on conflicts/divergence or partial sync; inspect logs before retrying.
- Record source/model/data identities, configs, dependencies, hardware, precision, seeds, scoring, token/latency/memory measures, failures and observed evidence. Local CPU success is not GPU or benchmark success. Reuse completed controls only when justified; never silently rewrite old results. Update `plans/todo_plan.md` and experiment records for actual milestones.

## Initial handoff

If the user requests the initial LLMC handoff, inspect the whole project, the November LLMC reproduction plan and any approved local historical reference archive (ask for its location if needed). Produce a source-grounded consolidation plan before implementation: reuse validated patches/evidence, keep independent LLMC work within LLMC, identify unresolved protocol assumptions, specify local tests and bounded manual GPU checks, and keep joint work in Distillation. Do not launch workloads or recreate the historical workspace. The full benchmark scope must be reviewed after a measured pilot.
