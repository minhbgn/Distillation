# Experiment Log

**Purpose:** Chronological record of every experiment run. Each entry captures hypothesis, config, result, and next step.
**Naming:** EXP-001, EXP-002, etc. Reference these IDs in meeting notes and thesis drafts.

---

## Template

Copy this for each new experiment:

```
## EXP-XXX: [short description]
- **Date:** YYYY-MM-DD
- **Config:** configs/expXXX.yaml (or inline if simple)
- **Hypothesis:** What you expect to happen and why
- **Setup:** Model pair, batch size, GPUs, ZeRO stage, any memory-saving techniques
- **How to run:** Which file to execute, which config file/data file to wire up
- **Result:** What actually happened (metrics, OOM, training time, etc.)
- **Analysis:** Why this happened, what it means
- **Next:** What to try based on this result
```

---

## Experiments

Historical full-run records are under `reproduction/GRACE/experiments/`; the entries below record subsequent work.

## EXP-001: 576-token QAT/GRACE memory feasibility
- **Date:** 2026-10-05
- **Hypothesis:** The unchanged two-A100 adaptation recipe can accommodate a higher visual-token ceiling, supplying headroom for later token reduction.
- **Config:** [Experiment recipe](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t2048_seed42/recipe.env). Production targets 589,824 pixels, 2,048 total tokens, batch 128 and 256 updates; not launched.
- **Setup/run:** Four separate three-update diagnostic runs (QAT/GRACE × W4/W8), two A100 40GB GPUs, BF16, ZeRO-2, microbatch 1, checkpointing. Diagnostic accumulation=1 and RCKA warmup=1, with a synthetic long-answer maximum-grid input; not training-quality evidence.
- **Result:** All four training/checkpoint/export checks passed. [Measured memory, costs, source artifacts and limitations](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t2048_seed42/memory_report.md).
- **Next:** User prepares the full shared subset, trains/evaluates the new controls and reports to the supervisor before LLMC+ integration.

## EXP-002: 4,096-token memory preflight and reusable runner
- **Date:** 2026-10-05
- **Config:** Same 576-token image ceiling; user raises total sequence limit from 2,048 to 4,096 before production preparation.
- **Setup:** Two free A100 40GB GPUs (PCI 0/4), all QAT/GRACE W4/W8 arms, synthetic 576-visual/4,096-total/3,506-supervised-token input. Three updates with accumulation=2 and RCKA warmup=1; unchanged production accumulation=64, warmup=25.
- **Result:** All four updates/checkpoint/export checks passed. Peak reserved: GRACE W4/W8 31.89 GiB/GPU, QAT W4/W8 13.08 GiB/GPU; guard remains 34 GiB. No production training or evaluation launched.
- **Reproducibility:** `run_memory_checks.sh` fingerprints recipe, model/data/code/environment identity, preserves prior results, validates completion evidence and skips matching successful checks. Source/config mutation, missing artifacts and corruption invalidate reuse.
- **Evidence:** [Memory report](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t2048_seed42/memory_report.md) and linked per-arm artifacts.
- **Next:** User launches full preparation/training, then the latest seven-suite evaluation.

## EXP-003: Completed larger visual budget comparison
- **Date:** Audit/report 2026-10-12; training completed October 5–6 Singapore time, evaluation October 11–12.
- **Config:** Released BF16 SFT initialization; 589,824 maximum pixels (up to 576 merged visual tokens), 4,096 total-token limit, 32,768 examples, batch 128, 256 updates, seed 42, QAT/GRACE W4/W8 on two A100 40GB GPUs.
- **Result:** All four full runs and 28/28 latest local evaluation pairs complete. Means QAT W4/W8 75.77/77.37, GRACE 74.56/74.86; gains over old controls 2.01/1.83 and 1.95/1.52 pp. GRACE still trails QAT by 1.22/2.51 pp. Actual peak reserved memory QAT 9.55 and GRACE 27.13 GiB/GPU; total recorded adaptation launch cost 17.87 GPU-hours.
- **Analysis:** Gains on 27/28 method–task comparisons; MMStar remains the main GRACE deficit. Both training/evaluation image budgets and sequence cap changed, plus one subset replacement and 99 positional changes. Mean visual count is 254.64. Single-seed and native/export limitations remain.
- **Evidence:** [Report, audit JSON, CSV and figures](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t2048_seed42/experiment_report.md). CPU reporting only this session; no new training/inference.
- **Next:** Supervisor discussion, then approved LLMC+ token-only reproduction and controlled pruning study with QAT as main control.

## EXP-004: Offline video evaluation and token accounting
- **Date:** 2026-10-17 (Singapore).
- **Config:** All ten models in `released_bf16_init_32k_b128_p589824_t4096_seed42/experiment.json`; user-selected 2 fps, full source resolution rounded to the patch grid, no maximum frames, no adaptive video resizing or tokenizer truncation. Native context 262,144; common greedy 4,096-new-token allowance, EOS required for certification. No training, subtitles, audio or paid judging.
- **Setup/run:** One A100-SXM4-40GB, physical PCI GPU 2; BF16, batch 1, FlashAttention 2. One TempCompass question per model, then one longer question on LoRA-GRACE W4. Separate full CPU metadata/tokenizer preflight. Workspace commit `ebb8769fdf65350adc256763899139489f1c8d71`, GRACE commit `e0c06b915707be5a7f71e3625ffe25383378c31e`; uncommitted implementation hashes and package versions are preserved in the validation JSON.
- **Result:** Six focused tests and 10/10 GPU smoke jobs passed with identical input-token hashes: 1,330 visual input, 100 prompt text, 2 generated IDs including EOS. Longer LoRA-GRACE W4 input: 10,752 visual + 245 text = 10,997 tokens, EOS-complete generation beyond the saved 4,096-token training setting. These examples validate execution, not full benchmark quality. Peak allocated memory and elapsed time for the longer check are in the evidence; no aggregate GPU-hours estimate was made.
- **Full input audit:** TempCompass 1,580 questions: mean 2,875.36 visual tokens, maximum 10,752, zero context overflows. Each Video-MMMU set, 300 questions: mean 1,000,586.8, maximum 10,118,400; 261 overflow. Video-MME is missing 253/900 videos; one present ZIP member was successfully probed with per-video cleanup. Empty/unavailable benchmarks excluded. A real context-overflow attempt failed before loading weights and produced a blocked status.
- **Evidence:** [Run guide](../reproduction/GRACE/evaluation/docs/README_video_evaluation.md), [validation JSON](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/reports/video_evaluation_validation.json); full input audit and certified smoke artifacts remain under the experiment's local `video_evaluation/video_unsaturated_v1_6ff1792ea4d2/` directory.
- **Next:** Full GPU TempCompass scores remain unstarted. Keep the chosen source-resolution policy; full Video-MMMU requires a separately specified lower-input policy or a different model context, and Video-MME requires its missing assets. Quantized checkpoints do not choose an adaptive visual-token count; equal input visual counts across methods are expected under this common policy.

### Evaluation layout maintenance — 2026-10-17

Grouped shared scripts into `evaluation/{runners,workers,protocols,audits,data_tools}`
and project READMEs into `evaluation/docs/`. The
[documentation index](../reproduction/GRACE/evaluation/docs/README.md) maps entry
points to their guides. The pre-layout sources and original SHA256 checksums are
preserved in `evaluation/provenance/layout_20261017/`. Existing prediction,
protocol, completion and validation artifacts were not repinned. Current video
runs use `video_unsaturated_v2`; current image runs use a fresh
`local_development_layout2/` base. Updated imports, launchers and documentation
links; all 50 CPU regression tests passed, including archive checksums and old
video smoke artifact integrity. No inference or training was started.

## EXP-005: Completed Video-MME inventory and CPU input audit

- **Date:** 2026-10-17 (Singapore).
- **Config:** Existing `video_unsaturated_v2` runner, 2 fps/source resolution, no frame cap or adaptive resize, no tokenizer truncation, 262,144-token native context with 4,096 output tokens reserved. Same ten-checkpoint experiment; source code and policy unchanged for this update.
- **Setup/run:** CPU only. Checked all ten checkpoint/export mappings and all 900 extracted Video-MME references (2,700 questions). Probed metadata and the first frame of each video, then reconstructed prompt/token counts for every question; not an exhaustive decode of all sampled frames.
- **Result:** Zero probe errors; 1,077 proposed inputs fit and 1,623 exceed context. Short: 900/900 fit; medium: 177 fit, 723 overflow; long: 0 fit, 900 overflow. Mean proposed visual tokens 819,328.81, maximum 3,150,400. Means include blocked questions and are not observed inference usage. The earlier 253-video download gap is resolved; full scoring remains blocked by context.
- **Evidence:** [Saved input audit](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/reports/videomme_input_audit_20261017.json), [updated guide/commands](../reproduction/GRACE/evaluation/docs/README_video_evaluation.md#commands). New artifacts under `video_evaluation/videomme_complete_20261017/`; historical manifests and validation reports unchanged.
- **Next:** Preserve the selected policy and treat the complete suite as context-blocked. A full benchmark needs a separately specified feasible input policy or longer-context models. Optional first-question smoke commands are documented but were not launched; no GPU inference or training in this audit.

### Unified video default — subsequent user decision, 2026-10-17

The user selected one configuration for all suites: **2 fps, 256 px maximum
longest side**, including TempCompass. Updated the runner default and commands;
higher-resolution studies now use an explicit `--longest-side N`, while `0`
selects source resolution. With no suite/model filters, the full-run command
selects all ten checkpoints and all five tasks. Saved CPU projections show zero
context overflows at this configuration across 5,180 questions; worst-case
vanilla-8B GPU memory remains to be checked. This decision supersedes the earlier
source-resolution baseline recommendation and separate TempCompass configuration.
Historical source audits, manifests and results are preserved; policy hashes
separate new outputs. No inference or training launched for this default change.

## EXP-006: VideoMME runtime extrapolation from 50 questions

- **Date:** 2026-11-16 (Singapore).
- **Request:** Measure a representative 25-short/25-medium subset under matched execution settings, retaining the existing full-run accuracy results. User explicitly chose to wait for an idle GPU and keep all running jobs.
- **Config:** Frozen QAT W4 checkpoint, all ten baseline/resolution/uniform/merge configurations, batch 1, BF16 vision and packed INT4 decoder, FlashAttention 2, 2 fps/full duration, shared adaptive baseline with 131,072 decoder-token cap and 256-token output reserve, streamed vision and 512-token prefill. One exclusive A100 runs all configurations sequentially; no answer replay. One full first-input warmup per configuration is excluded.
- **Subset:** Seed 42, five uniformly sampled videos from each of five original-visual-token quintiles within each duration, one random question per video: 50 distinct videos and 50 questions. Each question has expansion weight 36; target population is 900 short + 900 medium questions. Long videos excluded. Selection does not use measured time or correctness.
- **Validation:** Three CPU sampling/extrapolation tests pass. The real offline VideoMME harness receives exactly the selected 50 IDs and returns 100% for supplied gold answers. Existing source, model, sidecar, package and dataset provenance pass CPU checks. Post-selection diagnostic: expanding historical baseline model times gives +1.25% versus its full recorded total; this is not a new runtime measurement or a guaranteed error bound.
- **Scheduling:** Idle-GPU controller launched as PID 2813840, polling physical A100 indices 0,1,2,4. Existing GPU 1/2 Video-MMMU jobs and other occupants are preserved. No GPU inference had started when queued. CUDA numerical gates run after GPU acquisition. Timings and paired speedups use 4,000 within-stratum bootstrap draws; intervals cover sampling uncertainty only. Startup and warmup are excluded from steady-state runtime projections.
- **Evidence:** [Run guide](../reproduction/GRACE/evaluation/docs/README_videomme_timing_subset.md), [live status](../reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/outputs/videomme_timing50_seed42_initial/status.json), [runtime report](../reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/outputs/videomme_timing50_seed42_initial/extrapolation.md), and adjacent pinned subset/protocol/CPU validation. Historical accuracy artifacts and pinned evaluator sources remain unchanged. The separate `results_videomme_timing50_seed42_preparation_draft/` is an unused CPU preparation snapshot.
- **Persistence update, 2026-11-16:** At the user's request, replaced the still-idle detached controller PID 2813840 with PID 2849637 inside tmux session `videomme-timing`. Verified the live Python pane and `waiting_for_idle_gpu` status. No measurements were lost and no GPU jobs were stopped. `queue` now creates this tmux session by default; reattach with `tmux attach -t videomme-timing`.
- **Restart, 2026-11-23:** Diagnosed the dead pane: the 2026-11-16 GPU-4 attempt detected concurrent `/opt/mwam` and `/opt/rmbench-fused-env` processes and rejected its timings after the first question; 0/10 configurations completed. Showed the user the manual `tmux respawn-pane` command before execution. Verified the pinned subset/source hashes and surveyed GPUs (2/4 free; user's jobs on 0/1 preserved), then respawned the existing pane on its pinned GPU 4 as PID 2057449. All ten configurations remain selected, with the same 50 questions and contamination guard; failed attempts are retained. No evaluator or protocol hashes changed.
- **Resolution-first revision, 2026-11-23 (user runs manually):** Added explicit configuration phases, selectable preparation seed and CPU projection checks. Prepared a fresh `results_videomme_timing50_seed42_phased_20261123/` with exactly the same 50-question manifest; old attempts retain their old hashes. Five CPU tests pass, including phase isolation and duration-error rejection. Verified historical full-resolution completions and backtested the fixed subset: overall model-time errors +0.98%, +2.28%, +2.26% for r050/r025/r010. All historical sampling checks pass (overall ≤10%, each duration ≤15%, bootstrap relative half-width ≤20%). Fresh resolution runs remain pending. Fresh r050 must also match its serial full reference within the error thresholds; fresh r025/r010 use a different input/runtime policy from their archived full references and are not directly compared to those old totals. The new `run_videomme_timing_phases.sh` stops after resolution/check; `remaining` requires passing checks before launching baseline/uniform/merge. CPU preparation/check only this revision: no GPU jobs launched or stopped. User will stop the old controller and execute the shown commands manually in tmux.

## EXP-007: LLMC+ isolated environment and real cache compatibility

- **Date:** 2026-11-26 (Asia/Singapore).
- **Purpose:** Complete Step 3 of the Qwen2.5-VL token-only reproduction plan; establish real import/attention/cache compatibility independently of GRACE.
- **Source/setup:** LightCompress `86f564ddb1d6548b228c67a10509a4ed7264345c`, original evaluator patch plus new cache-safe FastV probe patch. Named Conda `llmc` under `reproduction/llmc_token_only/.conda/llmc`; Python 3.11.13, torch/vision 2.6.0/0.21.0+cu124, Transformers 4.51.3, qwen-vl-utils 0.0.11, lmms-eval v0.3.5 commit `f7a6d6bf6b1622e08ebf5336a48f98e69d503ea6` (metadata version 0.3.4). Lock/rebuild and all dependency exceptions are recorded in the environment report.
- **How to run:** `conda activate llmc`, then `python reproduction/llmc_token_only/scripts/check_environment.py`. CUDA variant adds `--cuda` after surveying a free GPU, with PCI device ordering and a single visible A100.
- **Result:** `pip check`, full LLMC imports and seven target suite utility imports pass. Eight CPU float32 and eight GPU BF16 tiny random-weight Qwen2.5-VL cases pass: eager/SDPA × baseline/FastV-no-op/FastV/DART, synthetic image prefill plus three generated tokens. FastV zero-prune logits exactly equal baseline. Real upstream cached FastV first failed with 44-versus-22 KV/mask lengths; patch 0002 disables cache updates only in its extra scoring probe. DART code is unchanged; its nominal 50% setting retains 9/16 image tokens in this synthetic case, requiring actual-K accounting later.
- **Hardware:** Free physical A100 2 used briefly; driver 535.247.01, runtime 12.4, cuDNN 9.1.0, nvcc 12.4.131. Peak allocated tensor memory 11,470,848 bytes for the tiny test. Other GPU jobs preserved. CPU checks do not initialize CUDA. GRACE package freezes before/after are identical.
- **Limits/next:** No pretrained 7B weights or datasets downloaded; no benchmark accuracy, paper agreement, latency or 7B memory claim. Next resolve Step 4's model/data/scorer contract, then Step 5's layer/K/backend semantics. Optional qtorch/rotation/deployment backends are outside the validated token-only environment.
- **Evidence:** [Environment report](../reproduction/llmc_token_only/reports/environment.md), [manifest](../reproduction/llmc_token_only/manifests/environment.json), [CPU results](../reproduction/llmc_token_only/manifests/environment/cpu-validation.json), [CUDA results](../reproduction/llmc_token_only/manifests/environment/cuda-validation.json).

## EXP-008: Pinned Qwen2.5-VL-7B model and processor validation

- **Date:** 2026-11-26 (Asia/Singapore).
- **Purpose:** Complete the model preparation/inventory portion of LLMC+ Step 4 before dataset/scorer and reducer protocol work.
- **Checkpoint/source:** Official `Qwen/Qwen2.5-VL-7B-Instruct` snapshot `cc594898137f460bfe9f0759e9844b3ce807cfb5`; LightCompress `86f564ddb1d6548b228c67a10509a4ed7264345c` with the existing two patches. All 16 checkpoint files, including five BF16 shards and 390 vision tensors, are identity-verified. The 8,292,166,656-parameter model loads through the actual `Qwen2_5VL` wrapper; all 729 parameter names match the index and selected vision/merger/LLM weight slices match exactly. The actual evaluator is constructed from `VQAEval`'s checkpoint argument expression and reuses that model object and the same local tokenizer/processor files.
- **Inventory:** Recorded 16,595,981,281 snapshot bytes, 16,591,531,090 initially missing, 4,450,191 reusable metadata/tokenizer bytes, and 326,822,375,424 free disk bytes before large downloads. Existing MMBench/ScienceQA and image asset pools supply diagnostics; no datasets downloaded. Transfer failures/retries are logged. A temporary isolated Xet helper trial did not change the runtime package set; controlled per-file range downloads completed, then failed partial backups were removed.
- **Processor result:** 66 CPU cases pass: both paths × 30 natural local images plus three derived boundary probes. Image grids and image-token IDs agree with the 14-pixel patch / 2×2 merger formula. Model/evaluator defaults are 256–1280 / 256–2048 nominal merged-token equivalents; actual evaluation uses the latter. Mean diagnostic natural counts are 640.93 / 793.67; these do not estimate benchmark distributions. The pinned template renders the same diagnostic text, while pixel caps, JPEG roundtrip and two-stage rounding differ.
- **Pretrained smoke:** Three real full-token BF16 SDPA generations pass on free A100 physical GPU 2. Evaluator: ScienceQA image 5 has grid `[1,30,38]`, 285 image tokens, 311 prompt tokens; SAM `sa_1` has `[1,106,76]`, 2014 image tokens, 2040 prompt tokens. The actual model processor gives ScienceQA image 5 `[1,28,38]`, 266 image tokens, 292 prompt tokens. All three agree exactly with CPU probes. Generation caps are 16/16/8; captions may stop at the cap and are not scored. Cached decode uses single-token follow-up calls.
- **Resources:** Peak allocated/reserved memory 16.30/17.07 GiB for these short cases; driver 535.247.01, CUDA runtime 12.4, cuDNN 9.1.0. This is not a worst-case 7B memory or latency estimate. Other GPU jobs and GRACE files/environment are preserved.
- **Validation tooling:** Corrected patch replay to use an isolated temporary Git repository when Conda sets TMPDIR inside the worktree; upstream source/patch bytes did not change. Corrected the processor-check helper so importing its policy reader preserves CUDA visibility. Activated/system-TMPDIR source checks pass, and the runtime freeze still equals the Step 3 lock.
- **Limits/next:** M1 exact author checkpoint revision and P1 exact paper pixel policy remain undisclosed/unconfirmed. The official snapshot and toolkit evaluation defaults are explicit provisional choices. Resolve or retain them as adapted-reproduction assumptions; next freeze benchmark splits, scorers, prompts/decoding and actual reducer/layer/K semantics. No benchmark score or paper agreement claim.
- **Evidence:** [Model setup and checks](../reproduction/llmc_token_only/model/README.md), [immutable model contract](../reproduction/llmc_token_only/model/contract.json), [latest pretrained results](../reproduction/llmc_token_only/model/checks/pretrained.json), [processor results](../reproduction/llmc_token_only/model/checks/processors.json).

## EXP-009: Local static FastV and compact W8 correctness preparation

- **Date:** 2026-12-08 (Asia/Singapore).
- **Purpose:** Implement the approved inference-only static FastV path on frozen
  CE-only LoRA-QAT W8, with CPU contracts and an explicit user-run GPU gate.
  No training, CUDA execution or benchmark run occurred in this session.
- **Source identities at start:** Distillation
  `196114de1942a98cd0e0bb905e0fff1862c7ed8f`, GRACE
  `055768665a3efa525acbf85f28053a2e555b3896`, LLMC
  `b765ab119b8001699ab9cb78c6914ea139488833`; Gitlinks matched. Parent plan edits
  and the untracked W8 experiment README predated implementation and were
  preserved. New code/docs remain uncommitted; LLMC and Gitlinks are unchanged.
- **Protocol:** Batch-one, unpadded single-image inference; final prompt query
  attention averaged over heads, Q/K normalization, original M-RoPE and GQA,
  all-key softmax, stable visual top-k and ordered compaction. Provisional
  zero-based score layer 1, prune before layer 2; retained count
  `max(1, round(N*r))`. Preserve text/DeepStack and original logical decode
  positions; early-layer KV stays full, later-layer KV uses the fixed subset.
  Selection runs once, without writing to the live cache.
- **Compact weights:** Experimental signed W8/input-axis G128 Triton runtime,
  unchanged 16-bit activations, FP32 learned scales and accumulation, tile-local
  dequantization. Every recovered grid must reproduce the stored export exactly
  in its dtype and match the sidecar. No recalibration or dense CPU fallback.
  Backend uses the existing Triton dependency, with no new server library.
- **Local hardware/environment:** Local WSL CPU only; isolated temporary test
  environment, Python 3.12.13, Torch 2.5.1+cpu, Torchvision 0.20.1+cpu,
  Transformers 5.9.0, Triton 3.1.0. Tiny random Qwen3-VL, seed 42, float32 CPU
  forward, four decoder layers and synthetic short image inputs. Signed-code
  recovery also tests FP16/BF16/FP32 storage. No model/dataset download.
- **Observed evidence:** CPU native/no-pruning logits and greedy parity;
  one-query versus full eager attention; preserved nonvisual/DeepStack alignment;
  four cached decode steps versus uncached fixed-subset replay at three pruning
  boundaries; repeated-request state, text-only inputs, ties/rounding, unsupported
  input guards; learned-scale/code recovery and conversion coverage/failure
  checks. Final combined run: **38 tests passed in 10.568 s**, including existing
  W4/image/video/processor and completion/model-location regressions. Offline A100 SM80
  FP16/BF16 W8 PTX compilation passes; this is not GPU execution.
- **Failures and fixes:** The CPU processor regression initially lacked
  Torchvision; adding matching 0.20.1 only inside the isolated `/tmp` environment
  resolved it. An evaluator integration test exposed duplicate
  `input_visual_tokens` keyword construction; fixed by merging runtime telemetry
  after constructing the common record and retaining a regression test.
- **Scientific correction:** Per the user's clarification, the completed
  reduction matrix was W4. Fresh W8 baseline accuracy/runtime ablations are
  required. Saved W4 per-question outputs remain usable for within-model subset
  selection/backtesting; no raw question evidence or accepted subset was
  available/produced locally.
- **Limits/next:** CPU checks and compilation cannot establish real-export
  availability, BF16 CUDA correctness, benchmark accuracy, latency or worst-case
  memory. The handoff proposes one-image manual GPU correctness checks then a
  three-question paired image smoke, with budgets/stop rules and source/model
  identities. Once the user reports static FastV running on the server, local
  dynamic FastV, DART and SparseVLM development/self-checks are authorized;
  server execution stays manual. Keep those methods separately selectable.
- **Evidence:** [GRACE implementation and manual packet](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md),
  [updated experiment plan](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/README.md).

### EXP-009 observability follow-up — 8 December 2026

The user requested readable process-health/progress logs without server access
by the local agent. Gate/matrix workers now print timestamped stages, completed
question counts, rough ETA, warning/error counts and full uncaught tracebacks;
CPU-only 30-second heartbeats are explicitly separated from actual stage/question
progress. Loader/handoff/profiling/validation stages are visible, and matrix
worker stdout/stderr are unbuffered in the existing attempt `run.log`.

New read-only `evaluation_health.py` summarizes Linux PID/start-time identity,
heartbeat/stage ages, errors/warnings and completion evidence. Stale/missing
evidence, PID reuse, foreign-host snapshots and incomplete logs cannot be
silently treated as healthy. It does not query/control a remote host, run
inference, restart or terminate processes, or certify numerical correctness.
The user runs it on the server and shares a small snapshot, relevant log tail,
GPU activity and exact command/source identities for local diagnosis.

**Validation:** 49 CPU tests pass in 12.632 s (11 observability checks plus 38
earlier regressions), using the same local core package versions as EXP-009.
Git ignore checks confirm raw logs, events, heartbeat/status and snapshots stay
under ignored experiment outputs/logs. The original CPU validation record is
preserved; the [follow-up record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_logging_cpu_validation_20261208.json)
contains current checked-source hashes. No GPU/server execution, benchmark
measurement, commit or push occurred. New instrumentation applies to new
processes; do not modify an actively used checkout to retrofit a running job.
