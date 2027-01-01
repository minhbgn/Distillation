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
preserved; the [follow-up record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/archive/local_cpu_validation_history.json)
contains current checked-source hashes. No GPU/server execution, benchmark
measurement, commit or push occurred. New instrumentation applies to new
processes; do not modify an actively used checkout to retrofit a running job.

### EXP-009 saved-scale dtype fix — 8 December 2026

- **User-supplied evidence:** Server PID 717672 reached `packing_w8` at 0/196
  modules, then failed `Expected one FP32 learned log_scale per group` at
  05:22:56 UTC (13:22:56 SGT). The provided progress log/traceback does not contain
  saved tensor dtype/shape, source hashes or complete numerical gate metrics.
  Model path supplied by the user:
  `/raid/bgnminh/Distillation/reproduction/GRACE/models/Qwen3-VL-2B-LoRA-QAT-W8A16`.
  This is a failed user-run diagnostic, not agent-operated server execution.
- **Reproduction/source:** Local `QuantizedLinear.from_linear(...).to(dtype)`
  plus `materialize_quantized_state_dict` reproduces the error with BF16 and
  FP16 modules. The exporter saves the actual log tensor dtype; the quantizer
  computes `exp(log_scale.float())`. The loader incorrectly required FP32
  storage. Work began from clean parent `320eabde26583cb73b2c56301ece21b737566b24`
  and GRACE `01e244666fde4a70df229394236f80884bf196fa`; LLMC remains
  `b765ab119b8001699ab9cb78c6914ea139488833`.
- **Fix:** Accept saved FP16/BF16/FP32 logs, promote before exponentiation, retain
  FP32 packed scales. Preserve exact grid/export and module-coverage guards.
  Separate invalid counts/dtypes and include module name, tensor shape and dtype
  in conversion errors; record source scale metadata in the audit. No changes
  to the trainer, CUDA kernel, dependencies or server assets.
- **Validation:** 52 CPU tests passed in 13.932 s using the existing isolated
  Python 3.12.13 / Torch 2.5.1+cpu / Transformers 5.9.0 environment. Added real
  exporter fixtures for FP16/BF16/FP32, bitwise reconstruction, saved-tensor
  preservation, incorrect-grid rejection, conversion and count-error context.
  No CUDA tests were rerun locally; the kernel is unchanged.
- **Next:** Synchronize only with authorization, retain the failed attempt, and
  manually retry the same bounded gate in a fresh output directory. No passed
  real-checkpoint conversion, method evaluation or speed/accuracy claim follows
  from the local fix. Preserve the earlier validation records; see the
  [dtype-fix record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/archive/local_cpu_validation_history.json).

### EXP-009 full-model SDPA parity investigation — 8 December 2026

- **User evidence:** Server PID 726440, clean GRACE
  `8fcadd411e8166a80e120d05be950625e853c7c2`, A100-SXM4-40GB, Python 3.11.18,
  Torch 2.5.1+cu121, Transformers 5.9.0, Triton 3.1.0. At 13:35:53 SGT,
  no-pruning packed/reference logits fail on 25,660/151,936 elements with max
  absolute error .34375 under rtol/atol .03. Source hashes match the inspected
  revision. The [curated report](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/server_sdpa_failure_20261208_053553.json)
  retains model/sidecar/image identities and observed aggregates; original raw
  artifacts remain on the user-operated server.
- **What passed:** 18 synthetic CUDA kernel cases, 14 sampled real linears and
  reference no-pruning parity (RMS .000338, max abs .0625). Conversion returned
  after all 196 modules passed its exact export/grid checks. No FastV pruning
  is active at the failure. This is partial user-supplied GPU evidence, not a
  passed W8 gate, benchmark, or agent-operated server run.
- **W4 comparison:** The historical W4 numerical gate compares synthetic FP16
  GEMMs against its own dequantized reference and verifies integer codes. Its
  documented limits exclude a promise of identical whole-model outputs. It
  does not validate the new W8 BF16 full-model comparison.
- **Local defect/fix:** The gate asserted before saving failed-comparison
  statistics; failed full-model RMS/top-token information and greedy agreement
  were unavailable. Persist metrics before assertion and linear results
  incrementally. Add an on-failure same-feature native/static comparison,
  sampled decoder traces, all-196 same-input shadow linears using saved weights,
  CUDA reconstruction checks, feature roundtrip checks, precision controls and
  greedy diagnostics. Dense operations are transient diagnostic computations,
  not a deployed fallback. Preserve original failed status and tolerances;
  save secondary diagnostic exceptions without concealing the original error.
- **Hypotheses, not conclusions:** Accumulated BF16 numerical differences,
  reference reduction precision, real-activation kernel behavior and adapter
  or feature-path differences remain distinguishable possibilities. No kernel,
  quantizer, scale, default precision or acceptance policy was changed.
- **Validation:** 59 CPU tests pass in 13.822 s (52 existing checks plus seven
  new diagnostic regressions), in the existing local isolated environment.
  Full synthetic failure-path tests verify retained failed status, strict
  CPU-fallback refusal, scoped hooks and exception-safe precision restoration.
  No CUDA execution or kernel recompilation was performed in this follow-up.
- **Compact return evidence:** A failed retry now also writes
  `diagnostic_summary.json`, retaining gate failure, decoder differences and the
  five worst shadow linears while all-196 details remain server-side. Final
  regression after this addition: the same 59 tests pass in **13.101 s**; the
  earlier 13.822-second validation record is preserved separately. See the
  [final CPU record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/archive/local_cpu_validation_history.json).
- **Next:** One user-operated diagnostic retry in a new attempt directory under
  the existing 20-minute/A100 bound, returning report metrics and progress tail.
  Numerical root cause and fix remain pending this targeted evidence; do not
  launch the quality/runtime matrix or silently relax the threshold.

### EXP-009 diagnostic evidence review — 8 December 2026, 16:18 SGT

- **User-operated server evidence:** The supplied compact summary and progress
  log report PID 852927, source `e59a12737e65bc82fe3206d3232b4d614571710b`,
  A100 / Torch 2.5.1+cu121 / Transformers 5.9.0 / Triton 3.1.0. All seven source
  SHA-256 hashes match local files. Failure at 08:18:43 UTC / 16:18:43 SGT;
  raw logs remain ignored and untouched. The
  [curated diagnosis](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/server_sdpa_diagnosis_20261208_081843.json)
  retains input artifact hashes and relevant metrics. Current model/data hashes
  and dirty state are absent from the compact input and are not inferred from
  older attempts.
- **Isolated passes:** All 196 CUDA weight reconstructions, same-feature packed
  native/static logits and re-encoded feature-path logits are bitwise exact.
  Embeddings/positions/masks/three DeepStack tensors match, as do eight greedy
  tokens and the initial top-five token IDs. This is one prompt/image only.
- **Numerical evidence:** Packed/default full-model RMS .067270, max .34375,
  25,660/151,936 mismatches. Dense default/full-accumulation itself fails the
  same threshold (RMS .076689, max .3984375). Packed/full-accumulation still
  fails (RMS .071093), so disabling reduced-precision reduction alone is not a
  demonstrated fix. Nine default same-input shadow failures are down projections
  at layers 19–27. All five retained probes pass against full accumulation;
  layer 27 RMS drops from .0362007 to .0017613. The remaining 191 comparisons
  are available in the existing full server report, not this compact summary.
- **Conclusion/action:** Default dense BF16 reduction is a large contributor;
  no observed feature, weight or same-backend FastV discrepancy. Residual
  whole-model differences and complete arithmetic coverage remain unresolved.
  Do not repeat the unchanged gate, waive it for matching tokens, or claim an
  SDPA failure. A concrete
  [proposed acceptance correction](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#proposed-correction--reviewable-protocol-not-active-code)
  separates FP32-reference arithmetic checks, strict adapter/cache checks and
  paired quality evidence. Changing this scientific acceptance contract awaits
  approval; no active code, threshold, precision default or report status changes.
- **Local work:** Evidence/source consistency checks and documentation only;
  no inference suite rerun, dependencies, remote commands, GPU request, commit
  or push. Previous 59-test CPU validation remains applicable to unchanged code.

### EXP-009 approved FP32-oracle gate v2 — 8 December 2026

- **Decision:** The user approved the proposed acceptance revision after review
  of the third failed diagnostic. No retraining or re-export is required:
  trained weights, learned scales, packed codes, kernel and activation precision
  remain unchanged. No dependency changes. Earlier failures remain failed and
  are preserved, rather than being reinterpreted under the new contract.
- **Implementation:** `w8_fp32_oracle_v2` separates arithmetic/adapter acceptance
  from quality. Every converted decoder linear is audited on actual prefill and
  decode invocations against independent FP32 `F.linear` on stored weights,
  TF32/autocast disabled locally, then rounded to activation dtype. Complete
  coverage and exact device reconstruction remain mandatory; per-invocation
  records prevent later passes from overwriting failures. Synthetic GPU cases
  extend to real decoder dimensions and zero/cancellation inputs. Existing
  arithmetic tolerances and strict no-pruning/greedy/cache/state checks remain.
- **Contract:** Dense/packed whole-model `.03/.03` statistics are retained as
  nonblocking drift evidence. A v2 pass requires arithmetic and adapter checks;
  quality remains unevaluated and deployment unvalidated. Runtime guards reject
  obsolete/partial/mismatched reports and bind precision settings as well as
  prior source/model/backend/software identities. Matrix policy/comparison
  output states the quality limitation. No automatic quality acceptance follows.
- **Validation:** **66 CPU tests pass in 19.866 s**. Seven new regressions cover
  precision restoration, independent-reference arithmetic, retained decode
  failures, missing coverage/phases, report acceptance and full tiny-Qwen gate
  orchestration. The CPU integration fixture explicitly mocks CUDA placement
  and packed execution; injected legacy drift does not prevent structural
  checks, while failed arithmetic leaves final status failed after all three
  replay steps and repeat checks. This is not GPU kernel or checkpoint evidence.
  See the [validation record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/archive/local_cpu_validation_history.json)
  for exact source hashes, environment and command.
- **Handoff:** The [updated manual packet](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#approved-fp32-oracle-v2-implementation)
  uses a fresh v2 output directory under the existing one-A100/20-minute bound;
  real-checkpoint validation remains pending. CPU success is not GPU or quality
  success. No remote commands, training, commit, push, Gitlink change or model
  asset modification occurred. Dynamic FastV/DART/SparseVLM remain behind shared
  correctness and the user-reported static-run trigger.

### EXP-009 v2 synthetic failure isolation — 8 December 2026, 17:24 SGT

- **Evidence:** User-supplied summary/progress from `7bbf1c0`, PID 893274,
  A100 / Torch 2.5.1+cu121 / Transformers 5.9.0 / Triton 3.1.0. Failure at
  09:24:24 UTC. All eight source hashes match the inspected commit. Model and
  sidecar hashes match those explicitly present in the new summary. See the
  [curated record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/server_v2_synthetic_failure_20261208_092424.json).
- **Passed GPU evidence:** All 196 real modules / 1,764 linear invocations pass
  FP32-reference arithmetic and reconstructed-weight checks. Adapter passes:
  bitwise packed native/static logits, three bitwise pruned cache replays,
  exact eight greedy tokens, repeated requests and feature roundtrip. Static
  FastV retains 45/90 visual tokens at later layers. One diagnostic image only.
- **Remaining blocker:** Sole arithmetic failure is synthetic kernel acceptance.
  The compact exporter omitted the actual failing cases, so dtype, shape,
  pattern, magnitude and precise numerical cause are unavailable. Do not assume
  a cancellation-test problem or waive the gate. Extract existing full-report
  kernel entries without inference before deciding whether the kernel, reference,
  tolerance or validated precision scope needs a justified correction.
- **Local reporting fix:** Preserve all failed synthetic cases and counts in
  future compact summaries; distinguish absent evidence. Failed reports no longer
  claim eligibility for bounded measurements. Acceptance logic, thresholds,
  kernel, model assets and dependencies remain unchanged. **25 targeted CPU
  tests pass in 15.269 s**, including preservation of seven synthetic failures.
  [Validation record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/archive/local_cpu_validation_history.json).
- **Disposition:** Packed evaluation/claims await classified synthetic failure;
  independent method preparation and subset analysis can continue. No retraining
  indicated. No new GPU run requested, remote execution, commit, push or Gitlink
  change. Original raw files and failed status preserved.

### EXP-009 full-report FP16 case classification — 8 December 2026

- The subsequently supplied full report from the same `7bbf1c0` / PID 893274
  attempt contains 58 synthetic cases: 56 pass. Both failures are FP16 random
  K=6144/N=2048, M=33 and M=577, with 1/67,584 and 3/1,181,696 mismatches at
  `.002/.002`; normalized RMS is about 0.0075%/0.0078%. All 29 BF16 synthetic
  cases pass. All 196 modules / 1,764 actual BF16 invocations and adapter checks
  pass. Counts, source hashes against the reported commit, and agreement of
  full/compact report identities were checked locally without inference.
- This classifies the acceptance blocker as FP16 synthetic arithmetic outside
  the currently loaded BF16 path. Sparse long-reduction rounding is plausible,
  not established: failing coordinates/values and pre-rounding evidence are
  absent. Max absolute error 0.5 is not necessarily a failed element's error.
  Different per-dtype tolerances prevent interpreting passing BF16 as a proof
  of greater numerical accuracy. Dense/packed quality remains unmeasured.
- The [review and options](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/server_v2_fp16_case_review_20261208.md)
  propose either diagnosing the exact FP16 cases or approving a separately
  versioned, runtime-enforced BF16-only contract followed by fresh validation.
  No acceptance revision was made. Local preparation may continue; the original
  report stays failed and cannot unlock the packed matrix. No retraining,
  re-export, GPU execution, dependency/code change, commit or push occurred.

### EXP-009 approved BF16-default precision scope — 8 December 2026

- **Decision/implementation:** The user approved BF16-only default validation
  with an explicit `--allow-fp16` permission (default false). New contract
  `w8_fp32_oracle_v3_dtype_scope` records permission, required synthetic dtypes
  and the unchanged BF16 model-loading dtype. Gate, matrix policy and workers
  propagate/match it. Old/mismatched reports cannot unlock the matrix.
- **Guards:** FP16 packed inputs, FP16 autocast, FP16 converted exports and
  unexpected loader FP16 parameters fail by default. Dense reference linears
  guard inputs/weights; direct packed kernel entry also checks permission.
  Opt-in permits FP16 execution and requires both synthetic suites to pass;
  it does not switch the checkpoint to FP16 or certify full-model FP16 quality.
  FP16 code recovery on CPU remains available for historical asset inspection.
- **Validation:** **73 CPU tests pass in 27.728 s**, including denied dispatch,
  opt-in mocked dispatch, autocast, reference linears, atomic conversion rejection,
  synthetic dtype coverage and exact report/matrix matching, plus existing
  FastV/cache/DeepStack/scoring regressions. CPU fixtures mock CUDA placement
  and execution. See the [source-hashed record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/archive/local_cpu_validation_history.json).
- **Readiness:** The [updated handoff](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#current-bf16-default-v3-packet--8-december)
  gives fresh manual BF16 v3 gate and paired static-smoke commands under the
  existing 20/30-minute one-A100 bounds. A passed matching gate precedes static
  smoke; shared correctness plus user-reported static start precede authorized
  dynamic FastV/DART/SparseVLM implementation. All old failures remain preserved;
  no acceptance is inferred from CPU tests. No GPU execution, training/export,
  tolerance/GEMM arithmetic/dependency changes, commit, push or Gitlink change.

### EXP-009 static-smoke initialization preflight — 8 December 2026, 18:05 SGT

- **User evidence:** The supplied controller traceback at 10:05:10 UTC passed
  W8 gate/model and MMStar/image-asset preflight, then rejected the export with
  `Wrong training initialization`; the temporary GPU hold was released. No
  matrix worker/inference result was shown. The full v3 report, server recipe
  contents and actual current initialization hash were not supplied.
- **Diagnosis:** The shared validator required the recipe's absolute training
  initialization path to equal today's resolved student path. The curated W8
  recipe records `/raid/lvchengtao/Minh/Distillation/...`; the current server
  uses `/raid/bgnminh/Distillation/...`. Migration drift is strongly supported
  but the exact server values still require the documented CPU check.
- **Fix:** Preserve the immutable recipe. Permit differing paths only if the
  configured pinned initialization hash matches the recipe's saved hash and
  the actual current unsharded initialization weight file. Wrong/missing hashes,
  missing assets, unpinned relocation and existing export completion/bit/group/
  merge/update guards fail. Return a receipt of recorded/current paths and hash;
  persist it in matrix provenance and expose it from CPU check mode.
- **Validation:** **81 CPU tests pass in 25.285 s** (eight new file-fixture
  initialization tests plus previous 73). New tests cover successful relocation
  without modifying evidence, matching-path hash rejection, missing/wrong saved
  hash, wrong current bytes, missing current weights, unpinned path rejection,
  other export guards and the actual Experiment API. See the
  [source-hashed record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/archive/local_cpu_validation_history.json).
- **Handoff:** [CPU-only check, followed by fresh paired smoke](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#export-initialization-preflight-fix--8-december-1805-sgt).
  Gate-critical source hashes remain unchanged, so reuse the matching v3 gate;
  matrix source provenance changed, requiring a fresh smoke output. No remote
  commands, GPU tests, model/export edits, gate or threshold changes, commits,
  pushes or Gitlink changes occurred. Later algorithm implementation still
  awaits successful shared preflight and a reported static-worker start.

### EXP-009 migrated lmms-eval registration failure — 8 December 2026

- **User evidence:** A later matrix traceback reaches `environment()` while
  recording protocol/package versions, after source/export checks, and reports
  missing `lmms-eval` distribution metadata in the grace Python 3.11 environment.
  No timestamp, full gate/CPU receipts or worker evidence was supplied.
- **Diagnosis:** The earlier strict source check imports the clean pinned local
  harness successfully; that does not create installed package metadata. Missing
  editable registration after migration is consistent with this observation,
  rather than a FastV arithmetic failure. Existing setup uses editable harness
  installation; no new version or dependencies are necessary to address this
  particular metadata lookup.
- **Handoff:** Documented pinned-source verification, `python -m pip install
  --no-index --no-deps --no-build-isolation -e ./third_party/lmms-eval-v0.7.1`
  in the same active interpreter, then a CPU-only complete runner metadata check.
  See the [current repair packet](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#lmms-eval-metadata-repair-after-migration--8-december).
  Build prerequisites are checked by installation; unexpected errors remain
  evidence for targeted repair. Existing matching numerical gate is reusable
  if its enforced source/model/runtime identities remain unchanged. Fresh smoke
  output follows successful repair/check under the existing bound.
- **Local work:** Inspected source/setup and primary Python/pip/pinned-harness
  documentation; documentation only. Local harness/server environment absent;
  no installation, model/GPU test, runtime change, commit, push or Gitlink change.

### EXP-009 automatic migrated-package repair helper — 8 December 2026

- **User request/evidence:** Further missing metadata for `datasets` and
  `qwen-vl-utils`; user explicitly requested a Bash script that repairs missing
  server packages automatically instead of repeated individual diagnoses.
  The server remains user-operated; this is not authorization for agent access.
- **Implementation:** [Bash entry point](../reproduction/GRACE/evaluation/data_tools/repair_migrated_packages.sh)
  runs a standard-library Python helper in the active interpreter. Read the
  runner's metadata list directly from its AST, inventory every absence first,
  then repair missing/moved local editable registrations or exact known versions
  with dependency resolution disabled. Prefer supplied gate/recoverable import
  versions; use repository snapshot pins only as a documented fallback. Preserve
  registered versions, require known Torch/torchvision build identities, detect
  gate-version mismatch, and aggregate import/installation failures in one
  ignored JSON report and install log. Core imports can trigger bounded repair
  of recognized missing transitive modules; unknown pins/binary failures remain
  unresolved rather than silently changing working packages. `--check` performs
  no installation; `--all-requirements` opts into wider snapshot metadata repair.
- **Validation:** **92 CPU tests pass in 17.242 s** (11 new policy tests and
  prior 81 regressions). Install operations are mocked. Cases cover all-missing
  aggregation, no upgrades, preview safety, continued failure reporting, local
  source pins, stale editable account paths, gate/import version preference,
  CUDA-build selection, import-triggered transitive repair, offline subprocess
  imports and timeouts. Bash syntax/help pass. A real local check-only sweep
  found eight metadata absences/eight failed imports and the unavailable local
  harness, as expected for this CPU environment, with zero package changes or
  installation actions executed. This is not server validation.
- **Handoff:** [One-command repair guide](../reproduction/GRACE/evaluation/docs/README_migration_packages.md)
  and the current implementation header replace the per-package manual loop.
  Package repair alone does not verify model/data files, optional dependencies,
  CUDA kernels or benchmark quality. No agent package installation, download,
  server command, GPU work, commit, push or gate-critical source change occurred.

### EXP-009 static FastV smoke passed — user report, 10 December 2026

- **Evidence:** The user reports "The smoke passed" in reference to the paired
  static FastV smoke. No passing output path, protocol/source/model identities,
  logs, validation records or measured quality/resource numbers were supplied
  in this message. Record this as user-reported success, not an independent
  artifact audit. Earlier numerical and migration failures stay preserved.
- **Consequence:** The agreed static-server-start trigger is satisfied. Local
  dynamic FastV, then DART and SparseVLM development/self-checks are already
  authorized; no further routine implementation approval is needed. Dynamic
  FastV begins with uncached full-prefix reranking, preserving candidate re-entry
  and original multimodal/DeepStack alignment. This status update does not claim
  those methods are implemented or tested.
- **Next evidence/design:** Review passing `comparison.json` and `protocol.json`
  for paired completion, sample identity, pruning workload, packed calls,
  output cutoffs and timing boundaries. Use these to bound the next fixed image
  development pilot at r50/score-layer 1 with fresh matched W8 controls. Three
  smoke questions cannot establish quality equivalence, speedup or representative
  worst-case memory. Broader image/video evaluation remains staged and reviewed.
- **Local work:** Plan/handoff/journal status only. No model/code/dependency
  change, new tests, GPU request/execution, remote access, commit, push or Gitlink
  change. Preserve the passed attempt rather than rerunning or relabelling it.

### EXP-009 paired smoke artifact review — 10 December 2026

- **Evidence:** Reviewed supplied ignored `logs/comparison.json` and
  `logs/protocol.json`; [curated review with hashes](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/smoke_review_20261210.md).
  Both MMStar rows report complete on the same three-question identity, 1/3
  correct, three EOS finishes, two generated tokens per question and zero
  cutoffs/errors. FastV reports 272/544 visual tokens retained; early layers
  still process the original prefix. All 32 listed source hashes match locally.
- **Timing:** Mean scored-generation model time is 0.116578/0.132259 seconds;
  fixed 32-token profiles are 1.129542/1.161887 seconds (baseline/FastV), ratio
  0.972162x. FastV is 2.86% slower on the fixed profile. Maximum allocated memory
  is 2.747808/2.737625 GiB. Three questions establish no quality/speedup result.
  `reduction_seconds` excludes decoder-internal FastV selection; profile runs,
  preprocessing and startup are excluded from scored model-time totals.
- **Limits:** Raw attempts/full referenced gate, actual W8 checkpoint/sidecar
  identities, device, fused-call and layer/cache/selector telemetry are not
  supplied. Summary completion and pruning are supported; independent raw
  certification and dense/packed quality equivalence are not established.
- **Sequence:** Step 1 complete. The user explicitly requests a return after
  each step and will signal step 2. Do not begin dynamic FastV yet; subsequent
  steps are bounded static pilot preparation, then DART/SparseVLM independent
  implementation checks. No new inference, CPU model tests, GPU request,
  remote access, implementation/dependency change, commit, push or Gitlink change.

### EXP-009 completed-run evidence handoff tooling — 10 December 2026

- **Request/change:** Added a local-developed, manually server-run
  [completed-matrix audit exporter](../reproduction/GRACE/evaluation/audits/export_run_audit.py)
  and [handoff guide](../reproduction/GRACE/evaluation/docs/README_run_audit_handoff.md).
  Fresh `GRACE/reports/run_audits/NAME/` bundles carry curated protocol/comparison,
  exact referenced gate numerical checks, recorded model/data identities,
  completion/job/runtime/validation/exit records, complete available numeric
  telemetry shards and compact progress/request timing. Original raw
  predictions/logs/assets remain server-side; Git attributes preserve LF bytes.
- **Verification scope:** Rehashes every completion-listed attempt artifact on
  the export machine, checks gate identity/status/contract, binds summary/job/
  validation/populations and telemetry coverage, and records source drift at
  export time. Transfer verifier checks curated payload hashes locally. These
  receipts do not independently rehash absent raw bytes/weights/data, rescore
  predictions or certify scientific correctness. Missing FastV telemetry and
  nonpositive packed-call evidence remain explicit. Size/field guards do not
  replace confidentiality review; output is fresh, bounded and non-overwriting.
- **Validation:** **21 CPU checks pass in 4.512 s**, comprising 18 synthetic
  evidence-export tests and 3 existing matrix-plan tests. Covers raw/gate hash
  mismatches, stale/incomplete summaries, policy/population/coverage binding,
  full cache/selector/fused metrics, progress timing, content filtering, annotation hash
  preservation, sharding/bounds, source drift, traversal/symlinks, no overwrite
  and transferred-file tampering. CLI help and tracked whitespace checks pass.
- **Handoff/state:** Updated root `AGENTS.md`, current plan and implementation
  header with the exact existing-smoke export and reviewed child-commit/parent
  push/pull workflow. No real server bundle is present locally; no remote
  execution, GPU/inference, dependency/runtime change, commit, push or Gitlink
  update occurred. This is collection tooling, not a new experiment. Dynamic
  FastV and subsequent method work still await the user's next-step signal.

### EXP-009 folder-only audit command — 10 December 2026

- **User request:** simplify result collection to one run-folder argument and
  explain its purpose. Added `python evaluation/audits/export_run_audit.py RUN_FOLDER`:
  resolves an exact matrix or a parent with one smoke/full child, locates the
  original gate by its saved SHA256 within the surrounding bounded output tree,
  creates a timestamped report name and verifies the written bundle. No newest-
  run/gate guessing or raw evidence rewriting; ambiguous children and missing
  gates fail with actionable instructions. Optional gate/name overrides and
  the original explicit CLI remain supported.
- **Validation:** **27 CPU checks pass in 4.944 s** (24 exporter cases and 3
  unchanged matrix-plan cases). Six added cases exercise real fixture export
  via the shortcut, repeat naming, parent resolution/ambiguity, exact gate
  matching, moved-gate override, no-gate runs and legacy commands. This is local
  synthetic-file validation, not a real server export or GPU/scientific gate.
- **Documentation/state:** Updated root `AGENTS.md`, the current plan, the
  implementation header and the handoff guide with the short command and
  plain-language collection steps. Existing confidentiality, raw-byte audit,
  child-commit/parent-sync and local-only coding boundaries remain. No agent
  server execution, dependency/runtime change, commit, push or Gitlink update.

### EXP-010 dynamic FastV step 2 local implementation — 10 December 2026

- **Authorization/scope:** User gave the step 2 continue signal after the
  reviewed static MMStar smoke. Implemented in GRACE; stop and return after
  this local step. Static pilot preparation and DART/SparseVLM remain later
  user-signalled steps. No server access or GPU work was performed.
- **Method:** Added independently selectable `dynamic_fastv`, an uncached
  full-prefix adaptation. Vision is encoded once, but every output decision
  replays all original prompt embeddings plus generated text. Rerank at the
  same layer/count as static FastV; previously discarded candidates can return
  with original M-RoPE and DeepStack. No pruned hidden states or KV are reused.
  Batch-one unpadded single-image scope, frozen W8A16, BF16 default and explicit
  FP16 permission remain. Training, export, GEMM arithmetic and tolerances did
  not change. This is not an upstream cached-method or acceleration claim.
- **Measurement/handoff:** Added per-step selected IDs, candidate re-entry,
  prefix lengths, layer token counts and full-request token-layer work;
  cached methods also report comparable total token-layer work. Dynamic decode
  timing includes full-prefix replay. Audit export preserves numerical traces
  and mode labels while filtering sample contents. Zero KV does not mean zero
  activation/input storage. [Current contract/proposed manual packet](../reproduction/GRACE/evaluation/docs/README_dynamic_fastv.md).
- **Gating:** Existing v3 arithmetic/static checks remain mandatory. New
  opt-in `--check-dynamic-fastv` adds native no-op prefix parity, pruned replay,
  per-step budgets and repeat checks; failed/unrun requested checks fail the
  overall gate. Dynamic runs reject static-only evidence. Shared source hashes
  changed; preserve historical passes/failures and require a fresh matching
  gate for this checkout. No source/hash guard was bypassed.
- **Local validation:** **106 CPU tests pass in 23.151 s** on Python 3.12,
  Torch 2.5.1+cpu, Transformers 5.9.0 and Triton 3.1.0. Forced subsets alternate
  at score layers 0/1/2 to prove candidate recovery and pending DeepStack/
  position alignment; hooks forbid KV writes. Tests cover native 100% logits
  and greedy parity, EOS/fixed caps, determinism, telemetry, gate rejection,
  audit filtering and existing W8/static/W4/scoring/processor regressions.
  Initial broader run found missing Torchvision in the temporary local test
  environment; matching CPU Torchvision 0.20.1 restored the existing processor
  test. No project/server dependency recipe changed. CLI plan/help,
  compilation and tracked whitespace checks pass.
- **Evidence/limits:** [Source-hashed CPU record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_dynamic_fastv_cpu_validation_20261210.json).
  CPU packed-kernel fixtures simulate device dispatch; pruned replay shares
  the static architecture loop. No pretrained/CUDA, quality, speed, throughput
  or memory validation is claimed. Proposed manual GPU packet remains unrun
  and subject to the normal execution/budget approval. No commit, push, pull,
  remote execution or Gitlink update occurred; existing user changes retained.

### Validation-file navigation cleanup — 10 December 2026

At the user's request, removed ten superseded individual CPU validation JSON
files from the W8/FastV experiment root after consolidating their full records,
original filenames and original-file SHA256 values into
[one historical archive](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/archive/local_cpu_validation_history.json).
Kept the current dynamic FastV CPU receipt, experiment configuration and server
failure/diagnosis evidence unchanged. Updated 18 existing documentation links
and added navigation notes. Verified archived payloads and original hashes
against Git, current source hashes and replacement link targets. No new
experiment/test run, runtime/gate change, result relabeling, remote action,
commit, push or Gitlink update.


### Step 3 bounded static FastV pilot preparation — 10 December 2026

The user authorized local pilot implementation after step 2 and requested both
task performance and runtime comparisons. Prepared the GRACE-owned
[packet and current launcher](../reproduction/GRACE/evaluation/docs/README_static_fastv_pilot.md):
seven image suites, 32 seeded single-image units per suite, all supplied rotations
for selected MMBench groups, paired actual compact W8 no-pruning and static
FastV r50/score-layer-1 cells. Frozen indices/source identities bind both arms;
workers require positive W8 fused calls, image tokens, original control layer
budgets and exact pruned layer budgets. Reports show per-suite task-score deltas,
actual-generation latency/speedup and fixed-32-token speedup, with output length,
cutoffs and detailed numerical telemetry. No full-suite score or speedup claim.

Proposed manual packet: one A100, at most 640 scored requests plus 168 profile
generations, two-hour matrix timeout; stop scheduling after the first failure or
cutoff. A passed matching BF16 v3 gate remains mandatory. Step 3 leaves all ten
gate-critical files unchanged from step 2; a post-step-2 matching gate may be
reused, while the original smoke gate remains historical. No GPU work launched.

**Local validation: 131 CPU tests pass in 26.145 s.** Tests include all seven
actual evaluator mains with fake generation, original prefix behavior and frozen
non-prefix selection, complete circular scoring, tiny parquet eligibility,
source/label/order rejection, packed/pruning guards, cutoff/failure stopping,
paired task/runtime ratios, curated export and existing W8/static/dynamic
regressions. Bash syntax, launcher plan/sample bounds/missing-gate rejection,
tracked whitespace and unchanged gate-critical hashes pass. Initial setup
lacked pandas/pyarrow and pinned scorer files; existing test dependencies and two
exact-commit source files were retrieved into `/tmp` only, without repository
initialization or production source-guard changes. A broader regression found
and fixed early-load-failure logging's optional-policy lookup. See the
[source-hashed receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_static_pilot_cpu_validation_20261210.json).

Also verified 22 transferred payloads in the returned curated smoke bundle;
its three questions/arm have positive packed calls (392/control, 394/FastV) and
no missing FastV telemetry. Its historical gate records A100-SXM4-40GB. Equal
33.33% scores and 0.972162x fixed-profile ratio remain negative/inconclusive
pilot-cost evidence, not proof of benchmark quality or useful speedup. Raw
assets/predictions are not independently rehashed/rescored locally. No training,
export/kernel/server dependency recipe, remote action, commit, push or Gitlink
change. Return for step-3 review; DART/SparseVLM remain separate later work.


### User-reported static pilot cutoff stop — 10 December 2026

At 12:39:17 SGT (04:39:17 UTC), the supplied controller log reports
`qat_w8/scienceqa/fastv_r050` worker return code 0, comparison generation, VRAM
reservation release and `Pilot stopped for cutoff review after scienceqa/fastv`.
Source inspection confirms the intentional stop rule: a completed cell with
positive `output_cutoffs` halts further dispatch. Worker success does not mean
the entire matrix finished. Exact cutoff count, task-score/runtime impact and
underlying generation cause are not available from the supplied log.

Documented the existing read-only health/diagnostic handoff for this incomplete
pilot: save a fresh health snapshot and return it with comparison/protocol to
fresh ignored local logs or chat attachments. The completed audit exporter
rejects partial matrices; no marker/policy edits or GPU rerun are needed for
collection. Same-command resume encounters the recorded cutoff again.

Clarified that no combined full-image/video FastV command exists: the current
adapter rejects video/chunked prefill and multi-image inputs, including MMMU
rows in the full native population. Representative video manifests must still
be frozen and pass the existing paired accuracy/time backtests; the historical
25+25 VideoMME timing sample is not a quality/time acceptance result. Full/video
population, generation-policy and adapter work remain subsequent decisions.
This was local source/doc review only; no runtime changes, numerical tests,
remote/GPU execution, artifact transfer, commit, push or Gitlink update occurred.


### Reviewed partial pilot and minimal-run continuation — 10 December 2026

The user supplied comparison/protocol/health files in ignored `logs/` and asked
for local implementation through the next useful human-validation point, with
minimal GPU rounds and transfers. Reviewed six completed cells/eight pending;
all 35 recorded source hashes match. HallusionBench scores remain 65.625% in
both arms (actual/fixed speedups 1.162/1.019x); MMBench 87.500→84.375%
(−3.125 pp, 0.942/0.965x); ScienceQA 87.500→78.125% (−9.375 pp,
0.590/1.005x). MMBench covers 32 circular groups/115 rotations per arm;
other suites cover 32 questions. ScienceQA/FastV has exactly one length-finished,
unresolved/truncated answer and 31 EOS finishes; workers report zero errors.
The aggregate files do not identify the exact generation cause or independently
verify absent raw bytes. Health snapshot elapsed time is not worker benchmark
wall time after completion.

Implemented a separate-output continuation retaining the original source run
and six completed markers/attempts byte-for-byte, with canonical reviewed-cohort
binding and strict raw hash/job/population/model/environment/data/gate checks.
It uses the original numerical worker and passed gate; no repeated GPU gate or
smoke is needed when all recorded identities match. Eight pending cells require
only 256 scored requests + 96 warmup/profile generations, bounded to one 2-hour
user-run packet. The explicit scheduling policy records cutoffs and proceeds;
quality remains unpassed. Generation/scoring/cap/precision/r50/layer/seed are
unchanged. Errors/OOM/invalid artifacts stop dispatch; failed attempts are not
automatically retried. Missing imported evidence cannot cause silent reruns.

The same packet prepares video reference evidence, manifests and backtests on
CPU: five suites with proposed 50/100/50/50/50 question budgets, video-cluster
sampling independent of outcomes/timings, exact VideoMME 50+50 quotas, metadata/
workload strata and question inclusion weights. Checks retain per-question
numeric scores/time, same-reference accuracy/model/request-time expansion and
5% error tests, conditional bootstrap intervals and failed/missing states. For
Video-MMMU, four deterministic scalar helpers are extracted from the exact
pinned scorer (whole-file SHA256 verified); saved candidates are evaluated
without judge/module setup or regeneration. Full reference totals must match.
This does not establish W8 subset acceptance, transferred timing accuracy or a
video FastV adapter. No video inference is scheduled.

Complete execution automatically exports one curated bundle including all
numeric image telemetry, quality/cutoff statistics, video preparation and
imported-marker receipts. The exporter binds reuse/quality counts and leaves
quality/video readiness explicitly false for human review. Partial unexpected
failures retain the established health/diagnostic route. Original raw evidence
stays server-side. [Current one-run packet](../reproduction/GRACE/evaluation/docs/README_static_fastv_followup.md).

**Local validation: 159 CPU tests pass in 29.905 s**, plus six supplemental
checks of the actual exact-pinned Video-MMMU helpers. Simulated orchestration
starts exactly eight workers, preserves the known cutoff, starts none again on
completed resume, and refuses automatic failed-worker retries. Tests cover
immutable import/tampering/identity/environment/provenance, numeric export,
weighted sampling/backtests and existing W8/static/dynamic/scorer regressions.
The exact scorer was read into `/tmp` for review/tests; no repository source
vendoring, dependency initialization or package changes were performed this
turn. [Source-hashed receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_static_followup_cpu_validation_20261210.json).
All original 35 files and ten gate-critical files remain unchanged. No server,
CUDA, benchmark, training or kernel action, commit, push, pull or Gitlink update.

### EXP-011 completed W8/static FastV pilot review and video design — 10 December 2026

User reports the continuation completed and returned its curated bundle, then
requested video GPU adapter validation design with LLMC implementation/literature
inspiration. Locally verified all 114 transferred payloads in
`static_pilot_continued_001_pilot_32_20261210T061732_997149Z`; export checkout
GRACE `7fa502bafee126fcd535d303885bd9a11583b6eb`, review checkout
`113b5c2924c09fb6fa1713a0fd6e866bf119c30c`. All 40 source hashes match. All
14 cells completed with six reused/eight new; 614 scored requests show positive
packed-W8 calls, no INT4 calls, exact layer budgets and 876 consistent pruned
cache-step records. Referenced BF16 v3 gate reports passed, FP16 opt-in false;
recorded A100-SXM4-40GB, Torch 2.5.1+cu121, Transformers 5.9.0, Triton 3.1.0.
Seed 42, fixed single-image subsets, static r50/layer 1, greedy 256-token cap
and original scoring remain unchanged. Continuation requested only 256 new
scored requests plus 96 warmup/profile generations; original controls were reused.

Descriptive equal-suite image score **78.125→75.000% (−3.125 pp)**; five subsets
lose accuracy, two tie, none improves. Fixed-32 model speedups **0.965–1.047x**,
median **1.017x**; these small profiles do not establish useful general speedup.
Actual-answer ScienceQA speedup 0.590x includes one 256-token unresolved cutoff
(paired control emits 93 tokens); cache/subset evidence is valid, exact content
cause remains unproven. One answer cannot explain its net three-answer deficit.
Keep failed/mixed quality evidence; no answer repair or rerun. Image cell maximum
allocated memory falls only approximately 4–24 MiB; this is not a video memory
result. Local bytes/numeric consistency are verified, not absent raw rescoring
or independent model/data rehashing.

Recomputed all five historical W4 subset backtests from **4,280 numeric records**
and the 300 frozen selected questions. All model-time estimates pass the existing
5% rule; accuracy passes **VideoMME (+0.813% relative)** and **Adaptation
(+2.963%)** only. TempCompass +11.920%, Perception −17.088%, Comprehension
−40.728% fail. Request times are absent. Conditional bootstrap limitations,
singleton strata and lack of fresh W8 transfer validation remain explicit.
No source subset is silently accepted. Returned populations support further
local CPU design analysis without new inference or raw-data transfer.

Inspected clean pinned LLMC `b765ab119b8001699ab9cb78c6914ea139488833`, upstream
base `86f564ddb1d6548b228c67a10509a4ed7264345c`, with 14 relevant file hashes
recorded, plus targeted LLMC+ video sections/Tables 6–7 and the FastVID abstract.
Useful lessons: model-supplied metadata, selectors separated from architecture
execution, temporal grouping, sorted original IDs and non-mutating cache probes.
LLMC's one-token decode heuristic fails for one-token prefill tails; its
contiguous spans, legacy cache API, Qwen2.5 image metadata and LLaVA-OneVision/
SigLIP/FP16 FastVID path are not direct Qwen3-VL video support. FastVID remains
a distinct, unselected method; no toolkit/environment import or LLMC edit.

[Full result analysis and video validation proposal](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/static_pilot_review_and_video_design_20261210.md)
specifies global selection after all layer-1 chunks, original M-RoPE/DeepStack,
two full plus 26 compact layer caches, identical adaptive spatial baselines,
explicit offset causality, six outcome-independent engineering fixtures and a
proposed single two-hour A100 packet: 18 fixed-eight-token generation passes,
16 fixed-32 warmup/profile passes, 16 small replay forwards, one small vision
check and bounded new-shape arithmetic diagnostics. Model/request/staging/
selector/prefill/decode/memory telemetry and one diagnostic return bundle are
specified. This is a design proposal, not implemented video runtime or GPU
authorization. [Numeric local review/source receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/static_pilot_review_20261210.json).

Validation this turn: bundle integrity, all-request packing/layer/cache checks,
all five numeric backtest recomputations, source hashes and documentation links.
No agent-operated remote/GPU action, dependency/kernel/model change, new benchmark,
commit, push, pull or Gitlink update. Existing user edits and source reports remain.

### EXP-012 static W8/FastV video adapter and full packet — local preparation, 10 December 2026

The user authorized implementation through a meaningful manual GPU validation
point, selected **static FastV first**, and approved preparing larger
predetermined metadata-only video subsets. No server/GPU job was launched.
[Current guide and single launcher](../reproduction/GRACE/evaluation/docs/README_postquant_static.md)
prepare paired actual packed-W8 no-pruning/static-r50 cells for seven full
supported single-image populations and five representative video suites. Frozen
CE-only LoRA-QAT W8A16, BF16, SDPA, layer 1, retention .5, seed 42 and 256-token
greedy cap remain explicit. No training/export/kernel/dependency change.

Implemented host-staged, two-stage video prefill with one global last-query
selection after all score-layer chunks, original three-axis M-RoPE, pending
DeepStack gathering and per-layer physical KV growth. Full-retention and
independent full-prefix reference checks cover chunks, disjoint spans,
one-token prefill tails, generation/EOS and no cross-request cache state.
Real BF16 CPU video-encoder/worker paths pass. All ten original gate-critical
sources still match the returned passed BF16 v3 gate; the new video contract
has its own strict source-bound six-fixture GPU engineering gate. Its
correctness, arithmetic, memory and uninstrumented timing records must pass
before dispatch; inconsistent medium-fixture speedup stops for review.

One fixed revised design uses 600 TempCompass, 270 Perception and 285
Comprehension questions, preserving original passing VideoMME 100 and Adaptation
50. All five historical 5% accuracy/model-time point checks pass. Selection reads
only metadata/workload, uses seed 42 without a search and preserves old failures.
Total **1,305 questions/arm, 2,610 video scored requests**. Historical paired W4
sample model time is **52.028 h**, excluding profiles/I/O/images, and does not
forecast W8 or validate W8 population transfer. Question sampling has explicit
inclusion weights and design-specific finite-population uncertainty; unchanged
cluster designs retain their original limitations.

The manual launcher requires an explicit budget. Its documented 72-hour ceiling
is a proposal for review, not an approved allocation. A two-hour gate-only path
and combined gate/full path avoid repeated image pilots or mandatory intermediate
transfers. Exact completed cells/gates are verified/reused; incomplete attempts
require review, and controller events are retained without overwriting earlier
failures. Server CPU preflight checks the real pinned harness request order,
prompt hashes and native/scalar scoring using discarded empty answers before
CUDA. Curated collection automatically preserves complete or diagnostic evidence
and all numeric telemetry in gzip shards, including per-question correctness,
weights, actual/fixed-output/model/request times, selected ID bitsets, temporal
retention, cache bytes and GPU/host peak memory. New bundle limits are 5 MiB/file,
48 MiB total to accommodate the enlarged mandatory selection receipts; old
collectors keep 20 MiB. Raw content stays server-side; no truncation or Git action.

**Validation:** 193 available CPU regressions pass in 41.179 s. Two existing real
pinned-harness checks are unavailable locally because the checkout/package and
server assets are absent; their initial failures are recorded, not called passes.
After collector/dispatch changes, 41 focused exporter/packet checks and 15 packet
checks pass. Bash syntax, compilation, revised portable plan, 114 original
payloads and all ten gate-critical identities verify.
[Source-hashed CPU record](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_static_cpu_validation_20261210.json).
Only the existing collector router intentionally drifts from the pilot's 40-source
record. Scientific quality, CUDA/pretrained-model behavior and performance remain
pending manual evidence. No commit/push/pull, submodule initialization or Gitlink
change was performed.

### EXP-012 CPU-preflight empty-response failure — user report, 10 December 2026

The user started the combined static packet with `--budget-hours 72` on the
server. TempCompass 600 and VideoMME 100 synthetic harness preflights completed.
Video-MMMU Perception processed 270 requests, printed an aggregate valid count
of zero and raised `Unsupported/missing saved scalar correctness` inside
`prepare()`. This is before immutable protocol/preparation creation, GPU gate
dispatch or benchmark inference; no GPU test pass is inferred.

Exact pinned Video-MMMU utils SHA256
`7b11bcfc0925750ecf57f00c13cc3d71e0a3cd69dc27e827d58f87bdbceec56b`
maps the empty synthetic response to `API Error` in `parse_open_response`,
then excludes those entries from aggregation. The preflight's empty dummy
answers caused this failure; the strict scalar guard correctly rejected them.
Changed synthetic replies to fixed nonempty `A`, independent of gold targets.
Actual invalid/missing model scores still fail; errors now report numeric doc
IDs/counts without response contents. Sampling, production scoring, W8 kernels,
precision and all ten gate-critical sources are unchanged.

**30 focused CPU checks pass in 8.740 s**, including weighted scoring, bundle
guards and an exact-pinned native parser/aggregate regression for all three
Video-MMMU preflight interfaces. That test AST-loads verified local source
functions and simulates the harness API; it does not claim a real installed
lmms-eval/server/GPU test. It reproduces empty-response exclusion, rejects its
missing scalar, and checks valid nonempty responses against a nonzero native
aggregate. Historical validation receipts and failed evidence are preserved.
[Correction/source receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_preflight_fix_cpu_validation_20261210.json).
Retry the same launcher/output after reviewed synchronization, without deleting
files or bypassing guards. The kernel/fewshot warnings did not raise this
exception; this correction requires no environment upgrade, retraining or
repeat image smoke. No local agent GPU/remote execution, commit or sync occurred.

### EXP-012 CPU preparation missing video sampling policy — user report, 10 December 2026

The next supplied server transcript completes all five synthetic request/scoring
preflights (600/100/270/285/50), confirming that the preceding empty-response
correction works on that machine. Fixture preparation then raises
`KeyError: 'video_fps'`. The inherited reviewed image-pilot policy lacks video
fields, whereas the video probe and adaptive input adapter require them. This
failure remains before immutable protocol/preparation writes or GPU dispatch.
The printed synthetic Video-MMMU scores are not model accuracy measurements.

The current packet spec now explicitly freezes 2 fps, matching the approved
full-duration baseline. A policy builder validates required spec and reviewed
image settings before harness/fixture work and composes complete shared control/
FastV execution settings. The portable plan also displays fps. Historical
protocols, manifests, failed evidence and all ten original gate-critical sources
remain unchanged. No package, kernel, model, inference arithmetic or server
environment change is required by this error.

**62 focused CPU tests pass in 12.216 s**, covering policy rejection, actual
preparation through all six fixture geometries and frozen jobs, the actual
adaptive worker input adapter, oversized-context/frame/grid pairing, cache/
vision regressions, weighted scoring and result collection. The integrated
test simulates assets, processor and harness; it does not establish real-server
processor/CUDA behavior. The original image-only reviewed protocol is used to
reproduce the missing-field assumption.
[Source-hashed policy correction receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_video_policy_fix_cpu_validation_20261210.json).
Retry the same combined launcher after reviewed synchronization, including its
updated spec; preserve the output directory and original W8 gate. No remote/GPU
execution, commit, push, pull or Gitlink change was performed by the agent.

### EXP-012 video gate child exits unsuccessfully — user report, 10 December 2026

The next supplied transcript completes all five synthetic harness preflights,
fixture preparation and protocol freezing, then launches gate attempt
`attempt_20261210T102848_909244Z`. Planned image counts per arm are AI2D 3,088,
HallusionBench 951, MMBench 4,329, MMMU 877, MMStar 1,500, ScienceQA 2,017 and
SEEDBench image 14,233: **53,990 paired image requests**, plus **2,610 paired
video requests**. These are preparation counts, not completed evaluations.

The worker exits unsuccessfully, the GPU holder is released, and the controller
exports `reports/run_audits/postquant_static_001_20261210T102927_810552Z` on the
server. The pasted parent traceback contains only `RuntimeError: Worker failed`
and the worker log path, not its underlying exception. No CUDA arithmetic,
model-load completion or failure phase is established by this excerpt. The
tokenizer warning 23,545 > 4,096 occurs before successful CPU plan completion;
it cannot identify the child failure by itself. No benchmark cells are dispatched.

Requested a read-only tail of the existing attempt's `run.log`; the diagnostic
bundle also exists for the normal reviewed handoff. Neither has been supplied
locally yet. Preserve the failed attempt and frozen protocol. Earlier
same-command retry advice applied only before protocol freezing; do not delete
evidence, bypass guards, or dispatch another attempt before diagnosing this one.
No runtime/source-identity change, dependency change, agent-operated server/GPU
action, commit, synchronization or test rerun was performed for this update.

### EXP-012 parent environment tuple/list comparison failure — reviewed 10 December 2026

The user supplied the child exception from failed `_001` gate attempt
`attempt_20261210T102848_909244Z`: `ValueError: Video gate requires the parent
gate device/runtime contract`, at initialization after `load_w8` returned and
before fixture work. No video generation, arithmetic fixture checks or benchmark
cells ran before this exception. The failed status and server diagnostic bundle
remain evidence, not passed validation.

Source inspection identifies a guaranteed false mismatch: live
`torch.cuda.get_device_capability(0)` returns a tuple, while the saved gate's JSON
contains a list. The reviewed parent records `[8, 0]` on A100-SXM4-40GB; comparing
equivalent live `(8, 0)` directly rejects it. A CPU reproduction against that
actual parent record reports only capability as different when its values match.
The supplied exception alone does not exclude another genuine live difference.

Worker initialization, completion reading and export now share stdlib comparison
that canonicalizes only the two-integer capability tuple/list, preserves exact
GPU name and Torch/CUDA/Transformers/Triton version checks, rejects missing or
malformed fields, persists expected/actual values and per-field matches, and
reports genuine differences explicitly. Numerical kernels, precision policy,
sampling and all ten original gate-critical source hashes are unchanged.

**53 focused CPU tests pass in 16.902 s**, covering live/saved round trips,
mutation/missing/malformed checks for all six fields, the actual worker entry
point with simulated model loading/environment, completion/export rejection of
genuine drift and existing video graph/encoder/cache/collection checks. These
are not real CUDA/pretrained-model validation. New current spec output is
`outputs/postquant_static_002`: changing sources must not rewrite the frozen
failed `_001` packet. The user-operated launcher remains the same. A read-only
saved-report comparison is documented to check for other actual differences
without allocating a model. [Source-hashed correction receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_environment_fix_cpu_validation_20261210.json).
No old gate is relabeled, no report/attempt is deleted, and no dependency,
agent-operated GPU/server execution, commit or synchronization was performed.

### EXP-012 video full-retention SDPA/GQA dispatch mismatch — 10 December 2026

The next user-supplied traceback and selected report fields identify failed
`postquant_static_002/video_gate/attempt_20261210T132859_536017Z`, fixture 0.
All eight greedy tokens match and every logit tensor is finite BF16 with shape
1×1×151,936. Nevertheless every `.01/.01` comparison fails: 16.45–59.79% of
elements disagree, max absolute error .125–.375, normalized RMS .00854–.01642.
This is drift on matching generated prefixes; matching tokens do not satisfy
adapter parity. The full report/bundle has not been transferred or hash-verified
locally. [Preserved pasted numerical excerpt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/server_video_noop_failure_20261210_132859.json).

Local actual-forward tracing on Torch 2.5.1+cpu / Transformers 5.9.0 confirms
a dispatch difference: native initial SDPA chunks have no explicit mask and
enable GQA, whereas the adapter's additive BF16 mask repeats KV and disables
GQA. Native cached multi-token masks are boolean, while the adapter used additive
masks. The independent full-prefix and score-layer references repeated that
dispatch difference. This is a confirmed local bug and plausible contributor
to server drift; complete GPU causal isolation is not claimed.

The adapter now calls the pinned native SDPA mask helper with the current layer's
physical prefix, preserving distinct post-pruning cache lengths. Initial chunks
use implicit causality, cached multi-token chunks use boolean offset masks, and
single queries attend all keys. Independent references use native unpadded
SDPA dispatch without importing the adapter mask builder. Eager behavior and
all precision, packed arithmetic, selection, sampling and tolerances remain.
Failure messages now identify the fixture, matching-token status, logit capture
counts and failing one-based generation steps.

Two regressions were first observed failing on old source, then pass after
correction. **55 focused CPU tests pass in 14.383 s**, covering six BF16
511/512/513/1023/1024/1025-token boundaries, actual native versus adapter SDPA
arguments/causal visibility and independent reference dispatch, plus existing
cache/position/DeepStack/scoring/export guards. Additional random-model BF16
19/513/1025-token traces have bitwise-equal native/r100 logits at all eight
steps after correction; eager traces are also exact. These CPU tests do not
validate server weights/assets, CUDA kernels or benchmark quality.

Current spec selects fresh `outputs/postquant_static_003` with the same user-run
combined launcher and selected 72-hour ceiling. Preserve `_001` and `_002`
attempts/protocols/diagnostic bundles. The original ten W8 gate-critical source
hashes are unchanged, so no repeated parent W8 gate/image pilot is requested.
The separate corrected video gate still must pass correctness/performance before
benchmark dispatch. [Source-hashed validation receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_sdpa_dispatch_fix_cpu_validation_20261210.json).
No server/GPU execution, dependency installation, commit, synchronization or
Gitlink update was performed by the agent.

### EXP-012 independent video reference failure — user report, 10 December 2026

The supplied log at 14:12:47 UTC / 22:12:47 SGT reaches
`Video independent reference/selection/replay mismatch`, after fixture 0's
full-retention comparison has passed. The saved `small_independent_reference`
fields have been requested without a GPU rerun. The exception alone does not
establish which native/streamed feature, global-selection or baseline/pruned
decode replay failed. No current numeric metrics, exact attempt path or full
report/bundle were supplied at this stage.

The user's requested thorough local review now includes the actual independent
checker with a tiny real BF16 video encoder, all three generation paths and
16/513/1,025-token prompts, missing-DeepStack evidence and an injected pruned
replay error isolated at step 4. The checker now derives the model device,
requires all six tensors (embeddings, positions, visual mask, three DeepStack
levels), reports selection overlap/text retention and names failing components/
steps. Completion/export reject missing feature proof. Existing precision and
numerical tolerances remain unchanged. These are coverage/reporting corrections;
the server numerical cause and its remedy remain pending saved results.

Final local review: **202 available CPU tests pass in 51.509 s**, including
missing-feature and isolated injected replay-failure checks. Two tests require
the real pinned harness checkout and remain unavailable locally.
[Source-hashed review receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_independent_review_cpu_validation_20261210.json).

Preserve frozen `_003` and earlier failed packets. Hold the previous retry
command; choose a fresh source-bound output only after actual numerical review.
No remote/GPU execution, threshold/precision/baseline/dependency change, commit,
synchronization or Gitlink update was performed locally.

### EXP-012 independent reference numerical-design correction v2 — 10 December 2026

The user returned selected fields of `_003` gate attempt
`attempt_20261210T141157_124038Z`. All six prepared tensor comparisons have
max absolute difference zero: 1,167 input positions, 1,080 visual / 87 text,
three 1,080×2,048 DeepStack levels. Native/r100 already passed. All 16 full-prefix
baseline/pruned replay comparisons fail `.03/.03`; baseline mismatch fractions
are 1.07–22.55%, pruned .273–31.10%, max absolute error .517578125/.625 respectively.
Global selected IDs also disagree. This excludes measured vision-feature drift
for this fixture; it does not prove the runtime's pruned cache/selector correct.
[Preserved pasted numerical excerpt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/server_video_reference_failure_20261210_141157.json).

Source review confirms a numerical execution mismatch in the oracle: runtime
prefill uses 512/512/143 rows below pruning and 512/115 above, then one-token
decode. Full-prefix references instead use 1,167 or 627 rows plus growing forced
prefixes, changing SDPA/GQA paths; uncached K/V views also differ from contiguous
native-cache prefixes. The exact contribution of each difference to GPU drift
is not isolated by the supplied report. Increasing tolerance is not the remedy.

New explicit `qwen3vl_video_shape_matched_prefix_reconstruction_v2` proof executes
independently by layer and reconstructs all preceding K/V from independent
projections for every query. It uses neither DynamicCache nor production decoder/
layer forward, mask helper or selector. Projection/attention query shapes, first
and later K/V layouts, original M-RoPE, pending DeepStack and global ordering are
matched. Independent stable ranking must exactly match selected IDs, eight
teacher-forced next-token choices must match, and logits still require `.03/.03`.
Readers/export require the explicit v2 contract, shape receipts, matching
reference/runtime position bitsets and complete features. The old 16 full-prefix
comparisons and global-ranking discrepancy remain in `cross_shape_diagnostics`
with `blocking: false`. This explicitly changes the oracle contract; it does not
relax thresholds, establish the old oracle's numerical equivalence or relabel
any failed run. All six-fixture no-op/cache/budget, arithmetic, environment, memory
and performance gates remain required.

**204 available CPU tests pass in 51.157 s**. New tests cover r100/r50 at
511/512/513/1023/1024/1025/1167 lengths, returned 1,080-visual/87-text geometry,
actual SDPA Q/K/V shapes and strides, masks/causal/GQA arguments, 112 bitwise
BF16 CPU next-logit comparisons, independent FP32 full-prefix equivalence,
disabled production cache/layer forwards, stable ties and deliberately corrupted
reference/evidence paths. Two tests requiring the real pinned harness checkout
remain unavailable. These use random small CPU models and cannot certify the
pretrained A100 reference or model quality.

Fresh spec output is `postquant_static_004`; preserve `_001`–`_003`, their frozen
protocols, reports and diagnostic bundles. The same reviewed user-run combined
command retains the selected 72-hour ceiling and two-hour video gate, with two
small shape-matched teacher-forced passes added to existing diagnostics, outside
profiles. It dispatches benchmarks only after correctness and the existing
consistent medium-video speedup rule pass. Original ten parent W8 gate-critical
sources are unchanged; no repeated parent gate/image pilot is requested.
[Source-hashed v2 receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_postquant_reference_v2_cpu_validation_20261210.json).
No baseline, precision, threshold, dependency, server/GPU execution, commit,
synchronization or Gitlink update was performed by the agent.

Final source verification additionally matches the native control's whole-last-
chunk final normalization versus FastV's one-query normalization and requires
those row counts in the reference receipt. The final rerun has **204 available
CPU tests passing in 39.010 s**, with the same two unavailable real-harness tests.
CPU launcher plan and shell syntax pass; GPU validation remains pending.

### EXP-013 DART / SparseVLM frozen-W8 integration — local implementation, 11 December 2026

The user reports step 3 implemented and the FastV server evaluation in progress,
awaiting results review, and explicitly authorizes local DART/SparseVLM work in
parallel with that wait. This supersedes the earlier implementation pause and
does not authorize another GPU run or synchronization into the active checkout.

Added GRACE-only independent Qwen3-VL adapters for `dart`, `sparsevlm_fixed`
(single-stage ranking ablation) and `sparsevlm` (rank-adaptive successive pruning
and density-peak recycling). Original authors' commits and Apache-2.0 licenses
are pinned. Three unmodified-author DART selector fixtures and one SparseVLM
ranking fixture use random synthetic tensors. DART preserves the authors' pivot
iteration convention; sorting pivots was found to change one fixture's subset
and was corrected before completion. The SparseVLM paper/code differences are
explicit: paper rank budgeting versus code presets, paper sum reconstruction
versus code averaging, and code Euclidean center assignment versus paper prose
cosine. Stable ties, rank tolerance, rounding, small-pool guards and original
M-RoPE/DeepStack merge alignment are documented adaptations.

Matrix configuration, supplemental source/config/W8-bound gate and curated
numeric selector/lineage export are implemented. Default BF16 guards reject
FP16 tensors, model parameters and enclosing autocast unless `--allow-fp16` is
explicitly enabled with matching gates. Every method records actual per-layer
visual counts, nominal budget semantics, selector overhead, represented IDs,
cache lengths/bytes and token-layer work. A nominal r is not equal work across
these methods. No model-quality or performance improvement is claimed.

**Local validation:** 95 targeted tests ran in 35.372 s: **94 passed and one
existing exact-pinned Video-MMMU source test skipped**. Coverage includes FP32
and BF16 native no-op/eager/SDPA, pruned cached versus frozen-plan uncached
replay, repeated recycling events, group/position/DeepStack alignment, exact
reference subsets, EOS/caps/request isolation, precision and gate rejection,
CLI planning and synthetic completed audit export/tamper checks. This replay
shares the production architecture loop; it is structural evidence, not an
independent pruning-quality oracle. Existing FastV/dynamic/video/audit tests
also pass. The first regression command contained a nonexistent test module
name; corrected to `test_export_run_audit` before the successful run.

CPU environment: Python 3.12, local PyTorch 2.14.1+cpu and Transformers 5.9.0
in an isolated `/tmp` environment reusing read-only installed PyTorch. No server
recipe or project production dependency changed. All ten W8 gate-critical source
hashes match the current GRACE HEAD `9d9d6b9484f4abd56669d16bdf8571aa0645cd66`.
The matrix runner and audit collector do change; existing frozen protocols stay
unchanged and may reject resumption under new runner sources. No LLMC edit,
remote/GPU execution, commit, sync or Gitlink update was performed.

[Method guide and CPU plan](../reproduction/GRACE/evaluation/docs/README_feature_reduction.md).
Pretrained GPU correctness and scientific evaluation remain pending after the
FastV results review and a separate reviewed manual packet/budget.

### EXP-014 CPU bundle review and independent feature-method oracle — 12 December 2026

The user explicitly requests implementation of the CPU FastV review tool and
stronger DART/SparseVLM validation, including automatic validation of the checker
itself, while FastV server results are pending. Added GRACE-local source and
CPU tests; no model, data, training, kernel, production runtime or gate changed.

The standard-library review command verifies curated bundle bytes and produces
per-suite score deltas, cutoffs, actual visual budgets/layers, timing components,
equal-output profile comparisons and allocated-memory maxima. Missing metrics,
profile coverage, population/policy/geometry inconsistencies, source drift and
pending cells remain explicit. It does not infer confidence intervals from
aggregate task scores or promote an audit into a scientific gate. Historical
returned smoke, 14-cell image pilot and failed `_003` packet were processed as
reader checks under `GRACE/reports/run_reviews/tool_check_*_20261212/`. They are
not new results from the active server evaluation. Source bundles are unchanged.

The independent small-model oracle computes DART and SparseVLM selections,
rank and density recycling independently, then reconstructs prompt/teacher-
forced suffix layers without the production decoder/layer/attention forward,
selectors, grouping, cache or DeepStack helper. It shares model parameters,
primitive norm/projection/MLP modules, native M-RoPE frequency generation and
Torch arithmetic. The checker compares every decision's logits/greedy choice,
exact plans, stage boundaries, all-layer K/V, merged lineage, original positions
and pending DeepStack, including unused levels. Hard CPU/model-size bounds
make its scope explicit.

**Automatic meta-validation:** 24 controls pass (three methods, two backends,
two dtypes and feature seeds 42/81; model seed 42). All **12 exercised injected
faults** are detected: incorrect DART/fixed-Sparse subsets with unchanged budgets,
wrong rank, skipped second event, hidden/pending-feature mean instead of sum,
reordered pending features, rebased positions, lost text, corrupted cache,
shifted decode coordinates and corrupted reference rotation. Native no-pruning
controls reject the corrupted reference. An isolation test disables production
helpers and caches and still obtains bitwise-identical reference outputs.
Pinned-author DART fixtures also match. Passing these checks is bounded evidence
of fault sensitivity; it does not prove detection of every bug or CUDA parity.

**Regression evidence:** 109 targeted tests run in **42.125 s**, **108 passed /
one existing exact-pinned Video-MMMU harness test skipped**. This includes the
new differential/mutation/review checks and existing FastV, dynamic FastV,
feature reduction, audit, full-static and video tests. A separate standard-
library-only reviewer test blocks Torch/Transformers/NumPy/Triton imports;
synthetic pairing, tamper, privacy, gzip, decompression-limit, metric and
non-overwrite failures are covered. The standalone saved self-check reports
`status: passed`, 24 controls, 12 detected mutations and zero survivors.

Environment: isolated `/tmp` Python 3.12 with existing local PyTorch 2.14.1+cpu
and cached Transformers 5.9.0. The reviewer also runs under the local base Python
without Torch. Production dependency recipes are unchanged. GRACE base at task
start is `29e91990ee0833bc496b61292a1bc74148af5340`, already one commit ahead of
its remote and the parent's pinned `9d9d6b9484f4abd56669d16bdf8571aa0645cd66`.
LLMC remains at `b765ab119b8001699ab9cb78c6914ea139488833`. This task performs
no commit, push, pull, synchronization, Gitlink update, server/GPU execution or
additional GPU request. Historical reports and all existing user changes remain.

[Commands and limits](../reproduction/GRACE/evaluation/docs/README_cpu_review_and_reference.md),
[saved self-check](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_feature_reference_self_validation_20261212.json).

### EXP-015 CPU fair-work comparison and proposed decision plan — 12 December 2026

The user requested the remaining two CPU preparations while the server FastV
evaluation continues. Added a standalone standard-library comparison reader in
GRACE; no production runtime, numerical gate or dependency was edited by this
task. It verifies one curated bundle and reuses recorded pairing checks, then
independently reconciles prompt layer counts, cached T−1 decode work and every
dynamic prefix/layer trace. Reports expose actual per-layer counts, total and
recomputed token-layer work, selector seconds/calls, per-suite quality/cutoffs,
actual/fixed-output latency, peak allocated memory and fixed original-length
bins. Exact equal-work checks require matching per-question layer vectors and
output lengths; a decoder-row surrogate is not a FLOP measurement. Missing
method results, selector evidence and profiling workload remain unknown.

Recorded four falsifiable hypotheses and a machine-readable **proposed** plan,
with immutable hashed snapshots. Two concrete profiles propose 0 pp/1.05x or
1 pp/1.10x per-suite loss/fixed-output-speed tradeoffs, respectively; both
require actual speedup ≥1, no peak allocated memory growth and zero cutoffs.
These are unapproved screening proposals, never scientific acceptance budgets.
Every required image suite must meet a profile; one failing suite cannot be
averaged away. Missing gates/configuration coverage/source evidence block a
complete screen. Pending video cells remain outside the image decision; video
subset and numerical/performance contracts are unchanged. Historical pilots
were already known and the current server run already underway, so this is
explicitly not retroactive preregistration or authorization for further GPU work.

**Local validation:** 124 targeted tests run, **123 passed / one existing exact
pinned Video-MMMU harness test skipped, 41.394 s**. Actual tiny-model layer input
shapes match accounting for all six methods at one/four output decisions (12
controls). Tests cover bad/missing counters, complete dynamic traces, equal
totals with different layer placement, per-question output-length changes,
selector bookkeeping, missing/cutoff/gate evidence, all-suite criteria, exact
threshold boundaries, privacy, standard-library isolation and fresh outputs.
After the final image/video-summary separation, all **23 standard-library
comparison/reviewer tests pass again (1.932 s)**. No new production dependencies.

Fresh final reader checks on three previously returned bundles reconcile all
14 completed image-pilot and two smoke cells; the failed video packet's 24
pending cells remain diagnostic. Existing source bundles and earlier generated
checks are preserved. The final examples are under
`GRACE/reports/method_comparisons/tool_check_*_final_20261212/`; earlier
`tool_check_*_20261212/` outputs record initial reader checks before the final
summary isolation regression. Neither set contains new server results.

All ten original W8 gate-critical sources remain unchanged by this task.
Unrelated working-tree edits, including queue/static-packet work that appeared
during local review, are preserved and are outside this change's validation
claim. No server execution, GPU request, sync, commit, push, pull, deletion or
Gitlink change was performed. LLMC is untouched.

[Current command, formulas and decision limitations](../reproduction/GRACE/evaluation/docs/README_method_comparison.md),
[proposed hypotheses/criteria](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/method_comparison_plan.json),
[source-hashed CPU receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_method_comparison_cpu_validation_20261212.json).

### EXP-016 parallel QAT/token evaluation dispatch — local checks, 12 December 2026

The user requested confirmation of multi-GPU evaluation for the new QAT/token
integration, with workload distributed across explicit GPUs such as 0 and 4.
Inspection confirmed the general matrix already uses one serial consumer per
physical GPU and a shared job queue for static/dynamic FastV, DART and both
SparseVLM variants. The current full static image/video packet accepted only
one GPU. Added its missing `--gpus` / `GPUS` support, preserving the historical
single-GPU pilot protocols and the default GPU 0 behavior.

The static packet queues suite pairs, longest existing conservative estimate
first; baseline and FastV run sequentially on the same device. Free devices
consume another pair. This balances utilization, without guaranteeing equal
counts/times or splitting each suite's questions. Partial-pair resume preserves
its original device, and prepared GPU lists remain frozen. Completion markers
and summaries share a write lock. Failures cancel only owned worker groups;
budget admission stops new work while already-running cells finish within the
shared deadline. Metadata checks require every selected GPU to match the
parent gate's hardware/runtime; they are not per-device numerical gate passes.
The existing video gate still precedes evaluation on the primary GPU.

New `--output` permits a fresh packet after active-run/results review, without
rewriting `_004` or historical evidence. The scheduler is now source-hashed in
the static packet. All ten original W8 gate-critical sources and pruning/runtime
kernels are unchanged. Model/data/precision/scoring/retentions and gate
thresholds are unchanged. Wall budgets are explicit; 72 wall hours on two GPUs
would permit up to 144 GPU-hours and is not authorized by the prior one-GPU
budget. No additional GPU work or synchronization is requested by this task.

**Local verification:** 81 targeted tests run in 35.069 s, **80 passed / one
existing exact-pinned Video-MMMU harness test skipped**. Simulations cover
noncontiguous GPU 0/4 concurrency, equal-cost distribution, exactly once/serial
per-device execution, paired placement, resumed affinity, removed-device
rejection, all-method matrix planning, launcher CLI/environment precedence,
budget stops, hardware mismatch rejection and owned-process cancellation.
Existing static packet, matrix planning, audit export and memory-aware parallel
scheduler regressions pass. Initial fixture tests accidentally included the
helper's historical completed cells; isolated fresh test folders before the
successful run. Shell syntax/CPU plans and source checks pass. Python 3.12.13,
PyTorch 2.14.1+cpu / Transformers 5.9.0 in the existing temporary CPU environment;
no dependency changes, model/data downloads or real CUDA execution.

Pre-existing local CPU reviewer/reference/comparison work was preserved. GRACE
HEAD remains ahead of the parent Gitlink; neither checkout/pin nor LLMC was
changed. No server execution, inference/GPU testing, commit, push, pull or
synchronization was performed. Real parallel throughput remains unverified.

[Current parallel plans and limits](../reproduction/GRACE/evaluation/docs/README_token_reduction_parallel.md),
[source-hashed local receipt](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/local_parallel_evaluation_cpu_validation_20261212.json).

### EXP-012 full static FastV export — server evidence received 13 December 2026

The supplied terminal excerpt records a successful re-export after a packet
size failure. The user ran step 2 with a proposed 128 MiB aggregate ceiling.
Bundle `reports/run_audits/postquant_static_004_20261213T050159_935831Z`
occupies 58 MiB on disk. Server verify reported 190 payloads. The excerpt
shows 24 completed cells and verification of raw hashes on the export machine.
This matches the planned cell count for seven image and five sampled video
suites, each with packed QAT W8 control and static FastV. The excerpt omits
the full protocol, overall status, total cells, metrics and most source hashes.
The exporter sets quality and deployment flags false by design. Rehashing
original weights/data and independent rescoring were outside this handoff.

Full bundle transfer and review remain pending. Local checks covered the
gzip Git attributes and bounded CPU review/comparison with 51 passing tests
and an additional 72,013,545-byte synthetic telemetry case. Both readers
accepted the latter with an explicit 128 MiB limit after the default review
rejected it. These are local tooling checks. No server execution, benchmark
measurements, commit, synchronization or Gitlink changes by the agent.

### EXP-012 returned static FastV 004 reviewed locally on 13 December 2026

Received GRACE `eb2482f` at Distillation `be8af7a`, LLMC `b765ab1`. Verified
190 payloads, 24/24 cells and 56,600 scored requests. Export receipts match
all 49 frozen sources at `9d9d6b9`. Current GRACE differs in the matrix runner
only among those sources. Both static correctness gates passed. Frozen
CE-only QAT W8A16, BF16 SDPA, seed 42, GPU 0 with A100-SXM4-40GB gate
evidence, score layer 1, r50, cap 256. The returned bundle supports paired
analysis of recorded scores and telemetry. Raw rescoring remains unavailable.

Across 26,995 image rows per arm, model time was 4,895.6 → 4,422.9 s,
with 39.8% fewer decoder rows. Every image score fell, by 1.89–6.20 pp.
Across the five sampled video suites (1,305 questions per arm), model
speedups were 1.25–1.99× and request speedups 1.17–1.53×. Maximum observed
allocated video memory fell from 17.85 to 11.41 GiB. Flag ScienceQA and
Video-MMMU comprehension/adaptation for cap hits. No deployment or quality
pass. See the [full review and provenance](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/static_004_review_20261213.md).

Used temporary copies of the saved CPU readers and plan with a 192 MiB
decompressed limit. The six-cell follow-up plan and Bash syntax were checked
locally. Proposed method-specific gates and image smoke await budget approval.
No new inference, server access, stash application or synchronization.

#### Dec 13 diary — immediate next steps

- [ ] **Next session · Image validation.** After budget approval, use the
  [combined GPU commands](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/static_004_review_20261213.md#proposed-server-packet).
  Run the dynamic-inclusive W8 gate and bind the DART and SparseVLM gate to
  that report. If both pass, compare the cached baseline, static FastV,
  dynamic FastV, DART, fixed SparseVLM and adaptive SparseVLM on the same
  three MMStar rows. Review the returned audit before expanding.
- [ ] **Next implementation · Video adapters.** After image review, design
  streamed prefill for DART's global pivots and quotas, then SparseVLM's
  fixed ranking and successive rank-adaptive pruning with recycling.
- [ ] **Before benchmarking video · Correctness gates.** Check each adapter
  against independent small examples, then propose bounded GPU checks for
  full-retention parity, selection or recycling, temporal alignment, M-RoPE,
  DeepStack and cached decode. Preserve the static video gate as its own
  evidence. See the [implementation handoff](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md#next-implementation-work-for-video).

### EXP-017 · Returned six-arm image smoke and resumable full-image preparation · 13 December 2026

Verified 51 payloads at parent `3ae7610`, GRACE `cc3f5d0` and LLMC `b765ab1`.
The user-operated A100 run records GRACE `ce0fe7e`, packed BF16 W8A16,
SDPA and seed 42. All 18 requests completed on three matched MMStar inputs.
Both correctness reports passed, with dynamic re-entry and adaptive recycling
observed. Every arm scored 1/3. The [review and launch guide](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/image_smoke_review_20261213.md)
records full provenance, timing, memory, source checks and limitations.

The user chose four new methods with matched static 004 controls. The full
queue has 28 cells and 107,980 requests. Local CPU tests passed for interruption,
four-to-two scheduling, partial-cell restoration, scoring and export. Server
preflight, real multi-GPU interruption and full benchmark execution remain pending.

### 2026-12-13 · GRACE A1 joint adapter preparation, local CPU only

[Joint protocol and manual sequence](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/joint_run_20261213.md).
Implemented four video reducers against the frozen Static 004 sampling and
image policy. Checked whole-clip selection, independent replay, ragged causal
chunks, KV lengths, recycling and interrupted queue recovery. The local plan
verifies 48 new cells with 113,200 scored requests and historical controls.
Packed video correctness, long-context cost and benchmark results remain pending.

### 2026-12-13 · GRACE A1 joint 001 vision gate failure

User-supplied step 2 log, GPU index 0, packed W8/BF16 SDPA protocol, seed 42.
Local review at parent `686dc7f`, GRACE `64ca7f6`, LLMC `b765ab1`. The first
TempCompass fixture failed the streamed versus full-clip embedding comparison
before any reducer, with 898,064 of 2,527,232 elements outside 0.01 relative
and absolute tolerance and maximum absolute difference 2.84375. No benchmark
score, latency or memory result was obtained. The [joint 002 gate](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/joint_run_20261213.md#vision-checks-for-the-second-attempt)
checks native execution at each shape and FP32 cross-shape agreement. Original
BF16 cross-shape metrics remain available for review. A tiny CPU model did
not reproduce the server drift. The next user-operated gate must establish
where it first occurs and whether it is independent of stream assembly.

### 2026-12-13 · GRACE A1 joint 002 bounded video gate review

The user-run GPU 0 terminal reported a pass after dynamic FastV, DART and
both SparseVLM checks. Local review at parent `c6f1f11`, GRACE `9f3650a`,
LLMC `b765ab1`. The supplied `vision_20261213T115911_302161Z.json` passed
the repository validator and matched the W8 gate precision settings. The
first TempCompass clip has seven groups, 1,134 visual and 100 text tokens.
The pooled output and all three DeepStack levels matched native BF16 exactly
at each matching shape. The FP32 comparison passed with maximum absolute
difference 0.002829. Patch embeddings matched. The first observed native
BF16 difference was at block 0, with maximum absolute difference 0.0625.
Disabling reduced-precision GEMM reductions preserved all four cross-shape
mismatch counts and maxima, including the original 898,064 embedding
mismatches and maximum 2.84375. The specific operation remains unresolved.

The [joint queue](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/joint_run_20261213.md#manual-server-sequence)
and Static 004 share one-group streamed vision. This supports starting that
comparison within the approved budget. Whole-clip BF16 equivalence, long-clip
resource use and benchmark performance remain unverified. The full gate report
was not supplied locally. The server runner validates it before dispatch.

### 2026-12-14 · Joint 002 notification monitor, local only

Added a [read-only evaluation monitor](../scripts/README_watch_postquant.md)
at parent `c6f1f11`, GRACE `9f3650a`, LLMC `b765ab1`. The pinned controller,
model, scoring and benchmark protocol are unchanged. Ten local CPU tests
passed for controller discovery, resume suppression, simulated 48-cell
verification, corrupt artifacts, filtered error logs, deduplication and
mocked ntfy delivery. A detached tmux preview with a copied watcher blocked
a duplicate instance. No GPU, remote execution or live notification was used.

Moved the watcher, its tests and runbook to the parent `scripts/` directory
at the user's request. Both submodule pins remain unchanged. All 26 parent
script tests passed, including a new check for launching the monitor outside
the project working directory. No active evaluation was interrupted.

### 2026-12-15 · Joint 002 SparseVLM failure and local 003 recovery checks

At parent `08d4c56`, GRACE `9f3650a` plus local changes and LLMC `b765ab1`,
the supplied traceback reaches the explicit 256 MiB priority guard. The
failed suite, index, actual matrix shape and completion counts are unknown.
[Recovery guide and evidence](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/joint_recovery_003.md).
All 22 focused tests passed, including synthetic cross-protocol interruption,
combined export, exact priority parity and rank at 268,531,200 bytes. In a
broader 113-test run, 110 passed, the pinned Video-MMMU parser test skipped,
and two TempCompass tests required the absent lmms-eval v0.7.1 checkout.
No server actions, actual checkpoint migration or benchmark claims.

### 2026-12-16 · Joint 003 interim evidence collection

The user reports ongoing GPU evaluation with adaptive SparseVLM on
Video-MMMU perception still pending. Local parent `38dfb0c`, GRACE
`e296d29`, LLMC `b765ab1` with local planning and diagnostic additions.
[Standalone snapshot](../reproduction/GRACE/evaluation/audits/snapshot_joint_progress.py)
keeps the 002/003 protocols separate and links the verified 004 controls.
All 190 Static 004 files verified and the 24 summary rows cover 56,600
requests. Nineteen local CPU tests passed for health, queue and snapshot
handling, including held locks, torn tails, later appends and corruption.
No joint score, GPU timing, transfer or new run was observed here.
The diagnostic cannot replace the final joint audit.

### 2026-12-17 · Completed A1 results review

[GRACE analysis and evidence checks](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/a1_results_20261217.md)
and [72-cell table](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/a1_results_20261217.csv).
Local parent `b3474d9`, GRACE `581a7f3`, LLMC `b765ab1`. Reverified 190 Static 004
and 674 Joint 003 payloads. Checked all 56,600 control and 113,200 follow-up
records for the frozen packed QAT W8A16 comparison. Reproduced the video
sensitivity analysis, including the two oversized questions. No direction
reversed on exclusion. Reduced arms lost 33 of 35 image score comparisons.
Adaptive SparseVLM gained 10 net correct answers on sampled Video-MMMU
perception and lost 13 on TempCompass. Its observed request speedups were
1.630× and 0.289× respectively. Results depend on sampling, output length
and cross-run conditions. Local CPU review only. No independent rescoring
of private outputs or rehashing of original assets.

### 2026-12-17 · Historical W4 and A1 runtime review

[Analysis](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/w4_w8_runtime_review_20261217.md)
and [manual evidence transfer](../reproduction/GRACE/evaluation/docs/README_w4_audit_handoff.md).
Checked the existing 120-cell W4 summary and 10-cell timing inventory, with
all 37 historical source entries accounted for at GRACE `4a77caf` including
the archived pre-relocation files. Four shared image populations had identical
unpruned prefill row totals. Model time averaged 538.5 ms for W4 and 177.2 ms
for W8. Identical layer counts for W8 static FastV and fixed SparseVLM still
gave 155.6 and 238.2 ms. CPU singleton gather checks preserved features and
positions. All 72 focused CPU tests passed at GRACE base `581a7f3` with the
local collector changes. No new GPU measurements or server transfer.

### 2026-12-17 · Returned W4 traces and W8 follow-up integration

[Measurements and implementation](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/retention_runtime_20261217.md)
and [10% procedure](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/retention_followup.md).
Parent `0246d71` with pending edits, GRACE `6071cb3` plus local changes,
LLMC `b765ab1`. Verified 833 payloads from the user-operated W4 export.
All 120 scored and ten separate timing totals matched. W4 r10 uniform and
merge averaged 0.53 and 1.14 ms reduction time on the four shared suites.
Implemented bulk image gathering, cached key reuse, fixed rank omission
and nearest-distance selection. The original smoke sources remain pinned.
The 28-layer tiny BF16 CPU fixture matched all five original image paths at
r10 and r50 on logits, tokens and selection history. The isolated environment
needed cached requests and pandas packages. Updated the synthetic source and
policy fixtures after initial test failures. Final result was 99 passing
and one skipped for missing pinned Video-MMMU source. No GPU launch,
runtime improvement claim or new benchmark result.

### EXP-018 · Optimized image evaluation at 10% retention · 17 December 2026

[Results, audit limits and measurements](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/image_r010_results_20261217.md)
from the user-operated [image queue](../reproduction/GRACE/evaluation/runners/run_postquant_images.py)
at `--retention 0.10` without `--with-video`. Tested whether more aggressive
pruning with optimized prefill saves model time. Export checkout `82974c2`
was dirty. All 70 source receipts matched GRACE `cf25f3e` at parent `8ac9932`.
Seed 42, 576-slot cap, SDPA, four A100-SXM4-40GB devices, released BF16
and five packed W8A16 reducers, seven suites and 26,995 requests per arm.
Local checks passed for 422 payloads and all 161,970 traces. The exporter
checked the original gate binding before curation. Private predictions
were unavailable for rescoring. Six cutoffs occurred on ScienceQA.
Reduced W8 peaks were 2.81–2.84 GiB versus 4.17 GiB for BF16. DART was
fastest among reducers at 177.2 ms against 181.4 ms for historical W8.
Every reducer lost score against its 50% run. Timing spans different
sessions. Recommend a bounded video-only check before a full queue.

### 2026-12-17 · Dynamic FastV review and video-only scheduling

The user chose the [full matched video run](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_run.md)
without a separate pilot. At GRACE base `cf25f3e` plus local edits,
compared the upstream last-query rule against 32 uncached decisions at
10% and 50% on synthetic Qwen3-VL. Replaced repeated host prefix copies
with one append buffer. Five BF16 steps across a 512-token boundary
matched fresh prefix logits and indices exactly. All 51 focused CPU
tests passed. Of 47 additional tests, 44 passed, two needed the missing
lmms-eval checkout and one skipped for absent Video-MMMU source.
Verified the 7,830-request plan and tested detached command routing
with mock workers. No GPU work or new benchmark measurements.

### EXP-019 · Video pruning before pipeline optimization · 20 December 2026

[Supervisor report and suite measurements](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md)
from the user-operated [r010 video screen](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_run.md).
Measured whether nominal 10% visual retention reduces scored request time.
Released Qwen3-VL-2B BF16 SFT and four packed QAT W8A16 reducers used
850 matched questions each, seed 42, 2 fps, batch one, greedy SDPA,
512-position prefill chunks and a 256-token answer limit on A100 40 GB.
Python 3.11.18, Torch 2.5.1+cu121 and Transformers 5.9.0. The export recorded
a dirty GRACE checkout at `95f8614`. All 70 source receipts matched at export
and locally at `a0ec0ac` under parent `b1133cc`. Local integrity checks passed
for 214 interim, 190 Static 004 and 674 Joint 003 files. Matched historical
controls by question and prompt. No local raw prediction rescoring.

Pooled accuracy was 55.88% for BF16, 54.82% for unpruned W8 and 48.35–53.06%
for pruned W8. Peak allocated memory was 19.07, 17.80 and 5.61–6.42 GiB
respectively. Adaptive SparseVLM led on summed request time at 1.76× / 1.77×
versus BF16 / W8. Static FastV led after excluding the 50 comprehension
questions with 184 reused responses across methods. Cutoffs affect comprehension
and adaptation. Timing spans sessions. Review input preparation overlap next.
Dynamic FastV remains deferred. No new inference during local review.

**20 December · EXP-019 follow-up.** [Code review and paired outcomes](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_correctness_20261220.md)
at parent `37a369a`, GRACE `44c43b6`. Verified the three bundles and
reconstructed the adaptive layer and cache counts for r10 and r50. Adaptive
r10 had no imported answers and changed correctness on 137/850 questions
versus unpruned W8. All 55 focused CPU tests passed. A synthetic perturbation
showed that early visual features can influence logits after their positions
are dropped. Private predictions remain unavailable for rescoring. No GPU work.

### EXP-020 · CPU lookahead in GRACE video inference · 20 December 2026

[Trial settings, per-question measurements and limitations](../reproduction/GRACE/experiments/video_inference_optimization/video_trial_20261218.md).
The user-supplied summary from GRACE `a0ec0ac` reports status 0 after 29 min 4 s.
Seed 42, BF16 SDPA, one A100 under the trial contract, two paired repeats
on four fixed questions, natural EOS with a 256-token cap. Unscored throughput
rose 18.6% for released BF16 and 13.1% for packed static FastV W8A16 at 10%.
Peak allocated VRAM stayed at 19.06 and 5.99 GiB respectively. The last
question accounted for about 96% of each saving. Local summary checks passed.
Curated evidence review and same-suite validation remain open.

### EXP-021 · Parallel video inference diagnostics · 20–21 December 2026

The [operator-reported run and recovery procedure](../reproduction/GRACE/experiments/video_inference_optimization/recovery_20261221.md) cover five verified pairs from the 16-comparison schedule. The v1 controller corresponds to GRACE `809a6bd` locally. Server checkout and raw receipts await verification. The run used GPUs 2 and 4 under the A100-SXM4-40GB contract, 48 GiB RSS per worker and a 360-minute shared limit. The EXP-020 development fixtures, seed 42, BF16 SDPA and packed static FastV at 10% were retained. These comparisons were unscored.

User-supplied timing ranges showed device-resident prompt features at 1.047× for BF16 and 1.137–1.149× for FastV, with +1.88 and +0.94 GiB peak allocated VRAM. These are concurrent measurements. The controller rejected append-KV before pair 6 because it ignored positive device time when CPU time was zero. No pair 6–8 GPU results were reported. Original outputs remain on the asset machine. Local recovery testing used synthetic evidence.

**23 December 2026 · EXP-021 transfer verified.** The second run at GRACE `432152b` carried forward five pairs from `809a6bd` and completed append-KV and mask reuse on GPUs 2 and 4. The [returned manifest](../reproduction/GRACE/reports/video_inference_optimization/video_opt_tail_20261221T020531Z_20261221T024644_612921Z/manifest.json) records six completed pairs under the same unscored protocol. The local sync advanced Distillation to `23fa028` and GRACE to `6d4eb8b`, with LLMC unchanged at `b765ab1`. The parallel verifier checked all 13 payloads, including the separate EXP-020 lookahead comparison, and reported `incomplete 12 / 16 new comparisons`. This verifies the transferred evidence only. Raw outputs remain on the asset machine.

The operator's worker traces show two independent BF16 parity failures on TempCompass 0 in pair 7. The reported `prefill-1024` logit vector had 38,979 mismatches in 151,936 entries (maximum absolute difference 0.09375). The failing `vision-2` feature comparison block had 370,980 mismatches in 1,048,576 entries (maximum absolute difference 1.5625). Both failures preceded profiling and timed windows. Pair 8 did not run. Keep the 512-token prefill and single-group vision controls pending review.

**23 December 2026 · [Candidate review](../reproduction/GRACE/experiments/video_inference_optimization/review_20261223.md).** The local review checked 52 paired timing rounds across 13 comparisons and two methods. W8 static FastV throughput rose 13.75–14.87% with GPU-resident prompt features (+0.94 GiB peak allocated) and 9.67–9.77% with four Decord threads (unchanged peak). Both thread settings and features improved all eight request comparisons per method. Prioritize isolated confirmation and a same-device thread comparison. Lookahead needs within-suite testing because the final request supplied about 96% of savings. Append-KV helped mainly dense BF16. All timings are unscored. No GPU launch, benchmark change or promotion.

**23 December 2026 · [Video trial profiler correction](../reproduction/GRACE/experiments/video_inference_optimization/README.md#reading-operator-times-in-v3).** Local changes on Distillation `23fa028` and GRACE `6d4eb8b` with existing planning and review edits. LLMC remained clean at `b765ab1`. Reproduced same-name CPU and CUDA event collisions with synthetic PyTorch events. The v3 collector preserves the device rows, uses host calls when available and avoids adding device durations from both views. A live CPU-only test with 94 annotated concatenations recorded 94 calls and positive host time on Python 3.13.14 with Torch 2.5.1+cpu. Single- and two-GPU plans agreed on trial digest `7dc3805dab1b1ba532ec30785dbd0e404aa515c56df832763d4a2aaaef5615d2`. The historical review verified and reproduced the same 52-row CSV byte for byte. The previous GPU summaries cannot establish which rows were overwritten. Confirm the new rows on the next approved pilot. No GPU execution, scoring or inference settings changed.

### EXP-022 · Adaptive video validation · 23 December 2026

**Local implementation and CPU dry run.** Starting checkouts were Distillation `23fa028`, GRACE `9480a1c` and LLMC `b765ab1`. The parent still pinned GRACE `6d4eb8b`. Existing planning and review edits were preserved. The [experiment guide](../reproduction/GRACE/experiments/video_inference_optimization/adaptive_20261223.md) records the source-bound plan digest, fixtures, timing rules, compute estimate, safeguards and manual handoff.

The controller tests GPU-resident features, Decord threads and within-suite lookahead incrementally on released BF16 SFT and packed W8A16 static FastV at 10%. Each method needs at least 2% more fresh questions per GPU-hour in both rounds. The FastV finalist receives separate confirmation on unpruned W8, DART and adaptive SparseVLM. Keep batch one, BF16 activations, SDPA, seed 42, two fps, adaptive 576-token groups, 512-token prefill and the frozen output cap. No scoring or answer reuse.

The local plan passed. Ten new and 41 existing tests passed on Python 3.12.14, Torch 2.14.1+cpu and Transformers 5.9.0. Synthetic runs exercised all branches, interruption, tampering, process cleanup and bundle replay. The tiny model used real CPU generation with simulated GPU and packed counters. No GPU time used locally. Server runtime, memory, arithmetic, live profiler, private inputs and recommendations remain unverified. No changes promoted.

**24 December 2026 · [EXP-022 returned evidence and decision](../reproduction/GRACE/experiments/video_inference_optimization/review_20261224.md).** The user-run validation on one A100-SXM4-40GB at Distillation `60ca84f`, GRACE `ea215c1` and LLMC `b765ab1` completed in 9,407.98 seconds (2.61 GPU-hours). Local verification at `851f79e` / `478944b` / `b765ab1` passed all 13 stages. All 58 paired fixed checks recorded zero maximum feature and logit differences. All 316 timed records ended after two tokens. Peak sampled device usage was 24.15 GiB and peak host RSS 18.31 GiB. The TempCompass 21 profiler matched 659 packed calls and preserved positive CPU scope durations.

B+C2+D improved pooled unscored throughput against each method’s own A by 21.57% for BF16, 15.25% for unpruned W8, 49.89% for FastV, 38.44% for DART and 39.07% for adaptive SparseVLM. Close the pipeline study and recommend this configuration for matched speed-first W8 profiling. Unpruned W8 prefill accounted for 59.85 seconds of the 65.03-second elapsed gap versus BF16 per ten requests. Scoring, answer import and r5 remain separate. Local verification covers transferred evidence only.

**24 December 2026 · [Forward video settings and W8 initialization](../reproduction/GRACE/experiments/packed_w8_speed/README.md).** At Distillation `851f79e`, GRACE `478944b` and LLMC `b765ab1` with local documentation edits, the CPU initializer verified the 13-stage EXP-022 transfer and wrote a private initialization receipt for matched, unpruned BF16 and packed W8. B+C2+D is the shared default for new GRACE video work. Six Python 3.14.6 CPU tests passed using the real queue scheduler and simulated model and media operations. Verified a one-run A override. The scored pipeline and historical protocols were left intact. No new GPU results.

**24 December 2026 · [Native W8A16 pilot preparation](../reproduction/GRACE/experiments/packed_w8_speed/pilot_20261224.md).** Local work at Distillation `1c0aedb`, GRACE `092316f`, LLMC `b765ab1` with uncommitted changes. Recounted 656 full prefill chunks and 10 tails from the selected EXP-022 windows. The four long inputs showed 89.94–90.97 ms additional prefill per chunk for packed W8, a diagnostic pattern that motivates profiling. The new source-bound controller preserves the full-retention B+C2+D settings. The [local validation record](../reproduction/GRACE/experiments/packed_w8_speed/pilot_20261224.md#local-validation-and-w8a8-decision) covers 16 CPU tests, 48 offline SM80 compilations, the interpreter limitation and a 12-layout software-dot check. The proposed 180-minute A100 pilot is pending review and synchronization. No GPU or benchmark run, A8 training, r5 evaluation or change to the selected backend.

### EXP-023 · Native packed W8A16 prefill · 24 December 2026

[Review with all stage links](../reproduction/GRACE/experiments/packed_w8_speed/review_20261224.md) · [Returned manifest](../reproduction/GRACE/reports/packed_w8_speed/native_w8_20261224T084906Z_20261224T093106_139567Z/manifest.json) · [Protocol](../reproduction/GRACE/experiments/packed_w8_speed/pilot_20261224.md)

Tested whether reusing group scales and tuning Triton tiles for full 512-row projections would let the existing CE-only LoRA-QAT W8A16 export beat released BF16 SFT. The user-run job used clean Distillation `2e91ce5`, GRACE `3d384cb`, LLMC `b765ab1` on one A100-SXM4-40GB, Torch 2.5.1+cu121 and Triton 3.1.0. Seed 42, batch one, B+C2+D, 2 fps, 576 visual tokens per group maximum, one vision group, BF16 SDPA, full retention, natural EOS capped at 256 and two fixed-32 probes. Verified all 16 stages and 93 bound source hashes locally. The job took 2,518.86 s or 0.70 GPU-hours. Peak sampled device use reached 24.28 GiB and host RSS 17.72 GiB.

Two reversed orders on ten natural requests averaged 192.81 s BF16, 253.31 s original W8 and 200.78 s optimized W8. Original to optimized prefill fell from 178.82 to 126.46 s. The optimized arm saved 1.27 GiB peak allocation versus BF16 and improved throughput 26.16% versus original W8, but throughput was 3.97% below BF16. The declared outcome was `packed_improvement`. The two W8 implementations matched all 24 paired output/cache digests. No scored quality, deployment, concurrency or A8 claim. Review end-to-end A8 feasibility before considering retraining.

### EXP-024 · Group-128 W8A8 feasibility and W8A16 tails · 24 December 2026

**Local implementation and CPU checks only.** [Protocol, manual launch and validation](../reproduction/GRACE/experiments/packed_w8_speed/exp024/pilot_20261224.md). Local bases Distillation `70b2010`, GRACE `a0086a1`, LLMC `b765ab1`. Parent and GRACE have uncommitted work. The new GRACE launcher verifies EXP-023, keeps B+C2+D and full retention, and tests the ten natural requests and separate fixed-32 probes against fresh released BF16 and optimized W8A16. The integer arm is conditional on lower weighted projection cost including per-token quantization, group rescaling and BF16 output. Planned budget is one user-operated A100 40GB for up to 90 supervised minutes.

27 CPU tests passed with simulated fixtures on Python 3.12 and Torch 2.14.1+cpu. Local Triton 3.7.1 compiled two activation, four masked BF16 and sixteen signed integer SM80 variants offline. Interpreter checks covered two input widths, four integer layouts and 20 masked cases with software BF16 dot. No server execution, GPU timing, peak memory, scored quality, retraining or r5 result. The server's Triton 3.1.0 path remains unverified.

**24 December 2026 · Returned A100 pilot.** [Summary](../reproduction/GRACE/reports/packed_w8_speed/exp024_20261224T142121Z_20261224T150313_388233Z/summary.md) · [Projection screen](../reproduction/GRACE/reports/packed_w8_speed/exp024_20261224T142121Z_20261224T150313_388233Z/stage-02.json) · [Manifest](../reproduction/GRACE/reports/packed_w8_speed/exp024_20261224T142121Z_20261224T150313_388233Z/manifest.json). Locally verified all 11 stages and 100 source bindings. Clean run commits were Distillation `c313a83`, GRACE `c5df8b9`, LLMC `b765ab1`. One A100-SXM4-40GB, Torch 2.5.1+cu121, Triton 3.1.0, seed 42, batch one, B+C2+D, full retention, 2 fps, 576 visual tokens per group maximum, one vision group, BF16 SDPA, 512-token chunks, 256-token reserve. Exit 0 after 2,508.28 s (0.697 GPU-hours). Sampled GPU peak 23.83 GiB, host peak 17.18 GiB.

Group-128 integer projections including activation conversion took 22.898 ms per full chunk versus 17.051 ms for optimized W8A16 in the weighted synthetic screen. All four shapes were slower. The controller skipped A8 video inference. Across two orders on the same ten natural requests, mean elapsed times were 191.35 s released BF16, 199.15 s optimized W8A16 and 198.99 s masked-tail W8A16. Tail throughput rose only 0.08% versus optimized W8A16. The candidate saved 1.2715 GiB but missed the BF16 +2% target by 11.49 and 11.29 s. Both W8A16 arms matched all 20 natural digests. Adding precision hooks to isolated BF16 vision on 172 increased median time by 0.935 s. Its contribution to the natural windows remains unresolved. No scoring, backend promotion, training or r5 result.

### EXP-023B and EXP-024B · GRACE W4 deployment check · 25 December 2026

**Local preparation and CPU validation only.** [Protocol, source comparison and manual handoff](../reproduction/GRACE/experiments/awq_speed/README.md). The local INT4 loader already uses the authors’ AWQ packer. Our W8A16 uses signed INT8 with FP32 group scales. The upstream INT4 layer cannot consume that W8 representation directly.

EXP-023B checks the packed buffers and projection arithmetic and measures decode, partial and full projection shapes. EXP-024B compares fresh released BF16, local CE-only W4A16 on Triton and the authors’ W4G128-AWQ on fused CUDA. An extra timing of the same released W4 on Triton isolates the backend. One bounded manual A100 pilot uses B+C2+D, full retention, seven requests per window, natural and fixed 32-token generations and two reversed orders. A separate Triton-only mode leaves the fused decision open.

Both plan previews and 15 CPU tests passed. A synthetic layer produced identical packed tensors through the official converter, local conversion and cache reload. The CPU Triton interpreter matched the reference on synthetic inputs at 1, 67 and 512 rows. No A100 timing, real-checkpoint validation, accuracy or training result exists for these follow-ups. Proceed to EXP-025 on a consistently slower fused release. Review matched-weight deployment timings on parity or better. Hold the decision for inconclusive evidence.

**25 December, asset check follow-up.** The user reported missing `.gitattributes` and `README.md` at revision `2a4cde13a84962f0fe17861057a86746652524e0`, then `HF LFS digest mismatch`. The original staging filter omitted both files. The original worker compared the file SHA-256 with the final resolved filename, which can be a Xet hash. The local revision stages the full snapshot and checks the first symlink target against the file SHA-256. Both plan previews and all 16 CPU tests passed, including synthetic shared storage and altered bytes. The server cache layout and file integrity remain unconfirmed. No GPU timing was reported.

**25 December, server cache verification.** The user ran `hf cache verify` with huggingface_hub 1.33.0 on the pinned AWQ revision. All 10 file checksums matched. The exact symlink layout and the outcome of the updated offline check remain unconfirmed.

**25 December, launch follow-up.** The user reported a successful offline check. The subsequent launch stopped at `Inspect plan digest before dispatch` before attempt creation or GPU work. The local fused preview at GRACE `16d7bad` reproduced the documented digest `391a5c21d9f5cdc1f90b0af041e1c0b8bfc3e2504026c7ebe9ce22689153e573`. The server backend and supplied digest were shell variables whose values were absent from the traceback.

**25 December, completed fused pilot.** The user’s console log ends with `Verified 8 stages continue_EXP025` and names the GRACE bundle `reports/awq_speed/awq_w4_20261225T044503Z_20261225T051651_099650Z`. Under the [decision rule](../reproduction/GRACE/experiments/awq_speed/study.py), the released fused W4 was slower than BF16 in both orders for natural and fixed-32 generation, with matched natural output lengths and repeatable traces within each arm. The loader applied 588 packed tensors to 196 modules after the skeleton warnings. The 65,603-position VideoMME input triggered a 16,384-token warning but completed. The server verified the export. Local review of the recorded plan, throughput ratios, memory and projection timings awaits the bundle. Stage elapsed times include setup. This pilot did not score accuracy or launch EXP-025.

**25 December, local review of the returned pilot.** [Analysis and replay](../reproduction/GRACE/experiments/awq_speed/review_20261225.md) · [A100 measurements](../reproduction/GRACE/reports/awq_speed/awq_w4_20261225T044503Z_20261225T051651_099650Z/summary.md). Verified eight stages and 101 source bindings at the documented fused digest. Clean run commits were Distillation `9d0e9b5`, GRACE `16d7bad`, LLMC `b765ab1`. Exit 0 after 0.529 GPU-hours. Mean seconds per seven natural requests were 30.08 for BF16, 92.71 for our W4 on Triton, 92.82 for released W4 on Triton and 33.91 for released W4 on CUDA. Fused W4 saved 1.943 GiB but trailed BF16 throughput by 11.29% natural and 12.64% fixed. Natural prefill cost 4.02 s more than BF16. Release backends matched all natural traces and differed on fixed-32 TempCompass 13 in both orders. Continue to EXP-025 design review. EXP-026 depends on a fast deployment with a measured PTQ quality deficit.

### EXP-025 · Native W8A8 PTQ and required EXP-025V follow-up · 25 December 2026

**Local implementation and design only.** Starting HEADs Distillation `456d605aaf0375296b27462a32d8ac8161b8b986`, GRACE `9adef83617b7d1a9ba9880e2ccd2882a34c2aee7`, LightCompress `b765ab119b8001699ab9cb78c6914ea139488833`. Both Gitlinks match. Parent and GRACE had existing edits. The implementation and plans are uncommitted. [EXP-025 packet](../reproduction/GRACE/evaluation/docs/README_exp025_native_ptq.md) · [EXP-025V design](../reproduction/LLMC/experiments/exp025v/README.md) · [Matched comparison](../plans/exp025_comparison_20261225.md).

EXP-024 replay verified all 11 stages and retained the negative screen decision. A8 starts from released BF16 SFT with per-channel weights, per-token activation quantization, full-width signed integer accumulation and invocation-local sharing. Preserve BF16 SDPA/vision/KV, 196 decoder projections, B+C2+D, full retention, seed 42, batch one, the ten EXP-024 cases and separate fixed probes. A8 plan digest `190c29189a180aac93b0146f945ade24dcf1a6c43302d0ebb6950aedcebe7b83`. B8 has a separate calibration-statistics interface. No real calibration or approved calibration population. W4A4 packing/reference only. Native four-bit execution remains unresolved.

Local validation used Python 3.12 with CPU Torch 2.14.1 and cached Triton 3.7.1. The default interpreter lacked Torch for the initial regression attempt. The existing CPU environment passed all 46 tests. Two activation kernels and 32 signed INT8 shape/tile/bias variants compiled offline for SM80 with PTX and disassembly checks on the dots. The CPU interpreter passed 48 masked dot cases and both activation widths. These checks do not establish correctness on server Triton 3.1.0. No new measured A100 latency, memory, quality or training evidence. One manual A100, at most 90 minutes for the proposed A8 pilot, subject to separate approval.

EXP-025V is a required follow-up even on an early A8 stop. Its offline design preview binds local sources and recomputes LLMC+ Figure 3 ratios from published values. Figure 3 and Table 10 use different LLaVA models. Require matched Qwen evidence before attributing a speed or quality difference to a backend or proposing Native QAT. No dependency installation, scoring, server execution or training. AI-assisted implementation and design await owner review.

### EXP-025V · Local implementation through V2-C · 26 December 2026

Starting HEADs were Distillation `f81c3e7`, GRACE `e69ee2a` and LLMC `28176c1` with matching Gitlinks. The operator reported EXP-025 running at the start. During local development Distillation advanced independently to `aa2ec8e` and GRACE to `462bb89` (returned bundle). Both Gitlinks still match. GRACE native PTQ source is unchanged and the returned results have not been assessed here. [Manual protocol](../reproduction/LLMC/experiments/exp025v/MANUAL.md) · [Synthetic CUTLASS and Triton comparison](../integration/exp025v/operator_comparison.py).

Implemented the environment inventory, signed-kernel probe, LLaVA HF adapters, LightCompress decoder export, prefill ladder, 7B and 13B quality matrices and receipt checks locally. Synthetic CPU tests exercise selected pinned LLMC code and offline invariants. No deployment or benchmark result follows. Figure 3 remains adapted and partial on A100. Table 10 scorer and calibration parity are open. V3 awaits discussion. No server action, installation, model acquisition, calibration, scoring or training was performed.

**26 December, operator workflow.** Added [three grouped commands and manual inspections](../reproduction/LLMC/experiments/exp025v/MANUAL.md#three-gpu-commands) on Distillation `b6856c1`, GRACE `462bb89` and LLMC `f75f925`. A synthetic rehearsal covered V0, V1 and all 134 V2 worker receipts for both modes and sizes, including prefix verification and resume. A receipt ordering issue found in the rehearsal was corrected. No GPU measurements or scientific decisions.

### EXP-025-A8 · Returned video pilot and implications for V3 · 26 December 2026

Local replay verified [all nine stages](../reproduction/GRACE/reports/native_ptq/exp025_a8_20261226T031916Z_20261226T035404_737917Z/summary.md), the A8 plan digest above and 112 source hashes. The [manifest](../reproduction/GRACE/reports/native_ptq/exp025_a8_20261226T031916Z_20261226T035404_737917Z/manifest.json) records clean run commits Distillation `f81c3e7`, GRACE `e69ee2a` and LLMC `28176c1`. The user-run A100-SXM4-40GB pilot used Torch 2.5.1+cu121, Transformers 5.9.0 and Triton 3.1.0. Exit 0 after 0.571 supervised hours. EXP-024 also reverified locally. Private model and video files were unavailable for independent rehashing.

Both A8 two-step checks passed. Shared conversion took 15.400 ms versus 19.159 ms independent per estimated full chunk. On ten matched-length natural requests per order, A8 reached 0.98487×/0.99202× BF16 and 1.01895×/1.02535× optimized W8A16 throughput. Peak allocation on 172 fell 1.3104 GiB versus BF16. The decision remains `reject`. The [V3 discussion draft](../plans/exp025v3_20261226.md) records trace differences and proposes identical A8 exports on Triton and CUTLASS before a separate calibrated comparison. Accuracy and EXP-026 remain open. No V3 implementation or new GPU work.

### EXP-025V3 · Two-phase Qwen implementation · 26 December 2026

Starting checkouts were Distillation `eec0b5c`, GRACE `462bb89` and LLMC `0bb855f`. Both Gitlinks matched. The parent was two commits ahead of origin. The [manual](../integration/exp025v/MANUAL.md) and [launcher](../integration/exp025v/v3.py) keep the GRACE graph, sidecar gate, thresholds, ten cases, fixed probes, A8 pack and Triton tiles. A–C checks the V0 receipts, requalifies the chosen binary on real Qwen inputs and times four arms in both orders. D–E requires a separate review with the first manifest hash and a disjoint 64-image / 64-video calibration ledger. It compares matched B8 and the adapted LightCompress SmoothQuant export. Optional fresh scoring starts with five questions per eligible arm and BF16. A second confirmation inside that command gates all 850 development questions. No automatic training.

Local Python 3.12, Torch 2.14.1+cpu. [18 V3 CPU checks](../integration/exp025v/test_v3.py) passed including replay of the original rejection, a synthetic four-arm comparison, the actual LightCompress scale/pack methods with optional imports stubbed, signed −128 preservation, a simulated 850-question paired bootstrap, permissions, order, drift and tamper checks. The existing 46 GRACE and 37 LLMC checks passed. Manual shell syntax and relative links checked. Neither child was edited. No candidate operator loaded, server execution, calibration, real scoring, synchronization or training. The vLLM extension ABI, CUDA dispatch, complete toolkit environment and actual quality remain unverified.

### EXP-025V · First V0-B bias check · 27 December 2026

The [operator-reported A100 failure and recovery procedure](../reproduction/LLMC/experiments/exp025v/MANUAL.md#v0-b-bias-check-on-27-december) supersede the earlier Decord preflight block. No completed timing rows, model, dataset, scoring or launch proof. Local checkouts started clean at Distillation `fada542`, GRACE `462bb89` and LLMC `dd866b6`, with matching Gitlinks.

Local Python 3.12.13 and Torch 2.14.1+cpu passed 39 LLMC and 18 V3 tests. In a synthetic CPU check at M/K/N 512/2048/1024 with seed 42 reset per dtype and probe-style operands, the revised oracle matched libc `fmaf` rounded to output dtype on 524,288 values per dtype. Separate FP32 multiplication and addition differed from that reference on 18 FP16 and 5 BF16 values. CPU random inputs differ from CUDA. This supports a rounding hypothesis without establishing the server discrepancy. No GPU rerun or synchronization performed.

### EXP-025V · Second V0-B attempt · 27 December 2026

[Launch trace review and replay](../reproduction/LLMC/experiments/exp025v/MANUAL.md#v0-b-launch-name-check-on-27-december). Local parent `0b01484` had pending log and plan updates. GRACE `462bb89` and LLMC `42461a3` were clean with matching Gitlinks. Both failed child receipts verified. The operator confirmed exact first-case bias output and a unique PyTorch-demangled match on the private launch. The second group remains partial, 0/2 workers. No complete timing row or V0-C result was established.

The local matcher retains full symbol identity and rejects ambiguity. Python 3.12.13 and Torch 2.14.1+cpu passed 41 LLMC and 18 V3 tests. No private trace was transferred, no server commands were run by the agent and no GPU rerun was performed locally.

### EXP-025 · Publish completed phases only · 27 December 2026

Parent `0b01484` had pending log and plan updates. GRACE `462bb89` matched its pin. LLMC `5007b16` contained the committed launch-name fix one commit beyond parent pin `42461a3`. During local work the parent independently advanced to `fc19c24`, updating only the LLMC pin to `5007b16`. Both child HEADs now match the pins. The [LLMC handoff](../reproduction/LLMC/experiments/exp025v/MANUAL.md#handoff) keeps worker receipts and resume state private until the whole requested phase verifies. It publishes one self-contained group. [GRACE](../reproduction/GRACE/evaluation/docs/README_exp025_native_ptq.md#evidence) and [V3](../integration/exp025v/MANUAL.md) also verify in ignored storage before publication. A valid negative result remains a final decision.

Python 3.12.13, Torch 2.14.1+cpu. All 42 LLMC, 19 native GRACE and 19 V3 tests passed. Checked interruption, failed validation, resume, all 134 synthetic V2 workers, synthetic V0 report admission to V3 with live source hashes and replay of the pinned nine-stage A8 rejection. Verified syntax of 39 Bash blocks. The original A8 manifest alone selects the archived launcher and exporter hashes. Current computation sources and all other plan fields still have to match. No new GPU evidence or scoring. The agent performed no synchronization.

### EXP-025V0 · Returned signed INT8 probe and operator comparison · 27 December 2026

[Joint timing analysis and replay](../integration/exp025v/review_v0_20261227.md) · [Completed group](../reproduction/LLMC/reports/exp025v/group_v0_20261227T145119_751817Z/complete.json). Local Distillation `e5e0a1f` had pending journal, plan and V3 edits. Clean children GRACE `86aa7a2` and LLMC `61c9cca` matched both pins. The comparison recorded clean Distillation `f2e9924`, GRACE `86aa7a2` and LLMC `10ea058`. Both workers exited 0 on the same A100-SXM4-40GB in 226.92 worker seconds total. The LLMC inspector and V3 source check accepted the group. Historical EXP-025-A8 replay retained its nine-stage rejection.

V0-B recorded 114 exact FP16/BF16 cases. V0-C covered 192 synthetic timing rows. At 512 rows the median shared seven-projection times in forward/reverse order were 0.5242/0.5345 ms on Triton, 0.5982/0.5904 ms on CUTLASS with identical A8 conversion and 0.4536/0.4570 ms on CUTLASS with vLLM conversion. Changing the converter changes rounding and zero-row scales. No Qwen video, LightCompress export or quality result follows. Recommend reviewing the V3 runtime next. No server execution by the agent, synchronization or new GPU work.

### EXP-025V3 · Local launch review · 27 December 2026

At Distillation `e5e0a1f` with pending parent edits and clean pinned GRACE `86aa7a2` and LLMC `61c9cca`, the live EXP-025 plan differed from the archived A8 plan only in the hashes of the launcher and evidence publisher. V3 previously required exact equality inside the worker. Planning and worker admission now pin the two reviewed live hashes while retaining strict replay of the original receipt. The [vLLM 0.6.6 registrations](https://github.com/vllm-project/vllm/blob/v0.6.6/csrc/torch_bindings.cpp) take six scaled MM arguments and four conversion arguments. The old registration check expected seven for MM. Corrected the checks and the coverage statement on early screen stops.

Python 3.12.13 and Torch 2.14.1+cpu passed 21 tests including actual V0 admission, live plan comparison, rejection of changed source and thresholds, parsed operator schemas and synthetic timing replay. The [manual](../integration/exp025v/MANUAL.md) passed syntax checks for 12 Bash blocks. Offline ABC planning used a file hash fixture only. The local CPU interpreter lacks Transformers and the CUDA extension. Actual worker imports, operator loading, SM80 execution, model and data checks and throughput remain unverified. No new installation, synchronization, GPU work or scoring.

### EXP-025V3-A · Operator-reported inspection failure · 27 December 2026

The user reported wheel SHA-256 `67391737826703bb50f8a3e610b8518e063ee8062026be2b030b7812f5d0765d` and extracted extension SHA-256 `1c9251c3ee0f38078e2362e5cbd43a8e26f719373af8e380739ae32872601b39`. Inspection stopped at the runtime comparison before extension loading. The specific mismatch remains unknown. Added a [read-only comparison](../integration/exp025v/MANUAL.md#troubleshooting-the-exp-025-runtime-check) and checked mismatch reporting on local CPU at parent `0904458` with pinned children. No GPU measurement or experiment source change.

### EXP-025V3-A · Hub version difference · 28 December 2026

The operator reported only one difference in each interpreter, Hub 1.5.0 versus 1.33.0. The [GRACE smoke protocol](../reproduction/GRACE/reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq/protocol.json) and A8 agree on 1.33.0. Transformers 5.9.0 accepts both versions. The earlier dependency error still needs its traceback if it recurs. [Clone-only recovery instructions](../integration/exp025v/MANUAL.md#hub-mismatch-reported-on-28-december) passed shell syntax checks and four synthetic metadata checks locally. No server package change, extension load or GPU result verified.

### EXP-025V3-A–C · Matched Qwen video pilot reviewed on 28 December 2026

Local Distillation `b0d4242` received the [14-stage bundle](../integration/exp025v/reports/v3_abc_20261227T161140_111392Z/manifest.json). Replay reproduced `reject` at the reviewed digest. [Analysis, runtime identities and replay command](../integration/exp025v/review_abc_20261228.md). Clean run sources were Distillation `0904458`, GRACE `86aa7a2`, LLMC `61c9cca`. The single A100-SXM4-40GB run exited 0 after 0.824 h with Hub 1.33.0. Full retention, B+C2+D, seed 42, batch one, ten natural and two fixed probes per arm and order. All 24 matched RTN trace pairs agreed. No accuracy scoring.

Mean seconds per ten were 195.343 BF16, 201.514 optimized W8A16, 197.627 RTN Triton and 197.149 RTN CUTLASS. CUTLASS reached 0.99111× / 0.99057× BF16 and 1.02544× / 1.01885× W8A16. It led Triton in one order. Both RTN arms saved 1.3104 GiB on 172, with BF16 KV still consuming 13.88 GiB. Preserve the speed rejection. The native converter was screened only. No calibrated LightCompress result, larger-model run, concurrency experiment or training decision.

### EXP-025V · Supervisor question 1 · 28 December 2026

[Historical replay and projection diagnostic](../integration/exp025v/PROJECTION.md) at local parent `b0d4242` with uncommitted work, GRACE `86aa7a2` and LLMC `61c9cca`. Replayed all 14 A–C stages and retained `reject`. The saved first-layer 512-row group took 438.221 µs BF16, 427.523 / 425.768 µs pre-encoded and 652.040 / 651.858 µs including matched conversion. The 51.54 billion useful operations yield 37.70% / 19.32–19.40% of the respective dense peaks for BF16 / encoded. All four shapes share one signed symbol. No per-shape durations or measured bottleneck in that bundle.

Prepared fresh controls in both orders, direct and preallocated variants, a short trace and CPU replay outside the frozen V3 sources. Default Python lacked NumPy and Torch. After correcting a synthetic linear fixture, six diagnostic and 21 V3 tests passed with existing CPU Torch 2.14.0. No new GPU run, private data access, scoring or training. The deployment result stands. Review before a separate ten-minute maximum manual diagnostic.

### EXP-025V · Q1 parser failure · 28 December 2026

The operator's trace for `projection_20261228T041440_285009Z` at Q1 digest `f6163102…97b5b` shows signed dispatch and output checks passed. At `ff80d1b` the worker wrote timings and exported the private trace before `trace_rows` found multiple complete events with one label. The supervisor then reported worker failure. The trace categories, numerical results, elapsed time and memory remain unverified. No completed bundle.

[Local fix and CPU recovery](../integration/exp025v/PROJECTION.md#recover-the-28-december-trace-failure-on-cpu) select a unique CPU annotation. Same-name GPU annotations are a plausible cause pending examination of the actual trace. Eight Q1 and 21 V3 CPU tests passed, including simulated duplicate labels and read-only recovery. The original failure remains recorded. No new GPU execution.

### EXP-025V · Q1 partial recovery reviewed · 28 December 2026

The operator supplied rounded timing and trace tables from the same failed attempt after filtering for CPU annotations. [Per-shape measurements, matched controls, provenance and limitations](../integration/exp025v/review_projection_20261228.md). Local arithmetic checks covered 70 reported cells. The scaled kernel sum was 247.62 µs against 310.18 µs BF16 (1.253×). K/V lost time. The normal pre-encoded group reached 0.843× / 0.822×, direct fresh outputs 1.119× / 1.136×, direct preallocated 1.226× / 1.297× and conversion-inclusive 0.530× / 0.519×. The original V3 control was substantially slower than either new BF16 control. The baseline shift remains unexplained. This is partial evidence of sensitivity to the calling path. No verified Q1 bundle, GPU-hour estimate, new deployment pass or additional run.

### EXP-025V4 · Q3 local adapter and replay · 28 December 2026

[Design and handoff](../integration/exp025v/Q3.md) at parent `86d99cc` plus uncommitted Q3 files, GRACE `86aa7a2`, LLMC `61c9cca`. Replayed the 14-stage V3-A–C rejection. The new parent modules preserve the frozen V3 sources. Raw Qwen3-VL-2B-Instruct and 8B-Instruct will each receive fresh BF16 controls and independently calibrated LightCompress SmoothQuant W8A8 with native vLLM conversion and CUTLASS. Seed 42, batch one, 512-position chunks, identical 512 / 2,048 / 8,192 prompts and 32 forced steps. Report both orders and pooled ratios. No scoring.

Local CPU Torch 2.14.0, CUDA hidden. All 55 Q3, Q2, Q1 and V3 tests passed. A separate synthetic check used the V3 test import stubs for optional packages and actual LLMC fold, integer quantizer and packer on one full-width block per size. All codes and scales matched the independent CPU reference. Maximum absolute folded-product errors were 0.00013828 (2B shapes) and 0.00008392 (8B shapes). These values describe synthetic BF16 rounding only. No private inputs, GPU work, timing or model quality results. The raw 2B weight digest requires an independent asset-machine record. Review verified D, inputs, quotas, time ceilings and permissions before a manual launch.

### EXP-025V3-D/E · Q2 verified and closed · 29 December 2026

[Local review](../integration/exp025v/review_de_20261229.md) of the [18-stage bundle](../integration/exp025v/reports/v3_de_20261228T145943_138930Z/summary.md) returned at parent `9552c92`. Operator source `86d99cc`, GRACE `86aa7a2`, LLMC `61c9cca`. One A100-SXM4-40GB, 1.047 GPU-hours, exit 0. Released BF16 SFT 2B, B+C2+D, full retention, batch one, seed 42, 64 image and 64 video calibration examples, α = 0.5. All six short/long checks passed. Each order used 338,620 prompt positions and 20 natural output tokens per arm, with two additional fixed-32 probes. LightCompress W8A8 averaged 190.381 s per ten versus 192.832 s BF16 and 195.571 s optimized trained W8A16. It saved 1.31036 GiB allocated. BF16 throughput ratios 1.00778× / 1.01799× missed 1.02× in both orders. The shared vision and embedding phase fell by 3.378 s while prefill increased by 0.618 s. No qualifying deployment. E skipped by the rule. Accuracy unknown. No repeat, scoring or training recommended.

### EXP-025V4 · Post-Q2 handoff · 29 December 2026

[Q3 manual](../integration/exp025v/Q3.md) now pins the returned Q2 manifest and [Qwen 2B file SHA-256](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/89644892e4d85e24eaac8bacfd4f463576704203/model.safetensors). Both sizes retain the LightCompress recipe. Fold checks run on CPU alongside the reference weights. Default local Python 3.10 lacked `hashlib.file_digest`. Replayed successfully with the existing sc4001 interpreter and passed all 56 CPU tests. Proposed worker ceiling 60 minutes including 15 minutes of timing. Actual server assets, 8B fit, timing and quality remain unverified. No synchronization or GPU work performed.

### EXP-025V4 · Q3 verified and reviewed · 29 December 2026

[Supervisor brief](../plans/exp025v_supervisor_results_20261229.pdf) · [Analysis and provenance](../plans/exp025v_supervisor_results_20261229.md) · [Returned measurements](../integration/exp025v/reports/q3_20261229T094733_493221Z/summary.md). Local replay passed at parent `82faf11`, operator `aee960d`, GRACE `86aa7a2`, LLMC `61c9cca`. A100-SXM4-40GB, exit 0, 0.4289 GPU-hours. Independently calibrated raw Qwen3-VL-2B/8B-Instruct with LightCompress SmoothQuant α = 0.5, 64 images + 64 videos, seed 42. Fresh BF16 versus vLLM conversion and CUTLASS W8A8, batch one. At 512 positions the ratio of 8B to 2B prefill speedups was 1.4444 forward, 1.1438 reverse and 1.2673 pooled. Both sizes slowed at 512. The 2B BF16 baseline moved 28% across orders. Only 8B prefill at 8,192 positions beat BF16 (1.0642×). All decode comparisons lost. Secondary per-sample prefill plus 32 cached forwards lost in every cell and order. Peak allocation fell 1.31 / 6.46 GiB. No video throughput or quality result from Q3.

[Offline count check](../integration/exp025v/supervisor_analysis.py) reproduced the 28-layer counts for 850 historical questions per selector. With fixed prompt lengths and rater or pivot counts, adaptive r5 would reduce visual token-layers by 11.2–12.2% versus adaptive r10. No r5 measurements yet. Close the W8A8 speed study and review a frozen W8A16 r5 pilot against fresh controls before any scoring or training.

### EXP-025V4 · Q3 video companion implemented locally · 29 December 2026

[Protocol and manual commands](../integration/exp025v/Q3.md#end-to-end-video-comparison). Parent working tree based on `82faf11`, GRACE `86aa7a2`, LLMC `61c9cca`. The new video run would reuse the verified raw 2B and 8B Q3 packs, fresh BF16 controls, seed 42, batch one and B+C2+D. Time Q2-style instrumented video preparation through decoded answer in both orders. Report natural and fixed-32 separately. Exclude Video-MMMU 172 because estimated 8B BF16 storage alone is 37.95 GiB against 35.45 GiB allowed. Keep all other suite windows intact.

Local CPU replay verified the archived V3 and Q3 evidence. On the nine common natural cases Q2 SFT LightCompress achieved 1.01660× its BF16, and 0.98252× on the two fixed probes. Q1 has projection measurements only. All 65 CPU tests passed including timing boundaries, both cache depths, length mismatch handling, pack drift, Q2 window compatibility and receipt verification. The local live-plan check passed. No synchronization, server checks, calibration, GPU execution or scoring performed. The retained private assets, 8B fit and new raw-model video ratios remain unverified.

### EXP-025V4 · Q3 end-to-end video reviewed · 30 December 2026

[Verified summary](../integration/exp025v/reports/video_size_20261229T114830_164852Z/summary.md) · [Analysis](../plans/q3_video_review_20261230.md). Operator run 29 December at parent `d708b79`, returned at `a234696`, GRACE `86aa7a2`, LLMC `61c9cca`. Local CPU replay passed. The worker recorded exit 0, 1,780 s on one A100-SXM4-40GB. Raw Qwen3-VL-2B and 8B Instruct BF16 versus retained Q3 LightCompress W8A8, B+C2+D, batch one, seed 42, full retention, two reversed orders, nine natural questions and two fixed-32 probes per arm. Case 172 excluded by design. Throughput versus own BF16 was 0.98235× / 0.96138× at 2B and 1.00424× / 1.00510× at 8B for natural / fixed. The fixed ratio of speedups was 1.04548×. Natural lengths differed across sizes on TempCompass 4. Peak allocation fell 1.31 / 6.46 GiB. On 8B natural requests, prefill saved 3.009 s, vision and embeddings cost 1.903 s more and decode cost 0.444 s more, leaving 0.623 s mean wall savings with other costs. Quality unscored. Review 2B pruning against pruned BF16 before any training decision.

### EXP-029 · Local runner and CPU replay · 30 December 2026

[Revised design](../plans/exp029_matched_r5.md) · [Operator handoff](../integration/exp029/README.md). Parent working tree based on `a234696`, GRACE `86aa7a2`, LLMC `61c9cca`. The operator chose 850 EXP-019 questions once per candidate. Balance original visual counts within suites across 425 forward and 425 reverse questions. Order, device and sample change together. Each order pairs fresh BF16 SFT with Q2-D LightCompress W8A8 and optimized trained QAT W8A16 on the same physical devices. GPUs 2 and 4 swap candidates. All arms use adaptive SparseVLM r5 at blocks 2, 6 and 15 with B+C2+D, seed 42, batch one and greedy EOS up to 256 IDs. Separate fixed-32 probes. Accuracy unscored.

CPU preview checked the Q2-D evidence, EXP-023 winners and 26,388,977 original visual slots. Seventeen EXP-029 tests and 65 previous integration tests passed locally. The synthetic replay covered 3,416 requests in 384 windows, resume, corruption and paired reporting. A simulated KV fixture initially supplied half the required bytes per position and passed after correction to the existing 4,096-byte check. The cumulative ceiling is 12 hours per GPU, including repeated work. No server access, GPU measurements, private pack verification, quality results or synchronization.

### EXP-029 · Matched r5 video results reviewed · 30 December 2026

[Operator report](../integration/exp029/reports/exp029_r5_850_01/summary.md) · [Local analysis and provenance](../integration/exp029/review_20261230.md). Run at parent `003b796`, returned in `5565f67`, GRACE `86aa7a2`, LLMC `61c9cca`. Two A100-SXM4-40GB devices, four successful rounds in 7.258 supervised hours per GPU. Local replay verified 3,416 timed requests across 384 windows. The 850 natural questions per deployment used the protocol above. LightCompress W8A8 took 11,669.9 s against 11,677.8 s for paired BF16, optimized QAT W8A16 took 11,677.2 s against 11,640.6 s. Peak allocated memory fell from 8.159 GiB to 6.849 and 6.888 GiB. Final visual slots were 0.1580% for BF16 and W8A8, 0.1586% for W8A16.

Both aggregate natural ratios withheld for 1 and 8 changed lengths respectively. W8A16 work differed on 541 cases. Only W8A8 reverse matched work and length, at 1.00273×. Both fixed-32 comparisons favored BF16 in each order. Neither candidate established the required 1.02×. Keep pruned BF16 as the speed reference. No unpruned arm, scoring or joint training in EXP-029. EXP-019 supplies historical full and r10 evidence only.

### EXP-029 v2 · Scored r5 runner prepared locally · 30 December 2026

[Manual handoff](../integration/exp029/scored/README.md). Working tree based on parent `5565f67`, GRACE `86aa7a2` and LLMC `61c9cca`. The operator chose to repeat the original three-arm adaptive r5 comparison. Keep both controls, GPU swap, 850 questions per candidate, 384 windows, seed 42, B+C2+D, natural greedy EOS or 256 IDs and the 12-hour cumulative ceiling per GPU. Save text and IDs privately for 3,400 natural answers, exclude 16 fixed probes, then score offline with the pinned lmms-eval harness after releasing the GPUs. Return per-question correctness and paired accuracy with the timing report. The historical full and r10 QAT scores provide context only.

The first local preview exposed a missing schedule import, corrected to use the original contract. The scored plan preview and v1 bundle replay passed. All 24 EXP-029 CPU tests passed, including simulated coverage of 20 scoring cells, corrupted answer rejection, interrupted windows and scoring retry without GPU work. The local checks used synthetic predictions and a mock harness. No live scoring, GPU rerun or synchronization. The new plan digest is `7ad3eb5eb7ab34c903b9f31310ced452983d8ae42e9882a044c1b1f33a477e22`.

### EXP-030 · Local replay and paired CPU preparation pilot · 30 December 2026

[Implementation, assumptions and manual handoff](../integration/exp030/README.md). Parent working tree based on `7dde72d`, GRACE `86aa7a2`, LLMC `61c9cca`. Original timing-only EXP-029 trace SHA-256 `43912cefc5f1d4020416429ccd8011feadb3e5c1c2643b261e496a7f4fa8d3fd`. The operator reports that scored EXP-029 is ongoing. Its data and code were untouched.

Replayed 3,400 historical natural requests in 184 synchronized pairs excluding the 16 fixed probes. Visible wait was 58.76% of summed worker seconds. The slower worker per window summed to 23,423.32 s versus 23,422.70 s reconstructed from CPU and consumer durations. With unchanged preparation costs the two-lane model gives 1.194× independently and 1.191× with lockstep sharing. With 25% higher per-item preparation costs these fall to 1.035× and 1.032×. These estimates exclude job overhead and carry no evidence of measured hardware speedup or a pruning effect.

The CPU pilot preserves the five suite boundaries on 78 round-two questions, seed 42, B+C2+D inputs, 2 fps, adaptive 576 cap and r5 metadata. Real producers will be checked against original tensor hashes, with two simulated consumers paced by recorded LightCompress and GRACE service times. Nine EXP-030 and 24 EXP-029 CPU tests passed locally including the synthetic handoff. Preview digest `fc6fab2c3d4ce783f6ca6d92fa81ee1dd7ada6b49de172346910db9f976dff8e`. No private inputs, remote execution, GPU measurements, scoring or synchronization. Accuracy is inapplicable because this stage generates no model answers.

### EXP-029 v2 scored results

**30 December 2026 · Qwen3-VL-2B with adaptive SparseVLM r5.** [Scored report](../integration/exp029/reports/exp029_r5_scored_850_01/summary.md) · [Protocol and scoring](../integration/exp029/scored/README.md). Run at parent `7dde72d`, GRACE `86aa7a2`, LLMC `61c9cca`. The local verifier passed for the numeric bundle returned in `a18b10d`. Private answers remained on the asset machine.

| Model | TempCompass | VideoMME | Perception | Comprehension | Adaptation | Overall | Δ vs paired BF16 (pp) | Requests/h | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 pruned (W8A8 control) | 53.00 | 48 | **38** | 20 | 46† | **49.18** | — | 259.95 | 8.159 |
| LightCompress W8A8 | **53.50** | 47 | 26 | **22** | **52†** | **49.18** | 0.00 | 261.34 | 6.849 |
| BF16 pruned (QAT control) | 53.00 | 48 | **38** | 20 | 46† | **49.18** | — | 261.04 | 8.159 |
| QAT W8A16 | 53.17 | **53** | **38** | 16† | 36† | 49.06 | −0.12 | 261.02 | 6.888 |

Accuracy is a percentage over 600, 100, 50, 50 and 50 questions respectively. Both same-device BF16 controls agreed on all 850 correctness flags and scored 418/850. W8A8 lost 23 and gained 23 against its control. QAT lost 58 and gained 57, scoring 417/850. † includes answers that hit the 256-token cap. Counts in row order were 2, 1, 2 and 5.

Output lengths differed from paired BF16 on one W8A8 and eight QAT questions, so both aggregate speedups are withheld. Peak allocated memory fell by 1.310 and 1.271 GiB respectively. QAT r5 scored 4.00 percentage points below historical EXP-019 adaptive r10. Pipeline and packed execution changed, so this gap cannot isolate the effect of retention.

### EXP-029B · Local preparation of unpruned baselines · 30 December 2026

[Protocol and operator handoff](../integration/exp029b/README.md). Parent worktree based on `a18b10d`, GRACE `86aa7a2`, LLMC `61c9cca`. The requested follow-up evaluates optimized CE-QAT W8A16 and retained Q2-D LightCompress W8A8 against fresh same-device BF16 SFT. Preserve both BF16 pairings, B+C2+D, 850 questions per pass, batch one, 2 fps, adaptive 576 cap, 512-position chunks, seed 42 and greedy EOS or 256 IDs. Retain every visual position. Measure continuous GRACE model time and complete wall time. Score 3,400 natural answers offline with the pinned EXP-029 scorers. Exclude 16 fixed-32 probes and all warmups.

The 24-hour-per-GPU proposal has preview digest `62a0c42a878566dc031db7e413ef1d677d458fe0fd429fb7e6e51c8902d627cc`. Historical full request totals suggest approximately 17.2 hours per GPU before overhead. No time allocation or GPU run is implied. All 30 local CPU tests passed after correcting a synthetic corruption test to alter an answer while preserving the journal structure. The tests use mock predictions and devices. No real accuracy, timing or memory result yet.

### EXP-029B · Revised three-model schedule · 30 December 2026

[Operator handoff](../integration/exp029b/README.md). Supersedes the unexecuted four-round proposal above. The user selected exactly one full-context evaluation each for BF16 SFT, optimized W8A16 and LightCompress W8A8 under the current video pipeline. GPU 2 uses BF16 → W8A8 → W8A16 and GPU 4 reverses the order on the other 425 questions. Each question stays on one device. Use the prior model, input and scoring settings. Score 2,550 natural answers across 15 cells, excluding 12 fixed probes and warmups. Both speed and accuracy use the new BF16 pass.

The proposed 18-hour cumulative limit per GPU yields plan digest `efc218f69ae55fe3ed2ad82aa250fe9b3946a7f0c0e8b36566e50c522446cdcd`. Local CPU preview, all 32 tests and synthetic report verification passed. The wrapper arguments were checked locally. No synchronization, GPU inference, real scoring or benchmark result.

### EXP-029B + EXP-029C · Full context and adaptive r10 · 30 December 2026

[Combined launcher and protocol](../integration/exp029b/README.md). Parent worktree based on `78340e6`, GRACE `86aa7a2`, LLMC `61c9cca`. The question is how quantization changes model speed and accuracy with and without adaptive SparseVLM. Use one fresh unpruned BF16 reference, optimized CE-QAT W8A16 and the retained Q2-D LightCompress SmoothQuant W8A8 pack. Repeat all three at r10, keeping B+C2+D, seed 42, batch one, adaptive 576 cap, 2 fps, 512-position chunks and EOS or 256 IDs fixed. Measure actual retained counts after blocks 2, 6 and 15. The earlier scored r5 run remains separate.

GPUs 2 and 4 each keep the same 425 questions across six rounds. Report BF16-relative continuous model speed, end-to-end timing and percentage-point differences, plus pruning effects within precision. All unpruned rounds precede r10, so drift across stages remains possible. Score 5,100 natural predictions outside inference with the pinned harness. Exclude the 24 fixed probes, parity checks and warmups. A shared 24-hour cumulative session budget includes retries and scoring. Resume accepted window pairs and verified scoring cells privately. EXP-030 is a separate CPU pilot and changes no deployed defaults.

Combined preview digest `2472140c05d1093529d76b5d384dc03673cff2a1152c8560df9c5597619d89f7`. The standalone 18-hour preview now has digest `832b3f2b5302f11f9c4f9f686fe39f01994c521243940e8a4d395b5e9684f00c` because the shared sources changed. Local CPU checks passed for all 46 tests, both synthetic report verifications, Bash syntax and argument routing. No GPU execution, synchronization, real accuracy or timing result.

### EXP-031 · Quantization threshold and pruning sensitivity · 30 December 2026

[Proposed design](../plans/exp031_quantization_threshold.md) based on Distillation `26e1478`, GRACE `86aa7a2` and LLMC `61c9cca`. After EXP-029B+C review, compare released 2B BF16 SFT with packed W8A16 and W4A16 derived from the same weights by group-128 PTQ. Measure full context and adaptive r10. Test whether the W4 accuracy gap widens with pruning and whether the combined deployment saves time or meets a memory constraint.

Proposed pilot on one A100 with ten matched questions, six configurations and reversed order. Score the 120 timed natural answers separately by order. Exclude 24 fixed probes. Review the measured cost and benefit before any 850-question comparison. W2 needs a verified packed backend. Check ordinary QAT before proposing joint training. Design only, with no new runner, GPU work or results.

### EXP-029B+C · Full context, r10 and the earlier r5 results · 1 January 2027

[Verified report](../integration/exp029b/reports/exp029bc_full_r10_850_01/summary.md) · [Paired review and reproduction](../integration/exp029b/review/README.md). Operator run at Distillation `26e1478`, GRACE `86aa7a2`, LLMC `61c9cca`, returned at `04e8c29`. Same B+C2+D settings as the combined plan above. Six successful launches, 16.880 supervised hours per A100-SXM4-40GB GPU, two GPUs. Local CPU replay passed for both scored bundles. B+C covered 5,100 natural generations in 30 score cells, excluding 24 fixed probes. No private rescoring or GPU execution locally.

Full → r10 out of 850, with model seconds and peak allocated GiB. BF16 SFT 475 → 448, 14,367 → 4,770 s, 20.953 → 7.681 GiB. Optimized QAT W8A16 466 → 451, 14,887 → 4,813 s, 19.682 → 6.410 GiB. Q2-D W8A8 466 → 436, 14,508 → 4,844 s, 19.643 → 6.371 GiB. Changed lengths on 3, 8 and 2 questions respectively preclude matched aggregate wall ratios. Caps were 0 → 2, 2 → 5 and 0 → 1. W8 saved memory without a demonstrated speed advantage over same-retention BF16.

Earlier scored r5 lost 30, 34 and 18 net answers versus r10 respectively. QAT r5 saved 41.4 s outside selection in prefill but spent 31.1 s more selecting. Cross-session wait and vision differences explain the apparent wall reversal arithmetically. Paired 95% video bootstrap intervals for r5 versus each own full control all lie below −2 pp, while r10 remains unresolved against that proposed margin. The exploratory short-full / long-r10 calculation is confounded with suite and needs independent validation. No further workload authorized.

### EXP-029D · Configurable SparseVLM and matched r5 rerun preparation · 1 January 2027

[Manual handoff](../integration/exp029d/README.md). Based on parent `04e8c29`, GRACE `86aa7a2` and LLMC `61c9cca`. Change per-stage retention to 0.05 with the C model identities, 850 questions per pass, GPU halves, B+C2+D, seed 42, 512-position chunks, 2 fps, adaptive 576 cap, greedy EOS or 256 IDs, synchronized continuous model and wall clocks and pinned scoring. The versioned integration path preserves the original source-bound adapters. Other differences include the session, omitted full passes, additional preparation and conversion telemetry and four excluded two-token checks at r10 and r5 on BF16. Preserve all 2,550 natural predictions privately for scoring in 15 cells and compare their output digests against the original r5 run.

The seven-hour cumulative allowance covers both concurrent A100 workers and scoring. Previous C launches took 24,601.7 s before scoring. The CPU replay test caught a missing ratio argument, which was corrected. All 53 local tests, Bash syntax, launcher routing and repeated preview passed. Plan `fb637a245f5e8f1cc1240c43bd106bf50dc30b51757983f29dbbc80fac68da49`. Local preparation only. No new GPU result.
