# LLMC+ token-only reproduction: plan and source provenance

Prepared **2026-11-23 (Asia/Singapore)**. Current status, **2026-11-26**: **Steps 2–3 and Step 4's model preparation/validation complete; paper-specific assumptions, dataset/scoring contracts and benchmark reproduction remain pending**.

Updated **2026-11-24 (Asia/Singapore)** by user request: use **Qwen2.5-VL-7B** for the published reference reproduction, then port a validated selector to **Qwen3-VL-2B**. The working checkout now uses the latest verified upstream `main`, **`86f564ddb1d6548b228c67a10509a4ed7264345c`**, with the required compatibility patch. The earlier v1.5.0 audit is preserved as a [historical reference](llmc_token_only/historical/README.md). See the [active source audit](llmc_token_only/reports/upstream_provenance.md). This replaces the earlier LLaVA-1.5-7B proposal. The isolated environment, tiny CPU/A100 runtime checks and full pretrained 7B load/generation checks are complete as of November 26; benchmark numerical validation remains pending.

The immediate goal is to learn LightCompress, the toolkit behind LLMC+, and reproduce one defined image-token-reduction experiment before adapting a reducer to our Qwen3-VL/QAT runtime. The deliverable is a working quick start, a reproducible quality/token/latency comparison, and an integration handoff. This supplies tested compression candidates for the eventual task-dependent compression selector; it does not yet build that selector.

This README expands the [current proposal](../plans/3_llmc_grace_proposal.md), [active checklist](../plans/todo_plan.md), and [completed experiment report, Section 11](GRACE/experiments/qat_int4_token_reduction_576_seed42/reports/history/documents/experiment_report_20261116.md#11-a-concrete-next-step-integration-plan). Those documents retain the broader research direction. Checked items have evidence linked below; unchecked items remain future work. Commands in pending steps are execution templates, not commands already run.

## 1. Agree on the experiment we will reproduce

**Model choice resolved on 2026-11-24:** reproduce the supported Qwen2.5-VL reference first to check toolkit/reducer behavior against published results, then adapt the selector to our Qwen3-VL runtime. Qwen2.5-VL provides a more relevant reference for this project than a separate LLaVA stage. A direct Qwen3-VL run would be a method-transfer experiment without a matching LLMC+ paper reference; passing Qwen2.5-VL does not certify the later port.

- [ ] Use **LLMC+ arXiv:2508.09981v2, Table 5, Qwen2.5-VL-7B slice**, with Appendix C, Table 17 for individual benchmark references. Exact reading locations in the [paper](https://arxiv.org/html/2508.09981v2) and [local PDF](../2508.09981v2.pdf):

| Purpose | Exact paper location | Selected content |
| --- | --- | --- |
| Aggregate quality target | **Table 5**, caption “Average performance of different token reduction methods in LLM across seven benchmarks”; [PDF page 5](../2508.09981v2.pdf#page=5), bottom **Qwen2.5-VL-7B** block | Vanilla baseline, FastV PA and DART PS rows; **Acc.** columns for 33.3%, 22.2% and 11.1% retention. Rel. columns are derived comparisons, not additional runs. |
| Individual benchmark targets | **Appendix C, Table 17**, caption “Detailed performance of different token reduction methods in LLM (Qwen2.5-VL-7B)”; [PDF page 16](../2508.09981v2.pdf#page=16) | Full-token baseline and FastV/DART rows under each retention heading; GQA through ScienceQA columns. OCRBench is excluded from the seven-suite mean. |
| Reduction placement | **Section 3.3, “Token Reduction in LLM”**, [PDF page 3](../2508.09981v2.pdf#page=3); repeated in Appendix C's explanatory text, [PDF page 12](../2508.09981v2.pdf#page=12) | The paper uses the **fifth decoder layer/block** for the controlled comparison; Step 5 resolves the implementation boundary. |

Page numbers above are one-based PDF viewer pages. This is a **selected Table 5 slice**, not the whole table: other models, SparseVLM and HoliTom remain outside scope. Table 3/Table 13 concern vision-tower reduction and are not this experiment's target. The earlier LLaVA-specific Table 15 target is superseded.

- [ ] Run the following seven configurations on the same checkpoint and inputs:

| Configuration | Starting visual tokens | Nominal fraction kept | Paper seven-suite mean |
| --- | --- | ---: | ---: |
| Full-token baseline | N, varies per image | 100% | 79.3 |
| FastV-r0333 | Same N as baseline | 33.3% | 75.9 |
| FastV-r0222 | Same N as baseline | 22.2% | 72.5 |
| FastV-r0111 | Same N as baseline | 11.1% | 64.5 |
| DART-r0333 | Same N as baseline | 33.3% target | 76.6 |
| DART-r0222 | Same N as baseline | 22.2% target | 74.6 |
| DART-r0111 | Same N as baseline | 11.1% target | 69.2 |

These are published reference scores, not our measurements. The comparison uses reduction at the paper's **fifth decoder layer**; Step 5 resolves the exact hook boundary and index. The seven suites are **GQA, MMBench EN, MME, POPE, TextVQA, VizWiz VQA, and ScienceQA**. Seven configurations × seven suites gives **49 full evaluation cells**. OCRBench is an optional extension, excluded from this seven-suite aggregate.

The ratio labels are nominal paper headings, not fixed token counts or fully specified config values. Step 5 must establish the pinned recipe's fractions and rounding and measure each realized K/N. Do not replace Qwen2.5-VL's variable N with 576 or fixed 192/128/64 budgets. Establish its paper input policy first; our later Qwen3-VL 576-cap protocol is a separate experiment.

**Rationale:** A named table slice provides a finite target with a published Qwen2.5-VL reference and an existing LightCompress wrapper. It avoids a separate LLaVA implementation stage while retaining a reference check before Qwen3-VL integration. FastV and DART contrast attention-guided and similarity-based selection.

**Scope:** inference only, floating-point model, batch one, no training or new quantization/calibration. Preserve the GRACE environment, checkpoints, pinned evaluators, and historical outputs. Video execution, the Qwen3-VL port, joint QAT, and the dynamic policy belong to subsequent milestones.

**Done when:** the seven configurations, seven suites, paper version, and scope are recorded in the reproduction manifest.

## 2. Create an isolated checkout and workspace

- [x] The user cloned the [official LightCompress repository](https://github.com/ModelTC/LightCompress) into `reproduction/LLMC/`. Our source evidence, manifests and patches now live outside that checkout:

```text
reproduction/
  README_LLMC_TOKEN_ONLY_REPRODUCTION.md   # this review plan
  LLMC/                                  # pinned upstream + recorded patch
  llmc_token_only/                        # source-provenance workbench
    README.md                            # verified source checks; inference guide pending
    manifests/                           # software/source hashes/evidence; data pins pending
    configs/                             # future: seven configurations + smoke variants
    scripts/                             # source/contract checks; inference scripts pending
    patches/                             # saved evaluator/processor compatibility patch
    results/<run_id>/<config>/<suite>/    # future: separate attempts and logs
    reports/                             # source audit; inference reports pending
```

The revision checkout and patch application are complete. From the workspace root, verify the recorded state:

```bash
git -C reproduction/LLMC rev-parse HEAD
# Expected: 86f564ddb1d6548b228c67a10509a4ed7264345c
python3 reproduction/llmc_token_only/scripts/verify_provenance.py
python3 reproduction/llmc_token_only/scripts/check_compat_patch.py
```

- [x] Inspected history/configs, verified the latest upstream `main` through the GitHub API, and checked out full SHA **`86f564ddb1d6548b228c67a10509a4ed7264345c`** in detached HEAD. The original v1.5.0 pin (`04eeca15ce0e89a95fc8548fa4d33ff2fefb54ba`) and its audit are [preserved byte-for-byte](llmc_token_only/historical/README.md). All 25 inspected core files have identical upstream blobs across both revisions; shared runtime/dependency changes still need validation. The [audit](llmc_token_only/reports/upstream_provenance.md) connects the official paper/repository and explicit Qwen2.5-VL/FastV/DART support. Neither pin proves the exact author experiment commit/config; the forthcoming paper comparison uses the latest pinned working source.
- [x] Rebased, saved and applied [0001-qwen25vl-evaluator-compat.patch](llmc_token_only/patches/0001-qwen25vl-evaluator-compat.patch), active SHA256 **`2f3f955981b2ebbb451aca6cb1d82297666ac6774a6abd75719d49a5ed51c05a`**. The same two fixes supply the author-documented media flag for Qwen2.5 scoring and correct `ax_pixels` to `max_pixels`; FastV/DART algorithms and configs are unchanged. [software.json](llmc_token_only/manifests/software.json) and [source_hashes.json](llmc_token_only/manifests/source_hashes.json) record upstream/patched hashes for 372 active parent-tree files and the separate uninitialized submodule gitlink. CPU contract checks with dependency doubles, patch integrity/replay and historical-snapshot checks passed; real dependency/processor/cache validation remains pending.

**Rationale:** An isolated checkout makes the experiment repeatable and keeps exploratory changes separate from completed GRACE runs.

**Completed evidence:** [software manifest](llmc_token_only/manifests/software.json), [source audit](llmc_token_only/reports/upstream_provenance.md), saved patch, per-file hashes and verified source/contract check commands. The generic upstream configs do not establish the Table 5 recipe; layer placement, pixel policy, dependencies and scoring remain to be resolved in Steps 3–6.

**2026-11-26 source follow-up:** real cached prefill required [patch 0002](llmc_token_only/patches/0002-fastv-cache-safe-attention-probe.patch) for FastV. Both patches and all 372 files are now verified against refreshed identities; previous active manifests are preserved under `manifests/environment/`. The original two-file patch and frozen historical reference remain unchanged.

## 3. Build and lock a separate environment

- [x] Created Python **3.11.13** in `llmc_token_only/.conda/llmc`, registered through `/home/air/miniconda3/envs/llmc` for **`conda activate llmc`**. No packages were installed into `grace`; its before/after package freezes match. Rechecked the selected commit's Python recommendation and conflicting evaluator instructions.
- [x] Locked **torch 2.6.0+cu124 / torchvision 0.21.0+cu124**, **Transformers 4.51.3**, **qwen-vl-utils 0.0.11**, and evaluator tag **v0.3.5** at full commit **`f7a6d6bf6b1622e08ebf5336a48f98e69d503ea6`**. That tag declares package version **0.3.4**; the Git commit is authoritative. Model-specific instructions override generic `lmms-eval==0.3.0`. Pinned compatible shared dependencies, including PyArrow 19.0.1; corrected Decord's mismatched wheel metadata reproducibly; excluded the unused qtorch extension after a native import-stack abort. Real cached prefill required [patch 0002](llmc_token_only/patches/0002-fastv-cache-safe-attention-probe.patch) to stop FastV's attention probe from double-writing the KV cache. See the [dependency decisions and limits](llmc_token_only/reports/environment.md).
- [x] Installed and validated actual CPU imports, the full LLMC entry point, Qwen evaluator registration and seven suite utility imports. **`pip check` passes**. Eight tiny real-model cases pass on CPU and eight on A100 BF16: eager/SDPA × baseline/FastV-no-op/FastV/DART, with exact no-op logit parity and cache-based decoding. Saved the [pip lock](llmc_token_only/manifests/requirements.lock.txt), [Conda lock](llmc_token_only/manifests/conda-explicit.txt), [environment/source manifest](llmc_token_only/manifests/environment.json), [installation journal](llmc_token_only/manifests/environment/installation-commands.sh) and [rebuild script](llmc_token_only/scripts/create_environment.sh). First CUDA use recorded driver **535.247.01**, runtime **12.4**, system nvcc **12.4.131** and cuDNN **9.1.0**.

Validated commands from the workspace root:

```bash
conda activate llmc
python -m pip check
python reproduction/llmc_token_only/scripts/check_environment.py
# Fresh rebuild only, after source checkout and both patches:
# bash reproduction/llmc_token_only/scripts/create_environment.sh
```

**Rationale:** Qwen2.5-VL wrappers and reducer hooks depend on specific forward/cache APIs and evaluator versions. Isolation avoids breaking the newer Qwen3-VL stack while we establish a known-working combination.

**Completed evidence:** [environment report](llmc_token_only/reports/environment.md), [CPU results](llmc_token_only/manifests/environment/cpu-validation.json), [CUDA results](llmc_token_only/manifests/environment/cuda-validation.json), source/patch identities and locks. This environment check uses tiny random weights and synthetic pixels; the separate Step 4 model check now verifies short pretrained 7B inference. Paper-specific policy, datasets and numerical reproduction remain pending. Optional quantization/deployment backends are outside this environment's validated scope.

## 4. Pin the model, datasets, and scoring contract

- [x] Selected the official **Qwen2.5-VL-7B-Instruct** candidate at **`cc594898137f460bfe9f0759e9844b3ce807cfb5`**, matching the paper's family/size and toolkit architecture. Downloaded and verified all 16 files, including all five BF16 shards, vision weights, tokenizer, image processor and chat template, under [`llmc_token_only/model/`](llmc_token_only/model/README.md). [Per-file manifest](llmc_token_only/model/model_manifest.json). Loaded the **actual `Qwen2_5VL`** wrapper and constructed **`Qwen2_5VLEval`** from the real `VQAEval` checkpoint-argument expression; it reuses the same model object and local tokenizer/processor paths. Three full-token pretrained A100 BF16 generations pass. **M1:** exact author checkpoint revision remains undisclosed; the evaluator's 3B default is not used or treated as evidence.
- [x] Audited and tested both input paths: model processor **200,704–1,003,520 pixels (256–1280 nominal tokens)**; evaluator **200,704–1,605,632 pixels (256–2048)**. The token-only evaluation path uses the latter. Saved the [provisional source-derived policy](llmc_token_only/model/image_policy.json), **66 CPU processor cases** over 30 natural images plus three boundary probes, actual grids, 14-pixel patches, 2×2 merger checks and diagnostic token distributions. Actual 7B inputs match CPU grids/counts; the high-resolution evaluator smoke uses **2014** image tokens. No GRACE 576 cap is used. JPEG and two-stage rounding differences are recorded, including 266 versus 285 tokens on the same small image. **P1:** exact paper pixel limits are undisclosed; this is a documented reproduction uncertainty/deviation, not certified paper-compatible policy.
- [x] Inventoried inspected model/data caches and free disk **before** the large download: snapshot **16,595,981,281 bytes**, initially missing **16,591,531,090**, reusable verified tokenizer/metadata assets **4,450,191**, free disk **326,822,375,424**. [Initial plan](llmc_token_only/model/download_plan.json) and [local dataset inventory](llmc_token_only/model/evidence/local_data_inventory.json). Reused existing image assets for diagnostics; no image dataset downloaded. Missing full benchmark splits/scorers remain below. Controlled transfer retries and checks are saved; completed files pass their pinned identities.
- [ ] Resolve **M1/P1** from additional paper/author evidence, or explicitly retain these assumptions in the adapted reproduction protocol. Do not label the current checkpoint/pixel policy paper-identical merely because model loading succeeds. [Selection evidence and limits](llmc_token_only/model/README.md).
- [ ] For each suite, record dataset revision, split, filters, exact ordered IDs/count, task YAML/code hash, prompt, answer extraction, scorer, primary metric, and transformation into the paper's scale.

| Suite | What must be resolved before calling it paper-matched |
| --- | --- |
| GQA | Evaluation split, answer normalization, exact-match definition |
| MMBench EN | Version/split, row versus circular aggregation, local or official scorer |
| MME | Included components, raw score range, exact normalization into the paper's scale |
| POPE | Included subsets and primary metric, including accuracy versus F1 |
| TextVQA | Split, OCR text supplied in the prompt, VQA scoring |
| VizWiz VQA | Split, answerability handling, VQA scoring |
| ScienceQA | Image subset versus all questions, split, prompt and choice parsing |

- [ ] Verify task names from the pinned harness rather than assuming today's aliases. The [toolkit documentation](https://llmc-en.readthedocs.io/en/stable/advanced/token_reduction.html) gives examples such as `gqa` and `mmbench_en_dev`; these are starting points, not proof of the paper's exact splits.
- [ ] Copy the selected **Appendix C, Table 17** reference cells into a small reference CSV, recording model, retention heading, method row and metric column. Verify the seven-suite mean against the **Table 5 Qwen2.5-VL-7B block** from the normalized per-suite values, allowing for published rounding. Preserve raw scores too. Do not guess an MME divisor or silently replace an unavailable scoring procedure.
- [ ] Freeze greedy decoding, seed 42, one beam, prompt templates, and task-specific generation limits from the verified recipe. If the paper leaves a setting unspecified, declare our value and label the departure. Do not automatically inherit GRACE's 256-token answer limit.

**Rationale:** Similar benchmark names can conceal different populations or scorers. Those differences can overwhelm the compression effect.

**Done when:** `manifests/reproduction.json` and `manifests/datasets.json` have no unresolved fields needed for full evaluation. If the paper protocol cannot be established, explicitly label the run an adapted/partial reproduction and list the gaps before running the full matrix.

## 5. Trace one input through LLMC+ and translate the budgets

- [ ] Follow model loading → prompt/image processing → visual span → decoder blocks → selector hook → compact sequence/cache → generation → scorer. Write this path in the workbench quick start with source-file references.
- [ ] Locate upstream examples with `rg --files reproduction/LLMC/configs` and read the actual schema. Token-only reduction uses `sparse.method: TokenReduction` and a selected method under `special` in the [documented configuration](https://llmc-en.readthedocs.io/en/stable/advanced/token_reduction.html). Exclude quantization and calibration blocks.
- [ ] Map the paper's fifth layer to the actual hook. The inspected implementations attach reduction to `blocks[pruning_loc]` and collect state from `blocks[pruning_loc - 1]`. Verify whether the intended boundary means `pruning_loc=4` at the pinned revision; log which blocks see full versus reduced inputs. The documentation's example `pruning_loc: 3` is not the paper setting by itself.
- [ ] Inspect [FastV](https://github.com/ModelTC/LightCompress/blob/main/llmc/compression/token_reduction/fastv.py): its `rate` is the fraction **removed**, with `K = round(N × (1-rate))`. The paper's nominal 33.3%/22.2%/11.1% retention corresponds approximately to removal fractions 2/3, 7/9 and 8/9. Verify whether the pinned recipe uses those fractions or rounded decimals; store the exact values and verify K for each actual N. These are ratios over variable visual counts, not fixed 192/128/64-token targets.
- [ ] Inspect [DART](https://github.com/ModelTC/LightCompress/blob/main/llmc/compression/token_reduction/dart.py): identify `reduction_ratio`, image/text pivot counts, candidate population, and integer rounding. The inspected code retains image pivots in addition to per-pivot selections. Derive the realized-count formula and trace it on real prompts; copying FastV's fraction need not produce the same K. Keep paper-compatible pivot settings and report any mismatch. An exact-K adjustment would be a separately labeled variant.
- [ ] Inspect how visual start/length are obtained. The inspected [Qwen2.5-VL wrapper](https://github.com/ModelTC/LightCompress/blob/86f564ddb1d6548b228c67a10509a4ed7264345c/llmc/models/qwen2_5vl.py) supplies a fixed start index of 15, while reducer hooks can count image-token IDs. Verify the actual contiguous image span against every expanded prompt/template; preserve vision boundary tokens and original multimodal positions. Exercise several image sizes and variable N rather than trusting a hard-coded offset.
- [ ] Implement a genuine selector-bypass baseline using the same loader/evaluator. Confirm the pinned entry point supports it, or add a small explicit bypass in our launcher. Do not assume deleting `sparse` is supported, or that DART at zero removal is a safe no-op.

**Rationale:** This is the central learning exercise. It prevents a successful-looking run from measuring the wrong layer, wrong span, or wrong token budget.

**Done when:** a configuration table lists each method's fields, insertion boundary, scoring inputs, target K, expected realized K, and remaining full-token costs. Write separate complete configs for all seven cases.

## 6. Run one full-token example, then a correctness smoke matrix

- [ ] Before allocating CUDA, apply the **gpu-guard ownership workflow**, select one available A100, and record its physical ID/UUID. Do not interrupt current GRACE timing/evaluation jobs. Start with batch one and one worker.
- [ ] Run one image/question through the full-token baseline. Save processed dimensions/grid, expanded prompt, actual N visual embeddings, answer, score parsing, and peak memory. Add different image sizes/aspect ratios to verify variable-token handling.
- [ ] Freeze two valid IDs per suite: **14 smoke requests per configuration**, identical across methods. Add a separate longest-prompt stress case. Check that prompts have enough text candidates for DART's configured pivots.
- [ ] Run baseline, a bypassed reducer adapter, and all six reduction configurations. Require deterministic baseline/bypass answers, matching sequence shapes, and logits within a recorded numerical tolerance using the same backend.
- [ ] Assert ordered unique retained indices, valid visual spans, preserved text/special tokens, finite outputs, expected per-layer token counts, correct cache lengths/positions, and successful multi-token decoding. Repeat a request to check that hook state does not leak between examples.
- [ ] Check that weights remain unchanged and no optimizer, calibration, or quantization path executes. Validate that answer parsing/scoring works on all seven tasks; a smoke score is not an accuracy estimate.

The later quick start will contain exact baseline, FastV, and DART commands. Its launcher will adapt the pinned upstream [`torchrun` entry point](https://github.com/ModelTC/LightCompress/blob/main/scripts/run_llmc.sh), for example:

```bash
# Template only: config paths are created in Step 5; GPU is chosen above.
LLMC_ROOT="$PWD/reproduction/LLMC"
LLMC_CONFIG="$PWD/reproduction/llmc_token_only/configs/fastv_r0333_smoke.yml"
export PYTHONPATH="$LLMC_ROOT${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES="$LLMC_GPU" torchrun --standalone --nproc_per_node=1 \
  "$LLMC_ROOT/llmc/__main__.py" --config "$LLMC_CONFIG" --task_id fastv_r0333_smoke
```

The launcher must save stdout/stderr, the resolved config, source hashes, exit status, and outputs under a unique attempt directory. Confirm CLI arguments against the pinned commit before using this template.

**Rationale:** Smoke checks separate plumbing failures from quality loss before spending time on benchmarks.

**Done when:** `reports/correctness.md` records passing assertions and actual counts for each configuration. Stop expansion if token/cache semantics are wrong; a plausible answer alone does not pass.

## 7. Freeze measurement rules and run a bounded pilot

- [ ] Add optional instrumentation for visual counts before/after selection, actual input count per decoder layer, generated-token count, vision time, selection time, prefill, decode, request latency, and peak allocated/reserved GPU memory. Define timer boundaries so selection is not double-counted within prefill.
- [ ] FastV's inspected hook invokes the preceding block to obtain attention scores. Measure extra block execution and any attention-backend fallback. DART reads cached keys; verify this API rather than replacing the selection rule when it fails. Record the actual backend used by each method.
- [ ] Run **100 fixed GQA IDs and 100 fixed TextVQA IDs**, seed 42, with baseline/FastV-r0333/DART-r0333: **600 pilot predictions**. Use the longest intended prompts and largest intended visual inputs for memory checks too. Select IDs without looking at correctness or runtime.
- [ ] Before full runs, propose and freeze numerical agreement tolerances: **±2 points on each paper-normalized suite score**, and **±2 points on each reducer's change from its matched baseline**. These are proposed investigation thresholds, not statistical confidence intervals. Revise them only with an explicit protocol reason before seeing full scores.
- [ ] Estimate full cost from task counts and pilot timings. Use short feasibility samples from the other five suites if needed; GQA/TextVQA alone cannot predict every suite's runtime.

**Proposed resource envelope for review:** one A100 40GB at a time; up to **4 GPU-hours** for correctness, pilot, and bounded compatibility diagnosis, then a measured estimate before the full matrix. Propose a **24 GPU-hour ceiling** for full accuracy plus timing. These are spending limits, not runtime predictions; re-estimate feasibility with Qwen2.5-VL's actual token distribution rather than carrying over a fixed-576 LLaVA estimate. If the estimate exceeds the ceiling, return a smaller explicitly partial scope or revised estimate for review; do not silently reduce coverage. Track actual GPU-hours separately from installation/download time.

**Rationale:** The pilot establishes feasibility and observability. Measuring overhead matters because lower token counts can still produce slower inference.

**Done when:** the measurement schema, agreement tolerances, GPU-hour estimate, and execution budget are recorded before full benchmark results are inspected.

## 8. Complete and validate the seven full-token references

- [ ] Run the baseline on each complete declared suite, with no smoke limits. Validate unique IDs, expected counts, generation termination/cap events, scorer outputs, and successful exits.
- [ ] Compare every suite to its paper reference using the frozen normalization and tolerances. Recompute the seven-suite aggregate from unrounded results.
- [ ] Investigate baseline mismatch in this order: data/split/scorer → model/processor/prompt → generation/backend → dependency/patch behavior. Save every attempt; do not tune the prompt to improve benchmark outcomes.
- [ ] If a substantial discrepancy remains, document it and choose whether to continue as an adapted reproduction. Preserve the unmatched baseline instead of presenting paper-level agreement.

**Rationale:** A reducer's score is interpretable only against a trustworthy local full-token reference. Fixing the baseline first avoids repeating 42 reduced evaluation cells.

**Done when:** seven baseline cells are validated and paper agreement or explicit deviations are documented.

## 9. Complete the 42 reduced evaluation cells

- [ ] Run FastV-r0333 and DART-r0333 across the seven suites first. Together with the seven validated baseline cells, this establishes a **21-cell intermediate checkpoint**. Then run the r0222 pair and r0111 pair: **28 additional cells**, completing all **49**. Reuse the same data/prompt/scoring contract and retain the full baseline once. Stopping at 21 cells is a partial reproduction, not completion of this plan.
- [ ] Save per-example predictions, token telemetry, score artifacts, failures, config/source provenance, and completion validation. Resume accuracy work only with verified matching identities; otherwise restart into a fresh attempt.
- [ ] Report target versus observed K, per-suite scores, quality changes, normalized mean, and deviations from the paper. Do not force a desired FastV-versus-DART ranking.
- [ ] If any suite is unavailable, show the missing cells. Report available-suite results separately; do not call a reduced-suite average the Table 5 mean.

**Rationale:** A budget-ordered sweep reveals where detail-sensitive tasks fail and keeps missing coverage visible.

**Done when:** the 49-cell matrix is either fully validated or explicitly marked partial, with per-cell evidence and a discrepancy log.

## 10. Measure latency separately from accuracy/resume work

- [ ] Freeze **20 timing requests** drawn from the pilot pools without using outcomes, balanced across GQA/TextVQA and prompt-length bands. Publish the IDs. This is an image-pilot timing population, not a representative seven-suite serving workload.
- [ ] On the same exclusive GPU, run all seven configurations with three excluded warmups per configuration and **three timed repeats** per request. Alternate/rotate configuration order across repeats. Recompute every timed prediction; never time answer replay.
- [ ] Measure both natural-answer generation and a separate diagnostic with exactly **32 generated tokens**, if supported and verified. Do not score the forced-length diagnostic as normal accuracy. Save output lengths and cap/EOS behavior.
- [ ] Use synchronized timing or CUDA events as appropriate. Measure request preprocessing/staging, vision, selector, decoder prefill/decode, and peak memory; list initialization/model loading separately. Use minimally instrumented runs for latency and separate detailed traces if hooks materially perturb it.
- [ ] Report paired baseline/method latency ratios, medians/tails, repeat variation, and memory. If methods require different backends, label the measured comparison accordingly; add a common-backend diagnostic only if needed to explain the result.

Reuse lessons from the [current VideoMME timing protocol](GRACE/evaluation/docs/README_videomme_timing_subset.md): fixed IDs, exclusive device, warmup excluded, fresh inference, explicit timing boundaries. The November 23 video timing work has its own phased outputs; it is neither a dependency nor a latency reference for this different model/workload.

**Rationale:** Accuracy jobs can resume or run under different conditions. Separate paired measurements give a defensible local speed comparison including selector overhead.

**Done when:** `reports/cost.md` contains reproducible timing/memory results and their population limits. Local speedups are measured claims, not inferred from K or copied from paper hardware.

## 11. Write the reproduction report and practical quick start

- [ ] Write `llmc_token_only/README.md` with tested setup, activation, model/data locations, one baseline command, one command per reducer, how to change budgets, and how to inspect actual counts/results. Commands must work from a stated directory.
- [ ] Write `reports/reproduction.md`: target and deviations, 49-cell coverage, per-suite and aggregate scores, actual token counts, layer placement, latency/memory, failures, and total compute used. Label **reproduced**, **adapted**, **partial**, or **unmatched** based on evidence.
- [ ] Include a small fixed diagnostic set for OCR/detail loss and **five two-turn image dialogues**. For the dialogues, record whether selection is reused or recomputed after the second question and whether the retained context can answer it. Keep this qualitative diagnostic separate from the single-turn paper mean and within the declared budget.
- [ ] Write a short explanation of both algorithms in our own words: scoring input, selection, placement, cache changes, costs retained, and failure cases. Establish whether the toolkit is usable without reading hidden assumptions in its examples.

**Rationale:** The result should teach us how to use the toolkit and explain its behavior, not just produce a score table. Follow-up questions are relevant to a future product that chooses compression dynamically.

**Done when:** the quick start, report, manifests, configs, patches, predictions, and validation evidence form a reproducible handoff. Update the canonical project checklist only for milestones actually completed.

## 12. Prepare the GRACE integration handoff, then review it

This step produces a design note, not the Qwen3-VL implementation.

- [ ] Recheck the pinned model registry for explicit Qwen3-VL support. The [registry inspected for this plan](https://github.com/ModelTC/LightCompress/blob/main/llmc/models/__init__.py) includes Qwen2/2.5-VL and Qwen3 text wrappers; this does not establish Qwen3-VL compatibility.
- [ ] Propose DART as the first port candidate because it avoids materializing full attention matrices, subject to the measured correctness and cost results. Keep FastV as a contrasting candidate. An unsuccessful reproduction may justify diagnosis before either port.
- [ ] Map the selector inputs and ordered output indices onto our existing visual spans, original multimodal positions, DeepStack streams, decoder layers, and per-layer KV caches. Specify no-op parity checks and a fresh runner/output namespace.
- [ ] Preserve the frozen **CE-only QAT W4** checkpoint, learned scales, and packed inference path. The project lives under GRACE, but this selected control was not trained with GDKD/RCKA. Do not replace it with LLMC+ PTQ or claim Qwen2.5-VL-7B results predict Qwen3-VL-2B quality/speed. Model architecture, size, weights, input policy and runtime differ; evaluate the port against its own matched controls.
- [ ] Begin the later port with images. For video, explicitly resolve the current 512-token chunked prefill: a selector needing global prompt states cannot simply select independently within each chunk. Preserve the adaptive input policy, timestamps, and full-duration sampling unless testing a separately named variant.
- [ ] Plan matched comparisons with resolution, uniform selection, and merge. Fifth-layer K and layer-0 K have different total work; compare measured cost and actual layer-token counts as well as final retained count.
- [ ] Define the future policy interface as `(task/prompt, input features, latency/memory budget) → (method, budget, placement)`. Later evaluate policy quality and decision overhead on held-out data against the best fixed method and an offline oracle. This reproduction supplies candidate measurements; it does not validate an adaptive policy or assume task labels/answer quality are available at inference.

**Rationale:** Separating toolkit reproduction from the architecture port lets us attribute failures and preserve the existing control. The final product needs useful choices at measured resource budgets, rather than a single universally preferred reducer.

**Done when:** `reports/grace_handoff.md` identifies the first candidate, required adapter boundaries, unresolved video/cache issues, and the next implementation scope for review.

## Review checkpoints

| Checkpoint | Evidence to inspect | Decision |
| --- | --- | --- |
| This document | Target, steps, proposed tolerances/budget | Review before cloning/setup |
| Before full evaluation | Locked protocol, correctness report, pilot cost | Proceed within agreed budget or revise scope |
| After reproduction | Quality/cost report and GRACE handoff | Choose and scope the Qwen3-VL port |

The immediate milestone is complete when we can run and explain baseline/FastV/DART locally, account for the declared paper slice, measure actual token/resource changes, and hand off a specific integration design. Exact numerical agreement is assessed and reported; an unresolved mismatch must not be renamed a successful reproduction.
