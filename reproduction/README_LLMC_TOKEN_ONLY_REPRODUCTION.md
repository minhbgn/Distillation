# LLMC reference preparation and direct QAT integration plan

**Current revision: 2026-12-10 (Asia/Singapore); 4 December baseline plan retained below.** Task status lives in [the canonical checklist](../plans/todo_plan.md); [to_do.md](../to_do.md) is its entry point. This document records the LLMC-specific reuse/consolidation route and how it supports the immediate research objective. The November plan is preserved below as historical evidence, including its original commands and paths.

## 1. Immediate objective and order of work

**10 December video-adapter design update:** at the user's request, reviewed
LLMC's token-reducer interface, VideoLLaVA/Qwen wrappers, FastV, DART, FastVID,
HoliTom and lmms-eval bridge at fork `b765ab119b8001699ab9cb78c6914ea139488833`
(upstream base `86f564ddb1d6548b228c67a10509a4ed7264345c`), plus targeted
LLMC+ video-paper sections and the FastVID abstract. The [GRACE result review
and video design](GRACE/experiments/qat_w8a16_fastv_576_seed42/static_pilot_review_and_video_design_20261210.md#llmc-literature-and-implementation-lessons)
maps source lessons to the proposed Qwen3-VL/packed-W8 adapter. Reuse explicit
model/input metadata, selectors separated from execution, temporal bookkeeping
and cache-safe probes. Do not assume LLMC's contiguous-span hooks, single-token
prefill heuristic, legacy cache API, SigLIP/FP16 FastVID path or Qwen2.5 image
configuration support our timestamped/chunked video inputs. FastVID is distinct
from FastV. Keep any future toolkit bridge in parent-owned integration planning,
with exact source/selector contracts and independent environments. No LLMC code,
Gitlink, dependency or benchmark run changed. This is design inspiration, not
an initial toolkit handoff, toolkit integration or published-result reproduction.

**Supervisor requirement, as reported by the user on 4 December:** research and choose a representative visual token reduction **or sparse attention** algorithm for direct integration into the existing QAT pipeline in GRACE. The student wants to understand representative methods fundamentally, share ideas, and have the local agent develop competing hypotheses and a conditional implementation/experiment workflow with them.

The next session starts with learning and comparison, not a predetermined FastV/DART implementation or a new evaluation launch. Token reduction and sparse attention are both initial candidates. The pipeline is a research platform; use prior results to challenge, rather than defend, an existing design. A useful established algorithm integrated correctly is the immediate deliverable; a new algorithm or adaptive controller needs a later evidence-based justification.

The current sequence is:

1. Learn representative mechanisms and explain them through intuition, equations, a worked example and code.
2. Gather the student's ideas and uncertainties; formulate competing explanations, predictions and falsification tests.
3. Review primary literature, existing results, feasibility and confounders; choose one representative candidate and the smallest informative implementation route.
4. Review the formal plan before implementation. Develop/test approved work locally, then prepare a bounded job packet for the user to run manually on the GPU server.
5. Analyze returned evidence, preserve negative results, and choose conditional confirmation, diagnosis, joint-QAT adaptation or stopping.

**LLMC paper reproduction is optional support for this sequence.** A direct Qwen3-VL adaptation does not require a full Qwen2.5-VL benchmark if the necessary algorithm/correctness questions can be answered more cheaply. The previously proposed nine-cell study and historical 21/49-cell matrices are scope options, not obligations. A sparse-attention choice may need a different upstream reference; do not force it through LLMC's token-reduction hooks.

## 2. Learning and scientific collaboration contract

The user supplied `research_field_guide_dark_revised_2026-12-04.html`, revised 4 December 2026, SHA-256 `c1f1e733bbfc4e57cea90d481f4e0cf5d0aeb2affc93e611adc23e265ad6b0a0`. Its local reference path is recorded in [the current checklist](../plans/todo_plan.md#collaboration-loop-adopted-from-the-research-field-guide). Its collaboration scheme informs this plan; embedded copy-ready prompts, simulated tradeoffs and personal timetable do not authorize research execution. This summary remains usable without the external HTML file.

- [ ] Learn dense causal attention, multimodal positions, visual merging/DeepStack, prefill/decode and KV storage before comparing interventions. Distinguish quantization, token removal/merging and sparse connectivity, including which operations each can save.
- [ ] Read a small, mechanistically diverse set. FastV, DART, ToMe, VisionZip and SparseVLM are token-method seeds to verify, not selected winners. [MInference](https://www.microsoft.com/en-us/research/publication/minference-1-0-accelerating-pre-filling-for-long-context-llms-via-dynamic-sparse-attention/) and [FlexPrefill](https://arxiv.org/abs/2502.20766) are adjacent long-context sparse-attention seeds; find and inspect direct VLM methods too. Their original results do not establish support or benefit on this Qwen3-VL/QAT workload. Dense FlashAttention 2 remains a comparator.
- [ ] Save source-linked method cards and one comparison matrix in the existing `literature_review/` structure; update `reading_log.md` as papers are actually read. Record intuition, equation/pseudocode, worked example, decision features/timing, layer/component, retained fraction/connectivity, rounding, actual remaining work, original setting, code revision/license, backend and training/cache assumptions, limitations and transfer uncertainties.
- [ ] The student shares general ideas and explains the relevant mechanisms. The agent translates each idea into a mechanism hypothesis, alternatives and a null explanation, checks disconfirming literature, and ranks experiments by information gain, relevance, implementation risk and cost. Do not manufacture novelty or treat the idea as a result to confirm.
- [ ] Before implementation, prepare the question, predictions/falsification, variables, matched baselines, development/held-out split, metrics, thresholds, costs, dependencies, validity gates, stop rules and conditional follow-ups. Include a skeptical review of selection bias, unfair comparisons and trivial explanations, plus five oral-defense questions.
- [ ] After approval, the local agent can implement/test that bounded scope, prepare exact manual launch/collection commands and analyze returned evidence. The student reviews consequential code, approves commits/synchronization and GPU work, manually executes on the server, verifies claims and can defend conclusions independently. Another GPU investigation needs another approved handoff.

Maintain claim/evidence/assumption/prediction/falsification records in the relevant existing note/report. Document AI assistance and human verification there; do not create a second research-memory hierarchy. This update is AI-assisted planning and records no new experiment. Literature review continues throughout design, failure diagnosis and writing.

## 3. Reusable evidence and current limitations

The 4 December familiarization found the following. These identities describe that inspection, not permanent expected HEADs; recheck status/branches/pins at the next session.

| Item | Evidence and reuse decision |
| --- | --- |
| Active topology | Distillation `main` owns joint planning/integration; GRACE `qat-int4-token-reduction` and LLMC `fyp-integration` are independent submodules. No extra active workbench. |
| LLMC provenance | Fork HEAD `b765ab119b8001699ab9cb78c6914ea139488833`; upstream base `86f564ddb1d6548b228c67a10509a4ed7264345c` is retained in history. Preserve original base/patch identities rather than recreating a detached checkout. |
| Compatibility fixes | Both archived patches exactly match committed changes in `llmc/eval/eval_vqa.py`, `llmc/models/qwen2_5vl.py` and `llmc/compression/token_reduction/fastv.py`. Media-flag forwarding, `max_pixels` correction and the non-caching FastV probe are already present. Do not apply them twice. |
| Local validation | Original-base patch apply/reverse roundtrip and dependency-free evaluator/processor contract checks passed. Of 372 historical source files, 371 match their patched hashes; `.gitignore` has migration additions. This does not certify inference. |
| Historical archive | `../../historical_reference/llmc_token_only_reference.tar.gz` relative to this directory; SHA-256 `4df7f4a9c3d2da00ec7fb99f9e346de1aa19c079837e4a9ec4a1c2d8cdb11ec1`. All 138 extracted files, 40 recorded evidence artifacts and the 15-file historical snapshot passed byte/hash checks. Reference-only; not a complete physical server backup. |
| Prior runtime evidence | Archived JSON/logs report eight CPU and eight A100 BF16 tiny-model eager/SDPA cases, FastV no-op parity, cache decoding, 66 processor cases and three pretrained 7B full-token generations. No benchmark reproduction is claimed. Current account/environment/assets and reducer-on-pretrained-model behavior need appropriate checks if used. |
| Model candidate | Qwen2.5-VL-7B-Instruct revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`; saved file hashes are reusable. Exact author checkpoint identity remains unresolved (M1). Reuse server assets after identity/path/permission checks; do not redownload to the laptop. |
| Provisional image policy | Model/evaluator processors used 256–1280 / 256–2048 nominal merged-token equivalents. Evaluator processing controls its inputs; exact paper policy remains unresolved (P1). Do not import Qwen3-VL's 576 ceiling. |
| Existing QAT foundation | [Completed adaptation report](GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md): QAT W4/W8 75.77/77.37 versus GRACE 74.56/74.86. Shared initialization is BF16 SFT, not prior KD. |
| Existing inference controls | [November 25 report](GRACE/experiments/qat_int4_token_reduction_576_seed42/REPORT.md): 120/120 frozen-W4 resizing/uniform/merge configurations, packed W4A16 and completed timing study. Curated records are local; the selected raw directories were absent at inspection. These are prior reported/audited results, not freshly rerun answers. |

Historical LLMC evidence is under `../../historical_reference/reproduction/llmc_token_only/` relative to this document, including `manifests/software.json`, `reports/environment.md`, `model/contract.json` and `model/checks/`. Those external files may not be available on another checkout. Version only the curated evidence needed for an approved implementation, after review; do not copy the whole archive or its raw logs by default.

## 4. Conditional LLMC consolidation inside its owning repository

Do this when the chosen candidate/reference question needs LLMC, rather than allowing consolidation to displace the supervisor's learning/selection task.

Proposed layout, not created by this documentation update:

```text
reproduction/LLMC/
  llmc/                              # existing implementation; no duplicate source tree
  experiments/token_only_qwen25/
    README.md
    configs/
    manifests/                       # source, environment, model, data, protocol
    scripts/                         # narrow launch/verification helpers
    tests/
    reports/                         # curated evidence and findings

integration/                         # parent-owned joint adapters/protocols, when needed
```

Weights, datasets, environments, caches and raw attempts remain at configurable ignored/server locations. Independent LLMC records belong inside LLMC, GRACE-specific QAT changes inside GRACE, and cross-framework orchestration/protocols inside Distillation. Reuse existing APIs with minimal changes. Do not merge LLMC's older dependency stack into GRACE or replace QAT with a new PTQ/calibration pipeline.

- [ ] Reuse only the needed provenance, compatibility, environment, processor and model-check logic; adapt paths and output destinations. Keep original evidence immutable and send new checks to fresh attempt directories.
- [ ] Update provenance verification for fork ancestry and committed patch content. The old verifier expects detached upstream HEAD, upstream as `origin`, exact old tracking files and a working-tree patch; it cannot be transplanted unchanged into the fork.
- [ ] Retain Python 3.11.13, Torch 2.6.0+cu124 / torchvision 0.21.0+cu124, Transformers 4.51.3, qwen-vl-utils 0.0.11 and lmms-eval commit `f7a6d6bf6b1622e08ebf5336a48f98e69d503ea6` as the validated historical reference stack. Its package metadata reports 0.3.4 despite tag v0.3.5; pin the commit. Do not install generic requirements over it blindly.
- [ ] Preserve the PyArrow 19.0.1 decision, reproducible Decord metadata-only wheel correction and exclusion of unused qtorch after its recorded native import failure. Reuse/check the environment before deciding a rebuild is necessary.
- [ ] Repair portable installation inputs separately from the original lock: it contains build-machine `file://` entries for `packaging` and `pip`. Inspect account/prefix permissions, `.pth` paths, caches and installed source identities. Do not overwrite the old environment or register a conflicting environment name.
- [ ] Keep LLMC's nested `lm-evaluation-harness` uninitialized unless needed and reviewed; its pin does not lock the separate lmms-eval VQA dependency. New shell helpers need narrow exceptions to LLMC's existing `*.sh` ignore rule.
- [ ] Add a genuine reducer-bypass baseline with the same loader/evaluator. Removing `sparse` alone is insufficient for the current entry point. Save structured results, actual effective seeds/settings, ordered sample IDs and completion validation rather than relying on printed score tables.

## 5. Choose reference coverage to resolve a named uncertainty

| Scope option | Question it can answer | Limits |
| --- | --- | --- |
| Contract/tiny-model and bounded original-model checks | Does selection, placement, preprocessing or cache behavior match the intended algorithm? | No benchmark accuracy or paper-agreement claim |
| 600-prediction pilot, if justified | Baseline/FastV/DART at nominal one-third retention on 100 fixed GQA + 100 fixed TextVQA examples; actual overhead, scorer and count checks | Development/feasibility evidence; not full-suite accuracy |
| Nine full cells, if justified | Baseline/FastV/DART at nominal one-third retention across declared GQA, TextVQA and ScienceQA populations | Partial reproduction; no Table 5 seven-suite mean |
| 21 full cells | Baseline and both one-third configurations across the seven paper suites | Partial retention coverage; not completion of the historical 49-cell plan |
| 49 full cells | Baseline plus FastV/DART at nominal 33.3%, 22.2%, 11.1% across seven suites | Optional broader selected-slice reproduction, separately reviewed after cost measurement |

The original target is LLMC+ v2 [Table 5 and Appendix C Table 17](https://arxiv.org/html/2508.09981v2): the Qwen2.5-VL-7B block and seven suites GQA, MMBench EN, MME, POPE, TextVQA, VizWiz and ScienceQA. OCRBench is outside its seven-suite aggregate. The historical plan below preserves published reference values. A direct Qwen3-VL experiment is an adaptation, not reproduction of these model-specific cells.

Before any chosen reference run:

- [ ] Resolve or explicitly retain M1/P1. Freeze checkpoint/processor, dataset revisions, splits/filters and ordered IDs, task/code hashes, prompts/OCR policy, parsing/scoring, normalization, generation limits, effective seeds, attention backend and stopping/completion rules. Do not guess MME normalization or equate matching task names with matching populations.
- [ ] Trace the fifth-block boundary. The pinned hooks collect state from `blocks[pruning_loc - 1]` and prune at `blocks[pruning_loc]`; source examples are not proof of paper indexing.
- [ ] Verify visual spans from real prompts instead of trusting hard-coded start 15. FastV's `rate` removes tokens with `K = round(N * (1-rate))`; DART adds image pivots to integer per-pivot selections. Measure actual K/N, short-text candidate limits and text-only behavior; an exact-K correction is a separately named variant.
- [ ] Check baseline/bypass logits and answers under the same backend, original positions, retained indices, text/boundaries, actual per-layer/cache lengths, multi-token decode and state reset between requests. FastV's cache fix preserves its additional attention-probe computation; measure that cost and any backend fallback.
- [ ] Reuse completed setup evidence when identities match; repeat only bounded checks justified by moved paths, changed interfaces/runtime or unresolved failure. Freeze numerical investigation tolerances before observing confirmation scores; the old ±2-point proposal is not a demonstrated confidence interval.

## 6. Direct Qwen3-VL/QAT integration and conditional follow-ups

Select the method after the learning/hypothesis review. No explicit Qwen3-VL wrapper was found in the pinned LLMC registry during familiarization; Qwen3 text support does not establish multimodal compatibility.

- [ ] Write the candidate's exact contract: selector/pattern inputs available at each stage, output indices/connectivity, budget, layer scope, causal behavior, training support, backend and fallback/stop behavior. Share the algorithm definition across train/eval where applicable; avoid duplicate slightly different selectors.
- [ ] Reuse GRACE's packed W4 loader and learned scales, compaction/M-RoPE/DeepStack tests, per-layer telemetry, evaluation protocols and audit behavior. Keep the image processor at 4,096 / 589,824 pixels and the existing 4,096 training-token cap unless a separately reviewed experiment changes them. 576 is a ceiling, not a fixed count.
- [ ] Validate bypass/full-retention or dense-pattern parity before nontrivial intervention. Preserve all text and visual boundaries, correct DeepStack correspondence, original multimodal coordinates, compact/cache positions and repeated-request behavior. Record actual early/full versus late/reduced layer shapes; equal final K at different insertion layers is not equal work.
- [ ] For sparse attention, distinguish vision/decoder scope and score-masking diagnostics from a real sparse kernel. Measure pattern construction and execution overhead, prefill/decode effects, and whether KV allocation actually changes. Long-context LLM evidence does not guarantee gains at the image workload's shorter lengths.
- [ ] First screen images on development examples using a small candidate-specific budget/placement set. Compare with dense W4, resizing, uniform and contiguous-bin merging at actual counts and separately measured resource use. No existing full sweep should be rerun merely to populate a new table; reuse only matched evidence.
- [ ] Keep the 75.77 historical W4 image mean and the approximately 75.61 newer packed r100 mean identified by their own protocols. QAT W8 is a quality reference; mismatched native processors/training recipes do not isolate numerical precision. Preserve existing Video-MMMU policy mismatches, cap events and cross-run timing limitations.
- [ ] Resolve late-layer global selection under chunked video prefill before video expansion. Do not apply a full-prompt selector independently to each 512-token chunk and call it the same method. Avoid materializing quadratic attention matrices on very long clips.
- [ ] Before joint QAT, quantify native `Q(W) + delta` versus merged/baked `Q(W + delta)`, verify full-tensor scale/LoRA/merger updates and optimizer state, and prevent selection from reading future ground-truth answers. DART's inference cache dependency and checkpointed/cache-disabled training need explicit design. Corrected computation requires separately matched controls.

| Result after a valid pilot | Conditional next step |
| --- | --- |
| Correctness/causality/cache/kernel check fails | Stop quality interpretation; diagnose within the agreed budget and return evidence |
| Quality loss exceeds declared guardrails | Inspect lost detail, pattern/selector, layer and token/task strata; change one justified factor or reject the candidate |
| No useful latency/memory gain | Profile selector/pattern, vision, attention/MLP, prefill/decode and request overhead; address the real bottleneck or stop |
| Useful frozen-W4 tradeoff | Confirm on held-out examples/tasks against the strongest simple control before broadening |
| Plausible benefit from adapting weights to intervention | Compare sequential composition with joint CE-only QAT from the same released SFT initialization, saved 32,768-example order, batch 128, 256 updates, LoRA scope and seed; same intervention at evaluation |
| Specific teacher-guidance hypothesis remains | Review a separate KD study with aligned supervised-token/retained-representation identities; it does not gate this task |

Hard top-k does not ordinarily train its discrete indices through gradients. Equal updates measure equal exposure, not equal compute. Treat joint training, a new selector and a learned policy as conditional investigations, not promised gains. Preserve a genuinely held-out confirmation set and uncertainty appropriate to grouped examples and training seeds.

## 7. Compute, manual handoff and next-session deliverable

No GPU budget or new execution is authorized by this documentation update. The earlier suggested **4 A100 GPU-hour correctness/pilot ceiling** and **24 GPU-hour reference ceiling** are proposal starting points only. Select a budget after the algorithm, populations and required checks are known. Estimate `sum(population * measured request seconds) / 3600`, adding load/scoring overhead; batch independent jobs only when every variant is approved.

Historical resource anchors: the pretrained 7B short smoke recorded 16.30 GiB allocated / 17.07 GiB reserved; unpruned QAT adaptation took about 1.96 elapsed hours on two A100s. Neither predicts worst-case reference inference or joint training. No V100/backend compatibility is assumed.

Every future job packet must contain the scientific question and predictions, approved controls/variants, exact parent/child commits, model/data/environment/config identities, manual preflight/launch/diagnostic commands, GPU count/memory, runtime/GPU-hour/retry limits, expected artifacts, validity/stop criteria and curated return paths. Finalize commands against implemented CLIs before review; no new CLI in this plan is claimed to exist. User-operated fixed scripts may follow only the approved retry policy.

All coding agents remain local. The user reviews/authorizes commits and synchronization, previews/applies the existing sync scripts, manually pulls pinned code and launches GPU jobs, and returns compact evidence. Do not control the server via SSH, remote tools, background services or another agent. Keep raw evidence, weights, datasets, environments and caches server-side; review small reports for confidentiality too. Verify the first real server-to-local report handoff without repeating completed science.

Use GPU, CPU and thinking queues; record early handoff minutes, waiting and failed GPU-hours before adding infrastructure. The guide's 40-hour weekday / up-to-five-hour optional weekend rhythm is a sustainable preference, not a quota; protect sleep and adjust to actual deadlines. Its approximate four-month roadmap reserves final weeks for confirmation, limitations, writing and defense; method development remains evidence-dependent.

**Immediate next-session output:** source-linked, worked explanations of one token-reduction and one sparse-attention mechanism, a comparison matrix and the student's ideas/questions. Then prepare a ranked candidate recommendation, competing hypotheses and the smallest conditional implementation plan for review. Do not start with the archived benchmark commands.

---

<details>
<summary>Historical November 23–26 plan — preserved evidence; superseded workflow, paths and commands</summary>

Everything inside this section retains its historical context. Its detached checkout, sibling workbench, setup instructions, mandatory 49-cell target and preselected port candidate are not current instructions. Resolve historical evidence through the external archive described above. Do not execute these commands or recreate that workspace.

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

</details>
