# FYP To-Do Plan

**Created:** 2026-08-14 (Week 1)
**Last updated:** 2026-08-21 (Week 2)
**Selected baseline:** GRACE (ICML 2026) — decision made 2026-08-20 after PhD candidate discussion
**References:** `1_initialization_plan.md`, `2_reproduction_plan.md`, `have_done.md`

---

## Status Key
- [ ] Not started
- [~] In progress
- [x] Done
- [!] Blocked (see notes)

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

## ★ CURRENT FOCUS: Week 2 (Aug 21-27)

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
