# VLM KD Papers: Hardware-Constrained Candidate Search (4xA100 40GB)

**Created:** 2026-08-17
**Context:** All original Tier 1 papers require heavier hardware than available (80GB A100s or 8-16 GPUs). This search identifies alternatives that fit on **4xA100 40GB (160GB total VRAM)**.

**Strict criteria applied:**
1. Hardware: Must plausibly fit on 4xA100 40GB without workarounds that compromise holistic evaluation
2. Reproducible: Must have actual training code released (not just eval/inference)

---

## Summary: What Passes Both Strict Criteria

| # | Paper | Venue | Stars | Reported GPU | Teacher→Student | Fits 4x40GB? | Training Code? | Already Known? |
|---|-------|-------|:-----:|-------------|----------------|:---:|:---:|:---:|
| 1 | **KDFlow** | arXiv 2025 | 236 | Flexible (colocate mode) | Qwen3-VL-30B-A3B→Qwen3-VL-4B | **Yes** | Yes | **NEW** |
| 2 | **DistiLLM-2** | ICML 2025 Oral | 70 | 4xA100 (unclear 40/80GB) | LLaVA-7B→TinyLLaVA-1.4B | **Verify** | Yes | Yes (B1) |
| 3 | **CompoDistill** | ICLR 2026 | 9 | 4-8x 48GB GPUs | Qwen1.5-4B→Qwen1.5-1.8B | **Yes** | Yes | Yes (B5) |
| 4 | **Align-KD** | CVPR 2025 | 39 | 8x V100 32GB (22-31GB/GPU peak) | 7B→MobileVLM-1.7B | **Yes** | Yes (on MobileVLM) | Yes (B7) |
| 5 | **EPIC** | NeurIPS 2025 | 49 | 8xA100 | 7B LLaVA-1.5 self-distill | **Likely** | Yes | Yes (B8) |
| 6 | **Vision-OPD** | arXiv 2026 | 276 | ~4xA100 80GB (est.) | Qwen3.5-4B self-distill | **Likely (4B)** | Yes | **NEW** |
| 7 | **Mini-InternVL** | Visual Intelligence 2024 | 10.1k* | 8xA100 (distill); 4xA100 (finetune) | InternViT-6B→300M (encoder only) | **Partial** | Yes | Yes (B6) |
| 8 | **Distill-R1** | arXiv 2025 | 22 | Flexible (FSDP+CPU offload) | Qwen2/2.5/3-VL families | **Possible** | Yes | **NEW** |
| 9 | **EasyDistill** | Toolkit (Alibaba) | 455 | Flexible | Flexible VLM KD | **Yes** | Yes (data gen only) | **NEW** |
| 10 | **TAID** | arXiv 2025 (Sakana AI) | 124 | 8xH100 80GB | InternVL2-8B→InternVL2-2B | No (VLM) | Partial (LLM only) | **NEW** |

\* Mini-InternVL stars are for the parent InternVL repo.

**Bottom line: KDFlow is the most important new find — a dedicated VLM KD framework with constrained-GPU support. Beyond that, most viable candidates were already in your B5-B8 list. Vision-OPD and EPIC are new self-distillation approaches worth evaluating.**

---

## CATEGORY A: Passes Both Strict Criteria (or close)

### A0. KDFlow — MAJOR NEW FIND (VLM KD Framework with Constrained-GPU Mode)

- **Paper:** No formal publication yet (framework paper)
- **Repo:** https://github.com/songmzhang/KDFlow (236 stars)
- **Type:** Dedicated KD framework for LLMs and VLMs
- **VLM setup:** Qwen3-VL-30B-A3B → Qwen3-VL-4B (off-policy and on-policy examples)
- **Architecture:** Decoupled design — SGLang for teacher inference, FSDP2 for student training. Claims 1.4-6x faster than other KD frameworks.
- **Supported modes:** Off-policy KD, on-policy KD, cross-tokenizer KD, multi-teacher KD, self-distillation
- **Key feature:** **"Colocate mode"** where teacher and student share GPUs with CPU offloading, specifically designed for constrained GPU setups.

**Hardware assessment:** The Qwen3-VL-30B-A3B teacher is MoE with only **3B active parameters** — comparable in memory to a 3B dense model during inference. Combined with the 4B student, this is very manageable. The colocate mode with CPU offloading is explicitly designed for resource-constrained environments. Multi-node TP/PP supported for larger teachers.

**Tradeoffs:**
- (+) 236 stars — strong community adoption for a framework
- (+) Designed for constrained hardware (colocate mode)
- (+) Supports Qwen-VL family natively (aligns with your target model family)
- (+) Supports multiple KD paradigms (off-policy, on-policy, cross-tokenizer)
- (+) Full training code with example VLM scripts
- (+) Very recent and actively maintained
- (-) No formal paper publication at a venue (framework, not a method paper)
- (-) The 30B-A3B teacher is MoE — while memory-efficient, only 3B active params means the teacher capacity gap to a 4B student is small
- (-) Would need to configure your own 7B→2B distillation setup if you want a denser teacher

**Action:** HIGH PRIORITY. Clone and test with the Qwen3-VL example. Then evaluate whether you can configure a 7-8B dense teacher → 2B student setup using this framework. This could serve as the infrastructure for your entire FYP if the framework is solid.

---

### A1. DistiLLM-2 — NEEDS 40GB VERIFICATION

- **Paper:** https://arxiv.org/abs/2503.07067
- **Repo:** https://github.com/jongwooko/distillm-2 (70 stars, 8 forks)
- **Venue:** ICML 2025 Oral (top 1%)
- **VLM setup:** LLaVA-1.5-7B (teacher) → TinyLLaVA-1.4B (student)
- **VLM script:** `src/run_distivlm.py` with config `training_configs/vlm.yaml`
- **Reported GPU:** The README lists "TinyLLaVA (4xA100)" as a configuration. Uses DeepSpeed ZeRO-3.
- **Training data:** Only 83K prompts from RLAIF-V-Dataset (very small data footprint).

**Hardware assessment:** The README says 4xA100 but does NOT specify 40GB vs 80GB. Your own table found "4xA100 (80GB)". The 7B teacher + 1.4B student pair is ~8.4B params total. With fp16, that's ~17GB for weights alone, plus optimizer states (3x with AdamW under ZeRO-3 = ~50GB distributed across 4 GPUs = ~13GB/GPU for optimizer), plus activations/gradients. With ZeRO-3 and gradient checkpointing, this is borderline on 4x40GB.

**Action:** Clone the repo and check `training_configs/vlm.yaml` for per-GPU batch size and memory settings. Run a 1-step smoke test on 4x40GB to see if it OOMs. This is the single most important verification to do.

**Why it matters:** If it fits, this is your #1 candidate — ICML Oral, clean codebase, explicit VLM support, small data requirement.

---

### A2. CompoDistill — BEST HARDWARE FIT

- **Paper:** https://arxiv.org/abs/2510.12184
- **Repo:** https://github.com/ptkjw1997/CompoDistill (9 stars, Apache 2.0)
- **Venue:** ICLR 2026
- **VLM setup:** Qwen1.5-4B + SigLIP (teacher) → Qwen1.5-1.8B + SigLIP (student)
- **Stages:** DPT (Distilled Pre-Training) → SFT → DFT (Distilled Fine-Tuning)
- **Reported GPU:** README explicitly says "GPU allocations in the scripts follow the paper's setup (4x/8x 48GB GPUs); adjust --include localhost:... and batch settings to your hardware."

**Hardware assessment:** The teacher is only **4B** (not 7B), making this the most memory-friendly option. 4B + 1.8B = 5.8B params total. fp16 weights ~12GB, distributed optimizer under ZeRO-3 ~9GB/GPU. With 40GB per card, there's ample headroom for activations and batch size. The explicit README guidance on adjusting GPU settings confirms hardware flexibility was designed in.

**Tradeoffs:**
- (+) Best hardware fit — explicitly designed for 4x48GB, trivially adaptable to 4x40GB
- (+) Full training pipeline released (DPT + SFT + DFT)
- (+) ICLR 2026 venue
- (+) Uses attention distillation for compositional reasoning — novel angle
- (-) Only 9 stars (very new paper, low community adoption so far)
- (-) Smaller teacher (4B vs 7B) means we're not distilling from the same teacher scale as most competitors
- (-) Focuses on compositional reasoning specifically, not general VLM KD

**Action:** This should be your first smoke test — highest likelihood of running cleanly on 4x40GB.

---

### A3. Align-KD — CONFIRMED PER-GPU FIT

- **Paper:** https://arxiv.org/abs/2412.01282
- **Repo:** https://github.com/fqhank/Align-KD (39 stars)
- **Venue:** CVPR 2025
- **VLM setup:** 7B VLM teacher → MobileVLM V2 1.7B student
- **Distillation type:** Cross-modal alignment distillation (feature-level, distills how vision tokens project into text embedding space at shallow layers) + output logit imitation
- **Reported GPU:** 8x NVIDIA V100 32GB. Peak memory: **22.3 GB/device** (Short subset) to **30.7 GB/device** (Long subset).
- **Training time:** 296 GPU-hours (Short) to 676 GPU-hours (Long)

**Hardware assessment:** Peak 30.7 GB/device is well within 40GB per A100. Going from 8 GPUs to 4 doubles gradient accumulation steps but doesn't change per-GPU memory (assuming same per-GPU batch size). A100 40GB is faster than V100 32GB per operation. **This fits.**

**Tradeoffs:**
- (+) Confirmed per-GPU memory (30.7GB peak) fits within 40GB
- (+) CVPR 2025 venue
- (+) Feature-level + logit-level distillation (interesting methodological angle)
- (+) Targets mobile VLMs — strong efficiency story
- (-) 39 stars — moderate community adoption
- (-) Built on MobileVLM codebase (not Qwen/LLaVA mainstream)
- (-) Code availability: one source confirms training code exists (incremental on MobileVLM), but needs direct repo verification

**Action:** Verify training scripts exist in the repo. If yes, this is a strong candidate.

---

### A4. Mini-InternVL — VISION ENCODER DISTILLATION ONLY

- **Paper:** https://arxiv.org/abs/2410.16261
- **Repo:** https://github.com/OpenGVLab/InternVL (10.1k stars, 789 forks)
- **Venue:** Visual Intelligence / Springer Nature, 2024
- **Distillation:** InternViT-6B (teacher) → InternViT-300M (student) via cosine distillation loss. Then InternViT-300M + small LLM → Mini-InternVL-1B/2B/4B.
- **Reported GPU:** 8xA100 for the ViT distillation step. Fine-tuning the 1B-4B VLMs: documented on 4xA100 by community.
- **Results:** Mini-InternVL-4B achieves 90% of InternVL2-76B performance with 5% parameters.

**Hardware assessment:** The vision encoder distillation (6B→300M) may be feasible on 4xA100 40GB with gradient checkpointing, since ViT-6B is smaller than a 7B LLM in activation memory terms. Fine-tuning the resulting 1B-4B VLMs definitely fits.

**Tradeoffs:**
- (+) Massive community (10.1k stars), actively maintained, production quality
- (+) InternVL is a top VLM family with extensive benchmark coverage
- (+) Produces very small, high-quality VLMs (1B-4B)
- (-) **Not full VLM KD** — only distills the vision encoder, not the full model
- (-) The LLM component is trained with standard SFT, not distilled
- (-) Different distillation paradigm than most VLM KD papers (encoder-only vs end-to-end)

**Action:** If your FYP scope includes vision encoder distillation as a valid approach, this is the highest-quality codebase available. But if you need end-to-end VLM KD (teacher VLM → student VLM), this doesn't qualify.

---

### A5. EPIC — Progressive Consistency Self-Distillation (NeurIPS 2025)

- **Paper:** https://arxiv.org/abs/2510.00515
- **Repo:** https://github.com/ZichenWen1/EPIC (49 stars)
- **Venue:** NeurIPS 2025
- **VLM setup:** Self-distillation on LLaVA-1.5-7B (CLIP ViT-L/14 + Vicuna-v1.5-7B). Same model acts as teacher (lower compression) and student (higher compression).
- **Distillation type:** Progressive consistency — the model learns to maintain performance as token compression ratio increases. Uses DART/FastV/Random token compression.
- **Reported GPU:** 8× NVIDIA A100 GPUs, ~12 hours training (second-stage visual instruction tuning on LLaVA-665K).

**Hardware assessment:** The model is a single 7B VLM (not teacher+student simultaneously like traditional KD). With DeepSpeed ZeRO-3 on 4×A100 40GB, a single 7B model should fit. Going from 8 to 4 GPUs doubles gradient accumulation. The 12-hour training time on 8 GPUs becomes ~24 hours on 4 — very manageable.

**Tradeoffs:**
- (+) NeurIPS 2025 venue
- (+) Full training code with DeepSpeed ZeRO-3
- (+) Self-distillation = no separate teacher model to load (memory-efficient)
- (+) Directly relevant to token compression (connects to LLMC+ work)
- (-) 49 stars — moderate community adoption
- (-) Self-distillation paradigm is different from teacher→student KD (may not align with FYP scope)
- (-) Based on older LLaVA-1.5 architecture (not Qwen-VL family)

**Action:** Check if your FYP scope includes self-distillation. If yes, this is a strong candidate — single-model approach means it definitely fits 4×40GB.

---

### A6. Vision-OPD — Self-Distillation for Fine-Grained Visual Details (NEW)

- **Paper:** https://arxiv.org/abs/2605.18740
- **Repo:** https://github.com/VisionOPD/Vision-OPD (276 stars)
- **Venue:** arXiv preprint, May 2026
- **VLM setup:** Self-distillation — same MLLM acts as teacher (crop-conditioned policy) and student (full-image policy). Applied to Qwen3.5-4B and Qwen3.5-9B.
- **Training data:** Only 6.2K samples, 1 epoch — extremely lightweight training.
- **Reported GPU:** Not explicitly stated. Uses FSDP. Inference uses tensor parallel 8. Estimated ~4×A100 80GB for 4B variant.

**Hardware assessment:** The 4B variant is small enough for 4×A100 40GB. Only 6.2K training samples means negligible data loading overhead. The self-distillation approach means only one model in memory at training time (with crop augmentations). The 9B variant is likely too large for 40GB cards.

**Tradeoffs:**
- (+) 276 stars — highest community adoption among new finds
- (+) Extremely lightweight training (6.2K samples, 1 epoch)
- (+) Qwen3.5 family (modern model family)
- (+) Full FSDP training code
- (-) Self-distillation, not teacher→student KD
- (-) No formal venue yet (arXiv preprint)
- (-) 40GB feasibility for even the 4B variant needs verification (FSDP overhead)

**Action:** Worth a quick smoke test on the 4B variant. If it fits, the 6.2K-sample training is essentially free compute-wise.

---

### A7. Distill-R1 — RL + Online KD for VLMs (NEW)

- **Paper:** No formal publication (framework)
- **Repo:** https://github.com/ByungKwanLee/Distill-R1 (22 stars)
- **VLM setup:** GKD-based on-policy distillation with RL (GRPO, DAPO, REINFORCE++). Supports Qwen2-VL, Qwen2.5-VL, Qwen3-VL families.
- **Reported GPU:** Not stated. Uses FSDP with CPU offloading, multi-node via Ray.

**Hardware assessment:** Running teacher + student + RL simultaneously is memory-intensive. May work with smaller variants (e.g., Qwen2.5-VL-3B teacher → Qwen2.5-VL-2B student) plus CPU offloading. Uncertain for 7B+ teachers.

**Tradeoffs:**
- (+) Combines RL with distillation — novel angle
- (+) Supports modern Qwen-VL families
- (+) Full training code
- (-) Only 22 stars — very new/niche
- (-) No paper — hard to evaluate claims
- (-) RL training is notoriously unstable and memory-hungry
- (-) Hardware feasibility uncertain

**Action:** Lower priority. Evaluate only if RL+distillation is in scope for your FYP.

---

### A8. EasyDistill (Alibaba/ModelScope Toolkit) — NEW DISCOVERY

- **Repo:** https://github.com/modelscope/easydistill (455 stars)
- **Type:** Toolkit, not a single paper
- **VLM support:** Yes — includes `mm_instruct_distill`, `mm_cot_distill`, `advanced_mm_distill` modules
- **LLM backends:** Supports Qwen2-VL and other model families via vLLM or API
- **License:** Apache 2.0

**Hardware assessment:** Designed to be flexible. Uses vLLM for teacher inference (efficient). You configure teacher and student sizes.

**Tradeoffs:**
- (+) 455 stars, backed by Alibaba/ModelScope
- (+) Flexible — you choose teacher/student models and distillation method
- (+) Supports VLM distillation natively (Qwen2-VL family)
- (+) Active development (recent commits)
- (-) Toolkit, not a published research paper — no single paper to reproduce
- (-) Less well-documented than standalone research repos
- (-) Results may not be directly comparable to published baselines

**Action:** Worth exploring as infrastructure, especially if you want to implement your own distillation experiments on Qwen-VL models. Could complement a paper-based baseline.

---

## CATEGORY B: Promising But FAILS One Strict Criterion

### B1. TAID — Temporally Adaptive Interpolated Distillation (Sakana AI)

- **Paper:** https://arxiv.org/abs/2501.16937
- **Repo:** https://github.com/SakanaAI/TAID (124 stars)
- **VLM result:** InternVL2-8B → InternVL2-2B (TAID-VLM-2B). Outperforms ALL VLMs up to 4B params, including Phi-3-Vision (4.2B).
- **FAILS:** VLM training code is NOT included. Only LLM distillation code (Llama-2 → TinyLlama). Also 8xH100 80GB for VLM.

**Why notable:** The VLM results are exceptional. If VLM code gets released, this would be a top candidate. The LLM-level distillation approach (time-varying interpolation between teacher and student distributions) is general and could be adapted.

---

### B2. LLaVA-CKD — Cascaded Knowledge Distillation

- **Paper:** https://arxiv.org/abs/2605.10641 (May 2026)
- **No code released**
- **GPU:** 2x RTX PRO 6000 (48GB each) — trivially fits 4x40GB!
- **Method:** Cascaded: 7B → 3B (Teaching Assistant) → 1.5B/0.5B student
- **FAILS:** No code. Builds on LLaVA-KD codebase (which itself has incomplete training code).

**Why notable:** Addresses the capacity gap problem directly. The idea of using intermediate "teaching assistant" models is specifically designed for hardware-constrained settings. Watch for code release.

---

### B3. Switch-KD — Visual-Switch Knowledge Distillation

- **Paper:** https://arxiv.org/abs/2604.14629
- **Repo:** https://github.com/haoyi199815/Switch-KD (12 stars)
- **Venue:** CVPR Findings 2026
- **Setup:** Qwen2.5-3B → Qwen2.5-0.5B (or 7B → 1.5B)
- **FAILS:** Only inference code (chat.py). No training scripts. Built on xtuner.

---

### B4. VA-OPD — Visual-Advantage On-Policy Distillation

- **Paper:** https://arxiv.org/abs/2605.21924
- **No code released**
- **Setup:** Qwen3-VL-8B → Qwen3-VL-2B. Visual-advantage reweighting on tokens.
- **FAILS:** No code. 8xA100 reported.

---

### B5. EM-KD — Efficient Multimodal KD with Unbalanced Vision Tokens

- **Paper:** https://arxiv.org/abs/2511.21106
- **Venue:** AAAI 2026
- **No code released**
- **Setup (small pair):** LLaVA-OneVision-SI-0.5B (0.9B) → 0.6B student. Small pair fits easily.
- **FAILS:** No code. 8xH20 (96GB each) reported.
- **Why notable:** Hungarian matching for unbalanced vision tokens is a novel technique.

---

### B6. VOLD — Reasoning Transfer via On-Policy Distillation

- **Paper:** https://arxiv.org/abs/2510.23497
- **Venue:** CVPR 2026
- **Setup:** Text-only LLM teacher → VLM student (reasoning transfer)
- **FAILS:** SFT phase requires 32xA100. RL phase uses 4xA100 (fits). Code status unclear.

---

## CATEGORY C: Useful Frameworks/Toolkits (Not KD Papers, But Relevant Infrastructure)

| Toolkit | Stars | VLM Support | Notes |
|---------|:-----:|:-----------:|-------|
| **TinyLLaVA Factory** | 1000+ | Yes (Phi, Qwen, etc.) | Modular VLM training framework. Confirmed on A100 40GB. Good base for implementing custom KD. |
| **EasyDistill** | 455 | Yes (Qwen2-VL) | Alibaba toolkit with VLM KD modules. Flexible teacher/student config. |
| **Mipha / LLaVA-Phi** | 401 | Yes (Phi-2 backbone) | Small VLM training (not KD), AAAI 2025. Shows Phi-2-based VLM outperforms LLaVA-1.5-13B on some benchmarks. |
| **HuggingFace TRL GKDTrainer** | — | Partial (VLM support requested, open issue #4368) | GKD algorithm implemented but VLM multimodal input not yet wired. |

---

## CATEGORY D: Papers That Do NOT Fit 4xA100 40GB (Confirmed)

For reference — these are confirmed too heavy:

| Paper | Venue | GPU Reported | Why Too Heavy |
|-------|-------|-------------|---------------|
| LLaVA-MoD | ICLR 2025 | 16xA100, 960 GPU-hrs | MoE + 7B teacher loading. NOTE: scripts use batch=1 + CPU offload — the Qwen2-0.5B student variant *might* work on 4x40GB with aggressive optimization, but this contradicts your strict "no workarounds" criterion. |
| GRACE | ICML 2026 | 16xA100 (64GB) | 16 GPUs required |
| MoVE-KD | CVPR 2025 | 16xA800 (80GB) | Multiple teacher encoders simultaneous |
| VisPer-LM / OLA-VLM | NeurIPS 2025 | 16x MI300X (192GB) | Massive multi-encoder distillation |
| Masters | arXiv 2025 | A100 80GB | 32-72B teachers |
| COSMOS | CVPR 2025 | 16-128x A100 40GB | Pre-training scale |

---

## Recommended Action Plan

### Priority 1: Evaluate KDFlow framework (2-3 hours) — NEW, HIGHEST PRIORITY
Clone https://github.com/songmzhang/KDFlow. Test the Qwen3-VL colocate mode on 4xA100 40GB. If this framework works on your hardware, it could serve as the infrastructure for your entire FYP — supporting multiple KD methods (off-policy, on-policy, cross-tokenizer) on modern Qwen-VL models. Check if you can configure a 7-8B dense teacher → 2B student setup beyond their MoE example.

### Priority 2: Verify DistiLLM-2 on 40GB (1-2 hours)
Clone the repo. Check `training_configs/vlm.yaml` for memory-related settings. Attempt a 1-step smoke test on 4xA100 40GB. If it runs → strong baseline candidate (ICML Oral, clean code, VLM-native).

### Priority 3: Smoke test CompoDistill (1-2 hours)
Best guaranteed hardware fit for a paper-based method. Clone, install, run smallest config. The 4B teacher makes this the safest bet on 40GB GPUs.

### Priority 4: Verify Align-KD training code (30 min)
Check if https://github.com/fqhank/Align-KD has actual training scripts. If yes, the confirmed 30.7GB/device peak makes it very feasible.

### Priority 5: Quick check EPIC and Vision-OPD (1-2 hours)
Both are self-distillation approaches (single model, no teacher loading). EPIC (NeurIPS 2025, 49 stars) works on LLaVA-1.5-7B. Vision-OPD (276 stars) works on Qwen3.5-4B with only 6.2K training samples. These are relevant if self-distillation is in scope.

### Priority 6: Monitor code releases
Watch for:
- **LLaVA-CKD** — most promising no-code paper for your constraints (2×48GB GPUs, cascaded distillation)
- **TAID** — best VLM results (InternVL2-8B→2B) but missing VLM training code
- **Switch-KD** — CVPR-F 2026, small models (3B→0.5B), only inference code released so far
- **LLaVA-KD** — ICCV 2025, training code still marked TODO

---

## Notes on Methodology Gaps (FYP Research Opportunities)

Based on this search, several gaps emerged that could be FYP contributions:

1. **Hardware-constrained VLM KD benchmarking:** No paper systematically evaluates VLM KD methods under constrained hardware (4xA100 40GB). Most papers use 8-16x 80GB GPUs. A benchmark showing what's achievable on accessible hardware would be valuable.

2. **Cross-method comparison on identical hardware:** DistiLLM-2, CompoDistill, and Align-KD use very different distillation approaches (contrastive logit, attention, cross-modal feature). No paper compares them head-to-head on the same hardware/data/models.

3. **Cascaded distillation without 80GB GPUs:** LLaVA-CKD's cascaded approach (7B→3B→1.5B) is designed for smaller hardware but has no code. Implementing it on top of an existing framework (TinyLLaVA Factory or EasyDistill) is a concrete contribution.

4. **On-policy VLM distillation:** VA-OPD's visual-advantage reweighting and TAID's temporal interpolation are promising but have no VLM code. Adapting these LLM-level techniques to VLMs on constrained hardware is novel.
