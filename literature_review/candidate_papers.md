# Baseline Candidate Papers — First-Tier Filter Results

**Generated:** 2026-08-14 (Week 1)
**Purpose:** Claude-assisted first-pass triage following Section 4.1 of `initialization_plan.md`
**Next step:** Human skim and evaluation per [4.1 Fast Triage] and [4.2 Repo Comparison Rubric], then select 5–7 candidates for deep read.

---

## How to Read This Document

Papers are grouped into tiers by how well they match your baseline selection criteria:

| Tier | Meaning | Your action |
|------|---------|-------------|
| **Tier 1** | VLM KD, code available, plausible on 4×A100 | **Deep read candidates** — evaluate with Section 4.2 rubric |
| **Tier 2** | VLM KD but significant caveats (no code yet, high GPU, low stars) | **Quick skim** — monitor for code release or adaptation feasibility |
| **Tier 3** | LLM-only KD with strong code and community; adaptable to VLMs | **Quick skim** — consider if Tier 1 pool is too thin |
| **Tier 4** | Quick-skim only (no code, wrong modality, too old, training-free) | **Note the idea, move on** |
| **Reference** | Surveys, curated lists, toolkits | **Background reading** |

For each paper, ✅/⚠️/❌ flags indicate:
- **Code**: ✅ = training code released, ⚠️ = partial/coming soon, ❌ = none
- **Hardware**: ✅ = fits 4×A100, ⚠️ = likely fits with adjustments, ❌ = exceeds 4×A100
- **VLM**: ✅ = directly targets VLMs, ⚠️ = tested on VLM but not primary focus, ❌ = LLM-only

---

## TIER 1: Strong Baseline Candidates

These papers directly address VLM distillation with teacher-student setups, have released training code, and plausibly fit on 4×A100. **These are your deep-read candidates.**

---

### 1. DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs
| Field | Value |
|-------|-------|
| **Authors** | Jongwoo Ko, Tianyi Chen, Sungnyun Kim, et al. (KAIST AI, Microsoft) |
| **Venue/Year** | **ICML 2025 Oral (top 1%)** |
| **arXiv** | https://arxiv.org/abs/2503.07067 |
| **GitHub** | https://github.com/jongwooko/distillm-2 |
| **Stars / Forks** | ~70 / 8 |
| **Code** | ✅ Full training configs for 2×A100 and 4×A100 |
| **Hardware** | ✅ **Explicitly designed for 2–4×A100** |
| **VLM** | ⚠️ Tested on VLM: LLaVA-1.5-7B → TinyLLaVA-1.4B (+4.61% on VLM benchmarks) |
| **Teacher→Student** | Qwen2.5-7B → Qwen2.5-1.5B/0.5B (LLM); LLaVA-1.5-7B → TinyLLaVA-1.4B (VLM) |
| **Method** | Contrastive distillation — simultaneously increases teacher response likelihood and decreases student response likelihood. Extends DistiLLM (ICML 2024) with contrastive loss. |
| **Why consider** | Top venue (ICML Oral), hardware match is perfect (4×A100 explicit), VLM results demonstrated, builds on well-tested DistiLLM codebase. Predecessor DistiLLM has 267 stars. |
| **Concerns** | Primary focus is text LLMs; VLM extension is secondary. Lower star count on the v2 repo. |

---

### 2. LLaVA-MoD: Making LLaVA Tiny via MoE Knowledge Distillation
| Field | Value |
|-------|-------|
| **Authors** | Fangxun Shu, Yue Liao, Le Zhuo, et al. |
| **Venue/Year** | **ICLR 2025** |
| **arXiv** | https://arxiv.org/abs/2408.15881 |
| **GitHub** | https://github.com/shufangxun/LLaVA-MoD |
| **Stars / Forks** | ~227 / 17 |
| **Code** | ✅ Training + eval code released Dec 2024, documented in `TRAIN_EVAL.md` |
| **Hardware** | ⚠️ Paper reports 16×A100, ~960 GPU hours total. Small student (0.5B/1.8B MoE) may adapt to 4×A100 with DeepSpeed/gradient checkpointing. |
| **VLM** | ✅ Directly targets VLM distillation |
| **Teacher→Student** | Qwen-1.5-7B teacher → Qwen-1.5-0.5B/1.8B student with sparse MoE (2B activated params) |
| **Method** | Two-phase: (1) Mimic Distillation via KL divergence, (2) Preference Distillation via DPO. Sparse MoE injected into student LLM backbone. Uses only 0.3% training data, 23% trainable params. |
| **Why consider** | Top venue (ICLR), highest stars among pure VLM-KD papers, strong results (surpasses Qwen-VL-Chat-7B by 8.8%), same-family distillation (Qwen→Qwen). |
| **Concerns** | 16×A100 in paper — need to verify if reducible to 4×A100. MoE architecture adds complexity vs. dense distillation. |

---

### 3. GRACE: Gated Relational Alignment via Confidence-based Distillation for Efficient VLMs
| Field | Value |
|-------|-------|
| **Authors** | Yanlong Chen, Amirhossein Habibian, Luca Benini, Yawei Li |
| **Venue/Year** | **ICML 2026** |
| **arXiv** | https://arxiv.org/abs/2601.22709 |
| **GitHub** | https://github.com/ForeverBlue816/GRACE |
| **Stars / Forks** | ~219 / 5 |
| **Code** | ✅ Full training pipeline: BF16 SFT, QAT-only, full GRACE, SLURM scripts |
| **Hardware** | ⚠️ Paper uses 16×A100 (64GB) across 4 nodes. May be adjustable to 4×A100 with smaller batch/gradient accumulation. |
| **VLM** | ✅ Directly targets VLMs |
| **Teacher→Student** | Qwen2-VL-7B → Qwen2-VL-2B (INT4); also LLaVA-1.5-13B → 7B (INT4); **newest version: Qwen3-VL-8B → Qwen3-VL-2B** |
| **Method** | Unifies KD + quantization-aware training (QAT) under Information Bottleneck principle. Three components: confidence-gated decoupled KD, relational centered kernel alignment, group-wise learned step-size quantization. INT4 student surpasses FP16 baselines. |
| **Why consider** | Most recent top venue (ICML 2026), directly combines KD with quantization (aligns perfectly with your Phase 4 goal of compression-during-distillation), uses Qwen-VL family (ideal for your setup), exceptional results (2B INT4 beats 8B FP16). |
| **Concerns** | 16×A100 originally — needs verification for 4×A100. Very recent (2026) so less community validation. |

---

### 4. CompoDistill: Attention Distillation for Compositional Reasoning in Multimodal LLMs
| Field | Value |
|-------|-------|
| **Authors** | Jiwan Kim, Kibum Kim, Sangwoo Seo, Chanyoung Park |
| **Venue/Year** | **ICLR 2026** |
| **arXiv** | https://arxiv.org/abs/2510.12184 |
| **GitHub** | https://github.com/ptkjw1997/CompoDistill |
| **Stars / Forks** | ~9 / 0 |
| **Code** | ✅ 3-stage pipeline scripts (dpt.sh, dft.sh, sft.sh) |
| **Hardware** | ✅ Designed for 4×/8× 48GB GPUs — **compatible with 4×A100-80GB** |
| **VLM** | ✅ Directly targets VLM compositional reasoning |
| **Teacher→Student** | LLaVA-4B (SigLIP + Qwen1.5-4B) → 2B student (SigLIP + Qwen1.5-1.8B) |
| **Method** | Aligns student's visual attention with teacher's to improve compositional reasoning. Achieves CR performance competitive with 4B models at 2B scale. |
| **Why consider** | Hardware fits perfectly (4× 48GB explicit), top venue (ICLR 2026), training code released, Qwen backbone (your target family). |
| **Concerns** | Very low star count (9), very new, teacher is only 4B (not 7-8B as in your target). Narrow focus on compositional reasoning rather than general VLM capability. |

---

### 5. LLaVA-KD: A Framework of Distilling Multimodal Large Language Models
| Field | Value |
|-------|-------|
| **Authors** | Yuxuan Cai, Jiangning Zhang, Haoyang He, Xinwei He, et al. |
| **Venue/Year** | **ICCV 2025** |
| **arXiv** | https://arxiv.org/abs/2410.16236 |
| **GitHub** | https://github.com/Fantasyele/LLaVA-KD |
| **Stars / Forks** | ~134 / 9 |
| **Code** | ⚠️ **Training code NOT YET released** (TODO in repo). Inference/eval code only. |
| **Hardware** | ⚠️ Used 8× NVIDIA L40s (~48GB each). Likely adaptable to 4×A100-80GB. |
| **VLM** | ✅ Directly targets VLM distillation — the most "textbook" VLM KD paper |
| **Teacher→Student** | 7B LLaVA teacher → Qwen1.5-0.5B / Qwen2.5-1.5B students with SigLIP vision encoder |
| **Method** | Three-stage: Distilled Pre-Training, SFT, Distilled Fine-Tuning. Introduces MDist (output distribution alignment) and RDist (visual token relationship transfer). Architecture-agnostic. |
| **Why consider** | Most cited pure VLM-KD paper, top venue (ICCV 2025), clean teacher-student framework, supports exact model pairs you want (Qwen 7B→0.5B/1.5B). Extended by LLaVA-CKD (2026). |
| **Concerns** | **Training code not released** — this is a significant blocker. 13 open issues. Monitor for code release. |

---

### 6. Align-KD: Distilling Cross-Modal Alignment Knowledge for Mobile VLMs
| Field | Value |
|-------|-------|
| **Authors** | Qianhan Feng, Wenshuo Li, Tong Lin, Xinghao Chen |
| **Venue/Year** | **CVPR 2025** |
| **arXiv** | https://arxiv.org/abs/2412.01282 |
| **GitHub** | https://github.com/fqhank/Align-KD |
| **Stars / Forks** | ~39 / 4 |
| **Code** | ✅ Training code on MobileVLM codebase (run.sh + start.py) |
| **Hardware** | ⚠️ Not stated; 7B→1.7B setup should fit on 4×A100. OOM warnings in issues. |
| **VLM** | ✅ Directly targets mobile VLM distillation |
| **Teacher→Student** | MobileVLM V2 7B → MobileVLM V2 1.7B |
| **Method** | Distills cross-modal alignment at shallow LLM layers. Unbalanced vision token enhancement based on text focus. +2.0 average on 6 benchmarks without architecture changes. |
| **Why consider** | CVPR 2025, clean 7B→1.7B setup, architecture-agnostic approach (no student architecture changes needed), focuses on what makes VLM distillation unique (cross-modal alignment). |
| **Concerns** | Lower star count (39), built specifically on MobileVLM (may need effort to adapt to Qwen-VL). |

---

### 7. EPIC: Efficient MLLMs via Progressive Consistency Distillation
| Field | Value |
|-------|-------|
| **Authors** | Zichen Wen et al. |
| **Venue/Year** | **NeurIPS 2025** |
| **arXiv** | https://arxiv.org/abs/2510.00515 |
| **GitHub** | https://github.com/ZichenWen1/EPIC |
| **Stars / Forks** | ~49 / 3 |
| **Code** | ✅ Training scripts (finetune_TCD.sh for multiple compression methods) |
| **Hardware** | ⚠️ Uses DeepSpeed ZeRO-3; GPU count not specified |
| **VLM** | ✅ Targets VLM token compression via self-distillation |
| **Teacher→Student** | Self-distillation (teacher and student share weights; no separate teacher model) |
| **Method** | Progressive learning with token consistency distillation (TCD) and layer consistency distillation (LCD). Decomposes perturbations along token-wise and layer-wise dimensions. |
| **Why consider** | NeurIPS 2025, self-distillation approach (no separate teacher needed, saves GPU memory), directly addresses visual token compression — complements LLMC+'s token reduction work. |
| **Concerns** | Self-distillation is a different paradigm from traditional teacher-student KD. May not align with mentor's "teacher-student" framing. |

---

### 8. Mini-InternVL: Flexible-Transfer Pocket Multimodal Model
| Field | Value |
|-------|-------|
| **Authors** | Zhangwei Gao, Zhe Chen, et al. (OpenGVLab / Shanghai AI Lab) |
| **Venue/Year** | 2024, Visual Intelligence (Springer) |
| **arXiv** | https://arxiv.org/abs/2410.16261 |
| **GitHub** | https://github.com/OpenGVLab/InternVL (parent repo) |
| **Stars / Forks** | ~10,100 / 788 (parent InternVL repo) |
| **Code** | ✅ SFT scripts, MPO training, RL training in parent repo |
| **Hardware** | ✅ Single 80GB A100 can load full model |
| **VLM** | ✅ Vision encoder distillation for VLMs |
| **Teacher→Student** | InternViT-6B → InternViT-300M (vision encoder); then pairs with Qwen2-0.5B / InternLM2-1.8B / Phi-3-mini for 1B/2B/4B VLMs |
| **Method** | KD from large vision encoder to small one, then modular assembly with small LLMs. Unified adaptation framework for domain transfer (autonomous driving, medical, remote sensing). 90% performance at 5% parameters. |
| **Why consider** | Highest parent-repo stars (10.1k), active maintenance, well-engineered codebase, MIT license, supports domain transfer. |
| **Concerns** | Distillation is only on the vision encoder, not the full VLM pipeline. Published in a less prominent venue. The "distillation" aspect is one component of a larger framework. |

---

## TIER 2: Promising but with Significant Caveats

These papers are relevant but have blockers (no training code, excessive GPU requirements, very low traction, or narrow focus). **Quick skim — note ideas, monitor for updates.**

---

### 9. MoVE-KD: KD for VLMs with Mixture of Visual Encoders
| Field | Value |
|-------|-------|
| **Venue** | CVPR 2025 | **Stars** | ~54 |
| **GitHub** | https://github.com/hey-cjj/MoVE-KD |
| **Code** | ✅ Pre-training + fine-tuning with DeepSpeed ZeRO-2 |
| **Hardware** | ⚠️ Not stated; likely 8×A100 (standard LLaVA pipeline). Student uses 7B/13B LLM backbone. |
| **VLM** | ✅ |
| **Why skim** | Multi-encoder distillation is a niche approach (distills visual encoders, not the LLM). Student uses 7B/13B backbone — not a small student. Lower traction (54 stars). |

### 10. VisPer-LM / OLA-VLM: Visual Embedding Distillation
| Field | Value |
|-------|-------|
| **Venue** | NeurIPS 2025 | **Stars** | ~74 |
| **GitHub** | https://github.com/SHI-Labs/VisPer-LM |
| **Code** | ✅ Multi-stage training scripts |
| **Hardware** | ❌ Originally 16× AMD MI300X 192GB — far exceeds 4×A100. |
| **VLM** | ✅ |
| **Why skim** | Innovative approach (distills visual perception into LLM layers), but GPU requirements are extreme. |

### 11. Switch-KD: Visual-Switch KD for VLMs
| Field | Value |
|-------|-------|
| **Venue** | CVPR 2026 | **Stars** | ~12 |
| **GitHub** | https://github.com/haoyi199815/Switch-KD |
| **Code** | ❌ Inference only — no training code released |
| **Hardware** | Unknown |
| **VLM** | ✅ Teacher 3B → Student 0.5B/1.5B (Qwen2.5-based) |
| **Why skim** | No training code. Very low stars. Interesting method (switches visual outputs into teacher's language pathway) — note the idea. |

### 12. VoCo-LLaMA: Vision Compression with LLMs
| Field | Value |
|-------|-------|
| **Venue** | CVPR 2025 | **Stars** | ~206 |
| **GitHub** | https://github.com/Yxxxb/VoCo-LLaMA |
| **Code** | ✅ Fine-tuning scripts |
| **Hardware** | ✅ 8×A100-40GB (adjustable batch size for fewer GPUs) |
| **VLM** | ✅ |
| **Why skim** | Vision token compression via attention distillation — not traditional teacher-student KD. More of a compression method that uses distillation internally. |

### 13. LLaVA-CKD: Bottom-Up Cascaded KD for VLMs
| Field | Value |
|-------|-------|
| **Venue** | arXiv 2026 (preprint) | **Stars** | N/A |
| **Code** | ❌ Extends LLaVA-KD codebase (which itself lacks training code) |
| **VLM** | ✅ |
| **Why skim** | Interesting cascaded approach (large→intermediate→small). No standalone code. Depends on LLaVA-KD releasing code first. |

### 14. LLAVADI: What Matters For Multimodal LLM Distillation
| Field | Value |
|-------|-------|
| **Venue** | arXiv 2024 | **Stars** | N/A |
| **Code** | ❌ Claimed but not found publicly |
| **VLM** | ✅ |
| **Why skim** | Systematic study of what matters in MLLM distillation — useful for understanding the design space. No runnable code. |

### 15. VLsI: Verbalized Layers-to-Interactions (NVIDIA)
| Field | Value |
|-------|-------|
| **Venue** | CVPR 2025 | **Stars** | N/A |
| **Code** | ❌ Not publicly released |
| **VLM** | ✅ Large VLM → 2B/7B students |
| **Why skim** | Layer-wise distillation using "verbalizers" — interesting method. No code available. |

### 16. EM-KD: Distilling Efficient MLLM with Unbalanced Vision Tokens
| Field | Value |
|-------|-------|
| **Venue** | AAAI 2026 | **Stars** | N/A |
| **Code** | ❌ Not found |
| **VLM** | ✅ |
| **Why skim** | Addresses a real problem (token count mismatch between teacher/student). No code. |

---

## TIER 3: LLM-Only KD with Adaptation Potential

These are strong LLM distillation papers with high community traction and solid code. They don't target VLMs directly, but their methods could be extended. **Quick skim for methodology — consider as baseline only if Tier 1 pool is insufficient.**

---

### 17. GKD (via HuggingFace TRL): On-Policy Distillation of Language Models
| Field | Value |
|-------|-------|
| **Venue** | ICLR 2024 (Google DeepMind) |
| **GitHub** | https://github.com/huggingface/trl (GKDTrainer + DistillationTrainer) |
| **Stars** | ~19,100 (TRL repo) |
| **Code** | ✅ Model-agnostic, vLLM teacher server support |
| **Hardware** | ✅ Flexible — runs on single GPU to multi-GPU |
| **VLM** | ❌ Text LLMs only, but model-agnostic framework |
| **Why note** | Highest community traction by far. Used in Gemma 2 training. GKDTrainer is the standard on-policy KD implementation. HuggingFace validation with Qwen3-4B → Qwen2.5-1.5B. |

### 18. DistiLLM: Towards Streamlined Distillation for LLMs
| Field | Value |
|-------|-------|
| **Venue** | ICML 2024 | **Stars** | ~267 |
| **GitHub** | https://github.com/jongwooko/distillm |
| **Code** | ✅ | **Hardware** | ✅ **"All experiments on 4×A100 40GB"** |
| **VLM** | ❌ Text LLMs only (VLM extension is in DistiLLM-2) |
| **Why note** | Predecessor to DistiLLM-2 (Tier 1 #1). Explicitly documents 4×A100 usage. Implements multiple baselines (SFT, SeqKD, MiniLLM, GKD) in one repo — useful for comparison. |

### 19. MiniLLM: Knowledge Distillation of Large Language Models
| Field | Value |
|-------|-------|
| **Venue** | ICLR 2024 (Microsoft/Tsinghua) | **Stars** | ~4,400 (LMOps parent) |
| **GitHub** | https://github.com/microsoft/LMOps/tree/main/minillm |
| **Code** | ✅ Full training scripts, integrated into TRL |
| **Hardware** | ⚠️ Paper used 16×V100; reducible for smaller models |
| **VLM** | ❌ Text LLMs only |
| **Why note** | Foundational reverse-KL method. Microsoft-backed, integrated into HuggingFace TRL. Highly cited. |

### 20. MiniPLM: Knowledge Distillation for Pre-Training LMs
| Field | Value |
|-------|-------|
| **Venue** | ICLR 2025 (Tsinghua) | **Stars** | ~79 |
| **GitHub** | https://github.com/thu-coai/MiniPLM |
| **Code** | ✅ | **Hardware** | ⚠️ Offline teacher — efficient |
| **VLM** | ❌ Pre-training KD for text LLMs |
| **Why note** | Offline teacher inference (compute-efficient). Cross-architecture KD (transformer→Mamba). Interesting "Difference Sampling" for data selection. |

### 21. DA-KD: Difficulty-Aware Knowledge Distillation
| Field | Value |
|-------|-------|
| **Venue** | ICML 2025 | **Stars** | N/A |
| **Code** | ❌ Not released |
| **Hardware** | Unknown |
| **VLM** | ❌ Text LLMs (LLaMA2-7B → 1.3B, Qwen2.5-7B → 1.5B) |
| **Why note** | Cited in LLMC+. Adaptive difficulty-based dataset selection for KD. Half training cost, surpasses teacher at 4.7× compression. No code limits usability. |

---

## TIER 4: Quick-Skim Only

| Paper | Venue | Why skimmed |
|-------|-------|-------------|
| **EfficientVLM** | ACL 2023 | VLM KD+pruning but older architecture (X-VLM, not decoder-based). 33 stars, 4 commits. |
| **CLIP-KD** | CVPR 2024 | CLIP-level distillation, not generative VLMs. 150 stars. |
| **PromptKD** | CVPR 2024 | CLIP prompt distillation, not generative VLMs. |
| **TinyCLIP** | ICCV 2023 | CLIP compression, not generative VLMs. 145 stars. |
| **MobileCLIP** | CVPR 2024 | CLIP multi-teacher distillation. 1,600 stars but wrong modality. |
| **COSMOS** | CVPR 2025 | Self-distillation for VL pre-training. Minimum 16×A100 — hardware fail. |
| **VLMCompression** | GCPR 2025 | Structural pruning + distillation recovery. 3 stars. |
| **VL2Lite** | CVPR 2025 | Task-specific KD from VLM to lightweight classifier. Wrong setup (not VLM→VLM). |
| **HKD4VLM** | ACM MM 2025 | Online distillation for hallucination detection. Niche focus, no code. |
| **MTA** | ACL 2026 | Multi-granular trajectory alignment. LLM-only, no code. |
| **SparseVLM** | ICML 2025 | Training-free token pruning — not KD. 273 stars. |
| **LLaVA-Mini** | ICLR 2025 | Modality pre-fusion, not KD. 575 stars. Good to know but different approach. |
| **Q-VLM** | NeurIPS 2024 | Post-training quantization, not KD. |
| **ShareGPT4V** | ECCV 2024 | Data distillation from GPT-4V — generates captions, not model KD. 16×A100. |
| **ShareGPT4Video** | NeurIPS 2024 | Video caption distillation from GPT-4V. ~1,100 stars but data-focused, not model KD. |

---

## Small VLM Frameworks (Not KD, but Useful Context)

These are not distillation papers but represent potential student architectures or comparison points:

| Project | Stars | What it is |
|---------|-------|-----------|
| **TinyLLaVA Factory** | ~1,000 | Modular framework for small VLMs. Supports Qwen/Phi/Gemma + CLIP/SigLIP. LoRA trainable on 1× RTX 3090. |
| **Bunny** | ~1,100 | Data-centric small VLMs. 3B model beats LLaVA-1.5-7B via better data. 8×A100. |
| **SmolVLM** | ~3,900 | HuggingFace compact VLMs (256M–2.2B). Full training pipeline. Apache 2.0. |
| **MiniCPM-V** | ~26,200 | Efficient MLLM design. 26k stars. LoRA fine-tuning on 2×V100. Not KD. |
| **FastVLM** | ~7,400 | Apple's efficient vision encoder. Inference only — no training code. |
| **MiniGPT-4** | ~25,600 | Frozen VLM with single trainable projection layer. 4×A100 for training. Stale repo (last commit Oct 2023). |

---

## KD Toolkits and Frameworks

These are general-purpose distillation tools, not single papers. Could serve as infrastructure for your baseline:

| Toolkit | Stars | VLM Support | Note |
|---------|-------|-------------|------|
| **HuggingFace TRL** | ~19,100 | ❌ (text LLM) | GKDTrainer + DistillationTrainer. Model-agnostic. vLLM teacher server. |
| **KDFlow** | ~236 | ✅ **Native VLM** | SGLang teacher + FSDP2 student. Cross-tokenizer, multi-teacher, LoRA. MIT license. Very new. |
| **EasyDistill** | ~449 | ⚠️ (MMKD module) | Alibaba toolkit. CLI-driven. MMKD for multimodal KD. DistilQwen published at ACL 2025. |
| **DistillKit** | ~1,000 | ❌ (text LLM) | Arcee AI. Production-ready. KL, JSD, TVD, ranking losses. |
| **DSKD** | ~64 | ❌ | Cross-tokenizer KD. Precursor to KDFlow. |

---

## Reference: Surveys and Curated Lists

### Surveys to read for background
| Survey | Year | VLM Coverage | Recommended Use |
|--------|------|-------------|-----------------|
| **"A Survey on Knowledge Distillation of LLMs"** (Xu et al.) arXiv:2402.13116 | 2024 | ❌ Text LLM | **Start here** — most comprehensive LLM KD survey |
| **"A Comprehensive Survey on Knowledge Distillation"** (Mansourian et al.) arXiv:2503.12067 | 2025 | ✅ VLM+LLM | 102-page survey covering all modalities including VLMs, TMLR 2025 |
| **"A Survey on Efficient Vision-Language Models"** (Shinde et al.) arXiv:2504.09724 | 2025 | ✅ Dedicated VLM KD section | **Best VLM-focused** efficiency survey |
| **"Gou et al. 2021"** — KD: A Survey | 2021 | ❌ | Foundational KD vocabulary (cited in LLMC+) |

### Curated GitHub lists
| List | Stars | Coverage |
|------|-------|----------|
| **Awesome-Knowledge-Distillation-of-LLMs** (Tebmer) | ~1,300 | 200+ LLM KD papers, multi-modality section, updated weekly |
| **Awesome-LLM-On-Policy-Distillation** (nick7nlp) | ~510 | 266 papers, VLM-specific OPD methods included |
| **Awesome-Efficient-LLM** (horseee) | ~2,000 | Broader efficiency focus, KD section included |
| **Awesome-Knowledge-Distillation** (dkozlov) | ~3,900 | General KD across all domains (1990–2026) |

---

## Recommended 5–7 Candidates for Deep Read

Based on the criteria alignment, here are the papers I'd recommend you evaluate first:

| Priority | Paper | Strongest signals |
|----------|-------|-------------------|
| **1** | **DistiLLM-2** | ICML 2025 Oral, **4×A100 explicit**, VLM tested, builds on proven codebase |
| **2** | **LLaVA-MoD** | ICLR 2025, highest VLM-KD stars (227), directly targets VLM, Qwen family |
| **3** | **GRACE** | ICML 2026, KD+QAT unified (your Phase 4 vision), Qwen-VL family, exceptional results |
| **4** | **LLaVA-KD** | ICCV 2025, most "textbook" VLM-KD, Qwen family — **but no training code yet** |
| **5** | **CompoDistill** | ICLR 2026, hardware fits (4× 48GB), Qwen backbone, training code released |
| **6** | **Mini-InternVL** | 10k stars parent repo, vision encoder KD, well-maintained, MIT license |
| **7** | **Align-KD** | CVPR 2025, clean 7B→1.7B setup, cross-modal alignment focus |

**Alternate if Tier 1 thins out:** DistiLLM (ICML 2024, 4×A100 explicit, 267 stars) or GKD via TRL (19k stars, model-agnostic).

---

## Notes for Your Triage

1. **Hardware verification needed:** LLaVA-MoD (16×A100) and GRACE (16×A100) report higher GPU counts. Check their repos' Issues/Discussions for community reports of running on fewer GPUs. Both use small students (0.5B–2B), so 4×A100-80GB may work with DeepSpeed ZeRO-3 and gradient checkpointing.

2. **Code release risk:** LLaVA-KD (#4) has no training code yet. If it releases code before your P1 deadline (~Week 4), it becomes the strongest candidate. Monitor the repo.

3. **Phase 4 alignment:** GRACE (#3) uniquely combines KD with quantization — this directly previews your Phase 4 goal of "compression-during-distillation." Even if not the baseline, it's essential reading for Phase 4 design.

4. **KDFlow toolkit:** Worth a quick look as infrastructure — it natively supports VLM distillation and could serve as the training framework regardless of which paper's method you implement.
