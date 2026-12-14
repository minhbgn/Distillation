# Paper Reading Log

**Purpose:** Master list of every paper touched during the FYP. One row per paper, flat and scannable.
**How to use:** Add a row when you read/skim a new paper. Update the Depth column if you revisit it later.

## Depth Key

| Code | Meaning | Time Spent |
|------|---------|------------|
| **Deep** | Full paper read, notes in `deep_reads/` | 3-6h |
| **Eval** | Read abstract + intro + results, checked repo, filled comparison table | 1-2h |
| **Skim** | Read abstract, checked if code exists, noted one-line takeaway | 10-30min |
| **Ref** | Referenced/cited but not read yet | — |

## Status Key

| Code | Meaning |
|------|---------|
| **SELECTED** | Chosen as baseline |
| **Eliminated** | Ruled out with documented reason |
| **Noted** | Idea noted for future reference |
| **Background** | Survey/foundational, not a candidate |

---

## Papers Read

| # | Paper | Venue | Date | Depth | Status | Key Takeaway |
|---|-------|-------|------|:-----:|--------|-------------- |
| **Phase 1 — Baseline Selection (Weeks 1-2)** |||||||
| 1 | KD Surveys (Xu 2024, Shinde 2025) | Various | Aug 14 | Skim | Background | Vocabulary grounding: logit/feature/relation KD, temperature, forward/reverse KL |
| 2 | DistiLLM-2 (Ko et al.) | ICML 2025 Oral | Aug 15 | Eval | Noted | Contrastive KD, 4xA100 explicit, VLM tested (LLaVA-7B→TinyLLaVA). Strong but VLM is secondary focus |
| 3 | LLaVA-MoD (Shu et al.) | ICLR 2025 | Aug 16 | Eval | Eliminated | MoE student, 16xA100 required — OOM on 4 GPUs per Issues page |
| 4 | GRACE (Chen et al.) | ICML 2026 | Aug 17 | Eval | **SELECTED** | KD+QAT unified via IB principle. Qwen2-VL 7B→2B. INT4 beats BF16 baseline |
| 5 | LLaVA-KD (Cai et al.) | ICCV 2025 | Aug 17 | Eval | Eliminated | Most "textbook" VLM-KD, but training code references local paths, 13 open issues |
| 6 | CompoDistill (Kim et al.) | ICLR 2026 | Aug 17 | Skim | Noted | Attention distillation for compositional reasoning. 4B teacher (small). 9 stars |
| 7 | Mini-InternVL (Gao et al.) | Visual Intelligence 2024 | Aug 17 | Skim | Noted | Vision encoder KD only (not full VLM pipeline). 10k stars parent repo |
| 8 | Align-KD (Feng et al.) | CVPR 2025 | Aug 17 | Skim | Noted | Cross-modal alignment at shallow layers. 7B→1.7B, MobileVLM-specific |
| 9 | EPIC (Wen et al.) | NeurIPS 2025 | Aug 17 | Skim | Noted | Self-distillation for token compression. No separate teacher needed |
| 10 | KDFlow (Zhang et al.) | arXiv 2025 | Aug 17 | Skim | Noted | VLM KD framework with colocate mode for constrained GPUs. 236 stars |
| 11 | Vision-OPD | arXiv 2026 | Aug 17 | Skim | Noted | Self-distillation, 6.2K samples, Qwen3.5-4B. 276 stars |
| **Phase 2 — GRACE Deep Study (Week 2+)** |||||||
| 12 | GRACE (Chen et al.) — deep read | ICML 2026 | Aug 21+ | Deep | **SELECTED** | → `deep_reads/grace.md` |
| | DKD (Zhao et al.) | CVPR 2022 | | Ref | Prereq | TCKD/NCKD decomposition — foundation for GDKD |
| | CKA (Kornblith et al.) | ICML 2019 | | Ref | Prereq | Representation similarity — foundation for RCKA |
| | LSQ (Esser et al.) | ICLR 2020 | | Ref | Prereq | Learned step-size quantization — foundation for GRACE QAT |
| | Information Bottleneck (Tishby et al.) | 2000 | | Ref | Prereq | Theoretical framework for adaptive IB controller |
| **Phase 3 — Token reduction / video adapter design** |||||||
| 13 | [LLMC+: Benchmarking Vision-Language Model Compression with a Plug-and-play Toolkit](https://arxiv.org/html/2508.09981v2) | arXiv 2025, v2 | Dec 10, 2026 | Skim | Background | Targeted §§2.3/3.4 and Tables 6–7 plus pinned toolkit source inspection: temporal segmentation and reduction are separate; realized retention and selector cost matter. [Design/source mapping](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/static_pilot_review_and_video_design_20261210.md#llmc-literature-and-implementation-lessons). Agent-assisted reading; no new reproduction. |
| 14 | [FastVID: Dynamic Density Pruning for Fast Video Large Language Models](https://arxiv.org/abs/2503.11187v3) | NeurIPS 2025 | Dec 10, 2026 | Skim | Noted | Abstract plus LLMC implementation inspected: temporal segments and salient/context feature aggregation inform bookkeeping. FastVID is distinct from FastV; inspected LLMC path requires LLaVA-OneVision/SigLIP/FP16, so it is not a direct BF16 Qwen3-VL adapter. No implementation or benchmark expansion selected. |

---

## Papers to Watch (no code yet, monitor for release)

| Paper | Venue | Why Watch |
|-------|-------|-----------|
| LLaVA-CKD | arXiv 2026 | Cascaded KD (7B→3B→1.5B), 2x48GB GPUs. No code, depends on LLaVA-KD |
| TAID (Sakana AI) | arXiv 2025 | Best VLM results (InternVL2-8B→2B). VLM training code missing, only LLM code |
| Switch-KD | CVPR-F 2026 | Small models (3B→0.5B), only inference code released |
| LLaVA-KD | ICCV 2025 | Training code still marked TODO |
