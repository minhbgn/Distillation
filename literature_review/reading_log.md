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
| 13 | [LLMC+: Benchmarking Vision-Language Model Compression with a Plug-and-play Toolkit](https://arxiv.org/html/2508.09981v2) | arXiv 2025, v2 | Dec 10 and 28, 2026 | §§2.3, 3.4, 5 and Figure 3 | Background | Temporal segmentation and reduction are separate. [Design/source mapping](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/static_pilot_review_and_video_design_20261210.md#llmc-literature-and-implementation-lessons). Figure 3 shows 1.62× incremental prefill speedup from W8A8 language layers after token reduction on LLaVA-NeXT-7B. The 2.54× includes pruning and vision INT8. |
| 14 | [FastVID: Dynamic Density Pruning for Fast Video Large Language Models](https://arxiv.org/abs/2503.11187v3) | NeurIPS 2025 | Dec 10, 2026 | Skim | Noted | Abstract plus LLMC implementation inspected: temporal segments and salient/context feature aggregation inform bookkeeping. FastVID is distinct from FastV; inspected LLMC path requires LLaVA-OneVision/SigLIP/FP16, so it is not a direct BF16 Qwen3-VL adapter. No implementation or benchmark expansion selected. |
| 15 | [FastV](https://github.com/pkunlp-icler/FastV#latency-test) | ECCV 2024 | Dec 17, 2026 | Code review | Noted | The latency procedure physically drops tokens. A1 static compacts the sequence. Dynamic prefix replay is a separate local experiment. |
| 16 | [DART](https://arxiv.org/html/2502.11494v1) | arXiv 2025 | Dec 17, 2026 | Code review | Noted | The [reference](https://github.com/ZichenWen1/DART/blob/0c888673198b0f2784053a5686f95a519ceef209/Qwen2_5-VL/Qwen2_5VL_DART/modeling_qwen2_5_vl_self.py#L1343-L1359) reuses layer keys and gathers retained positions directly. A1 recomputes keys and processes singleton groups. |
| 17 | [SparseVLM](https://arxiv.org/html/2410.04417v2) | arXiv 2024 | Dec 17, 2026 | Method and code review | Noted | The rank rule and the [released schedules](https://github.com/Gumpest/SparseVLMs/blob/b9619e61a6f840d7aa9817eadd68bb5e84ce7b95/llava/model/language_model/score.py#L5-L32) differ. A1 fixed computes rank as a diagnostic. [Runtime review](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/w4_w8_runtime_review_20261217.md). |
| 18 | [P4Q](https://arxiv.org/abs/2609.34867) | arXiv 2026 | Dec 21, 2026 | Abstract | Noted | Quantization-aware visual selection and calibration on retained tokens. Compare with the proposed training intervention. |
| 19 | [Towards Joint Quantization and Token Pruning of Vision-Language Models](https://arxiv.org/abs/2604.17320) | arXiv 2026 | Dec 21, 2026 | Abstract | Noted | QUOTA uses low-bit calibration to allocate layer budgets under W4A4 with a quantized KV cache. |
| 20 | [QAPruner](https://arxiv.org/abs/2604.02816) | arXiv 2026 | Dec 21, 2026 | Abstract | Noted | Combines quantization sensitivity and semantic scores in a post-training quantization setting. Check relevance to weight-only QAT. |
| 21 | [Rescuing Your Pruning](https://arxiv.org/abs/2610.33688) | arXiv 2026 | Dec 21, 2026 | Abstract | Noted | Direct recovery study. Check adaptation controls and encoder cost before interpreting decoder speedups. |
| 22 | [DUET-VLM](https://arxiv.org/abs/2602.18846) | CVPR 2026 | Dec 21, 2026 | Abstract | Noted | Training with two stages of visual reduction already covers adaptation to pruned image and video inputs. |
| 23 | [LearnPrunerV2](https://arxiv.org/abs/2610.36986) | arXiv 2026 | Dec 21, 2026 | Abstract | Noted | Learned token importance with fixed layer budgets motivates a strong fixed-schedule control for routing. |
| 24 | [SmoothQuant](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=7) | ICML 2023 | Dec 24 and 28, 2026 | Abstract and §5.3 | Noted | Training-free W8A8 via activation smoothing. Larger OPT models benefited more in the A100 PyTorch context test. O3 and batch four differ from V3. Compatibility with learned group scales and Qwen video quality remains open. |
| 25 | [Give Me BF16 or Give Me Death?](https://aclanthology.org/2025.acl-long.1304/) | ACL 2025 | Dec 28, 2026 | Abstract and Tables 5–6 | Background | Synchronous latency and asynchronous throughput can favor different quantization formats. Check GPU count before comparing results. |
| 26 | [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) | arXiv 2023 | Dec 28, 2026 | Abstract | Background | KV memory efficiency can increase serving throughput by allowing more simultaneous requests. V3 uses direct operators at batch one. |
| 27 | [Rethinking Small VLM Quantization](https://arxiv.org/abs/2607.08029) | arXiv 2026 | Dec 28, 2026 | §4.3 and Appendix F | Background | Qwen3-VL-2B INT4 decode time varied across BitsAndBytes and AWQ on Jetson. Different hardware and workload from A100 video prefill. |
| 28 | [MARLIN](https://arxiv.org/pdf/2408.11743#page=9) | arXiv 2024 | Dec 28, 2026 | Figures 1, 10–11 and kernel evaluation | Background | INT4 weight-only layers approach the 3.87× bandwidth limit for favorable shapes at low batch sizes. The advantage falls as the same weights serve more rows. |
| 29 | [QServe](https://arxiv.org/pdf/2405.04532#page=3) | arXiv 2024 | Dec 28, 2026 | §3.1 and kernel fusion | Background | Models compute and bandwidth limits separately. Fuses activation conversion into preceding normalization and activation kernels. Its W4A8KV4 deployment differs from the V3 W8A8 projections. |
| 30 | [Gamer](https://arxiv.org/abs/2611.18397) | arXiv 2026 | Dec 29, 2026 | §5, Appendix C, Figure 19 and repository | Background | Qwen3-VL-8B INT8 W8A8 client speedup on A800 changes from 1.191× at TP1 to 0.944× at TP4. [EXP-025V review](../plans/exp025v_followup_20261229.md) distinguishes streaming from independent video requests. |
| 31 | [SPHQuant](https://arxiv.org/abs/2609.24875) | arXiv 2026 | Dec 29, 2026 | Table 3 and repository | Background | Qwen3-VL-8B-Instruct W2A16 achieved 3.06× BF16 decoding throughput on RTX A6000 with specialized kernels. No W8A8 prefill comparison. |
| 32 | [ProQuant](https://arxiv.org/abs/2611.08216) | arXiv 2026 | Dec 29, 2026 | Appendix E.2 and E.4 | Background | Qwen3-VL-2B W8A8 prefill stayed near parity while decode reached 2× in a custom accelerator study combining measured chip behavior with simulated DRAM. |

---

## Papers to Watch (no code yet, monitor for release)

| Paper | Venue | Why Watch |
|-------|-------|-----------|
| LLaVA-CKD | arXiv 2026 | Cascaded KD (7B→3B→1.5B), 2x48GB GPUs. No code, depends on LLaVA-KD |
| TAID (Sakana AI) | arXiv 2025 | Best VLM results (InternVL2-8B→2B). VLM training code missing, only LLM code |
| Switch-KD | CVPR-F 2026 | Small models (3B→0.5B), only inference code released |
| LLaVA-KD | ICCV 2025 | Training code still marked TODO |
