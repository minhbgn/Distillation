# Deep Read: GRACE (ICML 2026)

**Paper:** Gated Relational Alignment via Confidence-based Distillation for Efficient VLMs
**Authors:** Yanlong Chen, Amirhossein Habibian, Luca Benini, Yawei Li
**arXiv:** https://arxiv.org/abs/2601.22709
**Repo:** https://github.com/ForeverBlue816/GRACE
**Date started:** 2026-08-21
**Detailed technical analysis:** `plans/2_reproduction_plan.md` Section 1

---

## One-Line Summary

Unifies KD + QAT under an Information Bottleneck framework; INT4 student surpasses BF16 baseline via confidence-gated logit KD, relational visual token alignment, and adaptive loss balancing.

## Two Paths

- **Path A (KD only):** BF16 student, distillation via GDKD + RCKA + adaptive IB controller
- **Path B (KD + QAT):** INT4/INT8 student, adds group-wise LSQ to Path A

## Three Components

1. **GDKD** — Decoupled KD (TCKD + NCKD) with confidence gating via teacher entropy. Suppresses noisy supervision from uncertain teacher predictions.
2. **RCKA** — CKA on visual token Gram matrices from penultimate LLM layer. Transfers visual reasoning patterns without needing projection layers (works across different hidden dims).
3. **Adaptive IB Controller** — Dual ascent on Lagrangian relaxation of constrained optimization. Dynamically adjusts β (KD weight) via EMA-smoothed feedback loop.

## Key Results

| Config | Avg Accuracy | vs Baseline |
|--------|:-----------:|:-----------:|
| Qwen2-VL 7B→2B BF16 (KD only) | 69.2% | +5.2% |
| Qwen2-VL 7B→2B INT4 (KD+QAT) | 68.0% | +4.0% |
| Qwen3-VL 8B→2B BF16 (KD only) | 76.7% | +9.4% |

## Prerequisites to Understand

| Concept | Paper | Status | Notes |
|---------|-------|:------:|-------|
| DKD decomposition | Zhao et al., CVPR 2022 | [ ] | |
| CKA / HSIC | Kornblith et al., ICML 2019 | [ ] | |
| LSQ | Esser et al., 2019 | [ ] | |
| Information Bottleneck | Tishby et al., 2000 | [ ] | |

## Observations & Questions

(Fill in during deep read)

- 
- 

## Gaps / Potential Improvements

(Fill in during deep read and codebase study)

- 
- 

## My own notes / understanding of the paper

- 
