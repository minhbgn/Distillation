# Reading guide: QAT, visual-token reduction and distillation

Prepared 2026-10-05. Read alongside [the experiment proposal](3_llmc_grace_proposal.md). Sources below are papers, author repositories, university materials and framework-maintainer documentation. Suggested durations are personal study blocks, not measured video lengths. Results claimed by papers have not been reproduced locally.

**Priority update, 2026-10-12:** the first integration target is the completed **576-cap / 4,096-total-token QAT W4** configuration. Learn toolkit usage and token selection first, then quantization/export arithmetic and the sequential-versus-joint QAT comparison. KD readings are conditional on a later GRACE extension; alternative pruning/sparse-attention study follows the result-based branches in the proposal.

## Start before implementation: approximately three focused sessions

| Resource | Why it matters here | Concrete output from reading |
| --- | --- | --- |
| [LLMC+ v2](https://arxiv.org/html/2508.09981v2), Sections 3–5; [official toolkit](https://github.com/ModelTC/LightCompress) and [token-reduction documentation](https://llmc-en.readthedocs.io/en/stable/advanced/token_reduction.html) | Establish the reproduction target and method/placement vocabulary. | A manifest of the selected table cells, model revisions, budgets, metrics and configuration differences. |
| [FastV: An Image is Worth 1/2 Tokens After Layer 2](https://arxiv.org/abs/2403.06764) | Attention-guided inference pruning; distinguish its original recipe from LLMC+'s controlled comparison. | Draw where scores are collected, where tokens disappear, and which costs remain. |
| [DART: Stop Looking for Important Tokens…](https://arxiv.org/abs/2502.11494); [author code](https://github.com/ZichenWen1/DART) | Similarity/duplication-based selection provides a contrasting mechanism. The author repository includes Qwen2/2.5-VL paths; that does not certify Qwen3-VL. | Explain the selection rule and why it does or does not require materialized attention weights. |
| [DivPrune](https://arxiv.org/abs/2503.02175), optional mathematical alternative | Formulates selection using max-min diversity. | Write the subset objective and distinguish diversity from task relevance. A diverse set can still omit answer-critical detail. |

Spend about 60–90 minutes per session. Finish with a local toolkit usage guide and a sketch of the QAT W4/selector computation before training integration. Add the teacher path only if the KD extension is selected.

## First training/evaluation wait: quantization and its gradients

- Watch MIT EfficientML [Lecture 5: Quantization I](https://www.youtube.com/watch?v=ymAzUz3qlIA) and [Lecture 6: Quantization II](https://www.youtube.com/watch?v=wrcgWm_nUeE). The [official course page](https://hanlab.mit.edu/courses/2024-fall-65940) supplies slides and also a knowledge-distillation lecture. Focus first on representations, scale/zero point, clipping, PTQ versus QAT, and hardware cost.
- Read [Learned Step Size Quantization](https://arxiv.org/abs/1902.08153). Derive a groupwise round/clamp/dequantize function, identify the straight-through surrogate and scale-gradient normalization, then compare those choices with GRACE's actual implementation. Calling something “LSQ-style” does not guarantee identical gradients.
- Read the maintainer blog [Quantization-Aware Training for Large Language Models with PyTorch](https://pytorch.org/blog/quantization-aware-training/) and the newer [TorchAO QAT discussion](https://pytorch.org/blog/quantization-aware-training-in-torchao-ii/). Use these to understand fake quantization, conversion and serving; library examples are conceptual references, not a recommendation to change your training stack now.
- Read [GPTQ](https://arxiv.org/abs/2210.17323) for layer reconstruction and approximate second-order sensitivity. Connect the activation second moment to `||E X||_F^2` in the proposal.

**Exercise:** choose a scalar weight and adapter update for which `Q(W)+delta` differs from `Q(W+delta)`. Explain why both methods sharing an exporter does not ensure equal export damage. Then list which tensors and logits would test this in the current checkpoints.

## Optional KD extension: what can actually be transferred after pruning?

- [Decoupled Knowledge Distillation](https://arxiv.org/abs/2203.08679): derive target versus non-target components; distinguish DKD's component coefficients from GRACE's outer adaptive coefficient.
- [Similarity of Neural Network Representations Revisited / CKA](https://proceedings.mlr.press/v97/kornblith19a.html): study centering and normalization. Different hidden dimensions are permitted, but examples/tokens still need corresponding rows.
- [GRACE](https://arxiv.org/abs/2601.22709): revisit the objective only after the above. Map each term and controller update to the pinned source, including masks, next-token shifting, warmup, stop-gradient and accumulation timing.
- [Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782): use the gradient-conflict concept to design diagnostics. This is not a proposal to add PCGrad before measuring whether there is a problem.

**Exercise:** for a student retaining indices I from N visual tokens, derive the two same-size centered Gram matrices from `H_S` and `H_T[I]`. Explain what that loss cannot preserve. Separately map teacher and student logits for each answer token when their visual sequence lengths differ. Identify how using ground-truth answer tokens to score image tokens during training would create an inference mismatch.

## Next wait: selection, merging and information constraints

- [Token Merging: Your ViT But Faster](https://arxiv.org/abs/2210.09461): understand token mass and matching. It also studies training with merging, but results on ViTs are not evidence that the same strategy will preserve Qwen3-VL's multimodal positions and relations.
- [MIT 6.441 information-theory notes](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/5d8f16adc3385c9ff2975b121bd620e4_MIT6_441S16_course_notes.pdf): read the lossy compression/rate-distortion sections selectively.
- [The Information Bottleneck Method](https://arxiv.org/abs/physics/0004057): understand preserving target-relevant information while compressing a representation.

**Exercise:** formulate task loss minimization subject to measured latency and memory constraints. Decide which quantities you can measure, which are proxies, and which mutual-information claims cannot be estimated from CE/CKA alone. Explain why fewer tokens and lower weight bit width are different constraints rather than interchangeable units of “information.” Derive the top-k margin stability condition under bounded score perturbations.

## Read before making a novelty claim

| Paper | Relevant reported mechanism | How it differs from our proposed test |
| --- | --- | --- |
| [QAPruner](https://arxiv.org/abs/2604.02816), April 2026 preprint | Combines semantic token scores with simulated quantization error/outlier sensitivity, including aggressive low-bit activation settings. | PTQ-oriented selection is not the same experiment as training attention LoRA and selected weight scales with CE-only QAT (KD is optional). Its outlier explanation must be tested in weight-only QAT rather than assumed. |
| [QUOTA: Towards Joint Quantization and Token Pruning of VLMs](https://arxiv.org/abs/2604.17320), April 2026 preprint | Uses low-bit calibration signals for layerwise token allocation and selection under W4A4 with quantized cache. The inspected abstract says code will be released. | Deployment/calibration consistency is relevant; available code, exact baselines and transfer to our setting need verification before committing to reproduction. |
| [P4Q](https://arxiv.org/abs/2609.34867), September 28, 2026 preprint | Couples quantization-conditioned feature selection with calibration on retained-token inputs. | Particularly close motivation for pruning-aware adaptation, but PTQ calibration differs from the proposed limited-budget joint QAT from the shared SFT initialization. Read the full method and evaluation before asserting novelty. |
| [SQAP-VLA](https://arxiv.org/abs/2509.09090), adjacent-domain reading | Co-designs training-free quantization and pruning for vision-language-action models. | Useful interaction evidence; robot policy success is a different endpoint from VQA and cannot validate our hypotheses directly. |

These sources establish related-work overlap, not that any method's claimed gains are guaranteed or independently verified. Venue/acceptance is not established here for the newer preprints. Do not broaden the initial reproduction to all of them. Build a compact comparison of precision (weights/activations/cache), pruning location, selector, calibration/training, teacher, budget and measured deployment backend.

## A repeatable learning routine

For each 60–90-minute block, write one page containing: the claim; assumptions; a derivation or worked example; the exact code component it concerns; one observable prediction; and a result that would disprove your explanation. Keep three labels distinct: mathematical identity, authors' empirical result, and our untested hypothesis.

Suggested first deliverables: (1) reproduction manifest and toolkit usage guide, (2) quantization/export arithmetic note, (3) QAT W4/reducer integration diagram. A retained-token KD/CKA diagram belongs to the optional KD extension. If the sparse-attention branch is selected, study sparse connectivity versus token removal, causal layouts and sparse-kernel overhead relative to our dense FlashAttention 2 baseline. Later job waits can cover information bottleneck and related-work comparison. This moves enough theory ahead of implementation to shape the experiment while retaining deeper study during execution.
