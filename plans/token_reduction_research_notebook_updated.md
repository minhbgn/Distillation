# Research Notebook — Token Reduction & Sparse Attention

**Purpose:** Capture research hypotheses, implementation considerations, and decision points while learning about visual token reduction and sparse attention. This is a living notebook, not a research proposal or a record of verified experimental findings.

**Context:** Qwen3-VL-2B student, Qwen3-VL-8B teacher, GRACE-style weight-only quantization-aware training (QAT), and W4A16 deployment. Existing CE-only QAT and GRACE-style QAT checkpoints provide useful starting points.

**Status convention:** `Idea` → `Planned` → `Testing` → `Supported / Not supported / Inconclusive`.

**Current implementation priority (2026-12-07):** [Entry 004](#entry-004--development-roadmap-from-sequential-compression-to-layer-wise-adaptive-compression) is the active Codex handoff and supersedes earlier sequencing suggestions. Start with Approach A1: inference-only visual pruning on existing QAT checkpoints (FastV → DART → SparseVLM). Produce a supervisor report before expanding scope. A bounded NSA feasibility study and pruning-aware QAT follow; the dynamic layer-wise framework is the long-term research goal.

---

## Entry 001 — Static vs. dynamic visual token pruning in multimodal reasoning

**Status:** Idea  
**Origin:** Discussion of FastV's last-query attention scoring and its KV-cache implementations.  
**Sources:** [FastV paper (ECCV 2024)](https://arxiv.org/abs/2403.06764), [FastV repository, Issue #14](https://github.com/pkunlp-icler/FastV/issues/14).

### 1. Observation and motivation

FastV ranks visual tokens using attention at an early decoder layer. A released implementation uses the attention from the last input query, averaged across attention heads. During prefill, that query is the final prompt token; during subsequent autoregressive decoding, it is the most recently generated token.

Different queries may require different visual evidence. With KV caching, however, the visual tokens physically removed during prefill have no deeper-layer key/value representations to retrieve later.

There are three relevant execution strategies:

| Strategy | Prefill | Subsequent decoding | Recover excluded visual tokens? |
|---|---|---|---|
| Uncached dynamic FastV | Prune early | Recompute the original sequence and rerank at each step | Yes, through recomputation |
| Full-cache dynamic selection | Keep full visual KV cache | Select a temporary subset for attention at each step | Yes, from the full cache |
| Static FastV with pruned KV cache | Prune once; cache only retained tokens in deeper layers | Reuse the same retained subset | Not directly in deeper layers, without recomputation or additional stored state |

```mermaid
flowchart TD
    X[Image + question] --> E[Early decoder layers: all visual tokens]
    E --> R[Rank visual tokens]
    R --> S[Static: keep V1, V3, V5]
    S --> C[Deeper layers: reduced KV cache]
    C --> Y1[Generate first answer token]
    Y1 --> Y2[Decode using same visual subset]
    Y2 --> Y3[Continue reasoning with same subset]
    E --> F[Alternative: full prefill and full KV cache]
    F --> D1[Decode: select V2, V4, V6]
    D1 --> D2[Next step: select V1, V4, V5]
```

The subsets above are illustrative. In the full-cache dynamic alternative, the first answer token is produced with full prefill, so its comparison with static pruning also includes a difference in prefill computation. Dynamic cached selection is not mathematically equivalent to uncached dynamic pruning: their historical hidden states and caches can differ.

### 2. Research hypothesis

**H1 — Task-dependent pruning robustness:** At a matched visual-token retention budget, static visual token pruning may cause a larger quality degradation on tasks requiring extended, multi-step visual reasoning than on immediate-answer visual question answering (VQA).

**H2 — Benefit of dynamic access:** If later reasoning steps require visual evidence not retained during prefill, dynamically selecting from a larger visual-token pool may recover some of the performance lost under static pruning.

**Mechanistic intuition:** A last-prompt query can provide a useful relevance signal for the first answer token. It need not anticipate all the evidence required by later reasoning steps. For example, solving a geometry problem may involve recognizing a right angle, reading side lengths, then examining an unknown angle or length. Static pruning commits to one visual subset before these steps unfold.

**Important counterarguments:**

- The last prompt token has access to the whole question and may already identify the necessary evidence.
- The surviving tokens and text hidden states may carry information from discarded visual tokens.
- In standard late-layer static FastV, early layers retain the full visual KV cache; later queries can still access visual information there.
- Dynamic attention rankings may be noisy or redundant, and changing the selected set does not guarantee improved reasoning.
- Output length is not equivalent to reasoning depth. Long answers may simply be verbose, while a short multiple-choice answer may require substantial reasoning.

**What would weaken or falsify H1/H2?** Static pruning is equally robust across task types after controlling for difficulty and budget; or dynamic selection provides no consistent quality recovery despite access to the larger cache. A null result is useful evidence against this proposed mechanism, subject to the tested setup.

### 3. Minimal experiment (before developing a new method)

Start with inference-only pruning on existing checkpoints rather than implementing a trainable selector immediately.

| Factor | Initial choices |
|---|---|
| Checkpoint | BF16 student; W4A16 CE-QAT; W4A16 GRACE-QAT if available |
| Visual retention | 100% (no pruning), 75%, 50%, 25% |
| Pruning policy | Static FastV; uniform or random pruning as a control |
| Pruning location | A fixed early decoder layer, verified for Qwen3-VL |
| Task groups | Immediate-answer VQA; multi-step visual reasoning; optionally long-video reasoning |
| Generation | Same prompt template, decoding settings and maximum output budget within each comparison |

Candidate benchmarks to consider: VQAv2 or GQA for immediate-answer tasks; MathVista, MathVerse or selected visually grounded reasoning subsets of MMMU for multi-step tasks. Video benchmarks can be considered separately. These are candidates, not verified classifications of every example, nor confirmed compatible with the current evaluation harness.

Where feasible, use the same questions with direct-answer and reasoning-first prompts, and report both. This helps distinguish answer format from underlying task difficulty, although prompting can itself change model behavior. Record actual generated length rather than relying on maximum generation length.

#### Measurements

- Task accuracy/score and drop from the same checkpoint's full-token baseline; report per benchmark and per task group.
- Generated token count; inspect truncation, reasoning errors and loss of visual evidence.
- Time to first token (TTFT), prefill latency, decode throughput or inter-token latency, end-to-end latency, peak GPU memory, and actual per-layer visual KV-cache length.
- If adding dynamic pruning: per-step retained subsets, subset overlap (Jaccard similarity), and whether recovered visual tokens appear relevant to corrected answers.
- Use matched samples, fixed seeds where applicable, GPU warm-up, synchronization, repeated timing runs, and paired uncertainty estimates where practical.

For checkpoint `c`, policy `p`, task group `g` and retention `r`, define the absolute quality loss (in percentage points for accuracy):

$$
D(c,p,g,r)=A(c,\mathrm{full},g)-A(c,p,g,r).
$$

A task-group interaction of interest is:

$$
\Delta D=D(c,\mathrm{static},\mathrm{long},r)-D(c,\mathrm{static},\mathrm{immediate},r).
$$

Positive values are consistent with H1, but cross-benchmark differences in task difficulty, metrics and baseline accuracy can confound interpretation. Prefer matched task subsets and report uncertainty instead of interpreting a positive value alone as causal evidence.

---

## Entry 002 — Integrating static FastV into GRACE QAT

**Status:** Idea / implementation consideration  
**Sources:** [GRACE paper](https://arxiv.org/abs/2601.22709), [FastV paper](https://arxiv.org/abs/2403.06764), [FastV Issue #14](https://github.com/pkunlp-icler/FastV/issues/14), [Qwen3-VL technical report](https://arxiv.org/abs/2511.21631).

### 1. Initial implementation choice

Use **static FastV as the primary starting point**, rather than immediately implementing dynamic sparse attention. It offers practical prefill and KV-cache savings, a simpler experimental reference, and an opportunity to test whether training under the pruning constraint improves the student.

Keep the following stages separate:

1. **Sequential baseline (Approach A1):** existing GRACE/CE-QAT checkpoint → static FastV at inference only, followed by DART and SparseVLM.
2. **Post-QAT sparse-attention feasibility (Approach A2):** after A1 evaluation and review, attempt a bounded NSA-inspired investigation; document and defer if infeasible.
3. **Pruning-aware QAT (Approach B):** insert the same static visual selection into the student training forward pass; start with CE-only, then add GRACE distillation with a full-token high-precision teacher.
4. **Further dynamic alternatives:** pursue based on diagnostics, resource constraints and supervisor feedback. See Entry 004 for the current roadmap.

Approach B is a proposed extension of GRACE, not part of its original algorithm.

```mermaid
flowchart TD
    P[Image + prompt + training target] --> T[Frozen BF16 teacher: full visual tokens]
    P --> S[Student: fake-quantized language backbone]
    S --> E[Early decoder layers]
    E --> F[Prompt-only FastV scoring: fixed subset per example]
    F --> L[Remaining layers: reduced visual sequence]
    T --> K[Align teacher outputs / visual relations]
    L --> K
    L --> CE[Ground-truth CE]
    K --> O[Combined training objective]
    CE --> O
    O --> U[Update permitted student parameters and quantization scales]
```

### 2. Critical training/inference consistency

**Avoid target leakage.** Standard supervised training typically uses teacher forcing: the input contains the prompt plus ground-truth answer tokens. If the training implementation simply takes `attention[:, :, -1, :]`, it may rank image tokens using the final ground-truth answer token instead of the final prompt token. That answer is unavailable during inference prefill.

Use the final prompt position (or explicitly defined prompt-only query set) for ranking, and hold the visual subset fixed while processing all supervised answer positions in that example. With variable-length batches, derive prompt boundaries per sample rather than assuming a shared last index. Use the same selection convention at inference.

Training need not enable KV caching. Static pruning in training means a fixed subset for the example's answer computation, not necessarily a persistent training-time KV cache.

### 3. Implementation checklist

- [ ] Verify the pruning point and actual attention scoring implementation; keep the early-layer selection semantics consistent between training and inference.
- [ ] Use per-example prompt boundaries, not the last padded or teacher-forced answer position.
- [ ] Retain all nonvisual tokens (including special tokens and required multimodal delimiters); only remove intended visual token positions.
- [ ] Preserve token ordering and Qwen3-VL multimodal positional information (mRoPE), rather than silently renumbering visual positions.
- [ ] Align DeepStack visual feature injection and visual masks/indices with the retained subset; validate every affected decoder layer.
- [ ] Update attention masks, labels, loss masks, sequence indexing, and position/cache metadata after physical pruning.
- [ ] For inference, verify layer-dependent KV-cache lengths and correct incremental decoding with `use_cache=True`.
- [ ] Verify that 100% retention reproduces the unpruned path within expected numerical tolerance.
- [ ] Compare fake-quantized and packed W4A16 behavior; verify that inference kernels actually benefit from the reduced sequence.
- [ ] Profile attention extraction and top-k overhead; extracting full attention matrices can undermine optimized attention kernels.
- [ ] Keep quantization recipe, LoRA configuration, data, and training budget matched across relevant ablations.

### 4. GRACE loss compatibility

A possible student training objective remains:

$$
\mathcal L=\mathcal L_{\mathrm{CE}}+\beta\mathcal L_{\mathrm{GDKD}}+\omega\mathcal L_{\mathrm{RCKA}}.
$$

However, introducing pruning changes how these losses must be computed:

| Component | Consideration |
|---|---|
| CE | Align labels and loss masks with the compacted student sequence. |
| GDKD | Align teacher and student logits at corresponding supervised text positions, not raw sequence indices. |
| RCKA | Teacher and student visual Gram matrices may have different sizes. Gather teacher representations corresponding to retained student visual positions before forming/centering the relational matrices, assuming compatible visual tokenization. |
| QAT | Retain fake quantization in the student forward pass and the existing quantization-scale/LoRA training recipe as appropriate. |
| Hard top-k | Treat selection indices as nondifferentiable for the first baseline. Gradients can flow through the retained features and the rest of the student, but not directly through the discrete ranking decision. |

For RCKA, if the student retains indices `S`, one possible adaptation is to compare its visual Gram matrix with the teacher's selected submatrix `K_T[S,S]`, centered after selection. This only supervises retained-token relations; it does not directly guarantee preservation of discarded information. Verify token correspondence and numerical stability at very low token counts.

A useful minimal ablation is CE-only pruning-aware QAT versus GRACE-style pruning-aware QAT, compared against their respective inference-only pruning baselines. This isolates whether relational or logit distillation provides additional pruning robustness rather than merely improving the unpruned checkpoint.

---

## Entry 003 — What makes a visual token valuable?

**Status:** Idea / foundational research question  
**Origin:** FastV's implicit hypothesis that tokens receiving more attention are more valuable; discussion of DART and GRACE's relational alignment.  
**Related reading:** [FastV](https://arxiv.org/abs/2403.06764), [DART](https://arxiv.org/abs/2502.11494), [GRACE](https://arxiv.org/abs/2601.22709).

### 1. Research question and motivation

**RQ — What is the value of a visual token, how can we estimate it efficiently, and does that estimate remain reliable under quantization and across reasoning steps?**

Many token-reduction approaches rely on an implicit definition of value: attention received, relevance to the question, novelty relative to other tokens, or the information retained by a compressed representation. These are not necessarily equivalent. A highly attended token may be redundant; a rarely attended token may contain a critical digit or spatial detail. Token value may depend on the question, layer, generation step, model precision, and other tokens already retained.

Distinguish three concepts:

- **Relevance:** How useful is this token for the current task or query?
- **Uniqueness:** How much information does it contribute beyond the other retained tokens?
- **Functional utility:** How much does keeping it actually improve the model's prediction or downstream performance?

### 2. Candidate ways to measure value

| Signal | Example measurement | What it captures / limitation |
|---|---|---|
| Received attention (FastV) | Mean across heads for the last prompt query, multiple prompt queries, or all accessible queries | Cheap proxy for relevance; high attention is not necessarily causal importance; all-query averaging can introduce exposure bias. |
| Attention contribution | Norm of the weighted value vector, e.g. `a_ij * ||v_j||`, optionally after head output projection | Accounts for the magnitude of the information transmitted; ignores cancellation, residual paths and downstream effects. |
| Representation redundancy (DART-inspired) | Cosine similarity to pivots or to already retained tokens | Estimates novelty or coverage rather than relevance; an unusual token can also be noise. |
| Teacher-based relevance | Attention scores or output changes in the full-token BF16 teacher | Potentially informative supervision; a larger teacher's preferences need not match the quantized student's needs. |
| Gradient-based saliency | Absolute gradient of answer loss with respect to a token gate; optionally integrated gradients | Estimates local task sensitivity; depends on target, model state and baseline, and requires backward computation. |
| Counterfactual output sensitivity | Remove/mask a token and measure change in answer loss, correct-answer probability or KL divergence from full-token predictions | More directly tests functional impact; costly, sensitive to intervention and context, and output changes are not necessarily harmful. |
| Relational preservation (GRACE-inspired) | Measure loss of alignment between corresponding teacher/student token relations after pruning or reconstruction | Captures collective representation structure, not intrinsic per-token value; requires a common comparison space and careful treatment of removed tokens. |
| Temporal / multi-query relevance | Aggregate importance across prompt queries or generation steps (mean, max, coverage) | May preserve evidence needed later in reasoning; future answer queries are not available during static inference-time selection. |

### 3. An operational definition of token utility

Let `S` be the retained visual-token set and `L(S)` the task loss under a fixed model, prompt and pruning intervention. Define the marginal utility of retaining token `j` as:

$$
U_j(S)=\mathcal L(S\setminus\{j\})-\mathcal L(S),\qquad j\in S.
$$

A positive value means removing the token increases loss in that context. A negative value is possible if removing it helps. This is an operational, intervention-dependent measure, not a universal ground truth. For label-free diagnostics, use output-distribution divergence from the full-token model instead, while distinguishing prediction preservation from correctness.

Two near-duplicate tokens can each have low leave-one-out utility when the other is present, yet removing both can be harmful. Thus ranking individual tokens need not produce the best subset. Consider pair/group ablations or marginal gains conditioned on an already selected subset when feasible.

```mermaid
flowchart TD
    T[Candidate visual token] --> A[Attention / task relevance]
    T --> D[Novelty relative to retained set]
    T --> R[Relational geometry]
    A --> P[Cheap utility proxies]
    D --> P
    R --> P
    P --> S[Select a fixed-budget subset]
    S --> E[Measure task loss and prediction changes]
    E --> V[Validate proxies against functional utility]
```

### 4. Connection to GRACE RCKA

FastV uses attention to select tokens; DART uses similarity to reduce duplication; GRACE uses relational centered kernel alignment (RCKA) to encourage the student to preserve teacher visual-token relationships. The shared theme is **which information matters and how to preserve it under compression**.

However, RCKA itself is a set-level alignment loss, not a token-importance scoring or pruning algorithm. It does not directly establish that any particular token is valuable for answering a question. GRACE's original relational supervision also occurs at a later layer than typical FastV/DART pruning.

Potential extensions to investigate (not original GRACE methods): use relational alignment to improve the reliability of similarity-based selection; evaluate whether retaining representative tokens preserves the teacher's visual geometry; or reconstruct/aggregate omitted-token relations using a shared set of anchors before comparing teacher and student. Simply calculating CKA on a different retained subset for each candidate can be misleading: the comparison target changes, and omitted information is not penalized. Prefer a fixed reference set or explicitly aligned/reconstructed representations when assessing preservation across subsets.

### 5. Falsifiable hypotheses

- **H3 — Attention as a proxy:** Higher prompt-conditioned attention predicts larger counterfactual task-loss increases when a visual token is removed. Compare against other scoring signals; a weak or inconsistent correlation would challenge the hypothesis.
- **H4 — Relevance and novelty complement one another:** At a fixed budget, combining question relevance with redundancy-aware selection preserves more task utility than either signal alone. A lack of consistent improvement over the strongest single-signal baseline would weaken this claim.
- **H5 — Precision and relational alignment:** Quantization may change the reliability of importance/redundancy proxies; GRACE-style relational distillation may improve their reliability relative to CE-only QAT. This requires layer-specific evidence and may not hold even if late-layer CKA improves.
- **H6 — Context dependence:** Token value may change during multi-step visual reasoning; a static score may be less predictive of later-step utility than of immediate-answer utility. Connect this to Entry 001 rather than treating generated length as reasoning depth.

### 6. Minimal experiment / decision criteria

Start with existing BF16, CE-only W4A16 QAT and GRACE-style W4A16 QAT checkpoints. On a small shared diagnostic subset, fix the pruning layer and use consistent token positions, attention masks, prompts and generation settings. Compare last-query attention, prompt-query mean, DART-style similarity, random/uniform controls and (if cheap enough) attention contribution. Use a sample of single-token or small-group ablations to estimate functional utility without exhaustively testing every subset.

Record proxy–utility Spearman rank correlation, top-k selection overlap, task quality at matched retention ratios, per-task failure patterns and selection overhead. Measure both baseline-relative degradation and absolute quality, and separately report BF16/quantized differences. If using teacher-forced answer loss for utility diagnostics, label it as an offline oracle: it must not leak ground-truth answer information into the deployed selector. If using dynamic decoding, compare at matched active attention budgets and report stored cache size separately.

Only invest in a trainable or combined scoring method if simple proxies are demonstrably unreliable or complementary and an improvement is plausible at acceptable runtime cost. Even a negative result can clarify what attention or relational alignment does and does not predict.

---

## Entry 004 — Development roadmap: from sequential compression to layer-wise adaptive compression

**Date:** 2026-12-07  
**Status:** Planned — Approach A is the active implementation task; NSA feasibility and Approach B are subsequent tasks.  
**Origin:** Discussion of SparseVLM, NSA/DSA, QUOTA and pruning-aware training, followed by the agreed FYP implementation roadmap.  
**Reading references:** [FastV](https://arxiv.org/abs/2403.06764), [DART](https://arxiv.org/abs/2502.11494), [SparseVLM](https://arxiv.org/abs/2410.04417), [NSA](https://arxiv.org/abs/2502.11089), [DeepSeek-V3.2 / DSA](https://arxiv.org/abs/2512.02556), [GRACE](https://arxiv.org/abs/2601.22709). QUOTA and pruning-aware post-training literature are useful for later design decisions; verify the original sources and implementation details before relying on them. This entry records a plan, not completed work or a claim of novelty.

**Implementation steering, 8 December 2026:** The active target is now **W8A16**,
superseding the W4-first choice later in this historical entry. The completed
token-reduction matrix used W4: **rerun W8 accuracy/runtime baseline ablations**
(no pruning and the matched simple controls). Saved W4 outputs remain suitable
for representative-subset selection/backtesting within that W4 run, then reuse
the frozen IDs for W8. They do not establish W8 quality or timing.

Static FastV now has local CPU-checked code and an experimental compact W8 path;
see the [handoff](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md).
No GPU validation is claimed. Once the user reports static FastV running on the
server, proceed with local implementation/self-checks of **dynamic FastV, DART
and SparseVLM**, independently selectable. First define dynamic FastV as uncached
prefix recomputation/reranking at each generated step; report its recomputation
cost and preserve access to all original candidates. A separate cached variant
needs a dense-candidate/sparse-read contract, not reuse of an irreversibly pruned
static cache. Pin reference versions and test DART pivot/rounding and SparseVLM
budget/recycling semantics; label partial adaptations. No routine local
reapproval is needed within this scope; server execution stays manual and
requires user-supplied logs to establish the trigger.

### 1. Long-term objective versus the immediate deliverable

The aspirational FYP objective is a **dynamic, task-conditioned, layer-wise compression framework for VLMs**. Given an image/video and a task, investigate which compression operations should be applied at which layers, how strongly they should be applied, and whether combining operations is beneficial:

| Compression dimension | Candidate layer-wise choices | Decision to investigate |
|---|---|---|
| Weight precision | No quantization (BF16), INT8, INT4, or other supported precision | Which layers tolerate lower weight precision, and is a mixed-precision policy worthwhile? |
| Visual sequence | Keep all, prune, merge, or a compatible combination | What information should be preserved, at what layer, and at what retention budget? |
| Attention connectivity | Dense, structured sparse, query-dependent sparse | Which query–key interactions can be skipped while maintaining access to task evidence? |
| Training supervision | CE, gated logits KD, relational KD, other justified signals | Which training objectives help the compressed model adapt, and at which layers should feature supervision be applied? |

These dimensions are not mutually exclusive. A layer could be quantized and prune tokens, use sparse attention over surviving tokens, or use none of these. Distillation is a training signal, not a runtime compression switch; its layer-wise analogue is the choice of supervised representations, loss weights and training policy. Similarly, a packed weight precision is generally fixed at deployment unless multiple weight formats or suitable runtime kernels are available. Initially consider offline mixed-precision allocation separately from genuinely input-dependent precision switching.

The long-term goal is to learn how these mechanisms interact and eventually choose an appropriate combination for each layer and task under accuracy, latency and memory constraints. Decisions are coupled across layers: a token removed early is not automatically recoverable later, and changing the precision or representations of one layer can alter later token rankings. The policy must account for these dependencies, not independently choose the apparently best action for each layer.

**Scope boundary:** This is the supervisor's broad research direction and a goal to work toward, not a commitment to deliver every component within the remaining FYP. The immediate goal is a correct, reproducible inference-only token reduction baseline on the existing GRACE QAT checkpoints, with sufficient results to discuss with the supervisor. Do not implement a joint controller, new quantizer, learned selector, token-merging extension or full sparse-attention architecture in the first implementation batch.

```mermaid
flowchart TD
    Q[Existing GRACE and CE-only QAT checkpoints] --> A[Approach A1: post-QAT visual token reduction]
    A --> F[FastV first; then DART and SparseVLM]
    F --> R[Controlled evaluations and supervisor report]
    R --> N[Approach A2: bounded NSA feasibility study]
    N --> G{Sparse attention viable within FYP budget?}
    G -->|Yes| H[Train and test a separate NSA-inspired variant]
    G -->|No or inconclusive| I[Record blocker and defer]
    H --> B[Approach B1: pruning-aware CE-QAT]
    I --> B
    B --> C[Approach B2: add GRACE distillation]
    C --> D[Review evidence, time and literature]
    D --> E[Optional future: adaptive layer-wise compression]
```

The first supervisor report is an explicit milestone, not dependent on successful NSA or Approach B implementation. The later steps should be revisited based on results and the remaining time.

### 2. Approach A1 — Immediate task: post-quantization visual token reduction

**Status:** Planned / active scope.  
**Meaning:** Integrate visual token reduction into the inference/evaluation path of the existing QAT pipeline, using already trained checkpoints. Do not change training losses, run additional QAT or introduce a learned pruning module yet. Quantization and token reduction are applied sequentially. The deployed target remains W4A16 (weight-only INT4, 16-bit activations); do not silently switch to W4A4 or quantize KV caches.

#### A1.0 — Inspect the repository before editing

Codex should first inspect the current repository, its instructions (`CODEX.md`, `AGENTS.md` and/or `RESEARCH.md` where present), configuration files, model loading/packing code, Qwen3-VL forward and generation paths, prior token-reduction experiments and benchmark harness. Identify the actual supported checkpoint and kernel paths, available evaluation datasets, and relevant tests. Reuse existing functionality rather than implementing an independent evaluation pipeline.

Produce a brief proposed change list with actual file paths, integration points, assumptions, tests and any blockers. The interface names in this notebook are conceptual, not claims about existing code. Do not assume the released FastV/LLaVA integration can be copied directly into Qwen3-VL.

#### A1.1 — Implement one shared pruning integration path

- Make pruning opt-in; the existing dense inference path must remain the default and continue to work.
- Separate **selection policy** (which visual indices to retain) from **sequence compaction** (gather hidden states, preserve positions, update masks and caches). Allow more than one pruning event for progressive methods.
- Preserve original visual IDs, modality/image/video membership and token order, text tokens and special tokens. Record original-to-current token index mappings across layers; merging will eventually require explicit provenance/assignment weights rather than just retained IDs.
- Expose method, pruning layer(s), target retention or method-specific budget, and deterministic seed as configuration rather than hard-coding them. Record effective retention per layer, including any recycled tokens.
- Retain support for the existing BF16, fake-quantized (diagnostic) and packed W4A16 (deployment) paths as applicable. A method that works only with fake quantization or eager attention must be labelled as such, not reported as a packed deployment result.
- Do not modify quantization recipes, pretrained model weights or existing historical results for this phase.

Suggested conceptual interface (adapt to actual repository conventions):

```text
SelectionPolicy(context, layer_id, budget, method_config) -> SelectionResult
SelectionResult: retained_original_ids, retained_current_indices,
                 optional_recycled_features_and_provenance, diagnostics
SequenceCompactor(state, selection_result) -> updated_state_and_metadata
```

`context` should provide only information available at that inference stage, including prompt boundaries, visual positions and necessary features/attention signals. Avoid collecting full attention matrices at every layer when only a subset of queries is needed.

#### A1.2 — Implement methods in this order

| Order | Method | Mechanism / purpose | Implementation notes |
|---|---|---|---|
| 0 | No pruning, existing uniform/random selection | Controls for correctness and whether learned model signals add value | Reuse existing controls where compatible; match placement and retention when comparing policies. |
| 1 | Static FastV | Attention-based relevance | Rank visual tokens using final prompt query attention averaged across heads, at a specified early decoder layer. Prune once during prefill and retain that subset in later layers' KV caches. Verify against the original implementation; do not rerank during cached decoding for this baseline. |
| 2 | DART | Duplication-aware selection | Implement reference pivot selection and cosine-based candidate selection from the original paper/code. Log pivot modality, scoring rule, quotas, selected IDs and runtime. Test one reference configuration first; pivot ablations and relevance–diversity hybrids belong in later diagnostics. |
| 3 | SparseVLM | Question-conditioned and adaptive reduction | Implement incrementally: multi-rater ranking with fixed budget (ablation), then rank-based adaptive budget, then token recycling if feasible. Verify the exact reference formula, rank tolerance, reconstruction and position handling. Label partial implementations as SparseVLM-inspired ablations, not a full reproduction. |

For all methods, distinguish original algorithm settings from Qwen3-VL adaptations. If using a common pruning layer/budget for fair comparison, also distinguish that controlled setting from any reference/native schedule. For SparseVLM, compare actual retained counts and layer-wise token workload, not just nominal final retention: progressive pruning and recycling can change the cost substantially.

**Suggested first experiment:** get the no-pruning path and static FastV working on a small fixed subset of image examples, then a small video subset if the existing harness supports it. Only after these correctness checks, expand the grid and add DART and SparseVLM. Avoid launching the full Cartesian product until each method passes smoke tests.

#### A1.3 — Required correctness gates before benchmark runs

- [ ] Dense/no-op and 100% retention paths reproduce the existing unpruned reference within documented numerical tolerance (logits and/or deterministic outputs; specify backend differences).
- [ ] With a nontrivial budget, verify actual visual tokens removed, preserved nonvisual tokens, original order, mRoPE position IDs and DeepStack feature alignment. Test image and video inputs, and multiple media / variable-length batches if supported by the harness.
- [ ] Verify prefill and several cached decoding steps, including layer-dependent cache lengths and the correct logical generation position. Compare against a suitable uncached or reference computation using the same fixed subset, not dynamic reranking.
- [ ] Verify prompt-only selection; no padding or ground-truth answer positions used. Selection should not depend on future generated tokens for static pruning.
- [ ] Verify packed W4A16 inference separately from fake-quant simulation and document kernel/backend compatibility. If full attention is materialized or a dense mask is used for debugging, record the actual execution path and do not claim sparse or compact kernel speedups from it.
- [ ] Check edge cases (no visual tokens, small token counts, 100% retention, budgets requiring rounding, ties, deterministic seeds, differing image/video lengths). Fail explicitly on unsupported configurations rather than silently falling back to a different method.

#### A1.4 — Evaluation plan and deliverables

Start with the existing BF16 student, W4A16 CE-only QAT and W4A16 GRACE-style QAT checkpoints, subject to availability. Existing PTQ can be an additional control if already supported; do not create a new quantizer just for this phase. For each method, use 100% (shared dense control), 75%, 50% and 25% retention as candidate targets. Start with 50% and a small fixed diagnostic subset before scaling. For adaptive methods, sweep aggressiveness to achieve comparable realized budgets and report their distribution.

Keep evaluation examples, prompts, decoding settings, image/video resolution, preprocessing and checkpoint identity consistent. Group tasks into immediate-answer and multi-step visual reasoning (Entry 001), including video where feasible. Use the actual benchmark suite already supported by the project; do not add new datasets unless the current suite lacks the required diagnostic coverage. Use disjoint calibration/development and final evaluation samples when tuning layers or budgets. Distinguish baseline-relative degradation from absolute task score. Do not equate long generated answers with multi-step reasoning.

Report both quality and actual deployment costs:

| Measurement | Required detail |
|---|---|
| Quality | Per-benchmark scores, full-token baseline delta, task-group comparison, uncertainty where feasible |
| Compression | Original/retained/recycled visual count per layer, cumulative token-layer workload, cache length/size, effective pruning budget |
| Runtime | TTFT, prefill, decode throughput/inter-token latency, end-to-end latency, selection overhead, peak GPU memory; record generated length |
| Reproducibility | Code/checkpoint revision, resolved config, seed, dataset/sample IDs or manifest, GPU/backend/dtype, timing protocol, failures |
| Mechanistic diagnostics | Rank correlation / Jaccard across precisions where aligned, qualitative failures and selected visual evidence; do not infer correctness from overlap alone |

Use the same GPU type, batch size and timing settings for comparisons; warm up and synchronize GPU timing. Record whether vision encoding/preprocessing is included in reported latency. Store lightweight JSON/CSV summaries and Markdown reports using existing result conventions; leave datasets, checkpoints, large per-token traces and raw GPU artifacts on the research server. Log commands and run IDs, so every reported figure can be reproduced.

Proposed supervisor deliverable:

- One table comparing no pruning, uniform/random, FastV, DART and SparseVLM at tested budgets across existing checkpoints (explicitly mark incomplete methods or missing cells).
- Accuracy–retention and accuracy–latency curves, per-layer retention plot, and a small set of representative failure cases. Include memory and TTFT/decode breakdown, not just theoretical FLOPs.
- Brief conclusions: which policies offer useful trade-offs, whether quantization appears to change selection behaviour or degradation, and whether longer reasoning is especially affected. Include implementation limitations and negative results.
- Proposed next step based on evidence: proceed with NSA feasibility and/or pruning-aware QAT, adjust budget/layer, or investigate a different failure mode. Discuss with supervisor before expanding the literature search or committing to a more ambitious architecture.

### 3. Approach A2 — After A1: post-quantization sparse-attention learning with NSA

**Status:** Planned feasibility study, not part of the immediate coding task.

The next intended experiment is to explore sparse-attention adaptation after obtaining the quantized model and token-pruning baselines. NSA is a candidate because it combines compressed historical KV summaries, query-dependent retrieval of original KV blocks, and sliding-window attention. Its selection and window branches skip query–key interactions; the compression branch reduces KV resolution. Unlike permanent visual-token pruning, it normally retains the original historical KV entries for possible retrieval by later queries.

NSA is natively trainable and is not a drop-in training-free pruning algorithm. Its learned compression functions, attention branches, gates, grouped-query block selection and sparse kernels require architectural and training changes. Thus A2 is a separate **post-QAT sparse-attention adaptation** stage, not another frozen inference-only A1 baseline. Keep this distinction in reports.

Proposed progression:

1. Inspect NSA paper/reference implementation and compatibility with Qwen3-VL's GQA, mRoPE, DeepStack, KV layout, packed W4A16 kernels and A100 training constraints. Estimate engineering and compute cost; select one or a few candidate layers first.
2. Establish a small correctness reference (e.g. full-cache fixed vs query-dependent block selection or dense masked attention). Match active attention budgets, distinguish full-cache storage from active keys, and keep original causal masking. A masked reference tests semantics/quality, not hardware acceleration.
3. If feasible, introduce a bounded NSA-inspired trainable module on the already quantized student: compressed KV summaries, selected blocks and local window; learn compression/gates while using a verified sparse execution path or clearly labelled reference. Backpropagate through branch outputs, gates and selected KV paths; hard block indices have no direct gradient. Use a frozen packed backbone only if its backend supports required gradients to trainable modules; otherwise use a documented fake-quant training surrogate and validate/repack for deployment. Record exactly which parameters are frozen or trainable.
4. Compare against the same dense quantized checkpoint and static pruning, with matched training controls if additional training is performed. Measure quality on long-form reasoning, active keys per query, stored KV, latency and memory. Test sparse attention alone before combining with pruning so that effects are interpretable.

The target is an NSA feasibility attempt, not a promise of a faithful full NSA reproduction. If kernels, architecture, GPU budget or quality make this impractical, record the blocker and move on to Approach B. Do not let this optional research complexity delay the core pruning-aware QAT objective. DSA's lightweight indexer and QUOTA's precision-sensitive budgeting are parked for later; they are not additional required implementations.

### 4. Approach B — Quantization-aware AND pruning-aware training

**Status:** Planned after A1 and the bounded A2 attempt/review.  
**Meaning:** Train the student while both fake weight quantization and an inference-consistent visual pruning rule are active. This differs from A1, where QAT finishes before pruning is introduced. It also differs from A2, whose aim is sparse-attention adaptation rather than joint pruning-aware QAT.

```mermaid
flowchart TD
    X[Training example: image/video + prompt + target] --> T[Frozen BF16 teacher: full visual sequence]
    X --> S[Student: fake-quantized early layers]
    S --> P[Prompt-only selection; fixed rule and hard indices]
    P --> C[Compact sequence; preserve original IDs]
    C --> L[Fake-quantized remaining layers]
    L --> CE[Answer CE]
    L --> KD[Aligned text logits and retained visual features]
    T --> KD
    KD --> LOSS[Optional GDKD + subset RCKA]
    CE --> U[Backpropagate to permitted student parameters]
    LOSS --> U
    U --> PACK[Pack W4A16; evaluate same pruning rule]
```

**B1 — CE-only pruning-aware QAT first.** Select one promising/diagnostically useful method and moderate fixed budget from A1 (FastV is the default starting point unless evidence suggests otherwise). Keep the pruning rule fixed; scores/subsets can still change as the model adapts. Update the existing permitted LoRA parameters and quantization scales as supported by the verified QAT recipe. Hard top-k indices may be detached; retain the autograd path through gathered hidden states. Do not introduce a differentiable selector just to run this experiment. Masking can be used as a correctness reference, but physical compaction is needed to claim corresponding sequence/FFN savings. Validate training forward/backward, finite gradients, 100% retention parity and packed inference consistency before a full run.

**B2 — GRACE-style pruning-aware QAT.** Keep the teacher high precision and full-token. Add gated logit KD and relational KD incrementally after B1 works. Use logical supervised text positions for logit/label alignment and original visual IDs for subset RCKA (Entry 002); gather corresponding teacher features before forming and centering Gram matrices. Use a pure-pruning method initially, since recycling/merging complicates correspondence. No ground-truth answer information may leak into the static selector. If subset RCKA is used, label it a proposed modification of GRACE, not the original unmodified loss. Check tokenization alignment and degenerate small subsets.

#### B experiment controls

Use one matched starting checkpoint and the same data, seed, optimizer/LoRA/scale settings and update count for each paired dense/pruned training comparison. Record actual training GPU-hours separately; equal steps need not imply equal compute. If testing CE vs KD, control starting weights and training exposure, and distinguish loss ablations from differences in existing checkpoint recipes.

| ID | Training after starting checkpoint | Evaluation |
|---|---|---|
| E0 | None | Full tokens |
| E1 | None | Pruned (A1 baseline) |
| E2 | Additional dense QAT | Pruned |
| E3 | Additional pruning-aware QAT | Pruned |
| E4 | Additional dense QAT | Full tokens |
| E5 | Additional pruning-aware QAT | Full tokens |

The pruning-specific adaptation gain is `score(E3) - score(E2)`, rather than only `score(E3) - score(E1)` (which also includes extra training). E4/E5 assess the cost of specialization when full context is restored. If resources allow, repeat matched BF16 experiments to test whether quantization changes the adaptation gain, and then vary retention during evaluation to assess cross-budget generalization. Do not expand into mixed-budget training until a fixed-budget baseline is established.

### 5. Later research — Toward a dynamic layer-wise compression policy

Only revisit after the initial results and supervisor feedback. Candidate research questions:

- Does quantization change attention scores, pivot geometry, rank estimates or the usefulness of token merging? Does relational distillation mitigate those changes at the actual pruning layers?
- Is reduced sequence length, sparse access to a larger KV pool, or their combination most effective for different tasks, modalities and reasoning requirements?
- Which layer-level signals (quantization-induced activation deviation, attention concentration, redundancy, effective rank, task relevance or measured utility) predict tolerance to each compression operation? QUOTA-inspired offline sensitivity profiling is a potential starting point for W4A16; do not transplant activation-quantization residuals uncritically.
- Can training with joint constraints or selected KD losses shift the accuracy–latency Pareto frontier? Does a combination outperform the strongest individual methods at matched actual resource budgets?

One conceptual future formulation is to choose a policy over layers `a_l = (b_l, token_op_l, retention_l, attention_op_l, attention_budget_l)` conditioned on available task/input signals and the surviving state. Training supervision is a separate configuration that may depend on the layer and policy. Optimize task quality subject to measured latency/memory constraints; include selection, conversion and kernel overhead. No claim is made yet that a learned policy, per-input precision switching or all combinations are feasible or necessary.

A practical future sequence is controlled single-operation ablations → pairwise interactions → small candidate layer schedules → simple offline/task-conditioned policy → learned dynamic policy only if justified. Avoid exhaustive combinations across every layer. Establish feasible candidate operations and a common cost model before joint optimization. Treat improvements and null results as evidence, not as a requirement to confirm the hypothesis.

### 6. Codex handoff and execution boundary

This notebook is research context and a task specification; follow existing repository instructions and server policy. Develop and review code locally, synchronize via the established Git/submodule workflow, and execute GPU runs manually or with approved non-agent scripts on the research server. Do not run a coding agent on the GPU server. Do not download large datasets/checkpoints to the local workspace, overwrite existing checkpoints/results, or modify unrelated repository components. Use existing paths and configs discovered in the repository, and keep changes small, reversible and documented.

For the next Codex session, implement **A1 only**, starting with repository inspection and the no-pruning/static FastV correctness path. DART and SparseVLM follow once the shared integration works. If a correctness gate cannot be verified locally without a GPU, provide a runnable remote test command and mark it pending; do not report a test as passed. NSA and B are context for avoiding dead-end abstractions, not authorization to implement or launch them now. Record deviations, blockers, tests performed, proposed server commands and remaining tasks in the project's existing lightweight reports.

### 7. Evidence and decision log (to fill after implementation)

| Milestone | Status | Evidence / report path | Decision / next action |
|---|---|---|---|
| A1 shared integration + FastV smoke tests | Planned | Pending | Proceed only after correctness gates |
| A1 DART / SparseVLM baseline evaluation | Planned | Pending | Report completed and incomplete comparisons |
| Supervisor report and review | Planned | Pending | Decide next scope based on results |
| A2 NSA feasibility attempt | Planned | Pending | Proceed with bounded variant or defer with reason |
| B1 CE-only pruning-aware QAT | Planned | Pending | Evaluate adaptation gain against matched dense training |
| B2 GRACE-style pruning-aware QAT | Planned | Pending | Decide whether distillation helps under joint compression |
| Dynamic layer-wise compression | Idea | Pending | Revisit with evidence and remaining FYP time |

---

## Decision log — When to divert toward dynamic pruning

**Current choice:** Start with static FastV, then DART and SparseVLM in Approach A1. Entry 004 defines the active implementation sequence. A bounded NSA feasibility study is planned after A1; deeper dynamic-pruning development remains evidence-dependent. The decision tree below is retained as a diagnostic guide for when to invest further in dynamic selection, not a replacement for the agreed roadmap.

```mermaid
flowchart TD
    A[Static FastV inference-only baseline] --> B[Evaluate short-answer and multi-step visual tasks]
    B --> C{Material quality deterioration?}
    C -->|No| D[Continue static pruning / pruning-aware QAT]
    C -->|Yes| E[Check controls: retention, layer, quantization, indexing, prompt leakage, output limits]
    E --> F{Disproportionate loss on multi-step tasks persists?}
    F -->|No| G[Fix implementation or tune static budget / layer]
    F -->|Yes| H[Run small dynamic-selection diagnostic]
    H --> I{Quality recovery worth extra cost?}
    I -->|Yes| J[Explore dynamic or hybrid sparse attention]
    I -->|No or inconclusive| K[Keep static approach or revise hypothesis]
```

### Proposed diversion criteria (set before reviewing final results)

These are provisional research heuristics, not thresholds specified by the FastV or GRACE papers:

- At a practical retention ratio, static pruning causes a substantial, repeatable loss on multi-step visual reasoning, e.g., at least 5 percentage points absolute accuracy loss from the same checkpoint's full-token baseline, and an excess loss relative to matched immediate-answer tasks that is meaningful given sampling uncertainty.
- The effect is not explained by implementation bugs, generation truncation, an unnecessarily aggressive budget, or general quantization degradation.
- A small-scale dynamic diagnostic recovers a meaningful portion of that loss (e.g., at least half of the static-pruning loss), with an acceptable additional latency/memory cost for the research objective.

Use actual benchmark variance, available GPU resources and target deployment constraints to finalize the thresholds. Do not use these illustrative numbers as universal acceptance criteria.

### Dynamic alternatives if the evidence warrants a diversion

1. **Full-cache dynamic selection:** retain full visual KV states, rerank visual keys during decoding. This tests flexibility but sacrifices static prefill and visual KV-memory savings.
2. **Uncached dynamic FastV:** recompute and rerank each generation step on a small diagnostic subset. Useful as a reference, not a practical default.
3. **Hybrid approach:** retain a small permanent visual core and a larger retrievable KV pool, activating extra visual keys only when needed. This is a possible research idea, not an implemented method; it requires explicitly accounting for how the extra deep-layer states are computed and stored.

When comparing full-cache dynamic selection with static FastV, report the different prefill paths. If feasible, add a full-cache fixed-selection decoding control with the same full prefill to isolate the effect of per-step reranking. Match active visual attention budgets while separately reporting stored-cache size and total computation.

**Interpretation:** A dynamic method that recovers accuracy but requires substantially more memory or latency may still be valuable as a diagnostic, even if it is not the final deployment method.

---

## Open questions / idea parking lot

- What makes a visual token valuable: relevance, uniqueness, functional utility, or some combination? See Entry 003.

- Does the last-prompt query remain a good importance estimator throughout multi-step reasoning?
- Would averaging the last few prompt queries, rather than using only the final one, produce a better fixed subset?
- Does quantization perturb token rankings enough to make static pruning less stable? Compare rank correlation and subset overlap between BF16 and W4A16 checkpoints.
- Does GRACE relational distillation improve pruning robustness despite its weaker full-token average in the existing local experiments?
- Can a static-pruning-aware student learn to preserve information from discarded tokens in the surviving representations?
- Could a lightweight learned retrieval/selection mechanism provide dynamic access without the full cost of dense attention?

These are candidate directions, not verified literature gaps. Before investing in a new method, check related joint quantization/pruning and dynamic visual attention work, including [QUOTA](https://arxiv.org/abs/2604.17320).

## Next actions — active implementation queue

**Now (Approach A1 only; see Entry 004):**

- [ ] Inspect repository and existing QAT inference/evaluation integration; identify actual files, configs, checkpoints, tests and constraints.
- [ ] Implement/verify shared pruning integration with no-op parity and static FastV first; validate cache, positions, DeepStack and packed W4A16 inference.
- [ ] Run a small matched smoke/diagnostic evaluation, then add DART and SparseVLM incrementally using the shared infrastructure.
- [ ] Establish controlled short-answer and multi-step reasoning evaluations; record accuracy, latency, memory, per-layer token counts and failure cases.
- [ ] Produce a lightweight supervisor report on completed baselines, limitations and evidence-based next steps. Review scope before further literature expansion.

**Later (not current Codex implementation scope):**

- [ ] Attempt bounded NSA post-QAT sparse-attention feasibility (A2); document blockers and defer if necessary.
- [ ] Implement CE-only pruning-aware QAT (B1) with matched dense-training controls, then GRACE-style pruning-aware QAT (B2) if justified.
- [ ] Revisit dynamic pruning criteria, QUOTA/DSA-inspired alternatives, merging and layer-wise joint compression policy using experimental evidence and remaining FYP time.

---

## Template for future notebook entries

```markdown
## Entry XXX — [Idea / observation]

**Date:**
**Status:** Idea
**Source(s):**

### Observation / motivation

### Hypothesis and mechanism

### Counterarguments / alternative explanations

### Minimal falsifiable experiment

### Implementation considerations

### Success / failure / diversion criteria

### Evidence and results

### Decision and next action
```
