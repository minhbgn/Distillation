# GRACE Reproduction Plan: Paper Analysis & Step-by-Step Guide

**Created:** 2026-08-20
**Paper:** "Gated Relational Alignment via Confidence-based Distillation for Efficient VLMs" (ICML 2026)
**Repo:** https://github.com/ForeverBlue816/GRACE
**References:** `1_initialization_plan.md` Phases 2-3, `have_done.md`

---

## 1. Paper Analysis: How GRACE Works

GRACE has **two paths** that can be used independently or together:
- **Path A: Knowledge Distillation only** (BF16 student, no quantization)
- **Path B: KD + Quantization-Aware Training** (INT4/INT8 student)

Both paths share the same three distillation components but Path B adds group-wise learned step-size quantization.

**Qwen3-VL release distinction (2026-10-05):** the authors' [BF16 SFT baseline](../reproduction/GRACE/README.md#1-bf16-sft-baseline) produces the released `GRACE-BF16` checkpoint. That SFT release is not the BF16 KD-only path described above. Our current comparison starts both branches from this SFT checkpoint: CE-only QAT versus QAT with GDKD/RCKA.

### 1.1 Architecture Overview

```
                    ┌──────────────────────────────────────┐
                    │           Frozen Teacher              │
 Input ──────────► │  Vision Encoder → Projector → LLM     │──► P_T (teacher logits)
  (image+text)      │                              ↓        │    V_T (visual tokens from penultimate layer)
                    │                        [BF16, frozen]  │
                    └──────────────────────────────────────┘
                                                    ↕  compare
                    ┌──────────────────────────────────────┐
                    │        Quantized Student              │
 Input ──────────► │  Vision Encoder → Projector → LLM     │──► P_S (student logits)
  (same input)      │  [BF16 frozen]   [BF16]   [quantized] │    V_S (visual tokens from penultimate layer)
                    └──────────────────────────────────────┘

 L_total = L_CE + β · L_GDKD + ω · L_RCKA
```

Key architectural decisions:
- **Vision encoder**: frozen in BF16 for both teacher and student (never quantized)
- **Projector**: trained but kept in BF16
- **LLM backbone**: this is what gets quantized (linear layers only)
- **Output head**: kept in BF16 to preserve output distribution quality

### 1.2 Component 1: Confidence-Gated Decoupled Knowledge Distillation (GDKD)

**Purpose:** Transfer logit-level knowledge from teacher to student, but selectively — suppress noisy supervision from uncertain teacher predictions.

**Step-by-step computation:**

1. **Decoupled KD (DKD)** — from Zhao et al. (CVPR 2022). Instead of standard KL(P_T || P_S), decompose into:
   - **TCKD** (Target Class KD): Binary KL between teacher/student on correct-vs-incorrect.
     - L_TCKD = KL([P_T(y), 1-P_T(y)] || [P_S(y), 1-P_S(y)])
     - Captures: how confident is the teacher in the right answer?
   - **NCKD** (Non-target Class KD): KL on renormalized distribution over wrong answers.
     - L_NCKD = KL(P̂_T^nt || P̂_S^nt)
     - Captures: the "dark knowledge" — relative rankings among wrong answers
   - Combined: L_DKD = α · L_TCKD + β_DKD · L_NCKD
   - Paper uses α=1.0, β_DKD=4.0 (emphasizes dark knowledge over target class)

2. **Confidence gating** — for each token i:
   - Compute teacher entropy: H_i = -Σ_v P_T(v) log P_T(v)
   - Normalize: h̃_i = H_i / log|V| ∈ [0,1]  (|V| = vocabulary size)
   - Gate weight: g_i = exp(-h̃_i)
     - Low entropy (confident) → g_i ≈ 1 (full weight)
     - High entropy (uncertain) → g_i ≈ 0.37 (suppressed)
   - Gated loss: L_GDKD = Σ_i g_i · L_DKD^(i) / Σ_i g_i

**Why this matters:** Figure 2 in the paper shows Pearson r=0.484 between teacher entropy and error rate on ScienceQA. High-entropy teacher predictions are unreliable — forcing the student to match them introduces noise. The gating mechanism is justified by Fano's inequality.

**Concepts to study:**
- [ ] DKD paper (Zhao et al., CVPR 2022) — understand the decomposition and why β_DKD > α
- [ ] Fano's inequality — information-theoretic lower bound on error probability given entropy
- [ ] Temperature scaling in KD — paper uses T=2.0 (softens distributions for better dark knowledge transfer)

### 1.3 Component 2: Relational Centered Kernel Alignment (RCKA)

**Purpose:** Transfer the teacher's visual reasoning patterns (how visual tokens relate to each other) rather than just logit distributions.

**Motivation (Section 2.2):** Figure 3 shows that 13B teacher progressively localizes objects in attention maps across layers, while 7B student shows scattered attention. Logit-level KD alone cannot fix this — need to transfer the internal visual structure.

**Step-by-step computation:**

1. **Extract visual token representations** from penultimate LLM layer:
   - V_T ∈ R^{n × d_T} (teacher, n visual tokens)
   - V_S ∈ R^{n × d_S} (student, n visual tokens)
   - **Text tokens excluded** — only visual tokens contribute

2. **Compute normalized Gram matrices** (pairwise cosine similarity):
   - V̄ = V / ||V||_2 (row-wise L2 normalization)
   - K_T = V̄_T · V̄_T^T ∈ R^{n×n}
   - K_S = V̄_S · V̄_S^T ∈ R^{n×n}
   - Each entry K_ij = cosine similarity between visual tokens i and j

3. **Center the Gram matrices** (mean-invariance):
   - K̃ = H · K · H, where H = I_n - (1/n) · 1_n · 1_n^T (centering matrix)

4. **Compute CKA** (Centered Kernel Alignment):
   - HSIC(K_T, K_S) = 1/(n-1)^2 · Tr(K̃_T · K̃_S)
   - CKA = HSIC(K_T, K_S) / √(HSIC(K_T, K_T) · HSIC(K_S, K_S))
   - CKA ∈ [0, 1], invariant to isotropic scaling

5. **RCKA loss:** L_RCKA = 1 - CKA(K_T, K_S)

**Key advantage:** CKA works even when d_T ≠ d_S (teacher/student have different hidden dims) because it operates on n×n Gram matrices. No projection layer needed.

**Concepts to study:**
- [ ] CKA (Kornblith et al., ICML 2019) — how HSIC measures statistical dependence between representations
- [ ] Gram matrices and their role in capturing relational structure
- [ ] Why penultimate layer (not final) — richer semantic features, less task-specific

### 1.4 Component 3: Adaptive Information Bottleneck Controller

**Purpose:** Dynamically balance the distillation loss weight β during training, rather than fixing it as a hyperparameter.

**Information Bottleneck framing:**
- Quantization constrains the student's information capacity: I(Z_S; X) ≤ C_b
- Distillation preserves teacher knowledge: maximize I(Z_S; Y_T)
- These compete — need to balance them

**Mechanism:**
1. Frame as constrained optimization: min L_CE subject to L_GDKD ≤ τ
2. Lagrangian relaxation: L = L_CE + β · (L_GDKD - τ)
3. Update β via projected dual ascent with EMA smoothing:
   - β ← clip(β + η · (L̂_GDKD - τ), β_min, β_max)
   - L̂_GDKD is EMA-smoothed (decay=0.99)

**Behavior:**
- When L̂_GDKD > τ: student struggles to match teacher → increase β (more distillation pressure)
- When L̂_GDKD < τ: knowledge transfer succeeding → decrease β (let CE loss drive task performance)
- Creates automatic curriculum: strong distillation early, task focus later

**Hyperparameters:** τ=0.35, η=0.0015, β_0=1.0, range [0.1, 5.0], EMA decay 0.99

**Concepts to study:**
- [ ] Information Bottleneck principle (Tishby et al., 2000) — rate-distortion tradeoff
- [ ] Lagrangian relaxation and dual ascent — constrained optimization basics
- [ ] Why EMA smoothing helps — reduces oscillation from stochastic gradients

### 1.5 Component 4: Group-wise Learned Step-size Quantization (Path B only)

**Purpose:** Compress the student LLM weights to INT4/INT8 for efficient inference.

**Step-by-step:**

1. **Group partitioning:** Flatten weight matrix W, partition into groups of size g=128.
   - G = d_out × d_in / 128 groups per layer

2. **Learnable log-scale:** Each group has θ_i, scale s_i = exp(θ_i).
   - Log parameterization guarantees s_i > 0 and stabilizes multiplicative updates.

3. **MSE-based initialization:** For each group:
   - Sample K=20 candidate scales from [0.3, 1.2] · max(|W_i|) / Q_p
   - Pick s_i^(0) = argmin ||W_i - s · clip(round(W_i/s), -Q_n, Q_p)||^2
   - Set θ_i^(0) = log(s_i^(0))

4. **Fake quantization during training:**
   - Ŵ_i = s_i · clip(round(W_i / s_i), -Q_n, Q_p)
   - Uses straight-through estimator (STE) for gradients through round()

5. **Joint optimization:** Both W and θ trained together:
   - W ← W - η_W · ∇_W L_total
   - θ ← θ - η_θ · ∇_θ L_total
   - η_θ = 10 × η_W (scales need faster learning rate)
   - θ has no weight decay

**What gets quantized:**
- All linear layers in LLM decoder (attention Q/K/V/O + FFN up/gate/down)
- Vision encoder: stays BF16
- Projector: stays BF16
- LM head: stays BF16

**Concepts to study:**
- [ ] LSQ (Esser et al., 2019) — learned step-size quantization
- [ ] Straight-through estimator — how gradients flow through non-differentiable round()
- [ ] Why group-wise > per-tensor or per-channel for VLMs — heterogeneous weight distributions

### 1.6 Total Training Objective

```
L_total = L_CE + β · L_GDKD + ω · L_RCKA

Where:
- L_CE: standard cross-entropy on ground truth labels
- L_GDKD: confidence-gated decoupled KD loss (Section 1.2)
- L_RCKA: relational CKA alignment loss (Section 1.3)
- β: adaptively controlled by IB controller (Section 1.4)
- ω: fixed weight = 1.0
```

### 1.7 Key Results to Reproduce

| Setting | Config | Key Result | Table |
|---------|--------|------------|-------|
| KD only (BF16) | LLaVA-1.5 13B→7B | 69.0% avg (+2.5% over baseline) | Table 1 |
| KD + QAT (INT4) | LLaVA-1.5 13B→7B | 67.2% avg (+0.7% over BF16 baseline) | Table 2 |
| KD + QAT (INT8) | LLaVA-1.5 13B→7B | 68.3% avg (+1.8% over BF16 baseline) | Table 2 |
| KD only (BF16) | Qwen2-VL 7B→2B | 69.2% avg (+5.2% over baseline) | Table 5 |
| KD + QAT (INT4) | Qwen2-VL 7B→2B | 68.0% avg (+4.0% over baseline) | Table 5 |
| KD only (BF16) | Qwen3-VL 8B→2B | 76.7% avg (+9.4% over baseline) | Table 6 |
| Ablation | Qwen2-VL 7B→2B (components) | Each component adds incrementally | Table 3 |

**Most feasible for us: Qwen2-VL 7B→2B** — teacher is 7B (vs 13B for LLaVA), student is 2B, and Qwen2-VL is actively maintained.

---

## 2. Concepts to Study Before Implementation

These are concepts referenced in the paper that require understanding before coding. Ordered by dependency.

### 2.1 Must-Understand (Blocks Implementation)

| Concept | Source | Why Needed | Est. Time |
|---------|--------|-----------|-----------|
| Standard KD (KL divergence + temperature) | Hinton et al. 2015 | Foundation for everything | 1h |
| DKD (Decoupled Knowledge Distillation) | Zhao et al. CVPR 2022 | Core of GDKD component | 2h |
| Straight-through estimator (STE) | Bengio et al. 2013 | How QAT gradients work | 1h |
| LSQ (Learned Step-size Quantization) | Esser et al. 2019 | Core of quantization component | 2h |
| CKA (Centered Kernel Alignment) | Kornblith et al. ICML 2019 | Core of RCKA component | 2h |

### 2.2 Should-Understand (Deepens Understanding)

| Concept | Source | Why Needed | Est. Time |
|---------|--------|-----------|-----------|
| Information Bottleneck principle | Tishby et al. 2000 | Theoretical justification for adaptive β | 2h |
| Fano's inequality | Verdú et al. 1994 | Why entropy → error rate | 1h |
| HSIC (Hilbert-Schmidt Independence Criterion) | Gretton et al. 2005 | What CKA is built on | 1h |
| Lagrangian duality and dual ascent | Convex optimization textbook | How adaptive IB controller works | 1h |

### 2.3 Nice-to-Know (For Paper Writing / Extensions)

| Concept | Source | Why Needed |
|---------|--------|-----------|
| VIB (Variational Information Bottleneck) | Alemi et al. 2016 | Connection to IB literature |
| RKD (Relational Knowledge Distillation) | Park et al. CVPR 2019 | How RCKA differs from prior relational KD |
| Microscaling formats | Rouhani et al. 2023 | Context for group-wise quantization |

---

## 3. Codebase Understanding Plan

### 3.1 Actual Repo Structure (from GitHub exploration)

```
GRACE/
├── qwen-vl-finetune/                   # Main training codebase (Qwen3-VL 8B→2B)
│   ├── qwenvl/train/
│   │   ├── train_qwen_grace.py         # ★ Main GRACE training script (KD + QAT)
│   │   ├── grace_modules.py            # ★ GDKD, RCKA, IB controller implementations
│   │   ├── qat_modules.py              # ★ LSQ fake-quant + save hooks
│   │   ├── train_qwen_qat.py           # QAT-only baseline (no KD)
│   │   └── train_qwen.py               # BF16 SFT baseline (no KD, no QAT)
│   ├── qwenvl/data/                    # Dataset registry + LLaVA-style data loader
│   ├── scripts/
│   │   ├── finetune_qwen3vl_2b_grace.slurm   # ★ GRACE training SLURM script
│   │   ├── finetune_qwen3vl_2b_qat.slurm     # QAT-only SLURM script
│   │   ├── finetune_qwen3vl_2b_bf16.slurm    # BF16 baseline SLURM script
│   │   └── deploy_awq_qwen.py                 # INT4 AWQ packing for deployment
│   └── requirements.txt               # Pinned training dependencies
├── deployment/                          # LLaVA-1.5 tree (separate codebase)
│   └── ...                             # LLaVA-1.5 13B→7B training + AWQ deployment
├── evaluation/                          # lmms-eval per-benchmark configs
├── requirements.txt                     # Training dependencies
└── requirements_inference.txt           # Lightweight inference dependencies
```

**Key finding:** The repo is Qwen3-VL focused (8B→2B), not Qwen2-VL as in the paper's main tables. The paper's Qwen2-VL results may require adapting configs. LLaVA-1.5 has a separate codebase under `deployment/`.

**SLURM scripts reveal:**
- 16× A100 (64GB) across 4 nodes — NOT 8× H100 as initially assumed from paper text
- DeepSpeed ZeRO-2, BF16 mixed precision
- Effective batch size 512 (large!)
- Key env vars control: `QAT_BITS`, `QAT_GROUP_SIZE`, `DKD_TEMPERATURE`, `RCKA_WEIGHT`, `TEACHER_MODEL_PATH`

**Pre-trained checkpoints available on HuggingFace (`ForeverBlue/`):**
- Qwen3-VL-2B-GRACE-BF16, W8G128, W4G128, W4G128-AWQ
- LLaVA-1.5-7B-GRACE-W4G128, W4G128-AWQ

### 3.2 Code Reading Order

Read the codebase in this order to build understanding incrementally:

1. **README + setup** — dependencies, installation, data download
2. **Training config** for Qwen2-VL 7B→2B — hyperparameters, paths
3. **Main training script** — training loop, loss computation, optimizer setup
4. **GDKD loss** — DKD decomposition + confidence gating implementation
5. **RCKA loss** — visual token extraction, Gram matrix, CKA computation
6. **IB controller** — EMA smoothing, β update logic
7. **LSQ quantization** — group partitioning, scale initialization, fake quant
8. **Evaluation scripts** — which benchmarks, how metrics are computed

### 3.3 Key Questions to Answer During Code Reading

- [ ] How does the code extract visual tokens vs text tokens from the LLM backbone?
- [ ] How is the teacher model loaded and frozen? Are teacher logits pre-computed or generated on-the-fly?
- [ ] Which DeepSpeed/FSDP config is used? Can it be adapted for fewer GPUs?
- [ ] How does fake quantization integrate with the training loop?
- [ ] What's the data loading pipeline for ShareGPT4V?
- [ ] Are there any hard-coded GPU count assumptions?

---

## 4. Reproduction Strategy

### 4.1 Hardware Mapping

| Paper Setup (from SLURM scripts) | Our Setup | Adaptation |
|----------------------------------|-----------|------------|
| 16× A100 64GB across 4 nodes (1024GB total) | 4× A100 40GB, 1 node (160GB total) | 6.4× reduction in total VRAM |
| Effective batch size 512 | Effective batch size 32-64 | Reduce + more gradient accumulation |
| DeepSpeed ZeRO-2 | DeepSpeed ZeRO-2 or ZeRO-3 | ZeRO-3 may be needed for memory |
| ~12h training | ~24-72h estimated | Acceptable |

**Memory budget per GPU (Qwen3-VL 8B→2B, the repo's default config):**
- Teacher (8B BF16, frozen, inference only): ~16GB
- Student (2B BF16, training): ~4GB weights + ~8GB optimizer states
- Activations + gradients: ~8-12GB
- Rough total per GPU (ZeRO-2): ~36-40GB — extremely tight on 40GB A100s

**Memory budget per GPU (Qwen2-VL 7B→2B, from paper tables):**
- Teacher (7B BF16, frozen): ~14GB
- Student (2B BF16): ~4GB + ~8GB optimizer + ~8GB activations
- Rough total per GPU (ZeRO-2): ~34GB — feasible with careful configuration

**Recommendation:** Start with Qwen3-VL 8B→2B (matches repo code directly) but be prepared to fall back to Qwen2-VL 7B→2B or even a smaller teacher if memory is too tight. Key memory-saving levers:
  - DeepSpeed ZeRO Stage 3 (shard model weights across GPUs)
  - Gradient checkpointing (recompute activations — ~30% memory reduction)
  - Teacher CPU offloading (keep teacher on CPU, transfer to GPU per forward pass)
  - Reduced sequence length (from 2048 to 1024 if needed)
  - Smaller effective batch size (accept slower convergence)

### 4.2 Phased Reproduction Plan

#### Phase 2A: Environment Setup (Est. 5-8 hours)

- [ ] Clone GRACE repo, create conda environment
- [ ] Install all dependencies — **pinned versions from requirements.txt:**
  - Python 3.11, PyTorch 2.5.1 (cu121), flash-attn 2.7.2.post1
  - DeepSpeed 0.15.4, transformers 5.9.0, accelerate 1.13.0
  - CUDA 12.3, GCC 12.2.0
- [ ] Download model weights from HuggingFace:
  - Student: `Qwen/Qwen3-VL-2B-Instruct` (or `Qwen/Qwen2-VL-2B-Instruct`)
  - Teacher: `Qwen/Qwen3-VL-8B-Instruct` (or `Qwen/Qwen2-VL-7B-Instruct`)
  - Pre-trained GRACE checkpoints: `ForeverBlue/Qwen3-VL-2B-GRACE-*` (for validation)
- [ ] Download ShareGPT4V dataset — requires images from **8 sources**:
  - Two annotation JSONs from `Lin-Chen/ShareGPT4V` (134MB + 1.2GB)
  - Images: LAION-CC-SBU-558K, COCO train2017, SAM subset, GQA, OCR-VQA, TextVQA, Visual Genome, WebData
  - **Warning:** Total image data is hundreds of GB — check storage availability first
  - Set `SHAREGPT4V_ROOT` env var to point to the data directory
- [ ] Adapt SLURM scripts to local setup (scripts are for "Leonardo" HPC cluster — need path/module changes)
- [ ] Verify setup: load both models, run a single forward pass

#### Phase 2B: Minimal Smoke Test (Est. 3-5 hours)

- [ ] Run training script with 1 step, 1 sample — does it start without errors?
- [ ] Profile GPU memory usage — does it fit on 4× A100 40GB?
- [ ] If OOM:
  - Try reducing batch size to 1
  - Enable gradient checkpointing
  - Try DeepSpeed ZeRO Stage 2 → Stage 3
  - Try moving teacher to CPU (inference only, load to GPU per forward pass)
  - As last resort: try smaller teacher (Qwen2-VL-2B self-distillation) for debugging
- [ ] Verify loss computation: L_CE, L_GDKD, L_RCKA all produce non-zero values
- [ ] Verify adaptive β updates: β should change after each step

#### Phase 2C: Abbreviated Training Run (Est. 1-2 days)

- [ ] Run with ~10% of training data (~130K samples) for a few hundred steps
- [ ] Monitor: loss curves, β trajectory, gradient norms
- [ ] Compare intermediate metrics with paper's Figure 22 (IB controller dynamics)
- [ ] Check for divergence, NaN, or other training instabilities
- [ ] Validate that the model generates reasonable text after partial training

#### Phase 2D: Full Reproduction (Est. 3-7 days)

- [ ] Run full training: Qwen2-VL 7B→2B, BF16 (KD only, no quantization) — 3 epochs
- [ ] Run full training: Qwen2-VL 7B→2B, INT4 (KD + QAT) — 3 epochs
- [ ] Evaluate on all 8 benchmarks from Table 5:
  - MMBench, MMStar, MMMU, HallusionBench, AI2D, OCRBench, SEED-Bench, ScienceQA
- [ ] Compare results with paper's Table 5
- [ ] Document any discrepancies and hypothesize causes

#### Phase 2E: Ablation Verification (Est. 2-3 days)

- [ ] Reproduce Table 3 (component ablation) on at least 3 benchmarks:
  - Vanilla KD (no GDKD, no RCKA, no IB)
  - +GDKD only
  - +RCKA only
  - +GDKD+RCKA
  - Full GRACE
- [ ] Verify that component contributions match paper's reported gains
- [ ] Document which components matter most on our hardware/batch-size

### 4.3 Fallback Plans if Full Reproduction Fails

| Problem | Fallback |
|---------|----------|
| OOM on 4×A100 40GB with 7B teacher | Try Qwen2-VL-2B as teacher (self-distillation), or use LoRA on teacher |
| ShareGPT4V too large to store | Use a subset (e.g., 100K samples) — clearly document the deviation |
| Training takes >7 days | Reduce to 1 epoch, scale results proportionally |
| Can't match paper numbers | Focus on relative trends (ablation ordering) rather than absolute numbers |
| Benchmarks fail to run | Use lmms-eval framework as alternative evaluation harness |

### 4.4 Memory-Saving Techniques (Ordered by Effort)

1. **Gradient checkpointing** (easy) — recompute activations during backward pass, ~30% memory reduction
2. **DeepSpeed ZeRO Stage 2** (easy) — shard optimizer states and gradients across GPUs
3. **Reduced batch size** (easy) — batch_size=1 per GPU with more gradient accumulation
4. **BF16 mixed precision** (easy) — should already be default, but verify
5. **DeepSpeed ZeRO Stage 3** (moderate) — shard model weights too, adds communication overhead
6. **Teacher CPU offloading** (moderate) — keep frozen teacher on CPU, transfer to GPU for forward pass only
7. **LoRA on student** (moderate) — reduce trainable parameters, but may affect reproduction fidelity
8. **Smaller teacher model** (last resort) — Qwen2-VL-2B teacher → Qwen2-VL-2B student (self-distill)

---

## 5. Gap Analysis & Potential Extensions (Preview for Phase 3-4)

These are preliminary observations from the paper. Validate/refine after reproduction.

### 5.1 Acknowledged Limitations (from Section 5)

1. **Weight-only quantization** — activations not quantized, may cause instability
2. **Requires strong teacher** — increases offline training cost
3. **Image-text VLMs only** — not tested on video-language or audio-language

### 5.2 Potential Gaps to Investigate

| Gap | What to check | Phase |
|-----|--------------|-------|
| No activation quantization | Add W4A8 or W4A4 — does GRACE framework extend? | P4 |
| Fixed RCKA layer selection | Is penultimate always best? Try multi-layer RCKA | P3 |
| Confidence gating uses exponential only | Compare with other soft gating functions (sigmoid, polynomial) | P3 |
| ShareGPT4V is the only training dataset | How sensitive are results to training data quality/distribution? | P3 |
| No pruning integration | Can token pruning (from LLMC+) be combined with GRACE? | P4 |
| No adaptive ω for RCKA | Currently fixed — could IB controller manage both β and ω? | P4 |
| Single-teacher only | How does GRACE compare with multi-teacher approaches (MoVE-KD)? | P3 |

### 5.3 Connection to LLMC+ (FYP Extension)

The mentor's LLMC+ paper covers training-free compression (token pruning + PTQ). GRACE covers training-based compression (KD + QAT). Natural extension:

- **GRACE + Token Pruning:** Apply LLMC+'s token reduction methods during GRACE training or at inference time. Does a GRACE-distilled INT4 model handle token pruning better than a vanilla INT4 model?
- **GRACE vs LLMC+ PTQ:** Compare GRACE's QAT (INT4 with KD) against LLMC+'s PTQ (INT4 without KD). Quantify the accuracy gap that KD recovers.
- **Triple compression:** GRACE (KD + QAT) + LLMC+ token pruning → extreme compression stack.

---

## 6. Timeline Integration

Maps to `1_initialization_plan.md` Phase 2 (Weeks 5-8).

| Task | Target Week | Hours | Dependency |
|------|:-----------:|:-----:|-----------|
| 2A: Environment setup | Week 5, Day 1-2 | 3-5 | Repo access, model downloads |
| Concept study (Section 2) | Week 5, Day 2-5 | 8-10 | None (parallel with setup) |
| 2B: Smoke test | Week 5, Day 3-5 | 3-5 | 2A complete |
| Codebase reading (Section 3) | Week 5-6 | 6-8 | 2A complete |
| 2C: Abbreviated run | Week 6 | 8-12 (mostly GPU time) | 2B passes |
| 2D: Full reproduction | Week 6-7 | 16-24 (mostly GPU time) | 2C validates |
| 2E: Ablation verification | Week 7-8 | 12-16 (mostly GPU time) | 2D produces model |
| Results analysis + documentation | Week 8 | 4-6 | 2D+2E complete |
| **Total Phase 2** | **Weeks 5-8** | **~60-86** | |

---

## 7. Success Criteria

### Minimum (Phase 2 Pass)
- [ ] Training runs to completion on 4×A100 without OOM
- [ ] Full GRACE model produces coherent text outputs
- [ ] Results within ~2-3% of paper's reported numbers (accounting for hardware differences)

### Target (Phase 2 Strong)
- [ ] Results within ~1% of paper's numbers
- [ ] Ablation ordering matches paper (GDKD + RCKA > each alone > vanilla KD)
- [ ] Identified at least 2 potential gaps/extensions for Phase 3-4

### Stretch (Phase 2 Excellent)
- [ ] Exact reproduction of paper numbers
- [ ] Additional evaluation on benchmarks not in the paper
- [ ] Working memory-efficient pipeline documented for community
