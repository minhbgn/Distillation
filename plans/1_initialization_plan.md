# FYP Initialization Plan: Benchmarking and Advancement of Distillation Compression Methods

## 1. Project Context and Positioning

### What LLMC+ Already Covers (Mentor's Paper)
LLMC+ benchmarks **training-free** VLM compression across two axes:
- **Token-level**: 15 algorithms for pruning/merging visual tokens (spatial + temporal redundancy)
- **Model-level**: 6 quantization algorithms (weight-only W4A16, weight-activation W8A8)

Key findings from LLMC+ that directly inform our work:
1. Spatial and temporal redundancy demand distinct strategies
2. Token reduction degrades badly on fine-grained tasks (DocVQA, OCR) and multi-turn dialogue
3. Combining token reduction + quantization achieves extreme compression with minimal accuracy loss (2.54x speedup, 1.64x memory reduction)

### Where This FYP Fits
LLMC+ explicitly excluded **knowledge distillation** as "time-intensive and energy-intensive." This FYP fills that gap:
- Investigate training-based distillation methods for VLMs
- Select one widely recognized distillation paper as the baseline and reproduce it thoroughly
- Then explore adaptively incorporating compression techniques **during** distillation for extreme compression

### Methodology: One Strong Baseline, Then Extend
**Mentor's guidance (2026-08-04)**: Do not try to benchmark every method. Instead:
1. **Survey** the landscape to understand what exists (literature review -- breadth)
2. **Select ONE baseline** -- a recent, widely recognized paper with significant attention and many GitHub stars
3. **Reproduce thoroughly** -- clone the repo, fully reproduce their results on our hardware
4. **Extend** -- adaptively incorporate compression techniques during distillation to achieve more extreme compression

**Do NOT focus on LLMC+ train-free compression methods at this stage.** That integration comes later, after the baseline distillation is solid.

**Target distillation setup**: teacher 7-8B → student 0.5-2B within the same model family.
- Example pairs: Qwen3-8B → Qwen3-1.7B, Qwen2.5-VL-7B → Qwen2.5-VL-2B, LLaMA-3-8B → LLaMA-3-1B, etc.
- Same-family distillation isolates the effect of the distillation method itself (no architecture mismatch confound)
- The 7-8B teacher aligns with LLMC+'s primary evaluation scale (all LLMC+ results use 7B models)

### Compute Resources
- **Team GPUs**: 4× A100 (primary resource for distillation training)
- **School GPU**: 1× V100 (secondary -- useful for smaller eval runs, debugging, preprocessing)
- A100s have 40/80GB VRAM -- comfortably fits 7-8B teacher + 0.5-2B student for distillation
- V100 (32GB) -- may be tight for full distillation but usable for inference/evaluation

---

## 2. Project Phases Overview

### Full Project Timeline

**45 weeks total** (Aug 2026 – Jun 2027). FYP is 8 AU across 2 semesters.

- **Graded window (Weeks 1-32)**: Report deadline. NTU expects **~400 hrs minimum** allocated here.
- **Full-time vacation**: Per SCSE policy, students are expected to work **full-time on FYP during the Dec-Jan break** (Weeks 19-22). This is an important factor in the FYP grade, especially if progress is slow.
- **Post-report (Weeks 33-45)**: Oral examination (graded Week 40) and paper finalization (Week 45). These weeks do NOT count toward the FYP report grade.

| Milestone | Week | Approx. Date |
|-----------|:---:|:---:|
| Project start (Thu of Week 1) | 1 | Aug 14 |
| Semester 1 ends | 18 | ~Dec 12 |
| Semester 2 starts | 23 | ~Jan 12 |
| **Report deadline (graded)** | **32** | **~Mar 16** |
| **Oral examination (graded)** | **40** | **~May 11** |
| Paper submission deadline | 45 | ~Jun 15 |

### Hour Definitions
- **Active hours**: reading, thinking, planning, coding, writing, debugging, analyzing — requires full attention
- **Training/monitoring hours**: checking logs, spot-checking metrics, restarting failed jobs — partially passive (GPU jobs run overnight on 4×A100)
- Assumes ~50 productive hrs/week ceiling

### Other Commitments by Period

| Period | Weeks | Modules | PhD Apps | Internship Paper | Total Other | Available |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|
| Light | 2-4 | 8-10 | 5-7 | 0 | **13-17** | ~33-37 |
| Moderate | 5-8 | ~12 | 8-10 | 0-5 | **20-27** | ~23-30 |
| Heavy | 9-14 | ~15 | 10-12 | 5-10 | **30-37** | ~13-20 |
| Light | 15-18 | 0 | 6-8 | 5-7 | **11-15** | ~35-39 |
| Winter Break | 19-22 | 0 | ~3-5 | 0 | **3-5** | ~45-47 |
| Semester 2 | 23-32 | ~10-12 | ~2-3 | 0 | **12-15** | ~35-38 |
| Post-semester | 33-45 | 0 | 0 | 0 | **0-3** | ~47-50 |

### FYP Target Hours by Period

#### Graded Period (Weeks 2-32 — FYP report)

Week 1 has passed (project start was Thu of Week 1). The ~16 lost hours are redistributed by bumping lighter periods by ~1-2 hrs/wk — imperceptible effort-wise but recovers the full amount.

| Period | Weeks | FYP hrs/wk | Period Total | Primary Phase(s) | Strategy |
|--------|:---:|:---:|:---:|:---:|-------|
| **Light** | 2-4 | **18-20** | ~57 | P1 | Front-load lit review; capitalize on lightest period |
| **Moderate** | 5-8 | **15-17** | ~64 | P2 | Training runs are passive GPU time; debug during active hours |
| **Heavy** | 9-14 | **9-11** | ~60 | P3, P4 design | Coast — run evals, analyze, design Phase 4 on paper |
| **Light** | 15-18 | **19-21** | ~80 | P4 experiments | Main experimental push; modules done, maximize lab time |
| **Break (full-time)** | 19-22 | **25-30** | ~110 | P4 intensive, P5 start | **Full-time push** — heavy experimental iteration, ablations, start writing |
| **Sem 2** | 23-32 | **12-14** | ~130 | P5 | Main writing period — results, analysis, FYP report |
| | | **Avg ~16/wk** | **~501** | | |

*NTU expects ~400 hrs for the graded period. The ~501 target is 25% above minimum — buffer for setbacks and publication ambition.*

#### Post-Report (Weeks 33-45 — oral exam + paper, NOT graded as FYP report)

| Period | Weeks | FYP hrs/wk | Period Total | Focus |
|--------|:---:|:---:|:---:|-------|
| **Post-sem** | 33-40 | **8-10** | ~72 | Oral exam prep, practice presentations, paper revisions |
| **Post-oral** | 41-45 | **5-7** | ~30 | Camera-ready preparation, conference submission |
| | | | **~102** | |

**Overall total: ~603 hrs across 44 active weeks (~13.7 hrs/wk average).**

### Phase Breakdown

| Phase | Weeks | Deliverable | Active hrs | Monitor hrs | Phase Total |
|-------|:---:|-------------|:---:|:---:|:---:|
| **P1**: Literature Review + Baseline Selection | 2-4 | Taxonomy of methods + ONE selected baseline paper | ~55 | 0 | **~55** |
| **P2**: Baseline Reproduction | 5-8 | Reproduced results on our hardware (4×A100) | ~50 | ~14 | **~64** |
| **P3**: Analysis & Gap Finding | 9-12 | Cross-benchmark testing, identify where baseline struggles | ~32 | ~8 | **~40** |
| **P4**: Compression-During-Distillation | 13-22† | Novel method integrated into distillation pipeline | ~140 | ~36 | **~176** |
| **P5**: Paper & Report Writing | 19-32† | Full paper draft + FYP report (graded Week 32) | ~164 | 0 | **~164** |
| **P6**: Oral Prep + Paper Finalization | 33-45 | Oral presentation (graded Week 40) + camera-ready paper (Week 45) | ~100 | 0 | **~100** |
| | | **Grand Total** | **~541** | **~58** | **~599** |

*† P4 and P5 share hours during Weeks 19-22 (break): ~19 hrs/wk to P4 experiments, ~9 hrs/wk to P5 writing. No double-counting — break hours are split between phases.*

### Phase 4 Strategy: Working Around the Heavy Period

Phase 4 spans 10 weeks because it straddles three very different workload periods:

| Sub-period | Weeks | FYP hrs/wk | Focus |
|------------|:---:|:---:|-------|
| **Design** (Heavy) | 13-14 | ~10 | Read compression-during-distillation papers, design approach, write experiment configs, run small pilots. Creative planning benefits from incubation time. |
| **Execute** (Light) | 15-18 | ~20 | Main experimental grind. Iterate on methods, run full training, analyze results. |
| **Intensive** (Break, full-time) | 19-22 | ~19 | **Heaviest experimental period.** Full-time focus — ablation studies, additional experiments, scaling tests, consolidate results. Shared with P5 writing (~9 hrs/wk). |

The full-time break is the single most productive period for Phase 4 — no modules, minimal other commitments, sustained multi-day focus. Schedule the most compute-intensive and iteration-heavy experiments here.

### Built-in Buffers

The plan is designed so that even with setbacks, you stay ahead:

1. **~100 hrs above NTU minimum** — the graded total (~501 hrs) is 25% above the 400-hr requirement. Even if you lose 2-3 full weeks to unexpected issues, you still exceed the baseline.
2. **P1 gets 3 full Light-period weeks** — despite losing Week 1, the bumped per-week effort (18-20 vs. original 16-18) makes P1 _stronger_ than before.
3. **P3 extended to 4 weeks** (originally 3) — extra buffer for analysis during the Heavy period, when you can't do much else anyway. If P2 reproduction slips by a week, P3 absorbs it naturally.
4. **Full-time Break as catch-up** — if any earlier phase slips, the 4 weeks × 28 hrs/wk of Break can absorb delays. This is your strongest safety net.
5. **Phase boundaries overlap by design** — P3→P4 and P4→P5 transitions have natural ramp-up/ramp-down periods rather than hard cutoffs.

### Scaling on Exceptionally Busy Weeks

If a specific week is worse than its period average (e.g., a PhD deadline during the moderate period), reduce FYP to **7-9 hrs** that week:
- **P1**: defer quick-skim papers, focus only on deep reads
- **P2-P3**: let training/eval jobs run unmonitored; batch debugging
- **P4**: pause new experiments, analyze existing results or write experiment code
- **P5**: switch to low-effort tasks (formatting, bibliography, figure polish)

Make up the difference in the following lighter week. The period averages already account for this flexibility.

---

## 3. Literature Review Strategy

### Guiding Principle (Mentor's Advice)

> You do not need to study every paper in depth. Select one widely recognized paper as the baseline — a recent paper with significant attention and many GitHub stars. Reproduce its code and results thoroughly first. Do not focus on the compression methods in LLMC+ at this stage.

The literature review serves ONE purpose: **find the best baseline to reproduce.** Read broadly enough to know the landscape, but invest deep reading only in papers that are serious baseline candidates (with runnable code and community traction). Everything else is context.

### 3.1 Topics to Survey (Breadth, Not Depth)

#### Topic A: Knowledge Distillation Fundamentals (Background Only)
Skim 1-2 surveys to understand the vocabulary. Do not deep-read individual method papers here.
- Logit-based, feature-based, relation-based distillation (know what these terms mean)
- Temperature scaling, intermediate layer alignment (recognize when papers use them)

#### Topic B: Distillation for Multi-Modal LLMs -- The Baseline Search (Primary Focus)
This is where you spend most of your time. The goal is to find candidate baselines.
- Search for papers that distill VLMs (LLaVA, Qwen-VL, InternVL families)
- Search for papers that distill LLMs and could transfer to VLMs (e.g., distilled LLaMA variants)
- For each candidate: **check GitHub immediately** -- stars, last commit, training code presence
- Only deep-read papers that pass the baseline viability check (Section 4.1)

#### Topic C: Evaluation Benchmarks (Reference -- Learn As You Go)
Don't study benchmarks in isolation. Instead, learn them as you encounter them in baseline candidate papers.
- Note which benchmarks each candidate tests on and which it skips
- Cross-reference with LLMC+'s benchmark suite to identify cross-testing opportunities later

#### Topic D: Compression During Distillation (Deferred)
**Do NOT actively survey this now.** Simply note any relevant mentions you encounter while searching for baselines. This becomes the focus in Phase 4 after baseline reproduction is complete.

### 3.2 Search Strategy for Finding Papers

**Primary sources** (search in this order):
1. **Semantic Scholar / Google Scholar**: query terms below
2. **arXiv** (cs.CV, cs.CL, cs.LG): most recent preprints
3. **Top venue proceedings** (2023-2026): NeurIPS, ICML, ICLR, CVPR, ECCV, ICCV, ACL, EMNLP, AAAI
4. **Citation tracking**: forward/backward citations from key papers
5. **LLMC+ reference list**: the 60+ references already cite relevant compression work

**Recommended search queries**:
- `"knowledge distillation" AND ("vision language model" OR "multimodal" OR "VLM")`
- `"model compression" AND "distillation" AND ("LLaVA" OR "Qwen-VL" OR "InternVL")`
- `"token distillation" AND "visual" AND "language"`
- `"distillation" AND "efficient" AND ("multimodal" OR "vision-language")`
- `"cross-modal distillation" AND "large language model"`
- `"self-distillation" AND ("vision" OR "multimodal")`
- `"quantization-aware training" AND ("VLM" OR "multimodal LLM")`
- `"progressive distillation" AND ("vision" OR "multimodal")`
- `"distillation" AND ("7B" OR "8B") AND ("0.5B" OR "1B" OR "2B") AND ("student" OR "smaller")`
- `"distillation" AND ("Qwen" OR "LLaMA" OR "Llama") AND "small" AND "model"`

**After finding candidates**: immediately check each paper for a GitHub link. On GitHub, check:
- Does the repo have actual training code (not just evaluation scripts)?
- Is there a config or script for the teacher-student setup?
- Are model weights or checkpoints available (or can they be generated with reasonable compute)?
- Last commit date -- is the repo maintained or abandoned?

**Temporal filter**: Prioritize 2023-2026 papers. Include pre-2023 only for foundational methods.

---

## 4. Paper Triage and Baseline Selection

The literature review funnels toward ONE decision: **which paper becomes the baseline?** The triage is designed to eliminate non-starters fast and spend deep-reading time only on viable candidates.

### 4.1 Fast Triage: Paper → Candidate or Not (5 Minutes per Paper)

For each paper found, apply this filter in order:

```
Step 1: Read TITLE + ABSTRACT (30 seconds)
  -> Is it about distillation for multi-modal or vision-language models?
     (Or LLM distillation adaptable to VLMs?)
     NO  -> Skip entirely (unless it's a foundational KD survey)
     YES -> Go to Step 2

Step 2: Check CODE AVAILABILITY (1 minute)
  -> Does the paper link to a public GitHub repo with actual training code?
     NO  -> QUICK SKIM only (note the idea, but it CANNOT be the baseline)
     YES -> Go to Step 3
  Note: "code coming soon" or empty repos count as NO.

Step 3: Check GITHUB TRACTION (1 minute)
  -> Does the repo have significant stars (50+) and recent activity?
  -> Is the repo actively maintained (commits in last 6 months)?
     LOW traction (< 50 stars, stale)  -> Quick skim only
     HIGH traction (50+ stars, active) -> Go to Step 4

Step 4: Read INTRO + CONCLUSION (5 minutes)
  -> Does it propose a distillation method applicable to VLMs?
  -> Can the teacher-student setup support 7-8B → 0.5-2B (same family)?
  -> Does it fit on 4×A100 GPUs?
     If all YES -> BASELINE CANDIDATE (deep read + repo audit)
     Otherwise  -> Quick skim
```

**Why GitHub traction is Step 3 (before reading the paper)**: Mentor's guidance is to pick "a recent paper with significant attention and many GitHub stars." A paper with a dead repo and 10 stars is not the baseline, no matter how clever. Check traction early to avoid wasting deep-reading time.

### 4.2 Repo Comparison Rubric: Picking THE ONE Baseline

After the fast triage identifies baseline candidates (expect 3-7), evaluate each repo head-to-head using this scoring rubric. This is the core decision tool.

#### Step 1: Collect Metrics for Each Candidate

For each candidate repo, fill in this comparison table:

| Metric | How to Check | Candidate A | Candidate B | Candidate C |
|--------|-------------|:-----------:|:-----------:|:-----------:|
| **GitHub stars** | Repo main page | | | |
| **Last commit date** | Repo main page | | | |
| **Open issues / total issues** | Issues tab (high ratio of unanswered = red flag) | | | |
| **Forks** | Repo main page (high forks = active community) | | | |
| **Publication venue + year** | Paper header | | | |
| **Citations** | Semantic Scholar / Google Scholar | | | |
| **Has training scripts?** | Browse `scripts/`, `train*.py`, or `run*.sh` | Yes/No | Yes/No | Yes/No |
| **Has configs for teacher-student?** | Look for YAML/JSON configs or CLI args | Yes/No | Yes/No | Yes/No |
| **Pre-trained weights available?** | README or HuggingFace links | Yes/No | Yes/No | Yes/No |
| **Supports 7-8B → 0.5-2B?** | Check model configs, teacher/student args | Yes/Adaptable/No | | |
| **Dependencies reasonable?** | `requirements.txt` / `setup.py` — not locked to ancient CUDA | Yes/No | Yes/No | Yes/No |
| **Training data accessible?** | Public datasets or download scripts provided | Yes/No | Yes/No | Yes/No |
| **Reported GPU requirement** | Paper or README | | | |
| **Fits on 4×A100?** | Compare reported requirement | Yes/No | Yes/No | Yes/No |
| **Number of benchmarks tested** | Paper results tables | | | |
| **README quality** | Clear setup instructions, reproducible? | Good/Fair/Poor | | |
| **Known reproduction issues?** | Scan GitHub Issues for "reproduce", "cannot run" | | | |

#### Step 2: Score Each Candidate (Weighted)

Score each candidate 1-5 on each criterion. Multiply by weight. **Highest total wins.**

| Criterion | Weight | What 5 looks like | What 1 looks like |
|-----------|:------:|-------------------|-------------------|
| **Community traction** (stars + citations + forks) | **×3** | 500+ stars, 100+ citations, widely adopted | <50 stars, <10 citations, unknown |
| **Repo reproducibility** (training code + configs + weights + README) | **×3** | One-command training, configs provided, weights on HuggingFace | Code exists but no instructions, missing dependencies |
| **Setup adaptability** (supports our 7-8B→0.5-2B target) | **×2** | Natively supports our model pairs with CLI args | Hardcoded to specific models, major refactor needed |
| **Compute fit** (runs on 4×A100) | **×2** | Paper reports ≤4×A100 or less | Requires 8×A100 or TPU pods |
| **Recency + venue** (publication quality) | **×1** | 2025-2026 at NeurIPS/ICML/ICLR/CVPR | 2023 workshop paper or only arXiv |
| **Benchmark breadth** (evaluation coverage) | **×1** | 8+ benchmarks including fine-grained tasks | 1-2 benchmarks only |

**Example scoring:**

| Criterion | Weight | Candidate A | Candidate B | Candidate C |
|-----------|:------:|:-----------:|:-----------:|:-----------:|
| Community traction | ×3 | 4 (12) | 5 (15) | 3 (9) |
| Repo reproducibility | ×3 | 5 (15) | 3 (9) | 4 (12) |
| Setup adaptability | ×2 | 3 (6) | 4 (8) | 5 (10) |
| Compute fit | ×2 | 4 (8) | 4 (8) | 4 (8) |
| Recency + venue | ×1 | 3 (3) | 5 (5) | 4 (4) |
| Benchmark breadth | ×1 | 4 (4) | 3 (3) | 3 (3) |
| **Total** | | **48** | **48** | **46** |

#### Step 3: Break Ties with a Hands-On Smoke Test

If top candidates score within 3 points of each other, run a **30-minute smoke test** on each:

1. `git clone` the repo
2. Install dependencies (does it install cleanly?)
3. Try to run the smallest possible training job (1 step, toy data, or their provided example)
4. Check: does it start? Does the training loop produce output? Any immediate crashes?

The candidate that runs cleanest wins. A repo that installs and trains in 30 minutes is worth more than one with 200 extra GitHub stars but broken setup.

#### Step 4: Present Top 2-3 to Mentor

Prepare a short summary for the mentor meeting:
- For each top candidate: paper title, GitHub URL, star count, your score, and one sentence on why it scored well
- Your recommendation for which one to use and why
- Any concerns or tradeoffs (e.g., "Candidate A scores highest but only supports LLaVA, not Qwen")

### 4.3 What to Deep Read (Baseline Candidates Only)

A paper gets a deep read ONLY if it passed the Step 4 triage (Section 4.1) — it has runnable code, high traction, and viable setup. Expect 3-7 deep reads total. You do not need to study every paper in depth.

Exception: 1-2 foundational/survey papers (e.g., Gou et al. 2021) get deep reads for conceptual grounding, not as baseline candidates.

### 4.4 What to Quick Skim (Everything Else)

- **No published code** (note the idea, move on)
- Low GitHub traction (< 50 stars, stale repo)
- Papers on text-only LLM distillation (useful for background, not the baseline)
- Papers on non-LLM vision model distillation (ViT compression without language)
- Older foundational papers (pre-2023) needed for context
- Papers with code that can't support 7-8B → 0.5-2B setup

### 4.5 What to Extract from Each Paper

For **baseline candidates** (deep read), record:

| Field | What to Note |
|-------|-------------|
| Paper ID | Title, authors, venue, year, arXiv link |
| Method name | The proposed technique's name |
| **GitHub URL** | **Link, stars, forks, last commit date** |
| **Repo health** | **Open vs. closed issues, response time, known reproduction problems** |
| **Repo quality** | **README clarity, setup instructions, dependencies, pre-trained weights** |
| Teacher-Student setup | What teacher and student models are used |
| **Adaptable to 7-8B→0.5-2B?** | **Can we run it with e.g. Qwen3-8B→1.7B? How much modification needed?** |
| Distillation type | Logit / feature / relation / self / cross-modal |
| Training cost | GPU hours, number of GPUs, data requirements, training time |
| Models tested | Which VLM families (LLaVA, Qwen-VL, InternVL, etc.) |
| Benchmarks used | Which evaluation benchmarks |
| **Benchmarks NOT tested** | **Which LLMC+ benchmarks are missing? (Cross-test opportunities for Phase 3)** |
| Performance | Accuracy on key benchmarks vs. teacher |
| **Rubric score** | **Score from Section 4.2 Step 2 (fill in after scoring)** |
| Key insight | Main technical contribution in one sentence |
| Limitations | What doesn't work or isn't tested? |

For **quick skim** papers, record:

| Field | What to Note |
|-------|-------------|
| Paper ID | Title, authors, venue, year |
| One-line summary | What the paper does in one sentence |
| Code available? | Yes/No/Coming soon — repo link + stars if yes |
| Why skimmed | Why it's not a baseline candidate (no code, low traction, wrong setup, etc.) |

---

## 5. Seed Papers to Start With

Based on the LLMC+ paper's references and the distillation landscape, start with these categories:

### Must-Read Foundational Papers (deep read even without code)
1. **Gou et al. 2021** - "Knowledge Distillation: A Survey" (cited in LLMC+) -- comprehensive KD survey
2. **He et al. 2025** - "DA-KD: Difficulty-Aware Knowledge Distillation for Efficient Large Language Models" (cited in LLMC+, ICML 2025) -- directly relevant, recent

### Priority Target: Finding THE Baseline Paper
The goal of the literature review is ultimately to select **one** widely recognized baseline. Search for:
3. Papers on distilling LLaVA-family models (most studied VLM family in LLMC+)
4. Papers on distilling Qwen-VL / Qwen family models (Qwen3-8B→1.7B is an ideal test pair)
5. LLM distillation papers with code that could transfer to VLMs (e.g., TinyLLaMA, distilled Llama variants)
6. Papers combining distillation with quantization for VLMs

**Baseline selection checklist** (the chosen paper must pass ALL of these):
- [ ] Can you `git clone` and find training scripts (not just eval)?
- [ ] High GitHub stars / strong community adoption?
- [ ] Does it support or can be adapted to a 7-8B teacher and 0.5-2B student?
- [ ] Are dependencies reasonable (not locked to a very specific CUDA/PyTorch version)?
- [ ] Is the training data accessible (public datasets, not proprietary)?
- [ ] Fits on 4×A100 GPUs? (check reported compute requirements)
- [ ] Published at a recognized venue or widely cited preprint?

### From LLMC+ Toolkit Context (Deferred)
7. ~~Review how LLMC+'s codebase is structured~~ -- **deferred per mentor's guidance**. Do not focus on LLMC+ integration at this stage. Revisit after baseline reproduction is complete.

---

## 6. Repository Initialization

### Suggested Directory Structure

```
Main Project/
├── initialization_plan.md          <- This file
├── literature_review/
│   ├── reading_log.md              <- Tracking all papers read with triage decisions
│   ├── deep_reads/                 <- Detailed notes for deep-read papers
│   │   └── [paper_name].md
│   ├── taxonomy.md                 <- Evolving taxonomy of distillation methods
│   └── gap_analysis.md             <- Identified gaps and research opportunities
├── references/
│   └── papers/                     <- Downloaded PDFs organized by topic
├── baseline/                        <- The selected baseline method
│   ├── README.md                   <- Setup guide, dependencies, GPU requirements
│   ├── repo/                       <- Cloned baseline repo (git clone here)
│   ├── original_results.md         <- What the paper claims (copy their tables)
│   ├── our_results.md              <- What we reproduced on our hardware (4×A100)
│   ├── cross_benchmark.md          <- Results on benchmarks the paper didn't test
│   ├── setup_log.md                <- Environment setup steps, issues encountered, solutions
│   └── analysis.md                 <- Where does it struggle? What can we improve?
├── experiments/                    <- Our own experiments (later phase)
│   ├── configs/
│   └── scripts/
├── docs/
│   └── meeting_notes/              <- Notes from mentor meetings
└── paper/                          <- Draft paper (later phase)
```

### Immediate Next Steps (This Week)

1. **Set up the directory structure** above
2. **Read the Gou et al. 2021 KD survey** to build foundational understanding
3. **Run the search queries** from Section 3.2 and collect an initial paper list (aim for 30-50 candidates)
4. **Filter for code availability first** -- check every candidate for a working GitHub repo
5. **Triage the filtered list** using the full framework in Section 4.1
6. **Deep read the top 3-5 papers with code** and fill in the extraction template
7. **Rank baseline candidates** using Section 4.1.1 criteria. Present top 2-3 to mentor for final decision.
8. **Clone the selected baseline repo** and attempt a minimal setup on the V100 (install deps, verify scripts exist, run a toy training step)
9. **Start `taxonomy.md`** with an initial categorization of distillation methods for VLMs

### Questions for Mentor (Answered)

| Question | Mentor's Answer (2026-08-04) |
|----------|------------------------------|
| How many methods to reproduce? | **ONE baseline** -- select the most widely recognized paper with high GitHub stars |
| What to do after reproduction? | Explore adaptively incorporating compression **during** distillation |
| Focus on LLMC+ train-free methods now? | **No** -- defer LLMC+ integration to a later stage |
| GPU resources? | **4×A100 (team) + 1×V100 (school)** -- 4×A100 is the primary compute for distillation |

### Remaining Questions for Mentor (Next Meeting)

- Which specific model family pairs for 7-8B → 0.5-2B distillation? (e.g., Qwen3-8B→1.7B, Qwen2.5-VL-7B→2B, LLaMA-3-8B→1B)
- Are there specific benchmarks beyond LLMC+'s suite that we should target?
- Should I present 2-3 baseline candidates for you to review, or pick the highest-starred one directly?
- What does "adaptively incorporating compression during distillation" look like concretely? (Any reference papers in mind?)

---

## 7. Key Research Questions to Keep in Mind

As you read papers, keep these guiding questions in view:

**For baseline selection (Phase 1):**
1. **Which paper is the most recognized baseline** for VLM distillation right now? (Stars, citations, adoption)
2. **Does the baseline support our target setup** (7-8B → 0.5-2B, same family)?
3. **What benchmarks does the baseline cover**, and which does it skip?

**For reproduction and analysis (Phases 2-3):**
4. **Do our reproduced results match their claims?** Where are the discrepancies?
5. **How does the baseline perform on fine-grained tasks** (DocVQA, OCR) where train-free methods fail?
6. **How does the baseline handle multi-modal alignment** -- does the student preserve vision-language grounding?
7. **What is the training cost** on 4×A100? Is it practical?

**For the compression-during-distillation extension (Phase 4):**
8. **Where does the baseline waste capacity?** Can compression during training eliminate redundancy the baseline misses?
9. **Can we adaptively prune/quantize during the distillation loop** without degrading student quality?
10. **What training data and compute budget** makes distillation practical vs. just using a smaller pre-trained model?

---

## 8. Risk Factors and Mitigation

| Risk | Impact | Mitigation |
|------|--------|------------|
| Literature too vast, review takes too long | Delays baseline selection | Strict triage (Section 4), timebox to 3-4 weeks; goal is ONE baseline, not exhaustive survey |
| Selected baseline code doesn't reproduce | Blocks Phase 2 entirely | Have a backup candidate ready; test minimal setup before fully committing |
| Baseline results don't match paper claims | Unclear if method or setup issue | Document discrepancies carefully; check GitHub issues for known problems; contact authors if needed |
| 4×A100 insufficient for 7-8B→0.5-2B distillation | Can't run experiments | Likely fine (A100 handles this well); fall back to smaller pairs or gradient checkpointing if needed |
| Compression-during-distillation doesn't improve results | Weakens the paper's contribution | The reproduction + cross-benchmark analysis alone is still a valid contribution; pivot to analysis focus |
| Overlapping with concurrent publications | Novelty reduced | Monitor arXiv weekly; the "compression during distillation" angle is likely less crowded than pure distillation |
| Few papers have code for VLM distillation | No good baseline candidates | Broaden to text-only LLM distillation code and adapt to VLMs; this adaptation itself becomes a contribution |
| 7-8B→0.5-2B pair not supported by baseline | Can't run in target setup | Check adaptability during selection; most good repos parameterize teacher/student models |
