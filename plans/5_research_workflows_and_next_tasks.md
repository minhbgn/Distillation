# Research workflows and next tasks

**Updated 26 November 2026.**

## 1 Project priorities

My earlier recommendation to defer LLMC+ gave the side study too much priority. This guide replaces that recommendation. :codex-annotation{index="1"}

| Track | Goal | Scope |
| --- | --- | --- |
| **Main: adaptive layer compression** | Develop and test useful choices of compression method, budget and layer placement. Let literature and experiments shape the exact algorithm. | Continue LLMC+ reference reproduction and Qwen3 integration. |
| **Side: GRACE loss ablation** | Understand what CE, gated-logit KD and relational KD contribute under the existing QAT setup. | Keep code, runs and reports within the GRACE experiment workflow. |

The side study does **not** gate LLMC+ progress. A crowded field still has research opportunities; earlier layer-wise methods define comparisons, not a reason to abandon the main direction.

The main project can become an **optimization problem**: choose layer actions to preserve quality under memory/runtime limits. Exploration experiments establish the useful actions, signals and costs needed to formulate that problem. These are connected stages. The final objective, constraints and controller remain open.

## 2 Clarify the BF16 starting point

Your existing pipeline is:

```text
Same released BF16 SFT initialization
    → CE-only QAT       → QAT model
    → CE + KD with QAT  → GRACE counterpart
```

The BF16 CE/KD rows I previously proposed meant **additional adaptation without quantization**. They were extra controls, not a description of your existing models. They are optional here. They become necessary only if you later claim that quantization specifically changes KD's benefit.

## 3 Give each tool a concrete output

| Tool | Use | Output to keep |
| --- | --- | --- |
| [Undermind](https://www.undermind.ai/) | Targeted literature discovery. | Closest papers and reasons they affect a decision. |
| [SciSpace](https://learn.scispace.com/guide/read-a-paper-with-chat-pdf) | Read methods and check source-linked answers. | Verified method cards with equations, tables and assumptions. |
| [Elicit](https://support.elicit.com/en/articles/14759154-systematic-reviews-in-elicit) | Screen papers and extract comparable fields. | One evidence matrix; a local spreadsheet also works. |
| [ResearchRabbit](https://learn.researchrabbit.ai/en/articles/12454456-what-is-researchrabbit-and-how-does-it-use-the-citation-network) | Follow references and later citations. | Missing connections or competing approaches. |
| [Scite](https://scite.ai/features) | Inspect supporting, contrasting and mentioning citation contexts. | Evidence that strengthens or limits a specific claim. |

Check important numbers against original tables. Citation labels and repeated AI summaries do not establish truth. Use tools when their output resolves a question; every task does not need all five.

## 4 Plan the GRACE side study before coding

### Step A Read the relevant mechanisms

Use **SciSpace first**. Start with GRACE, LLAVADI, SPEED-Q and ProQuant from the [decision report](VLM_Compression_Research_Decision_Report.md). Focus on losses and controls rather than reproducing entire methods.

Prompt, one paper at a time:

> Explain this paper's CE and KD objectives. Identify supervised positions, teacher/student alignment, loss normalization, weights, schedules and trainable modules. Which ablations isolate each component? Give exact source locations. Separate what transfers to our weight-only LoRA-QAT setup from what requires a different experiment. Mark missing settings as unknown.

**Done when:** you can explain each term and list the settings a fair ablation must preserve.

### Step B Match those methods to our code

Use a **coding assistant with repository access**, in read-only planning mode. Online paper tools cannot verify local code without receiving it.

> Read our GRACE trainer, loss code, saved recipes and reports. Map CE, GDKD, RCKA and the beta controller to their actual implementations. Check masks, alignment, trainable parameters, effective updates and native/export computation. Identify existing results we can reuse and unresolved checks. Do not change code or launch runs. Produce a short implementation specification for the loss ablation below.

Use this matrix; every arm retains QAT:

| Arm | Objective | Purpose |
| --- | --- | --- |
| A | CE | QAT control. |
| B | CE + GDKD | Incremental logit-KD effect. |
| C | CE + RCKA | Incremental relational-KD effect. |
| D | CE + GDKD + RCKA | Combined GRACE effect and interaction. |

Reuse A/D when their verified computation matches. Keep initialization, data/order, LoRA scope, updates, optimizer, processor and evaluation fixed. State controller behavior explicitly: keep the same rule for arms using GDKD; disable it when GDKD is absent. Separate controller or loss-strength tuning from this first component comparison.

### Step C Finish the implementation specification

Before coding, require:

1. Exact switches and files for each arm, including how a disabled loss stops contributing gradients.
2. Small checks for loss masks, parameter updates and native/export differences.
3. A fixed development evaluation, per-task metrics and saved predictions.
4. A compute limit, run order, reuse rules and fresh output paths.
5. An outcome map: which result leads to a weight/controller test, confirmation, or stopping the side study.

Short runs check mechanics. They do not establish final quality rankings. Keep confirmation data separate from choices made using development results.

## 5 Analyze the adaptive-compression literature

### Step A Give Undermind the project context and search brief

Use **Undermind**, continuing the existing search where useful but expanding beyond its earlier framing. The purpose is to understand the design space and find defensible research opportunities. Our early implementation choices are starting points; the literature should help shape the eventual algorithm and toolkit.

The context below follows the [LLMC+ reproduction status](../reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md) and the [completed November 25 token-reduction report](../reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/REPORT.md). Paste the entire block into Undermind; it is self-contained.

```text
PROJECT CONTEXT

We are at an early stage of a research project on adaptive layer-wise compression of generative vision-language models (VLMs/MLLMs). Much remains to explore: the action space, features, objective and decision algorithm are not finalized. Our central goal is to develop and evaluate an algorithm that chooses compression techniques, strengths and layer placements under quality and memory/latency constraints. A complementary practical deliverable could be a modular experimentation toolkit, analogous in spirit to LightCompress/LLMC+, for composing compression operators, plugging in decision policies and comparing them reproducibly. We want the review to inform both possibilities; we are not claiming either is already novel.

Our current foundation is Qwen3-VL-2B, an 8B teacher and LoRA-based QAT from a released BF16 SFT initialization, with CE-only and GRACE-style KD comparisons. We have a packed weight-only W4A16 runtime; activations and KV cache remain floating point. A completed frozen-W4 sweep covers seven image suites and five video evaluation settings, comparing resizing, uniform token selection and contiguous-bin embedding averaging at nominal 50%, 25% and 10% retention. Uniform/averaging compact tokens before decoder layer 0; these are simple baselines, not content-aware or adaptive layer policies. Rankings vary with task and budget, motivating investigation rather than demonstrating that adaptation works. Matched BF16 sweeps remain incomplete.

Next we plan a bounded FastV/DART reference reproduction through LightCompress/LLMC+ on Qwen2.5-VL-7B, then a validated Qwen3-VL-2B port. Source preparation is complete; environment setup and numerical evaluation remain pending. Initial experiments may hold W4 fixed while varying token methods, budgets and placement. Broader compression families remain research options. QAT/KD are offline ways to build or recover compressed models, distinct from runtime actions. We have shared access to four A100 40GB GPUs, so identify small informative experiments alongside more ambitious designs.

SEARCH QUESTION AND COVERAGE

Collect literature on how VLM compression algorithms decide WHAT to compress, HOW, HOW MUCH, WHERE across layers/components, and WHEN to decide. Prioritize generative VLMs, image/video understanding and layer-wise or cross-layer control. Include influential single-method reducers as building blocks/baselines. Search adjacent LLM, vision-transformer and automated compression work where it contributes a transferable decision mechanism; label that evidence separately from direct VLM results.

Cover token pruning, merging and hybrid reduction; mixed-precision weight/activation/KV quantization; structured pruning or layer skipping; and low-rank or other compression where relevant to method selection. Include joint/composed compression and frameworks supporting policy experimentation. Treat LLMC+/LightCompress and GRACE as starting references, not boundaries. Follow references and citing papers, and search alternative terminology such as adaptive inference, dynamic sparsification, conditional computation, budget allocation, compression policy search and hardware-aware optimization. Include recent preprints and earlier foundations; report the search date and coverage limits.

HOW TO CLASSIFY THE DECISION ALGORITHM

Separate these axes rather than assigning every paper a single 'adaptive' label:

1. Decision timing/conditioning: hand-designed or offline-searched fixed layer schedule; task/category-label lookup; prompt/input-conditioned recipe; or decisions recomputed during the forward pass using current layer state. State whether labels are supplied, inferred or unavailable at deployment, and whether the policy handles previously unseen inputs/tasks.
2. Action: one predetermined technique with adaptive token counts/precision, hard selection among different techniques at each layer, or a weighted/soft mixture of techniques or their scores. Distinguish score fusion from genuinely mixing operators, and from weighting training losses. Does the method jointly choose technique, strength and placement, or optimize only one?
3. Policy construction: heuristic threshold/ranking, sensitivity or reconstruction analysis, constrained optimization/search, learned router, reinforcement learning, differentiable relaxation, or another mechanism. Explain how features become actions, how constraints are enforced, and what is learned or calibrated offline versus computed online.

A deterministic function can still be input-adaptive. Distinguish static versus dynamic, hard versus soft, and deterministic versus stochastic; do not equate 'deterministic' with 'fixed'. A fixed compression operator can also use input-dependent token rankings while keeping its method, budget and layer schedule fixed: record that level of adaptation precisely.

For the closest methods, extract the features/signals used: attention or cross-modal relevance, entropy/confidence, feature similarity/diversity/redundancy, token importance, layer sensitivity, quantization error, prompt/task cues, spatial/temporal structure, and resource estimates. Identify where each signal comes from, when it becomes available, its extraction cost, and whether it needs annotations, teacher access, calibration data or an extra forward pass. Explain the paper's distinctive contribution relative to its nearest predecessors, supported by method details and ablations rather than the abstract alone.

GAP DISCOVERY AND COMPOSITION

First map what existing work establishes and its assumptions, then actively investigate meaningful gaps, complementary mechanisms and possible modifications. Consider whether combining or changing signals, operators, allocation rules, decision timing or training objectives could address a specific unresolved limitation. Examples to investigate, not preferred conclusions: switching pruning/merging by layer versus only changing one reducer's budget; adapting their relative weights; coordinating token reduction and precision; or conditioning a cross-layer budget on the request. Also investigate alternatives discovered in the search.

For each promising combination/twist, explain compatibility, information lost or preserved, the interaction it is meant to exploit, the closest existing solution and the smallest fair test. Consider strong fixed, single-technique adaptive and task-lookup baselines where relevant. Count signal extraction, routing, switching, kernels, model residency and cache effects; distinguish FLOPs/token savings from measured latency/memory. Our Qwen3 port must also preserve multimodal positions, DeepStack features and cache consistency.

Do not start by deciding that a technique combination is uninteresting or that prior adaptive compression makes this project redundant. Before making that judgment, compare the actual action space, conditioning, objective, constraints and evaluation, and search for meaningful remaining differences. Report full overlap when supported, partial overlap precisely, and unresolved evidence honestly. Equally, do not manufacture a gap, assume an untested combination helps, or treat absence from the retrieved collection as proof of novelty. The aim is an evidence-backed route forward, including a revised algorithm or a useful toolkit contribution if warranted.

REQUESTED OUTPUT

A. A grouped literature collection, with a concise taxonomy of decision mechanisms. Aim for 15–25 relevant candidates if available, with 8–12 closest or mechanistically distinct papers examined more deeply; group near-duplicates and retain a wider bibliography.
B. A comparison matrix: paper/year/version and original link; model/task; compression operators; decision granularity/timing; fixed versus conditioned elements; hard choice versus adaptive weights; features; algorithm/objective/constraints; offline requirements; measured cost and policy overhead; distinctive contribution and supporting ablations; limitations; code/toolkit availability. Mark unknown or abstract-only entries explicitly.
C. A synthesis of common techniques/features, distinctive advances, complementary designs and conflicting findings. Compare toolkits' operator composition, policy interfaces and evaluation support, identifying verified capability gaps separately from algorithmic gaps.
D. Three to five candidate research opportunities, each with closest prior work, the exact unresolved difference, a plausible mechanism/combination/twist, why it matters, feasibility on our setup, minimal experiment and a result that would reject it. Give novelty confidence and the next targeted search needed, rather than declaring confirmed novelty.
E. A short reading and implementation order for our early-stage project. Cite original-paper sections/equations/tables for decisive claims; distinguish authors' claims, verified evidence and your proposed extensions. If full text or settings are unavailable, report the uncertainty rather than filling it in.
```

**Done when:** the search yields a grouped collection, a source-backed comparison of decision mechanisms, and candidate gaps with explicit overlap and uncertainty. A list of papers sharing the word “adaptive” is insufficient.

### Step B Build one evidence matrix

Use **Elicit** to extract these fields. Verify decisive entries with **SciSpace**:

| Field | Question |
| --- | --- |
| Decision | Which operator, strength, precision and layer placement are chosen jointly? One technique, hard method selection, soft operator mixture, or score fusion? |
| Adaptation | Which elements are fixed, task-label-based, input-conditioned or recomputed per layer? Classify deterministic/stochastic separately. |
| Signals | Task labels, prompt, activations, attention, redundancy, sensitivity? When are they available, at what cost, and are labels supplied or inferred? |
| Objective | What quality metric and resource constraint are optimized? |
| Mechanism | How does the signal produce an action? Is training/calibration required? |
| Contribution | What changes relative to the nearest predecessor, and which ablations support that distinction? |
| Evidence | Which controls show why it works? Which tasks/models fail? |
| Runtime | Are selection cost, kernels, cache behavior and actual latency/memory measured? |
| Transfer | What prevents direct use in Qwen3 or our QAT runtime? |
| Toolkit | Can operators and policies be composed or replaced? What evaluation/provenance support is verified? |

Keep a source location for every decisive entry. “Not reported” differs from “tested and ineffective.”

### Step C Synthesize across papers

Give the verified matrix to a reasoning assistant. Ask for analysis, not another paper summary:

> Group these methods by the decision they make and the information they use. Explain their shared assumptions, complementary mechanisms and genuine disagreements. Check whether apparent disagreements come from different tasks, budgets or measurement rules. Develop the strongest three research questions from the search, including useful combinations or modifications where supported. For each, name the closest methods, the exact unresolved difference, why it matters, and the smallest experiment that could reject the idea. Examine compatibility and remaining design freedom before concluding redundancy; identify full overlap when the evidence supports it. Do not call an untested combination novel merely because it is absent from this table. Separately identify any concrete toolkit capability that would let us test these questions more reliably.

Useful **questions to investigate**, not established gaps:

- Does input/task conditioning improve on a fixed layer schedule at equal measured cost?
- Does choosing between pruning and merging help more than adjusting one method's token budget?
- Do adaptive operator weights or fused selection signals help beyond hard method selection, and what do they cost?
- Can token budgets and supported per-layer precision be coordinated better than optimized separately?
- Can a cheap signal predict when a layer needs more visual information?
- Does a layer policy remain useful under QAT and real cache/kernel constraints?

### Step D Challenge each candidate gap

Use **ResearchRabbit** to inspect references and later citations of the closest methods. Use **Scite** for claims with disputed support. Return to **Undermind** for a narrow search around the proposed mechanism and its alternative names.

Keep a candidate only when you can fill this short card:

```text
Existing methods establish:
Their relevant shared assumption or limitation:
Our proposed difference and why it could matter:
Closest competing explanation/method:
Smallest fair experiment and total-cost baseline:
Result that would reject the idea:
Remaining novelty uncertainty:
```

Take two or three completed cards to your professor and PhD guide. They support choosing a precise question without pretending the final algorithm is already known.

## 6 Connect the main research to LLMC+ work

Continue the [LLMC+ execution plan](../reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md): **Qwen2.5-VL reference → validated Qwen3 port → compression-policy experiments**.

| Task | Why it matters |
| --- | --- |
| Run and explain the reference reducers. | Learn their behavior, required signals and costs. |
| Validate the Qwen3 adapter. | Make the candidate actions trustworthy on our actual model. |
| Measure a small layer/budget sweep. | Test whether different choices create useful quality–cost tradeoffs. |
| Compare a proposed adaptive policy with the best fixed choices. | Test whether adaptation adds value after decision overhead. |

Keep actual token counts, placement and measured runtime/memory. Equal final token counts do not mean equal work when pruning occurs at different layers. A layer sweep alone does not validate an adaptive controller.

## 7 Immediate tasks

1. **Main implementation:** continue the pending LLMC+ environment and correctness steps in the existing README.
2. **Main research:** run the focused Undermind follow-up and create the adaptive-method evidence matrix.
3. **Side study:** use SciSpace and a repository-aware assistant to produce the GRACE ablation specification. Keep it separate from LLMC+.
4. **Before controller coding:** prepare two or three source-backed gap cards and discuss them with your guides.

The working goal is clear: **build reliable compression choices, identify what existing controllers miss, then test a useful layer-wise decision rule.** The exact rule and contribution should emerge from that process.
