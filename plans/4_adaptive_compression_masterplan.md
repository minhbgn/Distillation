# Masterplan for task aware compression of vision language models

Prepared **2026-11-23 (Asia/Singapore)**. Research direction synthesized from the current repository and the student's account of supervisor guidance. New algorithm designs and success thresholds below are proposals. Completed results retain their original protocols and dates.

**Updated 2026-11-24:** the user selected Qwen2.5-VL-7B for the initial published-reference reproduction, followed by the Qwen3-VL-2B port; the earlier LLaVA target is superseded. [Source revision/patch preparation](../reproduction/llmc_token_only/reports/upstream_provenance.md) uses latest verified `main`, pinned to `86f564ddb1d6548b228c67a10509a4ed7264345c`, with the same two compatibility fixes. The v1.5.0 audit remains frozen as historical evidence; environment setup and numerical evaluation remain pending.

The project aims to build an automatic system that chooses useful compression methods, budgets and layer placements for a vision-language model (VLM), given the request and deployment constraints. It should reduce **measured memory and/or inference time while preserving declared task quality**. The route is to establish reliable compression candidates, understand their interaction with quantization-aware training (QAT) and knowledge distillation (KD), and then learn or search for a policy that chooses among them.

The immediate research question is: **can content-aware visual-token reduction improve our existing packed W4 QAT model's quality–cost tradeoff, and can joint training improve it further?** The eventual question is whether task/input features support better compression decisions than the best fixed recipe. General compression across arbitrary models and tasks is a longer-term ambition; the first complete system should work on the current Qwen3-VL backbone and a bounded action space.

Use the [portable research brief](research_tool_context.md) when starting a session in another AI tool. Use this masterplan for the full experimental logic and prompts. The [active checklist](todo_plan.md) remains the task-status record; the [LLMC+ reproduction README](../reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md) remains the detailed immediate execution proposal. This masterplan does not authorize or launch new compute jobs.

Reading route: Sections 1–4 explain the research direction and milestones; Sections 5–6 specify the policy and evaluation; Sections 7–9 cover the five tools and reusable prompts; Sections 10–12 define records, final deliverables and next work.

## 1 What we have established

### Training and evaluation foundation

The experimental family is **Qwen3-VL, 8B teacher and 2B student**, adapted through LoRA under constrained hardware. The selected student starts from the authors' released BF16 **SFT** checkpoint. The name `GRACE-BF16` does not establish that this initialization was distilled. Our relevant comparison is:

```text
Released BF16 SFT initialization
    ├── CE-only LoRA-QAT                    → primary W4 control; W8 reference
    └── LoRA-QAT + GDKD/RCKA distillation   → matched GRACE comparisons
```

In the completed 576-cap / 4,096-training-token study, the seven-suite local means were QAT W4/W8 **75.77/77.37**, versus GRACE **74.56/74.86**. Added GRACE losses did not improve the average under this recipe, although some tasks benefited. These are constrained, single-training-seed findings, and strict paper-level numerical reproduction remains unestablished. They motivate testing when KD helps rather than assuming it always helps. See the [training report](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md) and [comparison proposal](3_llmc_grace_proposal.md).

The retained recipe uses 32,768 saved examples, batch 128, 256 updates, seed 42, maximum 589,824 image pixels and 4,096 total training tokens. **576 is a ceiling on merged visual tokens per image, not a fixed input count or image edge length.** Training averaged 254.64 visual tokens. Shared primary hardware is four A100 40GB GPUs; earlier adaptation runs used two. Available allocation must be checked for each workload.

### Inference compression already tested

The [November 16 report](../reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/reports/history/documents/experiment_report_20261116.md) records **104/120 QAT configurations**: all 70 image configurations and 34 video configurations. TempCompass, VideoMME short/medium and Video-MMMU perception are complete; comprehension and adaptation remain partial in that snapshot. This is a dated report, not a live completion count.

That sweep freezes a CE-only QAT W4 model and compares resizing, uniform visual-token selection and contiguous-bin averaging at nominal 50%, 25% and 10% retention. Uniform/merge remove tokens before decoder layer 0; resizing reduces the encoder's input too. Its backend stores packed INT4 weights and dequantizes tiles for W4A16 computation; activations and KV cache are not INT4. These results establish effects **within W4**, since the matched vanilla/BF16 sweeps are incomplete.

| Observed result | Research implication | Boundary on interpretation |
| --- | --- | --- |
| Merge leads five of seven image suites at nominal 50%; resizing leads all seven at 25% and 10%. | Method ranking changes with budget. Include resizing as a serious baseline. | Actual retained counts differ because of grid rounding; equal nominal retention is not equal cost. |
| TempCompass uniform-25% scores 61.646% versus baseline 61.329%, with about 681 versus 2,716 visual tokens. | Some temporal tasks tolerate substantial spatial reduction. | Five net additional correct answers do not establish a repeatable quality gain; attribute-change accuracy declines. |
| Matched VideoMME resizing-50% scores 61.222% versus 61.500%, with 2.059× observed model-time reduction. | A simple input policy can already offer a strong tradeoff. | This covers short/medium video, the adaptive baseline and that serial recovery pair. |
| VideoMME uniform/merge at stronger reduction lose much more accuracy; some timers mix execution conditions. | Test content-sensitive selection and collect controlled timing. | Those historical ratios cannot all support standalone speedup claims. |

All observations in this table come from the November report. They motivate task-aware decisions but do not validate a router or establish which input features predict a safe action. The current averaging baseline is simpler than similarity-based token merging.

### Next implementation remains proposed

The [LLMC+ README, updated November 24](../reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md#1-agree-on-the-experiment-we-will-reproduce), records source preparation complete and environment/evaluation pending. Its target is **LLMC+ v2, Section 3.3, Table 5's bottom Qwen2.5-VL-7B block** ([PDF page 5](../2508.09981v2.pdf#page=5)), with individual references in **Appendix C, Table 17** ([PDF page 16](../2508.09981v2.pdf#page=16)). Baseline plus FastV/DART at nominal 33.3%/22.2%/11.1% retention across seven suites gives **49 evaluation cells**. Starting visual counts vary; establish the paper's image policy rather than imposing our later Qwen3-VL 576 cap. That paper's seven suites and normalized mean differ from our GRACE suites.

The model choice is resolved: validate the supported Qwen2.5-VL reference first, then port a selected reducer to our Qwen3-VL-2B runtime. A published reference and an architecture port answer different questions; successful Qwen2.5-VL reproduction does not certify Qwen3-VL compatibility. Stage the matrix as baseline plus both 33.3% configurations (**21 cells**), then the remaining **28 cells**. If the exercise stops early, report it as partial and leave missing cells pending.

## 2 Define the final system precisely

The desired interface is:

```text
model + prompt + image/video + hardware + resource budget
    → available task/input features
    → feasible compression recipe and layer schedule
    → compressed inference
    → answer + actual quality/cost evidence collected during evaluation
```

At deployment, the system has the request and its computed features, not its correct answer or future benchmark score. A “correct method” means a feasible action with the best observed tradeoff for the specified objectives, with a conservative fallback when confidence is low.

Separate three levels of adaptation:

| Level | Decision and timing | Initial place in the project |
| --- | --- | --- |
| Offline recipe selection | Search a task/workload and hardware budget, then export a fixed model and layer schedule. | Establish candidate quality/cost frontiers and a simple task-specific baseline. |
| Request-level selection | Use prompt/input features to choose an already supported recipe for each request. | First adaptive prototype, initially with fixed W4 weights. |
| Within-request layer decisions | Use features available at layer l to select a feasible action for subsequent computation. | Extension after request-level selection demonstrates value. |

A layer schedule can vary token budgets across blocks even when selected once per request. This should not be confused with recomputing a decision at every layer. Per-layer adaptive pruning also cannot recover discarded tokens unless the design explicitly stores and reintroduces them and pays that cost.

### Compression actions and their roles

| Action | What changes | Deployment consequence |
| --- | --- | --- |
| Image/frame resizing | Input spatial detail and encoder/decoder token count | Can save vision work; needs safeguards for fine detail. |
| Visual-token pruning | Physically retained visual embeddings, placement and later caches | Decoder savings depend on where tokens disappear. |
| Visual-token merging | Combines embeddings using an explicit rule | Positions, DeepStack features and possibly token mass need consistent treatment. |
| Weight quantization | Weight storage and supported arithmetic path | Benefit requires a packed supported backend; start with existing W4. |
| Structured weight/channel/layer pruning | Model structure and tensor shapes | Later candidate; savings require matching kernels/export support. |
| QAT and distillation | Offline training/adaptation of weights, scales or representations | Candidate recipes may use these; they are not cheap inference-time operators. |

Initially hold W4 fixed and choose token method/budget/placement. Later consider per-layer precision **only among implemented kernel-supported formats**. Serving several complete W4/W8/BF16 variants may erase memory savings; count residency, reload and switching costs. Unstructured sparsity and low bit counts alone do not establish acceleration.

## 3 State the optimization problem and hypotheses

Let x contain the prompt and image/video, h identify hardware/backend, z_l contain features available by layer l, and a_l be a feasible compression action. A candidate policy is `π(x, h, budget, z_l) → a_l`. The optimization target is:

```text
minimize expected task loss of the compressed model
subject to measured latency ≤ the declared latency budget,
           measured peak memory ≤ the declared memory budget,
           per-task quality loss ≤ declared guardrails,
           offline search/training cost ≤ the research allocation.
```

Choose which resource constraints actually apply to the deployment scenario. A memory-focused result can be useful without a latency improvement. Report the quality–latency–memory Pareto frontier: an action is dominated when another is no worse on every objective and better on at least one. If the policy fails a budget, record a violation rather than omitting the request.

| Hypothesis | Comparison that tests it | Evidence against it |
| --- | --- | --- |
| H1 Content-aware selection helps W4. | Frozen W4 + chosen selector versus resizing/uniform/merge, at matched actual K and separately matched measured cost. | No improvement over the best simple baseline after overhead. |
| H2 Joint QAT compensates for token loss. | Jointly trained W4 + selector versus frozen W4 + the same selector, with matched initialization and data exposure. | No reproducible quality/resource improvement; benefit disappears under equal training controls. |
| H3 Input features support useful routing. | Learned/simple router versus best global fixed recipe and an allowed task-specific lookup, at equal budgets. | Routing collapses to one action or loses after decision cost and held-out evaluation. |
| H4 Layers need different compression. | Small searched layer schedules versus uniform schedules under matched cost. | Layerwise complexity adds no useful frontier improvement. |
| H5 A particular KD recipe helps a particular regime. | Matched joint-QAT arms with and without that KD component. | No benefit, harmful task regressions or disproportionate training cost. |

H5 is conditional. The initial mandatory training comparison is CE-only QAT. An automated choice among KD recipes would require a separate offline evidence base; the router must not infer the efficacy of an untested loss from its name.

Automatic compression is established prior work. For example, [HAQ](https://openaccess.thecvf.com/content_CVPR_2019/html/Wang_HAQ_Hardware-Aware_Automated_Quantization_With_Mixed_Precision_CVPR_2019_paper.html) searches hardware-aware mixed precision, and [APQ](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_APQ_Joint_Search_for_Network_Architecture_Pruning_and_Quantization_Policy_CVPR_2020_paper.html) jointly searches architecture, pruning and quantization. Their image-classification settings do not answer our VLM question, but they prevent claiming “automatic selection of compression methods” alone as novel. The literature review must establish the closest VLM work before narrowing a contribution.

## 4 Execute in milestones with decision gates

| Milestone | Work and concrete deliverable | Gate before expansion |
| --- | --- | --- |
| M0 Freeze context and evidence | Current-status summary, paper/claim matrix, declared tasks, metrics, primary hardware and provisional research question. Use existing results. | Distinguish local findings, paper claims and hypotheses; record remaining scope decisions. |
| M1 Learn and reproduce a bounded LLMC+ slice | Resolve model choice, isolate LightCompress, pin code/env/data, validate baseline/FastV/DART, write quality/token/cost report and working quick start. | Baseline and selector semantics validated; label exact/adapted/partial reproduction accurately. Follow the detailed README's pilot and budget gates. |
| M2 Compose one selector with frozen QAT W4 | Image-first adapter, r100 parity, development sweep at r100/r075/r050/r025; simple reducers as controls. Preserve packed quantizer. | Correct masks/positions/DeepStack/cache and measured useful tradeoff; otherwise bounded diagnosis or alternative candidate. |
| M3 Test sequential versus joint QAT | Two training arms from the same SFT initialization; shared training recipe; report quality and GPU-hours. | Verify effective updates/export parity and a credible comparison before adding KD or more training methods. |
| M4 Build the first automatic selector | Bounded action library, deployment feature extractor, simple policy, held-out evaluation and decision-cost accounting. | Improve over best fixed and task-aware baselines, or explain lack of headroom. M4 can start with frozen-model actions while M3 is assessed. |
| M5 Extend layer control and generalization | Small layer schedules, then optionally supported precision/structural choices; video adapter; one additional task/model setting where feasible. | Gains survive held-out tasks/inputs and total overhead. Broader compression is conditional on evidence and remaining budget. |
| M6 Deliver a reproducible research result | Configs/checkpoints, policy, evaluation harness, provenance, negative cases, thesis/report and demonstration. | Another researcher can reproduce the central comparison and understand its scope. |

Do not turn M1 into an exhaustive toolkit benchmark. Its purpose is to verify one transferable mechanism. Do not make completing every historical evaluation cell a prerequisite for M2; close only the gaps needed for the chosen scientific comparison.

### Required sequential and joint controls

| Arm | Training | Evaluation | Scientific role |
| --- | --- | --- | --- |
| A | Existing unpruned CE-only QAT W4 | Full tokens | Quality/cost reference. |
| A plus reducer | Reuse A; no added training | Chosen reducer and budget | Sequential composition. |
| B | Same BF16 SFT start, reducer active during CE-only QAT | Same reducer/budget as A plus reducer | Joint adaptation benefit. |
| B full-token diagnostic | Reuse B | Full tokens where supported | Diagnose specialization to reduction. |
| Optional matched KD arm | B's recipe plus one motivated KD change | Same inference contract | Incremental KD effect. |

Reuse A only if its computation and protocol match. If B instead receives continuation training, add a matched continuation control. Equal 256-update exposure does not imply equal compute. Hard top-k does not receive ordinary gradients through its discrete indices; joint QAT may adapt the retained features without learning the selector itself.

### Compare distillation strategies after the QAT control

The broader training question remains **which distillation strategy helps a quantized, token-reduced student, on which tasks, and at what cost?** Establishing CE-only controls first makes that comparison interpretable. A bounded follow-up can compare CE-only, CE plus GDKD, CE plus RCKA, and CE plus both, beginning with the single component most strongly motivated by the failure analysis. Add alternative KD methods from the literature only when they offer a distinct, testable mechanism.

Keep teacher, initialization, data/order, trainable parameters, updates, quantizer and inference selector fixed across these loss comparisons. Separate any retuning budget and report teacher/training cost. If resources permit, repeat the selected loss contrast with and without token reduction: this tests whether the KD effect changes under reduction. Without that contrast, report a result for the tested compressed setting rather than claiming a general KD–compression interaction. Existing unpruned GRACE results motivate the study but cannot replace newly matched arms when the computation changes.

## 5 Design a bounded automatic policy

Start with a measured finite library: no reduction; resizing; uniform; contiguous-bin merge; and one validated content-aware selector, at a few budgets. An action record should contain method, actual-count rule, placement/schedule, precision/backend, preprocessing policy and compatible model revision. Include no-op in every feasible action set.

Ultimately there are two connected decisions: an offline planner chooses which model/compression/training recipe to build, and a runtime policy selects among the resulting supported actions. The offline planner can compare QAT and KD recipes using measured development evidence and training budgets. The runtime policy cannot apply a new KD objective instantly; it needs the corresponding adapted model or shared supported parameterization already available.

Build features in increasing order of cost:

1. Prompt length and task cues, image dimensions/aspect ratio, modality, video duration and sampled-frame count, baseline token estimate and requested resource budget.
2. Already computed visual-feature statistics, such as redundancy or dispersion, when they are available before the chosen action. Include their collection overhead.
3. Layer features such as selection-score margins or activation statistics only if the target backend can expose them cheaply and consistently. A feature measured at layer 5 cannot justify skipping computation already performed in layers 0–4.

Explicit user task metadata can be a valid input when the intended product provides it. Benchmark names or answer labels are not a deployment task detector. A predicted “OCR-like” request should be checked for misclassification and conservative fallback behavior.

Proposed first algorithm:

```text
Offline:
  Measure each supported action on development inputs.
  Fit lightweight predictors of quality risk, latency and memory.
  Calibrate conservative risk margins on a separate validation split.

For a new request:
  Extract only features available before the decision.
  Remove incompatible actions and those predicted to violate constraints.
  Choose the feasible action with the lowest estimated quality risk,
    breaking acceptable-quality ties using the declared resource objective.
  Fall back to a validated conservative action if uncertainty is high.
  If no supported action fits, report that the budget is infeasible.
```

First compare a small decision tree or calibrated lookup with simple heuristics. Add a more complex learner only if it fixes a demonstrated limitation. For layer control, search a small number of monotone token schedules or layer groups before considering a decision at every block. Progressive reductions must respect the surviving population and the selector's required inputs.

Use ground-truth correctness **offline** to train/evaluate risk predictors if appropriate; never feed it to the deployed policy. One correct answer is a noisy quality label. Validate expected performance across grouped examples and task strata rather than claiming per-request correctness guarantees.

Measure oracle headroom before a large policy project. An offline oracle can choose the best feasible candidate using the true evaluation outcomes; it is an upper reference restricted to the tested library, with explicitly defined cost constraints. If it barely beats the best fixed recipe, seek better actions or cheaper features. The oracle is not deployable and its cost assumption must state whether it uses measured or predicted per-request latency.

## 6 Protect the experimental comparison

### Data and scoring

Use separate **training**, **policy development**, **validation** and **final confirmation** populations. Keep videos/images and all associated questions together; keep MMBench rotations and HallusionBench groups together. Split before action selection. Existing benchmark results have informed the hypotheses, so use them for development and describe them as exploratory. Reserve new IDs, an untouched task or another declared population for confirmation; check source overlap when feasible.

Keep the seven existing image suites visible: HallusionBench, MMBench EN, ScienceQA, AI2D, MMMU, SEED-Bench image and MMStar. Preserve their actual metric definitions and any explicitly defined historical mean. Add OCR/detail diagnostics separately. Video confirmation should preserve TempCompass category checks and the VideoMME short/medium population; incomplete Video-MMMU splits remain explicitly partial. Do not combine raw incompatible metrics or compare the local mean directly to LLMC+'s mean.

### Resource measurement

Report packed model bytes, resident weights, peak allocated/reserved GPU memory and, when material, host staging/cache memory. Record actual retained counts **per layer**, vision time, selector/feature-extraction time, prefill, decode, full request latency, generated-token counts and any model-switching cost. Separate setup/packing from steady-state serving, and report total training/search GPU-hours.

Use fixed hardware/backend and a declared, stratified timing manifest. Run one job at a time on the selected device, warm up outside timers, alternate method order and repeat measurements. Report natural-answer latency and a separate fixed-output-length comparison, with medians/tails and uncertainty where sample size supports them. Recompute the timed requests; replayed answers are unsuitable for measuring their inference latency. Existing first-three-example timing is diagnostic.

Compare equal actual K to study selection quality, and equal measured latency/memory to study deployment value. A fifth-layer selector pays for full-token early layers; matching its final K to layer-0 pruning does not match total work. Resizing also saves vision work that post-encoder pruning retains.

### Correctness and video constraints

Require no-op parity, preserved supervised/text/special tokens, valid original multimodal positions, aligned DeepStack streams, finite outputs, correct layer/cache sizes, repeat-request state isolation and functioning multi-token decoding. Keep the QAT codes/scales and strict packed execution; a toolkit PTQ substitution would change the question.

Video uses 2 fps/full-duration sampling with a declared spatial policy. The current recovery baseline has a 131,072 operational token cap and 512-token chunked prefill. “100%” means that adaptive baseline. A global late-layer selector cannot be silently replaced with a chunk-local decision. Design staged prefill/cache handling explicitly; early full-token caches and later compact caches may differ in length. Avoid materializing full quadratic attention for very long prompts.

If KD returns, align teacher/student answer tokens and retained visual identities. Different hidden dimensions can be compatible with relational alignment; unmatched token rows are a separate problem. During teacher-forced training, selection must not inspect future ground-truth answer tokens.

### Uncertainty and acceptance

Use paired comparisons on identical IDs, with resampling by video/image/group where needed. Evaluation uncertainty and variation across training seeds answer different questions; repeat training for the central positive result if budget allows. Keep task/category losses visible when reporting averages.

Before final runs, freeze these fields: primary quality metric and population, maximum allowed average loss, task/category guardrails, minimum useful latency or memory gain, tolerated budget-violation rate, timing sample/repetitions and compute ceiling. **Illustrative discussion values only:** at most 1 pp average quality loss, no more than 2 pp loss on protected categories, and at least 1.2× latency improvement or 20% lower peak GPU memory. Replace these with justified values before results are inspected. The LLMC+ README's proposed paper-agreement tolerances are a separate reproduction criterion.

## 7 Use the research tools for distinct deliverables

The following capabilities were checked against official pages on **2026-11-23**. Their assignment here is a workflow choice: capabilities overlap, and no tool establishes complete coverage or scientific truth. Subscription limits and full-text access should be checked in the account before committing a large review.

| Tool | Documented capability and source | Assignment in this project | Required output and check |
| --- | --- | --- | --- |
| Undermind | Deep literature discovery, relevance explanations, a paper/PDF workspace and monitoring. [Official overview](https://www.undermind.ai/) | Find prior work answering a defined research decision, including close competitors and negative findings. | Deduplicated candidates with identifiers, relevance and evidence-access status; inspect original sources for decisive claims. |
| SciSpace | PDF questions with source-linked answers; explanations of text, equations, tables and figures. [Chat with PDF](https://scispace.com/chat-pdf) | Reconstruct shortlisted methods and exact experiment conditions. | Method/evidence card with page, equation/table and verified numbers; manually inspect critical cells and footnotes. |
| Scite | Smart Citations classifies citation statements as supporting, contrasting or mentioning; it also offers literature search and an assistant. [Official features](https://scite.ai/features) | Audit a specific claim's later reception and find criticism, replication or boundaries. | Claim-level citation contexts and full-paper follow-up. A classifier label is a lead, not a verdict. |
| Elicit | Review workflow spanning search, screening, extraction and reports, with configurable criteria/columns. [Official workflow](https://support.elicit.com/en/articles/14759154-systematic-reviews-in-elicit) | Maintain a comparable evidence matrix and explicit eligibility decisions. | Structured export with source locations and missing values; spot-check and reconcile with original PDFs. |
| ResearchRabbit | Expands from seed papers through references, citations and related connections. [Official explanation](https://learn.researchrabbit.ai/en/articles/12454456-what-is-researchrabbit-and-how-does-it-use-the-citation-network) | Follow foundations, later extensions and nearby research clusters to check coverage. | Candidate additions with seed/direction/reason; use separate recent searches for weakly connected new work. |

Replace “Undermind finds everything” with “Undermind broadens discovery.” Replace “Scite verifies the facts” with “Scite helps locate citation evidence that we verify.” A later, higher-scoring paper may use a different protocol; a paper that mentions a claim neither reproduces nor refutes it. No contrasting citations can mean limited coverage or a very recent paper. Repeated summaries from several AI tools are not independent evidence.

## 8 Run a focused literature pipeline

### Search tracks tied to decisions

| Track | What to find | Decision it must inform |
| --- | --- | --- |
| Joint training | QAT + token reduction, KD after reduction, precision-aware selection, sequential versus joint adaptation. | What M3 should test and whether our proposed distinction is already covered. |
| Adaptive control | Task/prompt-conditioned budgets, dynamic token allocation, layer schedules, automatic pruning/precision search. | Smallest defensible policy design for M4/M5. |
| Deployment | Real packed low-bit VLM inference, attention/cache compatibility, long-video selection and overhead. | Which candidate can actually run and save resources here. |
| Failure and robustness | OCR/fine detail, spatial reasoning, temporal changes, hallucination and multi-turn degradation. | Protected categories and conservative fallback rules. |

Search both recent work through the search date and older foundations. Record the covered date range instead of assuming it. Use the [existing reading guide](llmc_qat_reading_guide.md) for candidate leads, and verify their exact versions before relying on them. A title or earlier note is not a verified novelty comparison.

### A repeatable cycle

1. **Name one decision.** For example: “Which content-aware method is compatible with our W4 runtime without full attention matrices?” Paste the portable brief, then the relevant prompt below.
2. **Discover.** Run one focused Undermind search per unresolved decision, retaining query/date and coverage gaps. Avoid launching a second near-identical search before screening the first.
3. **Screen in Elicit or a local table.** Deduplicate by DOI/arXiv identity and version. Initially triage about 20–30 candidates, select about five for close inspection and at most two or three for deep reading. These are attention limits, not claims of review completeness.
4. **Check the citation neighborhood.** Grow separate ResearchRabbit collections around training interactions, adaptive control and deployment. Trace foundational references and later citations without letting one popular cluster define the whole review.
5. **Read decisive papers in SciSpace.** Verify the actual method, precision, selection location, task population, backend and training cost against the PDF and author code. Critical numbers require the table row, column, units and footnotes.
6. **Audit decisive claims in Scite.** Inspect later citation passages and full methods where necessary. Update the claim card to supported-within-scope, challenged, unresolved or out-of-scope; preserve disagreement.
7. **Make a research decision.** Produce a short record: evidence, uncertainty, next experiment, cost and the result that would change the decision. Update the local reading log and active checklist as appropriate.

Stop broadening a decision's search when additional rounds mostly duplicate candidates and the best method/alternative/failure explanation can each be sourced. Record which sources and dates were searched. Reopen the search when a new result or paper changes the decision. This is a practical scoped review unless a formal systematic-review protocol is actually followed.

## 9 Prompts and instructions to reuse

### Shared instruction for a new AI session

Paste [research_tool_context.md](research_tool_context.md), then state one requested output. Add: “Separate published results, local findings and hypotheses. For every important technical claim, give the original source and exact location. Mark unavailable full text or missing settings as unknown. Do not infer a new method's compatibility from a related model's support.”

### Undermind search goals

Use these as separate natural-language searches. Each goal is self-contained; the discovery agent may not see attachments or earlier chat.

**Composition and training**

> I am studying compression of vision-language models using a Qwen3-VL 2B student initialized from a released BF16 SFT checkpoint. We have a CE-only LoRA-QAT model with packed W4A16 weights and have tested simple visual-token reduction at inference. I need to understand when content-aware token pruning or merging interacts constructively or destructively with quantization, and whether training with reduction active improves the quality–latency–memory tradeoff over applying it after training. Knowledge distillation from an 8B teacher is an optional training mechanism. Find the closest research that can guide a matched sequential-versus-joint experiment, including assumptions, failure cases and prior work that may already cover this contribution. We have shared A100 40GB hardware and need evidence relevant to a feasible small study rather than a broad benchmark of every method.

**Automatic compression policy**

> I want to build an automatic compression policy for image and video question answering with a compact vision-language model. Given a prompt, the visual input and a latency or memory budget, it should choose among supported token-reduction methods, retention budgets and layer schedules, initially with fixed packed W4 weights. I need prior work on policies that infer which information a task needs and make useful compression decisions without ground-truth answers or benchmark identities at deployment. Please identify close systems and the evidence needed to distinguish input-conditioned routing from a fixed task lookup, including decision overhead, held-out generalization, failure handling and comparisons with the best fixed recipe. Older work on automatic compression is relevant where it changes how this should be formulated.

**Failure and deployment**

> Our frozen Qwen3-VL W4A16 model tolerates simple spatial reduction well on some short-video questions but degrades more on other image and video tasks. I need research explaining when pruning, merging or resizing destroys answer-relevant visual information, especially small details, spatial relations, temporal changes and follow-up questions. The deployment uses packed low-bit weights, FlashAttention and streamed long-video prefill, so a selection rule requiring global attention or costly features may remove its own speed benefit. Find evidence and implementable approaches that can guide conservative routing and a controlled accuracy, memory and latency evaluation. Separate experimentally demonstrated mechanisms from plausible explanations.

After the search, request identifiers/links, exact model and task scope, method family, closest contribution overlap, available code/weights, failure evidence and reasons to read/reject each shortlisted paper. Treat hardware feasibility as an estimate until locally profiled.

### SciSpace deep reading prompt

> Use only this exact paper version for the authors' claims. Reconstruct the method so I could implement it. First state the model, precision of weights/activations/cache, training or calibration requirements, and datasets/splits. Then explain the compression action, score inputs, insertion boundary, removed-versus-retained fraction, rounding, positional handling and cache changes. Identify what information the method sees at inference and whether teacher-forced answers affect selection. For each important step, cite a page and section/equation/algorithm. Extract the decisive results with table/row/column, units, baseline, hardware, backend, output length and footnotes. List missing settings as unknown. Explain training/search cost and any ablation separating joint adaptation from extra exposure. Finally distinguish what the paper demonstrates from your proposed adaptation to Qwen3-VL W4A16. Give me the three source locations I should inspect manually first.

Ask follow-ups one mechanism or table at a time. Verify the cited text and table cells yourself before marking the reading complete; inspect author code when the PDF leaves implementation semantics unresolved.

### Scite claim audit prompt

> Audit this exact claim: [paste one sentence]. Its original source is [identifier, version, section/table], under [model/task/backend/protocol]. Find later papers that support, contrast with, replicate or restrict it. Return the citing paper identifier/date, exact citation context, classification and whether the underlying experiment tests the same claim under comparable conditions. Distinguish a new state-of-the-art score, a methodological criticism and a matched contradiction. Give a source-backed revision of the claim or mark it unresolved. Report coverage limitations; absence of contrasting citations is not confirmation.

### Elicit setup and extraction

Put this focused question in the research-question field; put the portable brief and eligibility rules in additional context:

> Under which task and deployment conditions does combining token reduction with quantization or training improve VLM quality at a measured latency or memory budget? What evidence supports adaptive method or layer-budget selection over a fixed recipe?

Include direct VLM studies and clearly tagged LLM/ViT/AutoML foundations. Exclude unrelated uses of “compression,” duplicates and records that cannot inform a decision. Keep directly relevant papers without code in the conceptual review, while distinguishing reproducibility. Mark absent information “not reported”; do not substitute a different paper's settings. Do not filter solely by venue or citation count.

Recommended extraction fields:

```text
paper ID; title; version/date; source URL; direct VLM or adjacent domain;
decision informed; action and layer placement; task conditioning;
weight/activation/KV precision; model and teacher; training/calibration;
data/split/metric; actual token budget; baseline; hardware/backend;
quality delta; latency boundary and result; memory boundary and result;
search/training cost; overhead included; code/weights/license;
limitations/negative results; source page/table/cell; manual verification;
closest overlap with our proposal; include/exclude reason
```

Pilot these columns on two already understood papers. Fix ambiguous definitions before scaling extraction. Export to a local table and keep the DOI/arXiv ID as the join key across tools.

### ResearchRabbit exploration instructions

ResearchRabbit is a discovery interface; use this as an exploration checklist rather than assuming it accepts a long chatbot prompt. Seed separate collections with verified GRACE/LLMC+ references and the most relevant training-interaction or adaptive-policy papers. For each collection, inspect earlier references, later citations and similar work. Record which seed led to each addition and why it changes our plan. Deliberately include a recent seed and use a separate recent search to reduce bias toward older, well-connected papers. Export identifiers/BibTeX where supported and deduplicate in the local reading log.

### Implementation handoff to a coding assistant

> Read the masterplan and the relevant existing execution guide. Current milestone: [M1–M5]. Implement only [specific bounded change]. Scientific comparison: [hypothesis, arms and frozen settings]. Required invariants: [positions/masks/cache/packed quantizer/provenance]. Success evidence: [correctness, quality and resource checks]. Budget: [agreed allocation]. Preserve historical results and create a new output namespace. Identify uncertainty from the pinned code before choosing an API or configuration. Report changed files, verification and unresolved limits. Do not claim an experiment completed from a plan or a smoke run.

## 10 Keep evidence portable and traceable

Keep one canonical local record and export from tools into it. The established destinations are `literature_review/reading_log.md` for paper status, `literature_review/deep_reads/` for verified method notes, `experiments/log.md` for substantive runs, `meetings/` for actual supervisor decisions, and `plans/todo_plan.md` for active progress. Suggested additional records, created when needed, are an evidence matrix, claim ledger and policy-development manifest under those existing directories.

Each important claim should have:

```text
Claim ID and exact sentence:
Status: paper claim / local observation / hypothesis
Original paper/version or local run/protocol:
Evidence location: page/table/row/column or artifact path/hash
Population, baseline, metric and hardware/backend:
Later supporting/contrasting evidence and comparability:
Manual check and date:
Implication for the next experiment:
```

Each experiment should record the hypothesis, source/checkpoint/data hashes, ordered IDs, preprocessing and scorer, arms and seeds, actual tokens/layer shapes, runtime/kernel, timing boundaries, failures and missing cells, GPU-hours, results/uncertainty and decision. Keep paper numbers and local measurements in distinct columns. A search result starts as a lead; a source check makes it an attributable paper claim; a local validated experiment supplies local evidence.

At the end of each tool session, request a compact handoff: **decision addressed; verified evidence; uncertain claims; papers/IDs added; recommended next action; artifact links**. Update the portable brief only when the project state changes. Tool outputs should reduce uncertainty for an experiment rather than accumulate disconnected summaries.

## 11 Finish with a defensible contribution

The first complete project should deliver a validated packed-W4 compression candidate library, a controlled sequential-versus-joint comparison, and a small automatic selector evaluated against strong fixed/task-aware baselines. It should show where adaptive choices help, where they fail, and what they cost. Per-layer schedules and broader compression families extend that result when justified.

The final package should contain:

1. A precise research question and source-checked related-work comparison identifying the contribution's actual scope.
2. Reproducible configs, model/quantizer provenance, candidate actions and a deployable policy with an explicit input/output contract.
3. Quality–latency–memory comparisons against uncompressed references, frozen W4, simple reducers, the best fixed recipe, a task-aware lookup where available, and the restricted offline oracle.
4. Ablations for feature cost, action library, budget, placement and joint adaptation; conditional KD and layer/precision experiments when pursued.
5. Held-out results with task/category failures, budget violations, uncertainty, total research cost and hardware limits.
6. A thesis/report and a small demonstration showing a request, budget, selected recipe, answer and measured resource use. Explain offline adaptation separately from runtime decisions.

A useful negative result can complete the empirical study if routing has little headroom or joint training adds no benefit. It must be reported as that narrower outcome, rather than presented as a successful adaptive algorithm. A claim of achieving the full automatic-compression goal requires the policy itself to pass its comparison gates.

## 12 Immediate next work

1. Use the portable brief and the **composition and training** search goal to build a small evidence matrix. In parallel with reading, resolve the README's reference-model choice and record the rationale; do not silently expand the reproduction.
2. Deep-read the two papers most likely to change the first selector or training comparison. Check their decisive method/results locations and any relevant later citation evidence.
3. Freeze the M1 scope, proposed resource ceiling and exact baseline/selector protocol, then follow the existing README's correctness/pilot gates before full evaluation.
4. Produce the Qwen3-VL adapter design for M2, including no-op parity, DeepStack/positions and the separate global-video-prefill problem.
5. Before M3/M4, reserve development and confirmation populations and agree numerical quality/resource guardrails. Preserve existing results as exploratory evidence.

Use milestone gates to allocate time. The historical [initialization plan](1_initialization_plan.md) contains a 45-week schedule and approximate academic dates; confirm actual submission dates with supervisors before assigning calendar deadlines to this revised scope.

## Sources and status precedence

For current facts, use the most recent explicit project decision and dated experiment evidence, checking underlying manifests when executing. The November token-reduction report is newer than several October checklist entries; an old pending checkbox does not invalidate a later recorded completion. Conversely, a planned command does not establish that it ran.

The principal local sources are the [project conventions](../CODEX.md), [active checklist](todo_plan.md), [LLMC+/QAT proposal](3_llmc_grace_proposal.md), [reading guide](llmc_qat_reading_guide.md), [576-cap training report](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md), [November 16 inference report](../reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/reports/history/documents/experiment_report_20261116.md), and [reproduction proposal updated November 24](../reproduction/README_LLMC_TOKEN_ONLY_REPRODUCTION.md). The external technical starting points are [LLMC+ v2](https://arxiv.org/html/2508.09981v2), [LightCompress](https://github.com/ModelTC/LightCompress) and the [GRACE source paper](https://arxiv.org/abs/2601.22709). Tool capability sources appear beside their descriptions in Section 7.
