# Choosing a Feasible VLM Compression Research Project

**Prepared for Minh · 24 November 2026**

## Executive abstract

This report evaluates two possible projects built on a Qwen3-VL-2B student, an 8B teacher, constrained LoRA-based quantization-aware training (QAT), and visual-token reduction. The first asks whether restricted adaptation capacity changes the usefulness of distillation specifically during QAT. The second asks why weight-only quantization and visual-token reduction sometimes cause additional failures: selection changes, calibration mismatch, or reduced ability to use retained visual information. Both are plausible directions, but neither is a confirmed novel contribution. Existing papers already establish that KD can hurt, teacher capacity can impede transfer, and quantization and token pruning can be combined or jointly optimized. The potential contribution is a tested explanation or a useful boundary on those results, rather than a new model application alone.

**Recommendation:** prioritize a small BF16/QAT × CE/KD comparison using existing runs where possible. Pursue a larger study only if it distinguishes a quantization-specific effect from a general KD or implementation problem. Keep the frozen-model token study as a lower-cost alternative. A full LLMC+ reproduction is not needed for either initial decision.

## How to interpret this report

- **Evidence** means a reported result or limitation checked in the retrieved material. It is scoped to the paper's tested systems.
- **Proposal** means a question, hypothesis, experiment or decision rule suggested here. It is not an established result.
- **Candidate gap** means the retrieved evidence did not resolve a specific question. It does not prove that no paper resolves it.
- **Potential paper contribution** means a result that could add useful knowledge if supported convincingly. It is not a prediction of publication acceptance.

Paper identifiers such as [Che26] link to the bibliography at the end through Markdown reference links. Locations refer to the PDF versions read during this conversation; pagination may change between versions. The literature inventory separates targeted full-text reading from abstract/metadata and title-only screening. It is not a claim to have read the entire field.

## 1. Starting point and current judgment

### 1.1 Completed work, as reported by the researcher

| Existing foundation | What it contributes | What remains unverified |
| --- | --- | --- |
| Qwen3-VL 2B student and 8B teacher; released BF16 SFT initialization | A concrete, reproducible starting point | Exact checkpoint identity and provenance must be recorded for comparisons |
| Constrained LoRA QAT and GRACE-style losses | Working training code and relevant baselines | Match loss masks, updates, data, quantizer, adapter settings and evaluation across runs |
| CE-only QAT outperforms combined KD on the local benchmark average; some tasks benefit from KD | A useful observation to explain | Stability across seeds; which KD component matters; whether the effect is specific to QAT |
| Resizing, uniform visual selection and averaging on frozen packed W4A16 | Cheap token-reduction baselines | Matching BF16 controls, selection location, token accounting and real timing |
| Shared A100 40GB GPUs | A realistic resource constraint | Per-run memory and runtime depend on images, sequence length, teacher placement and implementation |

These local observations are not treated as newly verified experiments in this report. In particular, the CE result does not show that KD generally fails.

### 1.2 Ranked directions

| Priority | Proposed direction | Evidence supporting investigation | Feasibility | Novelty risk |
| --- | --- | --- | --- | --- |
| 1 | Explain how restricted adaptation and quantization change the benefit of KD | Strong local motivation and direct VLM evidence that KD outcomes depend on objective and student limits | Good, because the code and some runs exist | High for a simple loss comparison; lower if a distinct explanation survives controlled interventions |
| 2 | Separate causes of quantization–token-reduction failures | Direct joint-compression work plus existing frozen-model experiments | Very good for a pilot | High: combining the methods and demonstrating interaction are already covered |

Task-aware or layer-adaptive compression is not a third project recommendation. It might become a justified intervention after identifying a predictable failure; it should not be assumed necessary in advance.

## 2. Direction 1 — When does distillation help constrained QAT?

### 2.1 Proposed abstract

Knowledge distillation is often used to preserve model quality during low-bit training, but its extra supervision may not benefit an already SFT-initialized student with limited trainable parameters. We propose a controlled study of Qwen3-VL-2B adaptation from an 8B teacher, comparing CE and distillation under BF16 adaptation and LoRA QAT. The study first establishes whether any KD regression is specific to quantized adaptation. It then separates logit and relational supervision and tests one explanation at a time, such as adaptation capacity, token masking or teacher-target strength. The intended output is a supported boundary on when KD helps under a fixed resource budget, rather than a general claim that distillation fails. This abstract describes proposed work; it contains no new experimental findings.

### 2.2 Precise question and importance

**Primary question:** does limited freedom to update the student change the incremental benefit of KD specifically during QAT, when starting from the same SFT checkpoint?

The practical decision is whether to spend GPU time on teacher supervision, increase adaptation capacity, simplify the objective, or move to another compression approach. The scientific question is why those choices behave differently under a controlled condition.

### 2.3 Closest evidence and the remaining distinction

| Prior work | Decisive evidence and source location | What it does not settle |
| --- | --- | --- |
| GRACE [Che26] | Qwen3-VL 8B→2B appears in Appendix A.2, Table 6, PDF p. 14. Its reported average is 67.3 for the BF16 baseline and 75.0 for INT4 GRACE. Qwen2-VL QAT-only/KD comparisons are in Table 4, PDF p. 8. | The Qwen3 table has no matched CE/QAT-only or LoRA baseline; exact initialization identity is not supplied there. It does not establish incremental KD benefit in the proposed constrained recipe. |
| LLAVADI [Xu24] | Feature-layer choices and affinity losses can harm performance: §4.1/Table 1, PDF p. 6; §4.3/Table 3, p. 7. Answer-token versus all-token logit KD differs: §4.2/Table 2, p. 7. | No QAT or LoRA; this already occupies the broad claim that a KD component can hurt. |
| SPEED-Q [Guo25] | InternVL3-1B Table 5 shows combined CE/KD outperforming either alone on the three reported metrics. Small VLM low-bit results are in Table 1. | Staged full-VLM training, not a matched test of the proposed LoRA-QAT limitation. It is positive counterevidence that must be discussed. |
| Fisher-Projected OPD [Xue26] | Figure 1 tests target strength and how much of the teacher shift the student can learn. Table 1 includes Qwen3-VL 8B→2B. | No QAT, LoRA or matched CE-only control. Capacity-aware teacher corrections are already an existing idea. |
| Visual-Advantage OPD [Liu26b] | §4.2/Table 1 studies Qwen3-VL 8B→2B and improves supervision focused on visually dependent response tokens. | No test of the proposed quantized adaptation comparison. The broad idea that visual supervision can be diluted is already covered. |
| QuantFT-VL [Jin26b] | §4.3, Eqs. 3–5; Tables 7–8 report 55.41 QLoRA versus 58.68 residual-initialized adaptation on its MobileVLM six-benchmark average. Table 9 varies rank; Table 10 varies precision. | No CE-versus-KD or GRACE experiment. Quantization–LoRA initialization mismatch alone is not a new explanation to claim. |

**Candidate contribution:** a reproducible interaction between quantization, adaptation constraints and a particular KD signal, supported by interventions that distinguish it from generic KD difficulty. Merely changing the model to Qwen3-VL-2B does not create that contribution.

### 2.4 Stage A: audit before training

Create a run table containing checkpoint, data identifiers, preprocessing, maximum image/token lengths, trainable modules, LoRA rank, quantization scales, optimizer, update count, loss weights, masks, teacher settings and evaluation configuration.

Check these points first:

1. Are CE and KD runs initialized from identical bytes?
2. Does CE supervise the same intended response tokens in every run?
3. Does logit KD use response-only or prompt-plus-response positions? Record the actual implementation, not an assumption about the paper.
4. Are teacher and student token positions and vocabularies aligned?
5. Are visual tokens used for relational KD matched meaningfully across models?
6. Are quantization and packed export consistent with the evaluated model? A fake-quantized score is not automatically a deployed packed score.

GRACE §3.2, Eqs. 4–6, describes aggregation over valid tokens without making prompt masking unambiguous. Its relational loss is on visual-token relations (§3.3). LLAVADI Table 2 makes masking a substantive control, not a minor implementation detail.

Do not turn a fixable mismatch into an explanatory research claim.

### 2.5 Stage B: cheapest decisive comparison

**Proposal:** fill the missing cells of the following table, reusing existing runs only when matched.

| Training condition | CE only | CE plus the existing KD recipe |
| --- | --- | --- |
| BF16 adaptation | B-CE | B-KD |
| LoRA QAT | Q-CE | Q-KD |

Keep starting checkpoint, examples, student updates and adapter configuration matched. Quantizer-specific trainable scales exist only where applicable; document them as a difference. This compares complete adaptation conditions; it does not isolate every numerical mechanism by itself.

**Hypothesis:** KD's effect becomes less favorable under QAT than under BF16 adaptation.

The key comparison is the KD change within QAT versus the KD change within BF16. A lower QAT score by itself is not evidence that quantization changes KD's usefulness.

Use a fixed development subset for screening, including at least one task where KD helped and one where it hurt. Keep a separate evaluation set for confirmation. Short runs can screen obvious issues but cannot establish final rankings if convergence rates differ. Repeating the decisive comparison is more informative than immediately expanding every cell.

### 2.6 Stage C: identify the responsible signal and test one explanation

If Stage B supports further investigation, compare CE, CE+logit KD, CE+relational KD and CE+both under the relevant condition. Then choose one intervention justified by the result.

| Leading explanation | Intervention | Important alternative explanation |
| --- | --- | --- |
| Adapter capacity limits useful teacher transfer | Test a modest second rank or targeted trainable-module expansion, with CE and KD controls in both precisions where needed | More parameters can help CE too; an overall gain does not prove a KD-specific limitation |
| KD is too strong for the student | Small, equal-budget loss-weight or target-strength sweep | A previously untuned baseline can create a misleading failure |
| Prompt supervision dilutes useful KD | Response-only versus existing masks | Masking effects are already known; novelty requires a distinct interaction or explanation |
| Teacher confidence is a poor indicator of useful supervision | Analyze teacher correctness, agreement and confidence on appropriate held-out tasks | Correlation does not show that confidence caused training harm |

Do not vary rank, data, masking and loss weights together and then attribute the improvement to one cause. Teacher correctness can be assessed most cleanly on tasks with reliable scoring; it is harder for open-ended answers. Training-example diagnostics should not use test labels to design the method.

### 2.7 Measurements and meaningful controls

- Per-task scores, a stated aggregate, and paired correct→wrong/wrong→correct changes.
- Student CE and each KD component separately during training; validation behavior across updates.
- Repeated training seeds for the decisive claim, plus paired uncertainty estimates on evaluation samples. Evaluation bootstrap uncertainty does not replace training-seed variation.
- GPU-hours, peak memory and extra teacher cost. Report equal-update comparisons; if practical, also report an equal-compute comparison because KD has additional cost.
- Same decoding, prompts, image processing, quantized modules, group sizes and evaluation harness.
- A comparable tuning allowance for CE and KD. A single arbitrary KD weight is not a strong test of the method.

If the final contribution concerns SFT initialization, a matched alternative initialization is required. Holding the selected SFT checkpoint fixed studies behavior from that checkpoint; it cannot establish that SFT initialization caused the effect.

### 2.8 Outcome-to-decision map

| Outcome | Decision |
| --- | --- |
| KD helps in BF16 but hurts in QAT, repeatedly | Continue: test the suspected KD component and one capacity/target intervention |
| KD hurts similarly in both | Downgrade the quantization-specific explanation; check whether an existing generic KD explanation accounts for the result |
| Higher capacity selectively restores KD's value in QAT | Candidate capacity-related boundary; confirm with another budget or a small second model/teacher condition |
| Both CE and KD improve equally with capacity | Capacity matters for adaptation, but the KD-specific explanation is not supported |
| Loss correction or equal tuning removes the regression | Keep the engineering lesson; abandon the original failure claim unless a distinct stable effect remains |
| Results are unstable or too small to matter | Pause; do not multiply explanations for an uncertain phenomenon |
| A stable finding remains but no mechanism is established | A careful empirical contribution may still be possible if broad and useful enough; state the unresolved explanation honestly |

### 2.9 Possible publishable result, and what is insufficient

**Conditional paper claim, not an observed finding:** “Under restricted adaptation, a specified teacher objective reduces QAT recovery while helping or remaining neutral in BF16; a controlled intervention predicts and removes this boundary.”

A convincing version would need strong baselines, alternative explanations tested, held-out confirmation and a modest check beyond one operating point. A workshop-sized empirical report may have a different scope from a broad methods paper; acceptance is never guaranteed.

Insufficient on its own: CE beats GRACE in one run; one loss weight is poor; a larger rank works better; a new model was used; teacher confidence correlates with errors.

## 3. Direction 2 — Why do quantization and token reduction fail together?

### 3.1 Proposed abstract

Weight quantization and visual-token reduction compress different parts of VLM inference, but their combined errors may have different causes. We propose a frozen-model study that compares BF16 and packed W4A16 under matched visual-token budgets, then holds retained token subsets fixed to separate selection changes from the model's ability to use retained information. Where supported, calibration on retained-token inputs provides a further test of distribution mismatch. The intended contribution is an explanation of when joint optimization is necessary and which intervention addresses the observed failure. Combining existing methods on Qwen3-VL-2B is not itself claimed as new. This abstract describes proposed work, not completed findings.

### 3.2 Precise question

**Primary question:** when combined compression causes additional errors, do they arise because quantization changes selection, because calibration mismatches the reduced inputs, or because the quantized model uses the same retained information less effectively?

These mechanisms can coexist. The study should test their contribution rather than assume a complete three-way explanation.

### 3.3 Closest evidence and novelty restrictions

| Prior work | Decisive evidence and location | Consequence for this project |
| --- | --- | --- |
| LLMC+ [Lv25] | §5/Table 10, PDF p. 7: LLaVA-7B GPTQ W4A16 relative average 99.5; FastV 93.4; combined 92.5. Detail/OCR and multi-turn failures: Tables 8–9, p. 6. | Combination and task dependence are established. The W4A16 comparison does not isolate calibration mismatch. |
| P4Q [Jin26] | §4.4/Table 4, p. 9: retention 92.1 sequential, 92.5 with selection change, 93.2 with pruned calibration, 95.5 with both. Appendix B.3: W4A4 decoder, FP16 KV. | Broad joint-design and calibration contributions are occupied. W4A4 evidence is not a direct W4A16 result. |
| QAPruner [Wan26f] | §4.2/Table 1: semantic pruning versus quantization-aware pruning on LLaVA W4A4/ScienceQA. | Quantization-aware visual selection is already proposed; experimental scope is narrow. |
| QUOTA [Li26b] | §4.4/Table 3: collaborative versus two stage-wise combinations; estimated compute in §4.5. | Layer-wise low-bit token allocation is occupied; FLOPs are not measured latency. |
| Qwen3-VL-2B unified framework [Zho26b] | §III-C and §IV/Table I, printed p. 316: mixed-precision PTQ, vision pruning and decode optimizations on the exact student architecture. | Same-model integration is not a novelty argument. The paper does not run the fixed-subset causal comparisons proposed here. |
| Reasoning-degradation study [Wan26c] | §4/Table 2; §5/Tables 4–5: W4A16 across Qwen3 and other families, reasoning effects, calibration and layer preservation. | Broad task sensitivity, calibration and reasoning degradation are already covered. |
| BEFORE THE FLIP [Sah26] | §4.2/Table 1 and §4.3: score shifts behind unchanged VQA answers. Stage 3 uses shuffled controls for precision-group selection. | “Average accuracy hides changes” is not new. It replaces image tokens rather than evaluating safe retained subsets. |
| BOS-sink topology [Che26k] | §IV-A/Table II and §IV-D/Table V: global attention ranks can remain stable while selected head sets shift under weight quantization. | Related text-only LLM evidence; not direct visual-token evidence. Changed selections alone are not a contribution. |

### 3.4 Stage A: cheap interaction screen

Compare BF16/full tokens, BF16/reduced tokens, W4A16/full tokens and W4A16/reduced tokens. Begin with existing uniform selection and averaging at a few budgets. Random selection with controlled seeds is a useful reference. Keep resizing as a separate experiment: it changes visual encoding and cannot be treated as identical to removing post-encoder embeddings.

**Hypothesis:** the extra loss from token reduction is different under W4A16 from BF16.

On a higher-is-better score, compare the token-reduction penalty within each precision. If the penalties are similar, there is no strong practical interaction in that tested condition. There is no universal additive law for accuracy: ceilings, floors and overlapping errors complicate interpretation. Examine paired errors and uncertainty, not only a difference of averages.

Select OCR/detail, grounding and general reasoning evaluations with credible full-model performance. Do not infer robustness from an already weak baseline.

### 3.5 Stage B: separate selection from use of evidence

Only add a model-dependent selector if Stage A reveals a stable problem worth explaining. Uniform selection is independent of model scores and cannot diagnose selector instability.

| Test | What is held fixed | What the result can show |
| --- | --- | --- |
| Feed identical selected tokens to BF16 and W4A16 | Original image and token indices | Whether the retained information is used differently across precisions; this still includes quantization effects beyond selection |
| In W4A16, compare subsets selected by BF16 versus quantized signals | Evaluated quantized model, budget and selection location | Whether changed selection contributes to the failure |
| Recalibrate using retained-token rather than dense inputs | Selector, evaluation inputs and model regime as far as the method permits | Whether calibration mismatch explains an additional part of the loss |
| Compare original retained embeddings with corresponding averaged/merged inputs | Budget and position handling | Whether preserving broader evidence helps, without assuming averaging preserves every detail |

**Implementation caveat:** post-projector subset sharing is simplest when both models use the same BF16 vision encoder/projector. If these components differ, holding indices fixed does not hold embedding values fixed. State whether the experiment shares indices, features or both. Keep image-grid and positional bookkeeping valid for Qwen3-VL; a positional implementation error can masquerade as a compression effect.

Measure subset overlap as a diagnostic, then downstream utility. Low overlap can be harmless if alternative subsets contain equivalent evidence. High overlap can hide a small but critical difference.

For calibration tests, preserve calibration sample count/content and optimization allowance. Do not assume every frozen packed checkpoint supports recalibration; that might require re-exporting from the source checkpoint. This is a conditional follow-up, not a mandatory first step.

### 3.6 Quality and efficiency measurements

- Per-task quality, paired failures and explicit aggregate definition.
- Real token counts and removal layer, not final keep ratio alone. A method that prunes late has already processed early-layer tokens.
- Selection time, preprocessing, vision encoding, prefill, decode, end-to-end latency and peak memory.
- Fixed-output-length timing and natural-generation timing as separate measurements.
- Warm-up and synchronized repeated measurements; interleaved paired runs on shared GPUs, with contention recorded.
- Same attention backend, batch size, input images and decoding. Exclude unrelated loading work from a kernel comparison; include all required work in an end-to-end comparison, stating the boundary.

Dou et al. [Dou26], Tables 4–5, demonstrate why more removed tokens need not yield greater total savings on A100. Yin et al. [Yin26c], Table 3, report 3.49× LLM-stage acceleration but 1.54× TTFT acceleration in their best configuration. These motivate measurement; they do not predict this system's speedup.

### 3.7 Outcome-to-decision map

| Outcome | Decision |
| --- | --- |
| Separate effects explain combined quality within uncertainty | Stop a joint-mechanism project at this operating point; use the simpler combination |
| Selection changes and swapping selectors restores quality | Continue with a narrow selection-mechanism hypothesis; confirm beyond one budget |
| The same subsets fail more in W4A16 | Investigate use of retained information; do not claim selector instability as the cause |
| Pruned calibration removes the extra loss | Useful engineering finding; compare closely with P4Q/QUOTA before claiming novelty |
| No average change, but a repeatable important failure group appears | Consider a focused reliability study, with appropriate controls against existing hidden-instability work |
| Quality benefit disappears after counting selector overhead | Simplify or stop the method for the intended deployment setting |
| Interaction is only visible at unusably destructive budgets | Reassess practical importance before expanding |

### 3.8 Possible publishable result, and what is insufficient

**Conditional paper claim, not an observed finding:** “Under a defined weight-only regime, joint-compression loss is dominated by a specific mechanism that standard joint methods do not address; a controlled test predicts when it occurs and a minimal intervention improves a matched quality–runtime trade-off.”

A useful negative result could also show that expensive joint optimization offers little value in a clearly defined operating region, provided existing evidence suggests otherwise and the conclusion is sufficiently robust. One null four-cell experiment does not establish a universal absence of interaction.

Insufficient on its own: combining pruning and W4A16, another Qwen3-VL benchmark table, different token indices without changed utility, OCR being fragile, or FLOPs savings without deployment measurements.

## 4. How researchers establish novelty in a crowded field

This section is a proposed research workflow, not an empirical claim drawn from one paper.

### 4.1 Start with the claim, not the experiment

Write the sentence you would want a reader to learn. Then identify the closest papers that might already justify it.

| Weak starting point | Stronger question |
| --- | --- |
| “Nobody has tested my exact model and settings.” | “Which existing conclusion could change under a meaningful condition, and why?” |
| “KD failed in my run.” | “Which constraint changes its incremental benefit, and what intervention tests that explanation?” |
| “I can integrate two compression libraries.” | “What uncertainty will the integration resolve that simpler code cannot?” |
| “A more complicated selector scores better.” | “Does it beat strong simple baselines under equal total cost, and what information makes it better?” |

A different model is valuable when it tests whether a principle transfers, not simply because its name is absent from a table. A different resource budget can matter when it changes the phenomenon and informs real decisions.

### 4.2 Build a nearest-work comparison table

For 5–10 closest papers, record: scientific claim, architecture, precision, initialization, trainable parameters, data and tuning budget, controls, measurements, limitation and exact source location. Include papers whose results conflict with your expectation. Compare what they establish, not only their stated future work.

For each proposed claim, use one of these labels:

| Status | Meaning | Action |
| --- | --- | --- |
| Already established | Existing controlled evidence answers substantially the same question | Reuse it; do not build the main contribution around rediscovery |
| Addressed with an important limitation | The result depends on a condition relevant to the proposed study | Explain why changing that condition could alter the conclusion |
| Conflicting evidence | Credible studies disagree under identifiable differences | Design an experiment that separates those differences |
| Unresolved in retrieved evidence | No inspected paper answers the precise question | Treat as a candidate gap and search further |
| Unknown because unread/unavailable | Potentially close papers have not been checked | Resolve before expensive commitment or novelty claims |

### 4.3 Search to challenge novelty

Search alternative names for the mechanism, not only your proposed method name. Follow references backward for established explanations and citations forward for updates. Search neighboring LLM/vision work, but label its evidence as an analogy. Read experimental sections and appendices of the closest papers; an absent abstract keyword is weak evidence of absence.

Use a stopping condition for the search: the central papers and their nearest citation neighbors no longer change the comparison table, and remaining unread items are unlikely to overturn the specific claim. This is a practical saturation judgment, not exhaustive proof. Recheck before submission because the literature continues changing.

Suggested novelty wording: “The studies we inspected establish X and Y, but do not isolate Z under condition C. We test Z with controls A and B.” Avoid claiming “first” unless a stronger, updated search supports it.

### 4.4 Recognize several contribution types

| Contribution type | What would make it useful |
| --- | --- |
| New method | A meaningful advantage over strong relevant alternatives at matched cost, with evidence explaining when it works |
| Explanation | An observation plus interventions that distinguish competing causes |
| Boundary condition | A well-supported account of when an existing result transfers or fails |
| Empirical study | A clear question, credible controls, enough breadth, uncertainty and decision-relevant findings |
| Negative result | A plausible claim tested fairly, with practical implications and alternative explanations checked |
| Evaluation correction | A documented measurement problem that materially changes conclusions, demonstrated beyond a one-off mistake |

A new loss is not required. However, a negative observation is not automatically a negative-results paper, and correlation alone is not a mechanism.

## 5. Decide whether an experiment is worth its cost

### 5.1 Separate three purposes

1. **Local engineering check:** chooses a recipe or verifies compatibility. Valuable, but keep it small if it is not central to the paper.
2. **Diagnostic experiment:** distinguishes explanations and determines the next step. It may not be publishable alone.
3. **Claim-supporting experiment:** validates the central contribution with sufficient controls and breadth.

Do not demand that every diagnostic be a paper contribution. Do demand that it changes a decision. Conversely, do not use “it might reveal something” to justify an unbounded reproduction.

### 5.2 Qualitative value-of-information check

Before running, ask:

- What uncertainty does this reduce?
- What are the plausible outcomes, including an inconclusive one?
- Would those outcomes lead me to different next actions?
- Is there a cheaper analysis, missing-control run or smaller pilot that separates them?
- Is the outcome connected to an unresolved claim, rather than a known general effect?
- Can I obtain a trustworthy answer within available GPU time and memory?

An experiment is especially valuable when different outcomes lead to different decisions at modest cost. If every possible result would lead you to run the same large reproduction, the pilot is poorly chosen or the decision is already made.

### 5.3 Account for discovery value without endless exploration

A surprising result can reveal a better question. Preserve predictions, per-example changes and run metadata so unexpected patterns can be inspected cheaply. Label any newly discovered pattern as exploratory, then test it on fresh examples or a held-out condition.

For each promising surprise, write: “I observed A; explanations B and C remain possible; the cheapest separating test is D.” Search for A/B/C before training a new method. If the surprise is already explained in a neighboring literature, use that knowledge rather than recreating it.

Do not redesign the test set around the observed result or describe a post-hoc hypothesis as if it had been predicted.

## 6. Continue, pause or change direction

### 6.1 Use staged commitment

| Stage | What must be learned before expanding | What to avoid |
| --- | --- | --- |
| Literature check | A precise unresolved claim or important disagreement | Equating no exact keyword match with novelty |
| Existing-result audit | The phenomenon is not an obvious mismatch | New training before checking records |
| Small diagnostic | Different explanations lead to different outcomes | A large benchmark sweep without a decision question |
| Confirmation | The effect repeats and matters in practice | Treating one seed or one favorable task as decisive |
| Focused expansion | The explanation transfers or its boundary is well defined | Adding unrelated tasks and features for volume |
| Paper assessment | One clear contribution survives comparison with closest work | Promising novelty solely because much work has been done |

Set a budget cap before each stage, measured in a small number of missing runs or an affordable GPU-hour allowance. The cap should fit actual availability; no universal number is appropriate. Budget expansion requires new evidence, not just sunk effort.

### 6.2 Decision rules

**Continue** when the effect is credible, the next test separates important explanations, and a distinct claim remains open.

**Narrow** when the effect exists only in a meaningful subset and that boundary can be described and tested. Do not hide counterexamples to create a universal claim.

**Pause** when missing full text, unmatched controls, unreliable evaluation or insufficient compute prevents a trustworthy next step. A paused project can resume after the specific blocker is removed.

**Pivot** when another question arising from the results is better supported, more useful and tractable. Write down what evidence changed the priority and what work transfers.

**Stop** when the effect vanishes, is already explained by existing work, is too small to matter, cannot be distinguished from noise at feasible cost, or has no plausible contribution beyond one setup.

Do not pivot after every null result: a null that rules out an explanation is progress. Do not continue indefinitely because a result is surprising: surprise without a testable, useful question is not enough.

### 6.3 Reusable experiment decision sheet

```text
Experiment name:
Decision it will inform:
Proposed claim:
Closest 3–5 papers and exact locations:
What those papers already establish:
What remains uncertain and why it matters:
Hypothesis and strongest alternative explanation:
Existing results that can be reused:
Smallest missing comparison:
Controls and held-out evaluation:
Main measurements and practical effect threshold:
Budget cap and completion condition:
If outcome A, I will:
If outcome B, I will:
If inconclusive, I will:
What result would make me stop:
Exploratory follow-ups to record, not automatically run:
Novelty assessment after the result:
```

Choose a practical effect threshold before the final evaluation: a quality difference, resource saving or failure reduction that would change the intended use. A statistically detectable but irrelevant effect is a weak reason to expand.

### 6.4 One next task

Audit existing results and fill the missing BF16/QAT × CE/KD comparison using a fixed development protocol. If BF16 already shows the same KD regression, inspect known loss/masking explanations before claiming a compression-specific mechanism. If QAT changes KD's effect, separate logit/relational contributions and test one capacity-related intervention.

**Infrastructure decision:** use the current pipeline. Do not reproduce LLMC+ in full for this task. For Direction 2, first run the existing simple baselines in both precisions. A small compatibility exercise should verify one model load, no-compression equivalence, one selector, positional correctness and packed execution only when those capabilities are needed. A full reproduction is justified only if its breadth is itself necessary to test the chosen claim.

## 7. Literature inventory and evidence audit

The following inventory covers the 100 identifiable papers whose titles, metadata, abstracts or targeted full-text results were inspected in this conversation. The broader Undermind search returned 297 relevant records at the time it was inspected; those records were not all read and are not represented as full-text-reviewed evidence here.

Search workspace: [VLM compression research direction](https://app.undermind.ai/projects/1e975bdc-6b99-4d58-88c8-90691d5dd893). Ranked search: [Feasible questions in VLM compression](https://app.undermind.ai/projects/1e975bdc-6b99-4d58-88c8-90691d5dd893?path=/Feasible%20questions%20in%20VLM%20compression).

**Reading-depth definitions:** targeted full-text questions mean specific questions were answered from the PDF through Undermind, not an independent reproduction or line-by-line verification. Abstract/metadata screening is weaker; some entries had no abstract. Title/relevance screening supplies leads only. Search matches outside the research scope are retained for transparency, not recommended as evidence.

**Access update:** QuantFT-VL [Jin26b], the Qwen3-VL-2B framework [Zho26b], and the reasoning-degradation study [Wan26c] were initially unavailable but later became readable and were examined. Their final status below supersedes earlier access limitations. PDF availability is not equivalent to having read a paper.

Bibliographic links and reported publication metadata were supplied by Undermind. Titles, dates and venue labels may refer to different versions; verify the primary version before formal submission. No citation counts or relevance scores are used as proof of quality or novelty.


### 7.1 Targeted full-text reading — 30 papers

| ID | Paper | Scope / reading note | PDF access at final check |
| --- | --- | --- | --- |
| Che26 | [Gated Relational Alignment via Confidence-based Distillation for Efficient VLMs (2026)](https://doi.org/10.48550/arXiv.2601.22709) | Direct autoregressive VLM QAT/KD. Closest model pairing; Qwen3 table lacks matched QAT-only/LoRA ablation. | Available |
| Omr25 | [Token Sequence Compression for Efficient Multimodal Computing (2025)](https://doi.org/10.48550/arXiv.2504.17892) | Direct VLM token reduction. Simple aggregation/sampling are competitive; efficiency figures include estimates rather than measured method latency. | Available |
| Das26 | [Towards Understanding Best Practices for Quantization of Vision-Language Models (2026)](https://doi.org/10.48550/arXiv.2601.15287) | Direct VLM PTQ/component study. Sensitivity depends on method, component and task; no measured end-to-end latency. | Available |
| Tuc25 | [When Better Teachers Don't Make Better Students: Revisiting Knowledge Distillation for CLIP Models in VQA (2025)](https://doi.org/10.48550/arXiv.2511.17886) | CLIP-style vision-encoder KD evaluated after VLM integration. Stronger teachers do not consistently help; not full-VLM QAT. | Available |
| Wan25 | [Bi-VLM: Pushing Ultra-Low Precision Post-Training Quantization Boundaries in Vision-Language Models (2025)](https://doi.org/10.48550/arXiv.2509.18763) | Direct VLM ultra-low-bit weight PTQ plus pruning. Not W4A16/QAT; hardware gains are not established by measured latency. | Available |
| Wan26f | [QAPruner: Quantization-Aware Vision Token Pruning for Multimodal Large Language Models (2026)](https://doi.org/10.48550/arXiv.2604.02816) | Direct LLaVA W4A4 pruning/PTQ. Quantization-aware selection improves ScienceQA; no broad hardware study. | Available |
| Jin26 | [P4Q: Co-designing Token Pruning and Quantization for Vision-Language Model Acceleration (2026)](https://doi.org/10.48550/arXiv.2609.34867) | Direct VLM W4A4 joint PTQ/pruning. Selection and pruned calibration ablations; RTX 4090 timing. | Available |
| Li26b | [Towards Joint Quantization and Token Pruning of Vision-Language Models (2026)](https://doi.org/10.48550/arXiv.2604.17320) | Direct VLM W4A4 with quantized cache. Layer-wise token allocation; estimated compute is not measured latency. | Available |
| Pen25 | [Can Visual Input Be Compressed? A Visual Input Token Compression Benchmark for Large Multimodal Models (2025)](https://doi.org/10.1145/3767308.3835379) | Direct VLM pruning benchmark. Strong random baselines, task-dependent rankings and severe OCR losses; no quantization study. | Available |
| End24 | [Feather the Throttle: Revisiting Visual Token Pruning for Vision-Language Model Acceleration (2024)](https://doi.org/10.1109/ICCV51701.2025.02119) | Direct VLM pruning failure analysis. Positional bias and localization loss can hide behind general benchmark scores. | Available |
| Li24b | [MBQ: Modality-Balanced Quantization for Large Vision-Language Models (2024)](https://doi.org/10.1109/CVPR52734.2025.00394) | Direct VLM modality-balanced PTQ. Benefits vary by precision; Qwen2 W4A16 advantages over AWQ are small. | Available |
| Bha25 | [LUQ: Layerwise Ultra-Low Bit Quantization for Multimodal Large Language Models (2025)](https://doi.org/10.48550/arXiv.2509.23729) | Direct VLM layer-adaptive ultra-low-bit PTQ. Large task differences; reported real inference evidence is CPU-specific. | Available |
| Cho26 | [How Much Can We Prune? Exploring the Performance Limits of Visual Token Pruning (2026)](https://arxiv.org/abs/2610.23974) | Direct VLM token-subset search, including Qwen3-VL-4B. Shows headroom but high per-image search cost; no quantization. | Available |
| Li26e | [OccamToken: Efficient VLM Inference with Training-Free and Budget-Adaptive Token Pruning (2026)](https://doi.org/10.48550/arXiv.2605.29657) | Direct VLM adaptive pruning including Qwen3-VL-8B. No quantization/KD or Qwen3-2B timing evidence. | Available |
| Aga23b | [GKD: Generalized Knowledge Distillation for Auto-regressive Sequence Models (2023)](https://doi.org/10.48550/arXiv.2306.13649) | Text-model GKD; on-policy supervision and divergence choices. Analogy for distribution mismatch, not direct VLM evidence. | Available |
| Gu23 | [MiniLLM: On-Policy Distillation of Large Language Models (2023)](https://arxiv.org/abs/2306.08543) | Text-only MiniLLM. Reverse-KL/on-policy KD with stability controls; not VLM or QAT evidence. | Available |
| Lv25 | [LLMC+: Benchmarking Vision-Language Model Compression with a Plug-and-play Toolkit (2025)](https://doi.org/10.48550/arXiv.2508.09981) | Direct VLM compression benchmark. W4A16+FastV already tested; OCR/multi-turn and hardware experiments have distinct settings. | Available |
| Guo25 | [SPEED-Q: Staged Processing with Enhanced Distillation towards Efficient Low-bit On-device VLM Quantization (2025)](https://doi.org/10.48550/arXiv.2511.08914) | Direct small-VLM staged low-bit training and self-distillation. Positive CE/KD ablation; substantial training resources. | Available |
| Xu24 | [LLAVADI: What Matters For Multimodal Large Language Models Distillation (2024)](https://doi.org/10.48550/arXiv.2407.19409) | Direct autoregressive VLM KD ablations. Feature/affinity and all-token logit supervision can hurt; no QAT/LoRA. | Available |
| Dou26 | [When Do Fewer Visual Tokens Accelerate Multimodal Inference? A Break-Even Study Across Decision Locations and Hardware (2026)](https://doi.org/10.48550/arXiv.2608.03649) | Direct VLM latency/break-even study including A100 40GB. Selection location/overhead matter; quality metric is conditional. | Available |
| Yin26c | [Rescuing Your Pruning: Rethinking Visual Token Pruning and Post-Training Recovery in MLLMs (2026)](https://arxiv.org/abs/2610.33688) | Direct VLM pruning recovery. Separates data gain and adaptation; discarded evidence remains limiting; not KD/QAT. | Available |
| Xue26 | [Distill What the Student Can See: Fisher-Projected On-Policy Distillation for Vision-Language Models (2026)](https://doi.org/10.48550/arXiv.2608.01263) | Direct Qwen3-VL 8B→2B OPD. Learnable teacher corrections; no CE-only/QAT/LoRA control. | Available |
| Liu26b | [Visual-Advantage On-Policy Distillation for Vision-Language Models (2026)](https://doi.org/10.48550/arXiv.2605.21924) | Direct Qwen3-VL visually targeted OPD. Response-token visual supervision; not visual-token removal or QAT. | Available |
| Jin26b | [QuantFT-VL: Harmonizing Quantization and LoRA for Efficient Mobile Vision-Language Model Fine-Tuning (2026)](https://doi.org/10.3390/a19050364) | Direct MobileVLM quantized LoRA. Residual-aware initialization and rank/precision tests; no CE-versus-KD analysis. | Available |
| Zho26b | [A Unified Inference Optimization Framework for Qwen3-VL-2B-Instruct (2026)](https://doi.org/10.1109/EIBDCT69742.2026.11566699) | Direct Qwen3-VL-2B integrated PTQ/pruning/decode pipeline. Does not isolate W4A16 subset-selection causes. | Available |
| Wan26c | [An Empirical Study of Reasoning Degradation in Quantized Multimodal Large Language Models (2026)](https://doi.org/10.1145/3767308.3836404) | Direct multimodel W4A16 reasoning study, including Qwen3. Calibration/layer tests already cover broad reasoning-degradation claims. | Available |
| Sha26 | [Rethinking Practical and Efficient Quantization Calibration for Vision-Language Models (2026)](https://doi.org/10.48550/arXiv.2602.07899) | Direct VLM PTQ calibration. Selects tokens for scale estimation, not removal; W4A6/W4A8 rather than W4A16. | Available |
| Sah26 | [BEFORE THE FLIP: Measuring Hidden Score Shifts In Quantized Vision Language Models Before The Answer Changes for Visual Question Answering (2026)](https://doi.org/10.48550/arXiv.2609.06922) | Direct VLM score-shift audit and shuffled precision-selection controls. Does not test retained visual subsets. | Available |
| Che26k | [Global Ranks Survive, Selected Heads Shift: BOS-Sink Topology under 4-bit Weight-Only Quantization (2026)](https://doi.org/10.48550/arXiv.2609.23585) | Text-only LLM weight quantization/attention-head topology. Related selection-stability evidence, not visual-token evidence. | Available |
| Gka26 | [LLaVA-CKD: Bottom–Up Cascaded Knowledge Distillation for Vision–Language Models (2026)](https://doi.org/10.1109/ACCESS.2026.3744200) | Direct LLaVA-style cascaded KD. Teacher/student capacity gap; no controlled CE-versus-GRACE or QAT comparison. | Available |

### 7.2 Abstract or metadata screening — 43 papers

| ID | Paper | Scope / reading note | PDF access at final check |
| --- | --- | --- | --- |
| Cao23 | [PuMer: Pruning and Merging Tokens for Efficient Vision Language Models (2023)](https://doi.org/10.48550/arXiv.2305.17530) | Earlier VL pruning/merging architecture; do not assume equivalence to modern autoregressive Qwen. | Available |
| Wu26b | [Vision Meets Language: Adaptive Joint Pruning for Efficient Multimodal Models (2026)](https://doi.org/10.1109/icassp55912.2026.11461792) | Abstract lead on joint visual/text guidance for pruning; full text unavailable in retrieval. | Unavailable through retrieval |
| Cao25 | [A Survey on Visual Token Compression for Efficient Vision-Language Models (2025)](https://doi.org/10.1109/AANN66429.2025.11257670) | Survey lead; not primary evidence for a particular compression mechanism. | Unavailable through retrieval |
| Fen26 | [AsymVLM: Asymmetric Token Pruning for Efficient Vision-Language Model Inference (2026)](https://doi.org/10.48550/arXiv.2605.29535) | Abstract lead on asymmetric/adaptive pruning and cache treatment; not full-text checked. | Available |
| Wan26b | [GranularCLIP: Structure-Preserving and Fine-Grained Knowledge Distillation for Efficient Vision–Language Models (2026)](https://doi.org/10.1109/CISCE69494.2026.11504932) | CLIP-style structure-preserving distillation; related encoder evidence. | Unavailable through retrieval |
| Fan21 | [Compressing Visual-linguistic Model via Knowledge Distillation (2021)](https://doi.org/10.1109/ICCV48922.2021.00146) | Earlier visual-linguistic KD; teacher/student visual-input alignment is relevant background. | Available |
| Vuo26 | [A Survey on Knowledge Distillation of Vision-Language Models (2026)](https://doi.org/10.18653/2026.findings-emnlp.180) | Survey metadata; no abstract supplied in the inspected record. Useful map for further citation checks. | Available |
| Wan22 | [EfficientVLM: Fast and Accurate Vision-Language Models via Knowledge Distillation and Modal-adaptive Pruning (2022)](https://doi.org/10.48550/arXiv.2210.07795) | Earlier VL distill-then-prune framework; modality adaptation is not an untouched idea. | Available |
| Sri25 | [Distilling Multilingual Vision-Language Models: When Smaller Models Stay Multilingual (2025)](https://doi.org/10.48550/arXiv.2510.26271) | CLIP/SigLIP multilingual distillation; cross-task stability analogy rather than QAT evidence. | Available |
| He24 | [Rethinking Pruning for Vision-Language Models: Strategies for Effective Sparsity (2024)](https://doi.org/10.1145/3764944.3764948) | Sparse VLM adaptation/SparseLoRA lead; structural sparsity differs from quantization. | Available |
| Wan24 | [Layerwised multimodal knowledge distillation for vision-language pretrained model (2024)](https://doi.org/10.1016/j.neunet.2024.106272) | Layer-wise multimodal KD abstract; unavailable PDF prevented verification. | Unavailable through retrieval |
| Pei23 | [CLIPPING: Distilling CLIP-Based Models with a Student Base for Video-Language Retrieval (2023)](https://doi.org/10.1109/CVPR52729.2023.01820) | CLIP-based video retrieval KD; different task and architecture from autoregressive VLM QAT. | Unavailable through retrieval |
| Zha26l | [One Adapter, Every Resolution: Gated Low-Rank Adaptation for Remote Sensing VLMs (2026)](https://arxiv.org/abs/2605.07562) | Remote-sensing scale-conditioned LoRA; peripheral to the proposed questions. | Available |
| Tia26 | [Neutral-Reference Prompting for Vision-Language Models (2026)](https://doi.org/10.48550/arXiv.2605.15615) | Prompt correction for base/new-class generalization; peripheral search match. | Available |
| Akh26 | [TinyNeRV: Compact Neural Video Representations via Capacity Scaling, Distillation, and Low-Precision Inference (2026)](https://doi.org/10.1109/ACCESS.2026.3735991) | Neural video representation distillation/precision study; not autoregressive VLM evidence. | Available |
| Yel26 | [Floating-Point Microformat Quantization and Pruning for Efficient MU-MIMO Neural Receivers (2026)](https://arxiv.org/abs/2609.31177) | Neural MIMO receiver precision study; off-topic search match, not VLM evidence. | Available |
| Lu26d | [Semantic Granularity Navigation in Image Editing (2026)](https://doi.org/10.48550/arXiv.2605.21190) | Image-editing control study; off-topic search match. | Available |
| Zhe25 | [Towards Lossless Ultimate Vision Token Compression for VLMs (2025)](https://doi.org/10.48550/arXiv.2512.09010) | Training-free multi-stage visual compression lead; full text not examined. | Available |
| Yan24d | [LLMCBench: Benchmarking Large Language Model Compression for Efficient Deployment (2024)](https://doi.org/10.48550/arXiv.2410.21352) | Text-only LLM compression benchmark; related deployment methodology. | Available |
| Zha26 | [Adaptive Visual Token Pruning for Efficient Multi-Image Understanding in Large Visual Language Models (2026)](https://doi.org/10.18653/2026.findings-emnlp.122) | Multi-image pruning metadata; no abstract supplied in inspected record. | Available |
| Ma26 | [Evading Visual Aphasia: Contrastive Adaptive Semantic Token Pruning for Vision-Language Models (2026)](https://doi.org/10.48550/arXiv.2605.09429) | Abstract lead on low-attention evidence loss and adaptive semantic routing. | Available |
| Pha24 | [Quadratic Is Not What You Need For Multimodal Large Language Models (2024)](https://doi.org/10.48550/arXiv.2410.06169) | Abstract lead on pruning vision-related computation rather than token inputs; unavailable PDF. | Unavailable through retrieval |
| Zha24 | [Beyond Text-Visual Attention: Exploiting Visual Cues for Effective Token Pruning in VLMs (2024)](https://doi.org/10.1109/ICCV51701.2025.01939) | VisPruner abstract: visual salience/diversity alternative to text-visual attention. | Available |
| Hu26 | [MASQuant: Modality-Aware Smoothing Quantization for Multimodal Large Language Models (2026)](https://doi.org/10.48550/arXiv.2603.04800) | Modality-aware smoothing/PTQ abstract; not proof of W4A16 pruning interaction. | Available |
| Wu26d | [MorphoQuant: Modality-Aware Quantization for Omni-modal Large Language Models (2026)](https://doi.org/10.48550/arXiv.2606.04349) | Omni-modal quantization abstract; broader modalities and weight-activation regime. | Available |
| Yu25 | [MQuant: Unleashing the Inference Potential of Multimodal Large Language Models via Static Quantization (2025)](https://doi.org/10.1145/3746027.3755433) | Static multimodal quantization abstract; modality-specific scales and runtime concerns. | Available |
| Liu26d | [MCTQ: Modality-Coordinated Transformation Quantization for Multimodal Large Language Models (2026)](https://doi.org/10.18653/2026.emnlp-main.1997) | Transformation-quantization metadata; no abstract supplied in inspected record. | Available |
| Gon24 | [LLMC: Benchmarking Large Language Model Quantization with a Versatile Compression Toolkit (2024)](https://doi.org/10.18653/v1/2024.emnlp-industry.12) | LLMC toolkit/LLM quantization benchmark abstract; toolkit scope is not current compatibility verification. | Available |
| Fan26b | [Efficient Multimodal Large Language Model via Dynamic KV Cache Quantization (2026)](https://doi.org/10.1609/aaai.v40i25.39241) | Dynamic multimodal KV-cache quantization abstract; separate precision target. | Available |
| Gho23 | [Can a student Large Language Model perform as well as it's teacher? (2023)](https://doi.org/10.48550/arXiv.2310.02421) | General LLM KD overview; low priority for specific VLM novelty. | Available |
| Rao26 | [Exploring and enhancing the transfer of distribution in knowledge distillation for autoregressive language models (2026)](https://doi.org/10.1016/j.knosys.2026.115382) | Autoregressive LM distribution-transfer metadata; no abstract supplied; PDF unavailable. | Unavailable through retrieval |
| Tur19 | [Well-Read Students Learn Better: The Impact of Student Initialization on Knowledge Distillation (2019)](https://doi.org/10.48550/arXiv.1908.08962) | Language-model student-initialization evidence; related background, not VLM QAT. | Available |
| Lu22 | [Knowledge Distillation of Transformer-based Language Models Revisited (2022)](https://doi.org/10.48550/arXiv.2206.14366) | Text transformer KD analysis across initialization/alignment/model choices; related background. | Available |
| Ram25 | [On the Generalization vs Fidelity Paradox in Knowledge Distillation (2025)](https://doi.org/10.48550/arXiv.2505.15442) | LLM teacher expertise/fidelity analysis abstract; related evidence, not VLM quantization. | Available |
| Tsi26 | [Dual-Space Knowledge Distillation with Key-Query Matching for Large Language Models with Vocabulary Mismatch (2026)](https://doi.org/10.1109/icassp55912.2026.11464298) | Text LLM vocabulary-mismatch KD abstract; relevant only if tokenization differs. | Available |
| Jun00 | [Empowering Compact Language Models with Knowledge Distillation (Unknown Year)](https://www.semanticscholar.org/paper/a0bac4f016cd1beb623a7a7c4bf6b79c7ed9afac) | General KD overview; incomplete metadata/unknown year; not relied on for conclusions. | Unavailable through retrieval |
| Wan26 | [ECM: Enhancing Compressibility of Quantized Vision Encoder and LLM for Large Vision-Language Models (2026)](https://doi.org/10.1109/icassp55912.2026.11460785) | ECM end-to-end VLM quantization abstract; component/memory focus; unavailable PDF. | Unavailable through retrieval |
| Zha24f | [VLM-KD: Knowledge Distillation from VLM for Long-Tail Visual Recognition (2024)](https://doi.org/10.48550/arXiv.2408.16930) | Long-tail vision classification using VLM supervision; not autoregressive VLM KD. | Available |
| Sun26 | [Switch-KD: Visual-Switch Knowledge Distillation for Vision-Language Models (2026)](https://doi.org/10.1109/CVPRF71909.2026.00893) | Switch-KD multimodal probability-space alignment abstract; possible adjacent KD method. | Available |
| Li23 | [Distilling Large Vision-Language Model with Out-of-Distribution Generalizability (2023)](https://doi.org/10.1109/ICCV51070.2023.00236) | Open-vocabulary visual-representation KD; related OOD evidence, different setting. | Available |
| Wu23b | [Vision-Language Dataset Distillation (2023)](https://arxiv.org/abs/2308.07545) | Dataset distillation rather than teacher-model compression; retain distinction. | Available |
| Jeo26 | [Efficient Quantization-Aware Distillation with Cross-Modal Alignment for Edge Vision-Language Models (2026)](https://doi.org/10.48550/arXiv.2609.16689) | CLIP/edge open-vocabulary classification QAT/KD abstract; related encoder evidence, not autoregressive VLM. | Available |
| Lee26b | [IWP: Token Pruning as Implicit Weight Pruning in Large Vision Language Models (2026)](https://doi.org/10.48550/arXiv.2604.00757) | Attention/implicit-weight perspective; abstract screened later; no full-text verification. | Available |

### 7.3 Title/relevance leads — 27 papers

| ID | Paper | Scope / reading note | PDF access at final check |
| --- | --- | --- | --- |
| Xue26b | [ProQuant: Progressive Quantization-aware Training for Edge MLLMs (2026)](https://arxiv.org/abs/2611.08216) | Priority unread lead before committing to a QAT study. | Available |
| Lia25 | [Are We Using the Right Benchmark: An Evaluation Framework for Visual Token Compression Methods (2025)](https://doi.org/10.48550/arXiv.2510.07143) | Unread evaluation-framework lead; check before proposing a new token benchmark. | Available |
| Yan26 | [Do As I Do, Not As I Say: On-Policy Distillation Inherits the Teacher in Vision-Language Models (2026)](https://arxiv.org/abs/2610.20989) | Unread OPD-transfer lead; check before claiming a new teacher-inheritance explanation. | Available |
| Wen25 | [Token Pruning in Multimodal Large Language Models: Are We Solving the Right Problem? (2025)](https://doi.org/10.48550/arXiv.2502.11501) | Unread pruning-question critique; relevant to problem framing. | Available |
| Sun25b | [Does Acceleration Cause Hidden Instability in Vision Language Models? Uncovering Instance-Level Divergence Through a Large-Scale Empirical Study (2025)](https://doi.org/10.18653/v1/2025.emnlp-main.425) | Priority unread lead before claiming new instance-level hidden failures. | Available |
| Reh26 | [GHOST-Q: Towards Studying Grounding Hallucinations Overlooked Under Same-score TradeOffs in Quantized VLMS (2026)](https://doi.org/10.48550/arXiv.2609.29999) | Priority unread lead before claiming new grounding failures under quantization. | Available |
| Jed26 | [SCOPD: Sparse-Context On-Policy Self-Distillation for Efficient Vision-Language Models (2026)](https://doi.org/10.48550/arXiv.2609.34044) | Unread sparse-context self-distillation lead; relevant if combining token reduction and recovery KD. | Available |
| Tan26 | [Confidence under Visual Token Pruning: Removed Evidence and Risk-Controlled Token Budgets for MLLMs (2026)](https://arxiv.org/abs/2604.12035) | Priority unread lead before claiming confidence-based token safety. | Available |
| Liu26g | [Beyond Accuracy: Auditing Spatial Provenance in Visual Token Pruning for OCR-Critical MLLM Inference (2026)](https://doi.org/10.48550/arXiv.2608.00077) | Unread spatial-provenance/OCR audit lead; relevant to detailed failure claims. | Available |
| Cai24 | [LLaVA-KD: A Framework of Distilling Multimodal Large Language Models (2024)](https://doi.org/10.1109/ICCV51701.2025.00030) | Unread core KD framework lead; important for broader method comparisons. | Available |
| Li26g | [Fewer Tokens, More Self-Teaching: On-Policy Self-Distillation for Extreme Visual Token Reduction (2026)](https://doi.org/10.48550/arXiv.2609.32353) | Unread extreme token-reduction self-distillation lead. | Available |
| Chi25 | [Grounding-Aware Token Pruning: Recovering from Drastic Performance Drops in Visual Grounding Caused by Pruning (2025)](https://doi.org/10.48550/arXiv.2506.21873) | Unread grounding-recovery lead; important if proposing a grounding repair. | Available |
| Shi26b | [Rethinking Small VLM Quantization: From Component-Wise Analysis to Hardware-Aware Edge Deployment (2026)](https://doi.org/10.48550/arXiv.2607.08029) | Unread small-VLM quantization/deployment lead; check before a broad component study. | Available |
| Yan26e | [CIVIC: End-to-End Sequence Compactness for Efficient Vision-Language Models (2026)](https://doi.org/10.48550/arXiv.2605.28115) | Unread end-to-end compactness lead; system-level overlap requires reading. | Available |
| Fen25 | [EM-KD: Distilling Efficient Multimodal Large Language Model with Unbalanced Vision Tokens (2025)](https://doi.org/10.48550/arXiv.2511.21106) | Priority unread lead on KD with unbalanced visual tokens. | Available |
| Wan25g | [When Token Pruning is Worse than Random: Understanding Visual Token Information in VLLMs (2025)](https://arxiv.org/abs/2512.07580) | Unread comparison-to-random lead; do not claim random-baseline observations are new. | Available |
| Liu26i | [TwinPrune: Density-Aware Two-Phase Token Pruning for Vision-Language Models (2026)](https://arxiv.org/abs/2610.17530) | Unread density-aware pruning method lead. | Available |
| Wen25d | [Stop Looking for Important Tokens in Multimodal Language Models: Duplication Matters More (2025)](https://doi.org/10.48550/arXiv.2502.11494) | Unread token-duplication critique; alternative explanation for selector behavior. | Available |
| Kan26b | [Beyond Reconstruction Loss in Post-Training Quantization: Balanced Fitting for Large Vision-Language Models (2026)](https://doi.org/10.48550/arXiv.2609.34765) | Unread PTQ balanced-fitting lead; relevant to calibration explanations. | Available |
| Liu26c | [UniCompress: From Multi-LoRA Experts to One Compact Model for Edge Intelligence (2026)](https://arxiv.org/abs/2611.06075) | Unread multi-LoRA compression lead; inspect if adaptation-capacity claims overlap. | Available |
| Wan25c | [EffiVLM-BENCH: A Comprehensive Benchmark for Evaluating Training-Free Acceleration in Large Vision-Language Models (2025)](https://doi.org/10.48550/arXiv.2506.00479) | Unread training-free acceleration benchmark lead. | Available |
| Wan26d | [Dynabits: Token Aware Weight-Activation Quantization for Large Vision-Language Models (2026)](https://doi.org/10.1109/icassp55912.2026.11461750) | Token-aware weight-activation quantization title; PDF unavailable; scope not verified. | Unavailable through retrieval |
| Bou25 | [Less Precise Can Be More Reliable: A Systematic Evaluation of Quantization's Impact on VLMs Beyond Accuracy (2025)](https://arxiv.org/abs/2509.21173) | Reliability-beyond-accuracy title lead; read before broad reliability novelty claims. | Available |
| Gao26 | [QuietPrune: Query-Guided Early Token Pruning for Vision-Language Models (2026)](https://www.semanticscholar.org/paper/73193b81b0dce31a8f9dff76db0cff1c57ed9c72) | Query-guided pruning title lead; PDF unavailable. | Unavailable through retrieval |
| Yan24 | [Quantized Low-Rank Adaptation Based Parameter-efficient Tuning for Low-resource Visual Question Answering (2024)](https://doi.org/10.1109/EEI63073.2024.10696314) | Low-resource quantized adaptation title lead; PDF unavailable. | Unavailable through retrieval |
| Luo25 | [Selective LoRA for Visual Tokens and Attention Heads (2025)](https://arxiv.org/abs/2512.19219) | Selective visual/attention LoRA title lead; read before module-selection novelty claims. | Available |
| Ira26 | [LinguDistill: Recovering Linguistic Ability in Vision-Language Models via Selective Cross-Modal Distillation (2026)](https://doi.org/10.48550/arXiv.2604.00829) | Selective cross-modal KD title lead; potential recovery/retention overlap. | Available |

### 7.4 Remaining novelty checks before expensive expansion

The inventory is intentionally larger than the evidence base. Unread near-neighbors can still change the assessment. In particular, check ProQuant [Xue26b], LLaVA-KD [Cai24], EM-KD [Fen25] and selective adaptation work before expanding Direction 1; check hidden-instability [Sun25b], GHOST-Q [Reh26], confidence-under-pruning [Tan26] and the evaluation frameworks before expanding Direction 2. These are reading priorities inferred from screened titles/metadata, not claims about what their full texts establish.

Records without a retrievable PDF remain evidence limitations. Their abstracts may identify overlap, but cannot verify detailed methods, fairness of controls or missing experiments. Availability can change; recheck the closest unavailable records when they become decision-critical.

## 8. Final working position

Direction 1 has the strongest starting observation, but the proposed paper question must concern a distinct interaction or explanation. Direction 2 has the cheapest pilot, but a crowded novelty landscape. Run bounded diagnostics to choose between them; expand only when the next experiment can change a scientifically meaningful decision. Preserve useful local findings even when they do not justify a paper, and let credible new evidence change the project rather than forcing the original method.

## Reference links

The links below support the in-text identifiers; the inventory above supplies titles and reading depth.

[Che26]: https://doi.org/10.48550/arXiv.2601.22709
[Omr25]: https://doi.org/10.48550/arXiv.2504.17892
[Das26]: https://doi.org/10.48550/arXiv.2601.15287
[Tuc25]: https://doi.org/10.48550/arXiv.2511.17886
[Wan25]: https://doi.org/10.48550/arXiv.2509.18763
[Wan26f]: https://doi.org/10.48550/arXiv.2604.02816
[Jin26]: https://doi.org/10.48550/arXiv.2609.34867
[Li26b]: https://doi.org/10.48550/arXiv.2604.17320
[Pen25]: https://doi.org/10.1145/3767308.3835379
[End24]: https://doi.org/10.1109/ICCV51701.2025.02119
[Li24b]: https://doi.org/10.1109/CVPR52734.2025.00394
[Bha25]: https://doi.org/10.48550/arXiv.2509.23729
[Cho26]: https://arxiv.org/abs/2610.23974
[Li26e]: https://doi.org/10.48550/arXiv.2605.29657
[Aga23b]: https://doi.org/10.48550/arXiv.2306.13649
[Gu23]: https://arxiv.org/abs/2306.08543
[Lv25]: https://doi.org/10.48550/arXiv.2508.09981
[Guo25]: https://doi.org/10.48550/arXiv.2511.08914
[Xu24]: https://doi.org/10.48550/arXiv.2407.19409
[Dou26]: https://doi.org/10.48550/arXiv.2608.03649
[Yin26c]: https://arxiv.org/abs/2610.33688
[Xue26]: https://doi.org/10.48550/arXiv.2608.01263
[Liu26b]: https://doi.org/10.48550/arXiv.2605.21924
[Jin26b]: https://doi.org/10.3390/a19050364
[Zho26b]: https://doi.org/10.1109/EIBDCT69742.2026.11566699
[Wan26c]: https://doi.org/10.1145/3767308.3836404
[Sha26]: https://doi.org/10.48550/arXiv.2602.07899
[Sah26]: https://doi.org/10.48550/arXiv.2609.06922
[Che26k]: https://doi.org/10.48550/arXiv.2609.23585
[Gka26]: https://doi.org/10.1109/ACCESS.2026.3744200
[Cao23]: https://doi.org/10.48550/arXiv.2305.17530
[Wu26b]: https://doi.org/10.1109/icassp55912.2026.11461792
[Cao25]: https://doi.org/10.1109/AANN66429.2025.11257670
[Fen26]: https://doi.org/10.48550/arXiv.2605.29535
[Wan26b]: https://doi.org/10.1109/CISCE69494.2026.11504932
[Fan21]: https://doi.org/10.1109/ICCV48922.2021.00146
[Vuo26]: https://doi.org/10.18653/2026.findings-emnlp.180
[Wan22]: https://doi.org/10.48550/arXiv.2210.07795
[Sri25]: https://doi.org/10.48550/arXiv.2510.26271
[He24]: https://doi.org/10.1145/3764944.3764948
[Wan24]: https://doi.org/10.1016/j.neunet.2024.106272
[Pei23]: https://doi.org/10.1109/CVPR52729.2023.01820
[Zha26l]: https://arxiv.org/abs/2605.07562
[Tia26]: https://doi.org/10.48550/arXiv.2605.15615
[Akh26]: https://doi.org/10.1109/ACCESS.2026.3735991
[Yel26]: https://arxiv.org/abs/2609.31177
[Lu26d]: https://doi.org/10.48550/arXiv.2605.21190
[Zhe25]: https://doi.org/10.48550/arXiv.2512.09010
[Yan24d]: https://doi.org/10.48550/arXiv.2410.21352
[Zha26]: https://doi.org/10.18653/2026.findings-emnlp.122
[Ma26]: https://doi.org/10.48550/arXiv.2605.09429
[Pha24]: https://doi.org/10.48550/arXiv.2410.06169
[Zha24]: https://doi.org/10.1109/ICCV51701.2025.01939
[Hu26]: https://doi.org/10.48550/arXiv.2603.04800
[Wu26d]: https://doi.org/10.48550/arXiv.2606.04349
[Yu25]: https://doi.org/10.1145/3746027.3755433
[Liu26d]: https://doi.org/10.18653/2026.emnlp-main.1997
[Gon24]: https://doi.org/10.18653/v1/2024.emnlp-industry.12
[Fan26b]: https://doi.org/10.1609/aaai.v40i25.39241
[Gho23]: https://doi.org/10.48550/arXiv.2310.02421
[Rao26]: https://doi.org/10.1016/j.knosys.2026.115382
[Tur19]: https://doi.org/10.48550/arXiv.1908.08962
[Lu22]: https://doi.org/10.48550/arXiv.2206.14366
[Ram25]: https://doi.org/10.48550/arXiv.2505.15442
[Tsi26]: https://doi.org/10.1109/icassp55912.2026.11464298
[Jun00]: https://www.semanticscholar.org/paper/a0bac4f016cd1beb623a7a7c4bf6b79c7ed9afac
[Wan26]: https://doi.org/10.1109/icassp55912.2026.11460785
[Zha24f]: https://doi.org/10.48550/arXiv.2408.16930
[Sun26]: https://doi.org/10.1109/CVPRF71909.2026.00893
[Li23]: https://doi.org/10.1109/ICCV51070.2023.00236
[Wu23b]: https://arxiv.org/abs/2308.07545
[Jeo26]: https://doi.org/10.48550/arXiv.2609.16689
[Xue26b]: https://arxiv.org/abs/2611.08216
[Lia25]: https://doi.org/10.48550/arXiv.2510.07143
[Yan26]: https://arxiv.org/abs/2610.20989
[Wen25]: https://doi.org/10.48550/arXiv.2502.11501
[Sun25b]: https://doi.org/10.18653/v1/2025.emnlp-main.425
[Reh26]: https://doi.org/10.48550/arXiv.2609.29999
[Jed26]: https://doi.org/10.48550/arXiv.2609.34044
[Tan26]: https://arxiv.org/abs/2604.12035
[Liu26g]: https://doi.org/10.48550/arXiv.2608.00077
[Cai24]: https://doi.org/10.1109/ICCV51701.2025.00030
[Li26g]: https://doi.org/10.48550/arXiv.2609.32353
[Chi25]: https://doi.org/10.48550/arXiv.2506.21873
[Shi26b]: https://doi.org/10.48550/arXiv.2607.08029
[Yan26e]: https://doi.org/10.48550/arXiv.2605.28115
[Fen25]: https://doi.org/10.48550/arXiv.2511.21106
[Wan25g]: https://arxiv.org/abs/2512.07580
[Liu26i]: https://arxiv.org/abs/2610.17530
[Wen25d]: https://doi.org/10.48550/arXiv.2502.11494
[Kan26b]: https://doi.org/10.48550/arXiv.2609.34765
[Liu26c]: https://arxiv.org/abs/2611.06075
[Wan25c]: https://doi.org/10.48550/arXiv.2506.00479
[Wan26d]: https://doi.org/10.1109/icassp55912.2026.11461750
[Lee26b]: https://doi.org/10.48550/arXiv.2604.00757
[Bou25]: https://arxiv.org/abs/2509.21173
[Gao26]: https://www.semanticscholar.org/paper/73193b81b0dce31a8f9dff76db0cff1c57ed9c72
[Yan24]: https://doi.org/10.1109/EEI63073.2024.10696314
[Luo25]: https://arxiv.org/abs/2512.19219
[Ira26]: https://doi.org/10.48550/arXiv.2604.00829
