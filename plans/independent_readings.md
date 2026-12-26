# Independent reading during implementation and GPU runs

**21 December 2026 to 7 March 2027** · [Interactive planner](publication-planner.html) · [Weekly priorities](todo_plan.md)

Choose either exercise in any window. Every exercise uses a hypothetical case, an existing reference or an archived report. Neither exercise requires the other. You can work ahead if you finish early. The dates suggest when a topic will be most useful.

- **15 minutes** fits between 20-minute pilot checks. Leave a few minutes to record one finding and return to the monitor.
- **30 minutes** fits an implementation handoff. During a longer run, check how much time remains before starting a second exercise.
- **Finish** by saving the diagram, calculation or argument and a question that could change the next design. Use Weekly log for a short summary. These activities fit inside the existing reading budget.

In **Work queue → Read now**, filter by duration and pin a task. **Read while waiting** also opens independent tasks. Use **All readings** to see work that may require fresh evidence. The dropdown on each reading lets you reclassify it.

## Sources already available

- [Training, quantization, selection and video workbook](../learning/README.md) · Use the named section directly.
- [QAT and token reduction reading guide](llmc_qat_reading_guide.md) · QAPruner, QUOTA and related work.
- [Research design and four-cell comparison](publication_sprint_20261221.md#1--isolate-training-exposure) · A and B use dense training, C and D use pruning-aware training. A and C use full evaluation, B and D use pruned evaluation.
- [W4 and W8 runtime review, 17 December](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/w4_w8_runtime_review_20261217.md).
- [A1 results, 17 December](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/a1_results_20261217.md).
- [EXP-019 correctness audit, 20 December](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_correctness_20261220.md).

## Supervisor week and handoff

### 21–23 Dec · Video preparation

**15 min** · Draw a timeline for three clips with CPU preparation of 6, 2 and 5 seconds and GPU inference of 4, 9 and 3 seconds. Compare serial execution with one-clip lookahead. Label GPU idle time and the cold start.

**30 min** · Using learning/README.md V1–V2, sketch two video groups separated by timestamps and split across prefill chunks. Mark features, positions and KV state. Write three invariants a faster implementation must preserve.

### 23–25 Dec · Quantized inference speed

**15 min** · For a hypothetical 100 ms request, preparation costs 40 ms, vision 25, packed prefill 25 and decode 10. Calculate the overall speedup if prefill doubles in speed, then if prefill takes zero time. Name the next bottleneck.

**30 min** · Read learning/README.md Q4 and the existing W4/W8 runtime review from Dec 17. Diagram where codes, scales and activations move in one linear layer. Give two reasons why smaller weights can still take longer and a measurement for each.

### 25–27 Dec · Adaptive SparseVLM

**15 min** · Start with 80,000 visual slots. Compare one 5% selection with three successive 5% selections in an idealized model with no recycling. Sketch the counts and explain why they cannot predict real SparseVLM retention.

**30 min** · Read learning/README.md S3–S4 and the Dec 20 EXP-019 correctness audit. Draw two ways visual evidence can survive pruning, then design one control each for ranking, recycled features and early-layer context. Specify what to hold fixed.

### 27 Dec · Supervisor brief

**15 min** · Use the archived EXP-019 comparison of 451 versus 448 correct answers on 850 questions. Write a two-sentence supervisor update that separates the observed difference from what it can establish. Mention unequal retention.

**30 min** · Draw the four-cell design from the research guide. Invent scores where the joint model improves under pruning but loses full-context quality. Write the three contrasts and one reason that a large interaction can mislead.

### 28–29 Dec carryover · Training prerequisites

**15 min** · Using learning/README.md Q3, take a base weight of 0.4, adapter delta of 0.4 and unit scale. Hand-calculate round(base) + delta and round(base + delta). Explain one export check suggested by the difference.

**30 min** · Read the QAPruner and QUOTA entries in plans/llmc_qat_reading_guide.md. Compare what is quantized, how tokens are scored and when the budget is chosen. Draft one claim that would need a matched training baseline.

## Weeks 2–11

### 28 Dec – 3 Jan · Training path

**15 min** · In a toy two-turn conversation, underline the supervised assistant tokens and circle the last prompt token allowed to select images for the first answer. Change that answer and write what must stay identical.

**30 min** · Use learning/README.md T3–T5 and Q1. Trace a 1 × 24 × 32 grid with spatial merge size 2 through one update. Tabulate patch rows, visual slots, trainable modules and the difference between a microbatch and an optimizer step.

### 4 Jan – 10 Jan · Export and profiling

**15 min** · A hypothetical two-GPU profile takes 90 seconds to load, 20 seconds per update and 60 seconds to export. Estimate wall time and GPU-hours for 256 updates. Explain why multiplying a ten-step total by 25.6 is biased.

**30 min** · Read learning/README.md Q2–Q4. Build a comparison table for native LoRA, merged weights, baked quantization and packed inference. For each transition, identify a tensor to compare and a symptom that would localize numerical drift.

### 11 Jan – 17 Jan · Matched controls

**15 min** · Suppose two classifiers both score 80/100. Construct one paired table with identical decisions and another with 20 gains and 20 losses. Explain why aggregate accuracy alone cannot distinguish them.

**30 min** · Read the Images section of the Dec 17 A1 report. Compare static FastV’s overall timing with the timing excluding SEED-Bench. Sketch a length-stratified plot and identify one confounder that survives pooling.

### 18 Jan – 24 Jan · Preliminary results

**15 min** · Using hypothetical paired scores A=80, B=74, C=79 and D=77 for dense/full, dense/pruned, joint/full and joint/pruned, compute the pruned gain, full-context change and interaction. State the denominator for relative recovery.

**30 min** · Use the Dec 17 A1 report as a mock reviewer. Write three challenges to a universal acceleration claim covering timing boundaries, repeated inputs and output caps. Pair each with a concrete analysis or narrower claim.

### 25 Jan – 31 Jan · Mechanism study

**15 min** · Two models keep original visual indices {1,3,5,7} and {1,2,5,8}. Calculate intersection-over-union and the fraction shared relative to one set. Explain why identical retention does not imply identical evidence.

**30 min** · Read learning/README.md F1 and S4. Design a two-model by two-index-set swap using imaginary IDs. Specify the own-index sanity check, a pattern supporting better evidence use and one ambiguity introduced by merged features.

### 1 Feb – 7 Feb · Layer placement

**15 min** · For 28 decoder layers and 400 visual tokens, calculate visual token-layers when half the tokens are removed after block 2 versus block 6. List two costs this measure ignores.

**30 min** · Design a paper-only routing example. Full inference takes 100 ms on short inputs and 300 ms on long ones. Pruning takes 110 and 210 ms. A router adds 5 ms. Find the long-input fractions where routing beats both fixed choices and explain how to check quality.

### 8 Feb – 14 Feb · Confirmation protocol

**15 min** · Use learning/README.md V3. For two questions weighted 9 and 1, only the first correct, compute raw and weighted accuracy. Explain which population each number describes.

**30 min** · Read the sampled-video section of the Dec 17 A1 report. Sketch a paired resampling procedure for six questions from three clips and a second one for rotated MMBench questions. Show which rows must travel together and why.

### 15 Feb – 21 Feb · Transfer and failure analysis

**15 min** · Create two task mixes using hypothetical per-suite accuracy changes of +4 and −2 points. Make the aggregate change switch sign without changing either suite. Write the reporting rule that avoids this trap.

**30 min** · Read the Dec 20 EXP-019 correctness audit. Construct a failure taxonomy for temporal order, fine detail, language cues and truncation. Write one synthetic example and one discriminating comparison for each.

### 22 Feb – 28 Feb · Paper drafting

**15 min** · Read the Dec 17 A1 timing definitions. Rewrite “pruning is twice as fast” as two testable statements, one about model time and one about complete request time. Leave unknown numbers blank.

**30 min** · Use the related-work entries in plans/llmc_qat_reading_guide.md. Draft a paragraph distinguishing inference selection, calibration and training exposure. Underline any novelty claim that still needs a full-paper check.

### 1 Mar – 7 Mar · Demonstration and defense

**15 min** · Using a fictional example with eight visual tokens, explain in 90 seconds how a model can save memory without reducing response time. Draw the before-and-after sequence and include the cost of selection.

**30 min** · Prepare a mock defense from the original research guide. Answer why W8 was chosen, what a matched BF16 control would add, how to detect leakage and what a null result would mean. Give one falsifying example per answer.
