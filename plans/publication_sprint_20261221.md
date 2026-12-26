# Can a quantized VLM learn to use fewer visual tokens?

**Publication plan · 21 December 2026 to 7 March 2027 · Singapore time**

**Preliminary results by 21 January · Complete demonstration and paper draft by 7 March**

**December 21–27 belongs to the three supervisor deliverables below.** Keep January 21 as the preliminary research target and reassess it on December 27. The paper still centers on one matched experiment. **When we give Qwen3-VL-2B the same training examples and updates, does exposing it to visual pruning during W8 quantization-aware training (QAT) improve the accuracy of the deployed, pruned model?** Then find out *why* it works or fails. Use that evidence to decide when to prune and at which layer.

| Commitment | Recommended | Most ambitious |
|---|---:|---:|
| Focused project work through 21 January | 237 h | 254 h |
| Focused project work through 7 March, including writing | 532 h | 568 h |
| Planned A100 GPU-hours through 7 March | 304 | 348 |
| Expected rental if the stated lab access holds | US$0 | US$0 |
| Target by 7 March | Three matched seed pairs, mechanism test, held-out evaluation, working demo and full draft | Add a validated input-dependent choice of pruning layer and a transfer test, subject to the results below |

These are planning estimates. The additional 36 hours and 44 GPU-hours buy **one stronger test**. A publishable outcome depends on the evidence and the novelty review. Acceptance and its timing are outside this schedule.

This proposal leaves the [active checklist](todo_plan.md) and its video scoring hold in force. Experiments, changes to the baseline or data, rentals, synchronization and external release require separate review. No new run is implied by a calendar date.

## Why this question is worth the next month

| Existing evidence | Consequence for the paper |
|---|---|
| [Matched constrained training](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md) gave CE-only W8 a 77.37 seven-suite mean versus 74.86 with the GRACE losses, at one training seed. Only 8.33% of training examples had at least 400 visual tokens. | Preserve the released BF16 SFT start. First isolate pruning exposure with cross-entropy (CE). Check whether it transfers to long inputs before investing in a teacher. |
| [At 50% retention](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/a1_results_20261217.md), static FastV cost 6.20 percentage points on MMStar. Its measured model speedup was 1.210× on images with 385–576 visual tokens but 0.914× at 4–128. SEED-Bench accounted for all net image time saved. | MMStar is a cheap stress test. Length is the first simple routing baseline. Check within suites and repeat timing under controlled conditions. |
| [At 10%](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/image_r010_results_20261217.md), all 35 image comparisons lost quality. Static FastV used 28.2% of the decoder work but achieved 1.016× model speedup. Released BF16 was faster than every reduced W8 model. | Start at 50%. Show a BF16 reference and the cost of the visual encoder. Avoid promising general acceleration. |
| [On 850 development video questions](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md), adaptive SparseVLM at nominal 10% got 3.15× model speedup and about 1.77× request speedup against W8, with a 1.76-point accuracy loss. It actually ended at 0.315% retention. Reused timings and output caps affected interpretation. | Video is the high-upside transfer test. Report actual per-layer counts, total token-layers, memory and complete request times. Use fresh, paired timings for a final claim. |

The December “Joint 003” results cover inference on frozen weights. The training comparison below is still open. A good paper would explain **whether the model learns to select better evidence, to use the same evidence better, or simply to tolerate a narrower evaluation setting**.

## Supervisor week · 21–27 December

**Feasibility.** Budget 52 focused hours and 36 of the 40 expected lab GPU-hours. This supports a focused attempt at all three supervisor tasks plus a short publication brief. Completing the original week in full as well looks unlikely. Allow roughly 60–80 focused hours for both lists before substantial retraining, based on 16–20 hours for optimization, 14–20 for the speed rule, 12–16 for the retest and 18–24 for the original research design and reading. These are estimates. Keep the publication scope flexible if the gates take longer.

| When | Work h | GPU-h | Priority and evidence due |
|---|---:|---:|---|
| Dec 21–23 | 16 | 6 | **Video optimization.** Verify the private prefix, finish EXP-021 pairs 6–8 after approval and review all 16 comparisons. Implement the qualifying changes with source-bound checks. Document any candidate rejected or left unvalidated. |
| Dec 23–25 | 14 | 6 | **Speed-first quantized inference.** Profile W8 and BF16. Design, implement and measure one rule on short and long clips. Record the speed, accuracy and memory trade-off. Decide whether to retrain the rule or weights. A full retraining cycle remains extra work. |
| Dec 25–27 | 14 | 20 | **5% video retest.** Prepare and validate a fresh comparison at nominal 5%. After scoring clearance and approval, target adaptive SparseVLM, static FastV and DART on 850 matched questions each. Compare with r10 and full W8. |
| By Dec 27 | 5 | 0 | **Paper essentials.** Combine the supervisor report with the research question, four-cell comparison, SFT and manifest inventory, tentative holdout and actual deadlines. Flag unresolved assumptions. |
| Flexible | 3 | 4 | Debugging, repeat checks and handoff. Protect this allowance until the last review. |
| **Total** | **52** | **36** | Four additional lab GPU-hours may be available if the allocation holds. No rental planned. |

**Decision on December 24.** If the diagnostic, implementation checks or approval are still open, prepare the retest protocol and analyze existing evidence. Keep scoring and answer import paused. If the approved window is short, prioritize adaptive SparseVLM and explicitly carry over missing comparators. If the new execution path changes scoring, budget fresh matched controls before drawing conclusions. Defer extended reading, the detailed training trace and the motivation figure to December 28–29 if necessary. Reassess the January 3 implementation milestone before adding work to week two.

**Why the full queue is risky.** The [recovery guide](../reproduction/GRACE/experiments/video_inference_optimization/recovery_20261221.md) estimates 106 minutes on two GPUs for the remaining pairs, about 3.5 GPU-hours, with a proposed 6 GPU-hour ceiling. At [historical r10 request times](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.csv), adaptive, static FastV and DART sum to about 17.8 request-hours for 2,550 questions. Adding fixed SparseVLM and BF16 brings that to 33.1 before Dynamic FastV, gate checks, startup or retries. Request-hours are a sizing proxy. A 5% run may differ. The standard runner includes extra arms, so confirm the smaller queue and export are supported before budgeting it.

**Interpretation.** The proposed 5% setting applies at each selection. Adaptive SparseVLM ended at 0.315% of original visual slots at nominal 10%. Its 451 correct answers were three above static FastV, fifteen below unpruned W8. Report per-suite changes, final slots, token-layers and cutoffs. Test the hypothesis that adaptive degrades more slowly. A target of 5% final slots would be a different experiment. See the [technical decisions](video_inference_optimization.md) and [active checklist](todo_plan.md).

## Eleven-week calendar

The [editable weekly tracker](publication_sprint_tracker.csv) includes the optional hours, planned GPU use and space for actuals. Dates are inclusive. Each row ends in something a supervisor can inspect. GPU time is a ceiling for planning, never a quota.

| Week | Dates | Work h | GPU-h | Deliverable and decision |
|---|---|---:|---:|---|
| 1 | Dec 21–27 | 52 | 36 | Prioritize video optimization, speed-first inference and the 5% retest. Deliver the supervisor brief and decide what carries over. |
| 2 | Dec 28–Jan 3 | 52 | 20 | Resolve week-one carryover first. After review, build the smallest training path for one fixed selector. Deliver tests for no-op parity, leakage, labels, gradients, checkpointing and export. Confirm a real parameter update on a tiny approved pilot. |
| 3 | Jan 4–10 | 52 | 28 | Profile both arms for 10 updates and complete an export round trip. Target the first paired development scores by **Jan 10**. If parity fails, use this week for diagnosis. Write methods and known limitations. |
| 4 | Jan 11–17 | 47 | 32 | Finish the matched 256-update pair. Evaluate four packed cells on MMStar and AI2D. Repeat controlled timing and inspect paired errors. If valid, begin an independent seed. Build a command-line comparison for one image. |
| 5 | Jan 18–24 | 47 | 28 | **By Jan 21**, deliver the preliminary packet below. Use up to 20 GPU-hours this week before that meeting. Select the explanatory experiment and freeze the February decision rules. |
| 6 | Jan 25–31 | 47 | 32 | Swap selected token IDs between the two trained models on matched prompts. Complete the second seed and start the third if justified. Submit the first four pages to the supervisor for feedback. |
| 7 | Feb 1–7 | 47 | 32 | Complete three seed pairs for the core test. Compare a simple bypass with one later layer on development data. Add the strongest feasible resizing or uniform control. Freeze the candidate, thresholds, seeds, metrics and test manifest by **Feb 7**. |
| 8 | Feb 8–14 | 47 | 32 | Evaluate the locked comparison on untouched data once. Repeat timings in alternating order. Produce the main table, uncertainty estimates and a demo that runs end to end on approved examples. |
| 9 | Feb 15–21 | 47 | 32 | Check transfer to one bounded video workload if cleared, or another approved image domain. Finish the selected ablation. **Freeze scientific results Feb 21.** Send the complete results section and strongest counterexample for review. |
| 10 | Feb 22–28 | 47 | 24 | Use reserved time only for validity fixes or planned repeats. Assemble a 6–8 page paper draft plus appendix and reusable FYP chapters. Give a mock talk and test the demo from a clean start. |
| 11 | Mar 1–7 | 47 | 8 | Reconcile every reported number to a run. Incorporate criticism, rehearse twice and prepare a recorded fallback. **Deliver March 7.** No new method development. |
| **Total** | **77 days** | **532** | **304** | **The final two weeks protect writing and demonstration.** |

### What counts as preliminary on 21 January

- One complete, valid seed pair at matched updates, all four packed evaluations, and a second seed if available. Give per-suite scores, paired gains and losses, intervals and actual compute. Include failed runs and an explanation of unresolved checks.
- One plot of task score against measured time, split by input length, and one diagram of exactly where tokens disappear. Include full W8 and BF16 context. Label any historical timings.
- Two pages for the supervisor with the strongest counterexample, two illustrative failure cases cleared for internal use and a decision to continue, change one factor or stop. A null or inconclusive result is a valid preliminary finding. A failed correctness check is a blocker and must be reported as such.

## The experiment that earns a paper

### 1 · Isolate training exposure

Use the [constrained recipe](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/recipe.env). Prefer two matched training runs from the **same released BF16 SFT initialization**. Use the saved 32,768-example manifest, subset seed 2026, effective batch 128, 256 updates, 576 visual-token ceiling, 4,096 total tokens, LoRA rank 32, group size 128 and W8A16. Start with seed 42 and predeclare 43 and 44 for repeats. Keep sample order identical within each pair, along with optimizer, trainable modules, precision, augmentation and export. Record actual compute separately. Reuse a historical cell only after equivalence is documented.

| Training | Full-token packed evaluation | Same fixed pruned evaluation |
|---|---|---|
| Dense CE-QAT | A · dense reference | B · sequential compression |
| CE-QAT with pruning active | C · check full-context cost | D · joint training |

**D − B** measures the gain at deployment. **C − A** measures full-context change. **(D − B) − (C − A)** tests whether the improvement is specific to the pruned condition. Show all four absolute scores. A large interaction can arise solely because C became worse. This design estimates an effect within W8. A claim about quantization causing the effect needs the corresponding matched BF16 adaptation comparison.

Start with static FastV keeping 50% after the first two decoder blocks, using only the prompt before the first supervised answer. The rule stays fixed while selected token identities can change. The [inference code](../reproduction/GRACE/evaluation/protocols/fastv_runtime.py) assumes unpadded single-image inputs. Audit the training manifest for multi-turn, text-only and multiple-image cases. Specify their treatment before fitting. Any revised subset needs review and identical controls.

**Validity checks before scaling**

- At full retention reproduce dense logits, loss and gradients within predeclared numerical tolerances. Change future answers and verify identical selections. Keep text, labels, original multimodal positions, DeepStack features and cache lengths aligned. Test checkpoint recomputation and multi-token generation.
- Verify finite gradients and actual changes to intended adapters, scales and merger weights. Check that pruning physically shortens the sequence. Compare the [training forward](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/qat_modules.py#L213) with the [merge and bake step](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/train_qwen_constrained.py#L290). Quantizing the base before adding LoRA can differ from quantizing their sum. Measure that gap in both arms and verify packed execution against the baked reference.
- Record model, data, source and environment identities, hardware, seeds, scoring, measured token counts, timing boundaries, GPU-hours, memory, retries and failures. Keep raw artifacts on the approved machine. Follow the [project handoff rules](../AGENTS.md) for manual execution and curated evidence.

### 2 · Explain what changed

Use a **token swap** on a fixed development subset. For each example, save each model's retained original visual indices. Evaluate both models with each index set forced at the same boundary. Each model computes its own hidden states. Verify that forcing its own indices reproduces normal predictions. Keep token counts, ordering and positions identical.

| Observation | Next decision |
|---|---|
| The joint model improves with either index set | Investigate how it uses retained evidence. Test whether the benefit survives at a second budget. |
| Both models benefit mainly from indices chosen by the joint model | Investigate ranking and selection stability. Compare against uniform selection at the same realized count. |
| Each model requires its own indices | Report a model–selector interaction. Check sensitivity to a later pruning point. |
| Gains disappear after packing or full-context quality collapses | Isolate export drift or specialization. Resolve it before claiming recovery. |

These are diagnostic interventions. They cannot fully separate changes in earlier representations from downstream processing. If the two index sets almost always match, report the overlap and spend the remaining time on a stronger control.

### 3 · Choose the most ambitious extension the evidence supports

**First choice · Adaptive layer placement.** On development data compare bypass, 50% after two blocks and 50% after six. Estimate request cost by visual length. Try a length-only threshold first. If failures remain predictable, add one cheap prompt-time feature such as attention concentration at the first decision. Charge the probe to the policy. Select the cheapest action meeting a development quality constraint. Compare against the best fixed choice and length-only rule at similar measured cost. Keep one shared checkpoint across choices. Include actual routing frequencies, token-layers and a failure case. A per-example oracle using answer correctness is a diagnostic upper bound only.

**Alternative · Targeted distillation.** Consider this only when the selector preserves useful evidence but the student still fails, and the 8B teacher is demonstrably better on those development cases. Replace the extra policy work with one matched CE versus CE plus gated logit KD pilot. Keep the teacher full-context, align supervised answer positions after pruning and check loss normalization and memory. Predeclare the weight. Drop relational alignment and controller sweeps from this sprint. Stop if gains vanish after packing or do not justify teacher GPU-hours.

**Highest bar.** If the core effect survives three seed pairs, show the routing policy beats the strongest fixed baseline on untouched data and transfers to one other workload. If the main scientific question becomes precision dependence, substitute a matched BF16 factorial for transfer after approval. Defer a second backbone, broad W4 sweep and new sparse kernels until after the demo.

## Decide what counts as success before training

These proposed thresholds support project decisions. They are neither observed results nor publication requirements.

| Decision | Proposed rule |
|---|---|
| Pursue recovery in January | Use MMStar as the primary development endpoint and AI2D as a cross-check. Aim for D − B ≥ 2 percentage points on MMStar, positive on AI2D, with C − A ≥ −1 point on each. At the historical 6.20-point MMStar gap, half recovery would be 3.10 points. Recompute the gap using the matched controls. |
| Change course | If the effect is small or reverses, check export, training updates and paired errors. Try **one** justified change, such as later pruning at the same retention. If it fails again, finish the token swap and write up the boundary of recovery. Avoid a search for a lucky seed. |
| Claim practical value | Target at least 1.20× complete request speedup **or** 20% lower peak allocated memory versus matched full W8, at no more than 2 points of quality loss on a declared workload. Report which target was met. If only memory improves, frame the contribution around memory. If neither improves, limit the conclusion to training behavior. |
| Claim adaptivity helps | At comparable request cost, target at least 1 point over the best fixed policy and the length-only rule, or a 10% request-time reduction at comparable quality. Define comparison tolerances before testing. Drop the extra feature when the simple rule ties. |
| Submit a strong paper | Confirm a meaningful effect on untouched examples, show each seed, quantify uncertainty, test a credible competing explanation and include a competitive control. If evidence stays narrow, aim for a focused workshop or technical report while strengthening the main paper. |

**Protect the test.** The seven historical image suites and 850-question video screen have informed decisions. Treat them as development evidence. Before training, inventory a licensed unused split or new benchmark with a compatible scorer and enough independent examples. Check training overlap, duplicate images and clips. Set aside whole groups. If no such population is available, label results exploratory and treat new seeds as replication on known data. Do not carve a “fresh” test set out of inspected scores.

**Lock one confirmation claim.** By February 7, name one untouched population, one native score and the primary comparison D − B at the fixed 50% budget. Report the mean paired difference across seeds alongside each seed. Use the same resampled examples across seeds when estimating example uncertainty. Treat routing, other suites and budgets as secondary. If the recovery hypothesis fails in development, write down the replacement question and its primary comparison before opening confirmation data.

**Plan for uncertainty.** Store paired numeric correctness for each example where permitted. Resample independent images, MMBench rotation groups or video identities together across arms. Show 95% paired intervals per suite and individual seed effects, including disagreement across seeds. For a rough independent binary example, 10% discordant pairs among 1,500 questions give a 95% half-width near 1.6 points around a small difference. A 1-point gain can easily be unresolved. Estimate precision from the pilot before fixing sample size. A narrow claim needs an interval supporting it. Keep capped or unresolved results inconclusive under the existing rules.

**Time the whole request.** Use the same physical GPU and software path per comparison, warm up, alternate order over at least three paired timing blocks and record contention. Separate input preparation, vision, selection, prefill, decoding and total request time. Report summed-time ratios, median and p95, actual output lengths, peak allocated and reserved memory, cache size and realized tokens by layer. Include fixed-length timing as a diagnostic. Report sensitivity without SEED-Bench and by length within suites. Never combine old and new timings into a single controlled claim.

## Time and money

### How hard to work

The plan assumes a full-time break through January 10 and your stated 45–50 project hours per week afterward. The [original calendar](1_initialization_plan.md) estimated another 12–15 hours of term commitments per week. If those still hold, the recommended term schedule means **59–62 hours of work across commitments**. Check actual progress each Friday.

| Schedule | Dec 21–Jan 10, 3 weeks | Jan 11–Mar 7, 8 weeks | Total |
|---|---|---|---:|
| Recommended | 5 × 9.5 h + 4.5 h Saturday | 5 × 8.5 h + 4.5 h Saturday | 532 h |
| Maximum planned | 5 × 10 h + 6 h Saturday | 5 × 9 h + 5 h Saturday | 568 h |

Keep Sunday free. A 10–12 hour **elapsed day** during the break can include lunch, exercise and breaks. Ten to twelve focused hours every day would mean 770–924 hours over 77 days. I would not budget that. A strong academic record is a reason to attempt the harder analysis early. It gives no dependable conversion to faster debugging, queue availability or acceptance odds.

A **47-hour term week** has 18 hours for implementation and testing, 8 for experiments and evidence checks, 7 for analysis, 6 for reading and repository tracing, 6 for writing and figures, and 2 for supervisor review and planning. During the break add five hours to code tracing and design. From February 15 move at least 12 implementation hours into writing and rehearsal. Count active monitoring once. Unattended GPU time is separate. After two weeks below 40 focused hours, cut the optional extension and protect confirmation.

### When to rent

Two A100s available 20 hours each give **40 GPU-hours per week**, or 400 through February 28. Assume another 40 only if access continues in March. The recommended plan uses 296 by February 28 and reserves 8 for March. The maximum uses 340 by February 28 and 8 in March. If March access is uncertain, finish the final recorded demo in February. Confirm overlapping windows for training. Two separate 20-hour bookings may not support one two-GPU job.

| Cost driver | Evidence or estimate | Planning implication |
|---|---|---|
| Six training runs, two per seed | [Dense W8](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md#training-cost-and-diagnostics) used 3.93 GPU-h per run. Assuming joint costs 1–2× dense gives 23.6–35.4 GPU-h for six. | Replace the multiplier with the 10-update pilot plus measured startup and export overhead. Reserve 40 GPU-h for the core training runs. |
| Full image evaluation | [26,995 full W8 requests](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/a1_results_20261217.md) took 4,896 model seconds, about 1.36 h per arm before preparation and retries. | Screen on two suites before expanding. Twelve full arms at that rate imply 16.3 model-hours alone. |
| Video evaluation | [850-question screen](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.csv) took 8.64 summed W8 request-hours. [1,305 questions](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/a1_results_20261217.md) took 26.36. | Four arms at the larger W8 rate would consume about 105 request-hours before startup or retries. Size a smaller, informative transfer comparison from measured throughput. |

Allocate the revised 304 GPU-hours as 32 for recovery and correctness, 24 additional hours for speed tests and the 5% retest, 40 for core training, 56 for image comparisons and repeated timings, 48 for mechanism and policy tests, 64 for bounded transfer or confirmation, and 40 for failures, reruns and the demo. These are flexible allowances. The maximum adds 4 for the supervisor week and 40 for one approved extension. Measure **occupied GPUs × elapsed hours** including failures. Summed request time only approximates occupancy for serial execution.

**Spend zero initially.** Reforecast each Friday using measured times, remaining cells, startup and retry rates. Consider renting only if validated work will miss a milestone by at least three days, a paired slot or extra lab time cannot close the gap, and the approved data and environment can move. A blocked correctness check, storage bottleneck or slow video preparation is a poor reason to rent.

At 30 usable GPU-hours per week through February, the main plan still fits in aggregate with 4 hours to spare. Move work across weeks where dependencies allow. At 20 usable GPU-hours per week the February shortfall is 96 hours. Drop the 64-hour transfer allowance first, preserve the core held-out evaluation, then reprice only the remaining gap.

| Extra A100 40 GB capacity | Example use of two rented GPUs | Compute only | With 20% contingency |
|---:|---|---:|---:|
| 20 GPU-h | 10 h each | US$39.80 | US$47.76 |
| 40 GPU-h | 20 h each | US$79.60 | US$95.52 |
| 80 GPU-h | 40 h each | US$159.20 | US$191.04 |

[Lambda’s public two-GPU A100 PCIe rate](https://lambda.com/instances) was US$1.99 per GPU-hour when checked on December 21. Prices and availability can change. Requote before spending. Taxes, persistent storage, setup and idle time can exceed the contingency. Allow 4–8 personal hours for a new environment and parity tests. Keep timing pairs on the same hardware. If lab or dataset policy precludes cloud use, reduce scope.

## Reading and repository mastery

Budget **about 80 hours** within the 532 for reading and source tracing. Aim for six close reads of 3–4 hours each, 8–12 targeted abstract and table checks, and roughly 45–50 hours tracing and reproducing small examples. Stop each reading session with a control, a predicted failure or a paragraph for the paper. The comparisons below come from an initial abstract screen. Check full methods and current versions before asserting novelty.

| By | Read or trace | Produce |
|---|---|---|
| Dec 28 if deferred | [P4Q](https://arxiv.org/abs/2609.34867), [QUOTA](https://arxiv.org/abs/2604.17320) and a targeted check of [QAPruner](https://arxiv.org/abs/2604.02816) | A table separating post-training calibration, quantization-aware scoring and offline layer allocation from matched weight-only QAT. Broad joint compression is already covered. |
| Dec 29 | [Rescuing Your Pruning](https://arxiv.org/abs/2610.33688) and [DUET-VLM](https://arxiv.org/abs/2602.18846) | Explain how each controls extra training, where it prunes and what its speed metric includes. Identify the closest recovery baseline. |
| Jan 3 | Revisit GRACE and work through the [local workbook](../learning/README.md) training, quantization and export sections. Trace static FastV and one LLMC reference implementation. | Hand-work a two-token decode, a shifted-label example and a quantized LoRA merge. Explain where each can silently alter the result. |
| Jan 24 | [LearnPrunerV2](https://arxiv.org/abs/2610.36986), FastV and SparseVLM schedules. Inspect one alternative sparse-attention approach for at most one day. | Explain the cost of an extra decision, the simplest competitive baseline and why the agreed extension deserves compute. |
| Feb 7 and Mar 1 | Repeat the closest-work search, including citations and new preprints. | Update a one-page novelty matrix with code availability, model, precision, training cost, quality, timing boundary and untested assumption. Narrow the claim if overlap appears. |

## What to show on March 7

1. **Five-minute demo.** Use an approved short input, a long input and a failure case. Compare full W8, sequential and joint models on the same prompt. Reveal retained visual positions by layer and show quality, latency components and memory. Include adaptive routing only if validated. Use clearly labeled prerecorded evidence if the GPU is unavailable.
2. **Research package.** Deliver a full paper draft, the FYP methods and results chapters, a one-page summary, three figures, a results table with uncertainty, a failure appendix and a reproducibility index. Link each number to a reviewed report. Keep restricted materials private.
3. **Submission decision.** Ask the supervisor for a critical review of novelty, authorship, venue fit and release permissions. If the evidence holds, target a main-track submission in efficient multimodal learning or ML systems. Recheck official deadlines and anonymity rules before any public release. If a reviewer could explain the result with a simple control, run that control first.

The older project calendar places the report around March 16. Treat that as provisional. Reserve **March 8–15** for FYP integration and review, then **March 17–April 15** for 40–60 additional hours of author revisions and one reviewer-driven check if the academic calendar allows. Aim for a submission-ready manuscript by April 15, subject to the actual graduation date, venue and supervisor approval.
