# After A1 · Decision guide and code walkthrough

15 December 2026 · Proposal for discussion before reviewing the joint 002 results

**Which visual information can we afford to discard, and can training recover the loss at a useful inference cost?** Use this question to choose the next experiment. A2 asks whether later queries need access to different evidence. B1 asks whether the student can adapt to a fixed pruning rule.

The [notebook roadmap](token_reduction_research_notebook_updated.md#entry-004--development-roadmap-from-sequential-compression-to-layer-wise-adaptive-compression) puts the supervisor review first. The [current plan](todo_plan.md) records the joint 002 gate pass. The [implementation](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md) defines the four methods. Use packed W8A16 and the matched Static 004 controls for this decision. The complete joint 002 audit was still pending at the time of writing.

## While the queue runs

For a four-hour block, spend two hours tracing one request, one hour preparing the supervisor report, 40 minutes drafting A2 and B1 feasibility questions, and 20 minutes reading something outside the project. If only one hour remains, do the walkthrough and write down the comparisons before looking at scores.

Keep the running checkout and frozen inputs unchanged. Record unclear names, duplicate definitions and untested assumptions in a cleanup list. Defer refactoring until after the evidence is collected. An exit notification also covers interruptions. Confirm complete cells and use the [joint handoff procedure](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/joint_run_20261213.md#handoff) before interpreting results.

### Trace one MMStar request

Use the first row of the [returned smoke](../reproduction/GRACE/reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq/qat_w8/mmstar). Each arm has a `telemetry-000.jsonl`. The prompt has 192 visual and 75 text tokens. The model has 28 decoder layers and generates two tokens. Before opening the answers below, predict the late-layer sequence length, selection calls and total decoder work for each arm.

1. Start in [launch](../reproduction/GRACE/evaluation/runners/run_postquant_images.py#L83), then [worker](../reproduction/GRACE/evaluation/workers/postquant_images.py#L42) and [worker_body](../reproduction/GRACE/evaluation/runners/run_token_reduction_matrix.py#L104). Where are the method, GPU, model and original question index bound? Which component replaces model generation?
2. Follow [prepare_features](../reproduction/GRACE/evaluation/protocols/token_reduction_runtime.py#L83). Draw the embedding, visual mask, three position axes and pending DeepStack levels. What must move together when a token is removed?
3. Compare [static FastV](../reproduction/GRACE/evaluation/protocols/fastv_runtime.py#L136) and [dynamic FastV](../reproduction/GRACE/evaluation/protocols/dynamic_fastv_runtime.py#L43). Explain how a token can re-enter. Read the [forced re-entry test](../reproduction/GRACE/evaluation/tests/test_dynamic_fastv.py#L44) to check your explanation.
4. Follow [DART and SparseVLM selection](../reproduction/GRACE/evaluation/protocols/feature_selectors.py#L68) into [compaction and caching](../reproduction/GRACE/evaluation/protocols/feature_reduction_runtime.py#L109). Why does a recycled token need both a position and a list of source tokens?
5. Contrast [video prefill](../reproduction/GRACE/evaluation/protocols/video_reducers.py#L153). Why must all chunks reach a selection layer before deciding which tokens survive? Trace a score back through the [exporter](../reproduction/GRACE/evaluation/audits/export_postquant_images.py). Identify which claims require server-only evidence.

<details>
<summary>Check your predictions against the first returned row</summary>

| Arm | Visual counts through the decoder | Selection calls | Decoder token-layers |
|---|---|---:|---:|
| Full W8 | 192 | 0 | 7,504 |
| Static FastV | 192 → 96 | 1 | 5,008 |
| Dynamic FastV | 192 → 96 on each decision | 2 | 9,988 |
| DART | 192 → 100 | 1 | 5,112 |
| Fixed SparseVLM | 192 → 96 | 1 | 5,008 |
| Adaptive SparseVLM | 192 → 112 → 71 → 49 | 3 | 4,236 |

Static prefill costs `2 × 267 + 26 × 171 = 4,980` token-layers. Prefill predicts the first token. Processing it to predict the second adds 28 with a cache. Dynamic replay adds the entire second prefix, another 5,008. Fifteen visual tokens re-entered. DART kept four image pivots plus eight quotas of twelve. Adaptive SparseVLM used 2, 4, 9 and 13 layers at its successive counts. These counts exclude vision and selector costs. They cannot predict measured latency by themselves.

</details>

## Before seeing the scores

Write down the primary workload, acceptable task loss, minimum useful time or memory saving, and what would count as inconclusive. These are research choices for discussion. Keep reported scores visible even for settings that miss a proposed threshold.

- **Audit first.** Check 48 completions, 113,200 scored requests, model and sample identity, packed calls, actual retention, cache lengths, cutoffs and parsing. Separate image suites from the five frozen video samples. Report observed video scores and weighted estimates separately. For uncertainty, respect repeated clips and MMBench circular groups. Mark missing paired evidence explicitly.
- **Compare within each workload.** Plot score change from full W8 against measured latency. Label realized token-layers and peak allocated memory. Show actual output lengths, selector time and prefill. Fixed-32 profiles cover three questions per cell. Historical controls, device changes and host contention can confound small differences. Use within-suite length bins and show the image summary with and without SEED-Bench.
- **Separate mechanisms.** Static FastV versus fixed SparseVLM is the closest ranking comparison at equal budgets. DART includes additional pivots. Adaptive SparseVLM changes schedule, budget and recycling together. Compare against matched work before attributing a gain to recycling. Dynamic replay changes both selection and computation. Verify first-decision agreement and inspect changed scored answers, not just token re-entry.
- **Protect the final claim.** A single W8 run cannot establish a quantization interaction. One nominal budget cannot establish a trade-off curve. If these results guide a new rule, label that discovery exploratory and confirm on disjoint data.

## Decision tree for the supervisor review

Apply the tree separately to images and video. Prefer a method that is at least as good on quality, latency and memory, and better on one. If none dominates, keep the trade-offs visible.

| Observation | Smallest informative next step | Decision |
|---|---|---|
| Missing evidence, mismatched controls, or conclusions sensitive to truncation | Resolve the affected cells or show sensitivity bounds | Hold claims for those cells. |
| Useful savings and acceptable quality | Confirm the simplest candidate on held-out examples. Check whether a simpler matched control explains the gain. | Keep the A1 result. B1 needs a residual failure worth fixing or an explicit robustness question. |
| Useful savings but material quality loss | Try one less aggressive budget, for example 75% retention, **or** one later layer on development data. Keep the other factor fixed. | If the loss persists at a useful operating point, prioritize B1 after the A2 feasibility review. |
| Benefits appear mainly for long inputs | Compare within suites, then test bypassing short inputs against fixed pruning and full W8 on held-out data. | Consider a length-dependent policy. Fit image and video decisions separately. |
| Dynamic selection rescues later scored decisions but replay is expensive | Hold the prefill and full cache fixed. Compare fixed versus query-dependent reads at equal active-key budgets. | Raise A2 priority only if the recovery survives this control and the execution path is feasible. |
| No useful runtime or memory benefit | Locate the dominant cost in vision, selection, prefill or decoding. If quality also falls, try at most one justified correction. | Stop the setting if savings remain implausible. Training cannot remove replay overhead by itself. |

The notebook's suggested five-point loss and recovery of half the loss are provisional screens for investigating dynamic selection. Require enough genuinely multi-step cases and check uncertainty. In [Static 004](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/static_004_review_20261213.md), most image answers ended after two tokens. If the first token decides the score and the second is EOS, reranking has little opportunity to help. A null result there leaves the multi-step hypothesis open.

## Two short design briefs

**A2 · Can later queries retrieve useful visual evidence affordably?** Time-box the initial feasibility review to one working day after supervisor feedback. Check one candidate layer, causal masking, GQA, original positions, stored versus active KV, backward support and an available A100 kernel. A dense mask can test semantics. Require measured sparse execution for any acceleration claim. If evidence for retrieval is weak or the needed kernel or training path is unavailable within budget, document the blocker and move on.

**B1 · Does exposure to pruning during CE-only QAT improve packed inference?** Start with one fixed, prompt-only, single-stage rule. Keep FastV as the fallback. Let A1 decide whether fixed SparseVLM or DART merits replacing it. Verify the availability of a common trainable checkpoint. The [training forward](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/qat_modules.py#L213) computes a quantized base plus a LoRA residual. The [export](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/train_qwen_grace.py#L761) merges before quantization. Check this difference before interpreting a training gain. A packed export alone does not establish resumable trainer state.

| Training from the same start | Full-token evaluation | Same pruned evaluation |
|---|---|---|
| No further training | E0 | E1 |
| Additional dense CE-QAT | E4 | E2 |
| Additional pruning-aware CE-QAT | E5 | E3 |

Primary comparison **E3 − E2** isolates the benefit of pruning exposure under matched additional training. **E5 − E4** checks the full-token cost. Match data order, steps, seed, trainable parameters, optimizer and export. Report GPU-hours separately. Test 100% retention parity, answer-independent selection, shifted labels, finite gradients through gathered states, actual parameter updates and packed evaluation. If the original trainable state is unavailable, design two matched arms from a verified common start and reconsider which historical controls remain comparable.

Bring the supervisor a one-page result summary, the strongest counterexample to your interpretation, and one proposed next experiment with a stopping condition. Defer B2, learned controllers and broad literature expansion until that discussion.
