# EXP-025 and EXP-025V · Which arithmetic should EXP-026 learn?

**25 December 2026 · Comparison protocol for review.** The [GRACE implementation](../reproduction/GRACE/evaluation/docs/README_exp025_native_ptq.md) and [LightCompress reproduction design](../reproduction/LLMC/experiments/exp025v/README.md) serve different purposes. EXP-025V is required even if the custom Triton screen fails. The speed and accuracy comparison is pending manual hardware evidence and separate scoring approval. No training decision has been made.

## Keep three evidence sets

| Evidence | What it answers | Transfer limit |
|---|---|---|
| V1, LLMC+ Figure 3 on LLaVA-NeXT-7B | Can we reproduce the 2,487 → 1,243 token prefill ladder with vLLM INT8 and q8? | Its 1.62× incremental prefill ratio follows pruning on an RTX 4090. It cannot predict full-video throughput. |
| V2, LLMC+ Table 10 on LLaVA-1.5 | How much does SQ W8A8 or GPTQ W4A16 cost on the five image suites with and without FastV? | Image retention relative to that model's original scores does not measure Qwen video accuracy. |
| V3, matched Qwen3-VL-2B SFT | Which backend, quantizer and export should we deploy or train? | Use this comparison for the Qwen decision. Keep 5% retention, vision quantization, joint training and distillation separate. |

## V3 · Isolate the backend first

After EXP-025 and the LightCompress feasibility check, develop a parent-owned adapter under `integration/exp025v/` subject to review. Reuse the exact model and approved control manifests from GRACE. Execute in the separate vLLM environment. Verify the original checkpoint, processor, rendered input hashes and positions, held-out exclusions, merged visual tokens, DeepStack, SDPA, 512-position chunking, BF16 vision and KV, 256-token reserve, seed 42, batch one and B+C2+D. Keep full retention. If a different engine requires a different pipeline or changes geometry, report a system comparison separately and withhold a kernel attribution.

1. **Operator ablation.** Feed identical signed W8 and A8 codes, scales and biases to both kernels on the same A100. Cover all four projection shapes, 512, all ten tails and one-row decode. Reject fallback. Check signed MMA, alignment, accumulator and epilogue against the same oracle. Report standalone dot/rescale and separately timed complete grouping including conversion. Verify 196 products and 112 conversions per decoder invocation when sharing is enabled. Any arithmetic change is a separate format.
2. **Matched export.** Recreate the A8 export from released SFT inside the isolated environment, verify packed digest, and run with vLLM CUTLASS using the identical activation rule. Repeat for the approved B8 export. Verify per-layer outputs, logits, cache history and generated traces. Re-run Triton in the same environment if supported. Otherwise report dependency differences alongside fresh controls in each environment. Replay the two PTQ variants using identical selected tiles for any calibration-only timing attribution. Independent tuning is a best-implementation comparison.
3. **Native LightCompress method.** Separately apply its actual SmoothQuant implementation to the same approved Qwen calibration split and use native vLLM activation conversion. Verify all 196 target layers, the 56 input norm folds and untargeted paths. Pin the rounding, saturation, floor and transform differences. If Qwen3-VL support is absent, a minimal reviewed adapter is required. Never silently switch to Qwen2.5-VL. Separate quality changes from the effects of merely swapping a GEMM.
4. **Runtime pilot.** Use the original ten cases with fresh released BF16 and optimized W8A16 controls. Include short TempCompass and both long-context suites. Warm each arm independently. Reverse the entire order including the PTQ candidates. For each order report projection costs, summed prefill ratios by suite, fixed-32 tokens/s, complete throughput ratios to both controls, preparation and waits, TTFT, vision, prefill, decode, peak allocated/reserved on 172 and the difference in saving from 1.271484375 GiB. Inspect lengths and verify matched work if they differ. Keep loading, export, calibration and profiling outside the windows. Show the additional host and GPU costs. Re-estimate the manual budget after the first feasibility stage. No GPU time is allocated by this document.

## Quality after separate review

Approve loss budgets, priority suites, score aggregation, scorer versions, cutoff handling and a bounded cost pilot before any scoring. Provisional discussion values are 1 pp pooled and 3 pp per priority suite. These are not acceptance thresholds until agreed. Maintain the answer-import hold. Re-evaluate released BF16 and eligible PTQ deployments on the same 850 development questions, with identical media identities and prompts. Treat timing probes as timing only. If the same IDs occur in development, score fresh predictions, disclose overlap and reserve disjoint confirmation media. Never use calibration samples as development or confirmation examples.

Report pooled accuracy, macro and per-suite accuracy, paired transitions, output lengths, saturation and cutoffs. Define loss as BF16 minus candidate in percentage points. Generate paired 95% intervals by resampling video identities with replacement, taking every question on the drawn videos together and preserving pairing across arms. Use 10,000 seeded draws (seed 42). Preserve shared media across tasks. Disclose small cluster counts and missing suite draws. Confirm selected effects on held-out data before training. Reject missing pairs and withhold decisions on unresolved cutoffs, intervals crossing the agreed boundary, or unexplained backend disagreement.

| Candidate | Speed in both orders | Allocation on 172 | Quality vs BF16 | Decision |
|---|---|---|---|---|
| A8 RTN / Triton | Pending | Pending | Pending | Pending |
| B8 SmoothQuant / Triton | Pending | Pending | Pending | Pending |
| Same exports / CUTLASS | Pending | Pending | Pending | Pending |
| LightCompress SmoothQuant / vLLM | Pending | Pending | Pending | Pending |
| Native W4A4 | Unsupported by this path | Unmeasured | Unmeasured | Separate feasibility review |

## Decision for the supervisor

Require ≥1.02× complete throughput against both controls and ≥1 GiB lower peak allocated memory than BF16 on 172 in each order. Treat comparable kernels with matching outputs as one numerical format. Prefer the faster validated implementation when replicated, or the simpler implementation when speed is unresolved. Among runtime-qualified formats at each precision choose the strongest confirmed PTQ quality. If LightCompress dominates, carry its exact transform, ranges and inference contract into the QAT proposal. A loss unique to custom RTN cannot justify training when calibrated PTQ removes it.

If the upper loss bounds fit the agreed budgets, keep PTQ. If a lower bound exceeds an agreed budget and the result replicates, propose teacher-free, deployment-matched QAT from released BF16 SFT. Match effective merged weights, activation rounding and clipping in training. Compare exported QAT with best same-format PTQ and ordinary matched CE adaptation followed by PTQ. Report accuracy recovered, increment over ordinary adaptation, training GPU-hours and repeated latency and memory. If all backends miss runtime, address engineering or explicitly review a different scientific objective. If only V1/V2 is feasible, use its measured degradation as evidence for a LLaVA-specific proposal with a matching runtime on the same model. A change of training backbone requires review. GPTQ W4A16 cannot establish a native W4A4 case.

**Defense questions.** Which comparison isolates kernel speed? What makes token counts comparable? Why can the two Table 10 score units not be pooled directly? Which paired interval would justify training? How does ordinary adaptation plus PTQ isolate the QAT contribution?
