# EXP-029B+C review · 1 January 2027

**Keep r10 as the uniform pruning reference. Test whether short inputs need pruning at all.** Going from full context to r10 cut measured model time by about two thirds for every deployment. At r5, the decoder saved little additional time after paying for selection, while accuracy fell for all three. W8 saved memory but gave no demonstrated throughput advantage over BF16 at the same retention.

[Six-pass results](../reports/exp029bc_full_r10_850_01/summary.md) · [Earlier scored r5](../../exp029/reports/exp029_r5_scored_850_01/summary.md) · [Offline calculations](paired.py) · [Protocol](../README.md)

## What changed on the same 850 questions?

Each entry covers one pass on Qwen3-VL-2B. Model and wall seconds are sums across the two workers' natural inference windows or requests. Rates describe one worker's throughput on this mix. Peak is maximum allocated GPU memory. Caps remain in every accuracy denominator.

| Deployment | Correct | Accuracy | Model s | Wall s | Requests/h | Peak GiB | Caps |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 full | 475 | 55.88% | 14,367 | 18,986 | 161.2 | 20.953 | 0 |
| BF16 r10 | 448 | 52.71% | 4,770 | 11,478 | 266.6 | 7.681 | 2 |
| BF16 r5, paired with W8A8 | 418 | 49.18% | ≈4,830 | 11,771 | 260.0 | 8.159 | 2 |
| BF16 r5, paired with QAT | 418 | 49.18% | ≈4,825 | 11,722 | 261.0 | 8.159 | 2 |
| QAT W8A16 full | 466 | 54.82% | 14,887 | 19,445 | 157.4 | 19.682 | 2 |
| QAT W8A16 r10 | 451 | 53.06% | 4,813 | 11,627 | 263.2 | 6.410 | 5 |
| QAT W8A16 r5 | 417 | 49.06% | ≈4,827 | 11,723 | 261.0 | 6.888 | 5 |
| LightCompress W8A8 full | 466 | 54.82% | 14,508 | 19,100 | 160.2 | 19.643 | 0 |
| LightCompress W8A8 r10 | 436 | 51.29% | 4,844 | 11,619 | 263.4 | 6.371 | 1 |
| LightCompress W8A8 r5 | 418 | 49.18% | ≈4,896 | 11,709 | 261.3 | 6.849 | 1 |

**Full → r10 follows the expected pattern.** For BF16, prefill fell from 11,427 to 1,849 s, including selection. Vision stayed near 2,900 s. Less model work could overlap media preparation, so visible wait grew from 4,617 to 6,690 s even though total preparation changed little. Wait and vision now consume 83.3% of wall time. The observed full/r10 model ratios were 3.01× BF16, 3.09× QAT and 3.00× W8A8. The full passes came first. Natural output lengths changed on 3, 8 and 2 questions respectively against each model's own full pass. Under the protocol, **matched aggregate end-to-end speedups remain withheld**. Both fixed-32 probes taken together favored r10 over full BF16 on both GPUs. These probes do not qualify the natural result.

**W8 adds capacity.** At r10, QAT and W8A8 saved 1.271 and 1.310 GiB relative to BF16. Both took more model seconds and wall seconds. With 840–846 of 850 answers taking only two IDs in each pass, little time is available to recover through faster generation. At r10 the two W8 paths spent 58–59 s more in prefill than BF16. Conversion or unpacking and small projection sizes are plausible contributors, but these data do not isolate kernel overhead. Whether saving another 1.3 GiB matters depends on an actual deployment constraint.

## Why did r10 finish before r5?

The intuitive expectation holds for **decoder work outside selection**. The overall ranking is dominated by other costs. Positive numbers below mean r5 took longer. Selection is split out of prefill exactly once. Wall includes staging, window drain and other small costs omitted from the phase columns.

| r5 minus r10, seconds | Visible wait | Vision | Selection | Rest of prefill | Decode | Wall |
|---|---:|---:|---:|---:|---:|---:|
| BF16 paired with W8A8 | +230.1 | +58.4 | +33.0 | −28.6 | +0.7 | +293.7 |
| BF16 paired with QAT | +186.2 | +45.3 | +35.6 | −22.9 | +0.2 | +244.7 |
| QAT W8A16 | +78.9 | +31.5 | +31.1 | −41.4 | −3.6 | +95.9 |
| LightCompress W8A8 | +35.7 | +60.1 | +28.9 | −36.5 | +2.8 | +90.5 |

1. **The final token count overstates the available savings.** SparseVLM applies the setting after blocks 2, 6 and 15, with rank adjustment and merging. QAT r10 retains 12.80%, 1.72% and 0.315% of original visual positions. QAT r5 retains 7.95%, 0.73% and 0.159%. Counting positions across all 28 blocks gives 9.67% versus 8.59% of dense visual work. The first two blocks alone account for 7.14%. Text, vision, chunk boundaries and per-call overhead remain. This count is a workload proxy, not a FLOP estimate.
2. **More aggressive pruning increases some selection work.** The [selector](../../../reproduction/GRACE/evaluation/protocols/video_reducers.py#L85) recycles about 30% of dropped positions and computes pairwise distances in tiles. At the first QAT stage the recycled pool grows from 7.12M to 7.51M positions summed across questions. Summing squared pool sizes per question and stage, a proxy for distance work, gives 200.4B at r10 and 221.0B at r5 (+10.3%). This plausibly explains some of the 31 s extra selector cost. Selection includes other operations too. QAT r5 saved just **10.4 s in total prefill** across 850 questions.
3. **The most likely reason for the wall-time reversal is cross-session variation in input delivery and vision.** These occur before pruning. Together they account for 110.3 s of QAT's 95.9 s difference, more than the net gap. On one 425-question half QAT r5 was about 10 s quicker and on the other about 106 s slower. Both BF16 controls had exactly the same output lengths as BF16 r10, yet showed the largest reversals. At r5 workers processed the same half concurrently, while B+C used different halves. QAT also swapped physical GPUs across sessions. Host load, overlap, storage and device variation are plausible. The receipts cannot identify which one dominated. The r5 model clock is a sum of phases and B+C uses a continuous timer. Do not claim a causal speed advantage for either setting from this small cross-session difference.

**Peak memory also reversed.** On the common maximum-allocation case, Video-MMMU comprehension 224, QAT's final KV fell as expected from 1.564 to 1.418 GiB. Yet peak allocation rose by about 0.478 GiB for every deployment. The [r5 adapter](../../exp029/adapter.py#L160) copies the list of DeepStack feature references while the caller retains the original. The [B+C runtime](../../../reproduction/GRACE/evaluation/protocols/video_trial_runtime.py#L193) clears consumed entries in the shared list. Different feature lifetimes and temporary clustering buffers are plausible explanations. There is no allocation trace at the peak to separate them. Avoid extrapolating peak memory from the final cache.

### Does removing preparation change the ranking?

The [EXP-019 model metric](../../../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md) includes vision. For a sensitivity check, sum vision and embeddings, staging, prefill including selection, and autoregressive decode for **both** sessions. These are comparable phase totals with different adapters. The original continuous r10 measurements remain in the main table. Wall minus visible wait still includes host-side checks, text conversion and drain. The decoder column isolates prefill plus generation.

| Deployment | Wall minus wait, s | Model phase sum, s | Decoder, s |
|---|---:|---:|---:|
| BF16 r10 | 4,788.1 | 4,766.7 | 1,892.7 |
| BF16 r5 paired with W8A8 | 4,851.7 | 4,830.3 | 1,897.8 |
| BF16 r5 paired with QAT | 4,846.6 | 4,824.9 | 1,905.6 |
| QAT r10 | 4,831.4 | 4,810.0 | 1,995.0 |
| QAT r5 | 4,848.5 | 4,827.3 | 1,981.0 |
| W8A8 r10 | 4,863.2 | 4,841.1 | 1,962.4 |
| W8A8 r5 | 4,918.0 | 4,896.3 | 1,957.7 |

Removing wait leaves r5 behind on model time by 0.36% for QAT, 1.14% for W8A8 and 1.22–1.33% for BF16. The QAT and W8A8 decoders alone were slightly faster at r5. The continuous r10 timer exceeds its phase sum by just 2.9–3.0 s per pass. That calculation measures the accounting difference within r10. It cannot estimate the cost of running different code at r5. There is no evidence that reading the clocks caused the slowdown.

**Rerun decision.** The original r5 study held its adapter fixed across precisions. B+C held its runtime fixed across full and r10. The cross-session comparison cannot isolate retention as the cause of a small timing or peak-memory difference. Preserve both bundles. Rerunning r5 alone would leave session effects unresolved. If a precise comparison becomes important, first test QAT r5 and r10 together in both orders on the same short and long cases, including comprehension 224. Use one versioned runtime with explicit retention (the [current reduced path](../../../reproduction/GRACE/evaluation/protocols/video_trial_runtime.py#L246) hardcodes 0.1), identical feature lifetimes, device, inputs, scheduling and clocks. Verify selection counts, cache, logits and predictions against the corresponding original arms, then score all natural answers. Expand only if the pilot could change the deployment decision.

## Where does accuracy clearly degrade?

Lost and gained are changes in correctness relative to the reference, with 850 paired questions. These are exploratory 95% intervals for the change in percentage points. The two-point tolerance is a [proposal](../../../plans/exp031_quantization_threshold.md), not a settled success criterion.

| Candidate vs reference | Lost / gained | Change, pp | 95% interval, pp |
|---|---:|---:|---:|
| BF16 r10 vs full BF16 | 77 / 50 | −3.18 | −5.93 to −0.46 |
| QAT r10 vs full QAT | 76 / 61 | −1.76 | −4.63 to +1.06 |
| W8A8 r10 vs full W8A8 | 88 / 58 | −3.53 | −6.50 to −0.59 |
| BF16 r5 vs full BF16 | 109 / 52 | −6.71 | −9.93 to −3.55 |
| QAT r5 vs full QAT | 106 / 57 | −5.76 | −9.01 to −2.57 |
| W8A8 r5 vs full W8A8 | 111 / 63 | −5.65 | −8.84 to −2.47 |
| BF16 r5 vs r10 | 60 / 30 | −3.53 | −5.82 to −1.27 |
| QAT r5 vs r10 | 57 / 23 | −4.00 | −6.14 to −1.94 |
| W8A8 r5 vs r10 | 53 / 35 | −2.12 | −4.31 to +0.03 |

**At r10**, the BF16 and W8A8 intervals exclude zero. All three overlap −2 pp. QAT's point estimate is within two points of its own full control. Against the primary full BF16 reference it is down 24 answers (−2.82 pp, interval −5.91 to +0.21). None of the uniform r10 deployments reaches the proposed 458/850 floor relative to full BF16. **At r5**, every interval relative to its own full control lies below −2 pp. This is the first tested setting here with a clear breach across all three. The precise transition remains unknown. The r5 comparisons span sessions with matched sample, assets, score policy and worker input checks.

**Does QAT protect against pruning?** Its loss at r10 is 1.41 pp smaller than BF16's, but the paired difference in losses spans −1.04 to +3.85 pp. QAT r10 beats BF16 r10 by three answers with 48 losses and 51 gains (−2.02 to +2.71 pp). W8A8's pruning effect relative to BF16 is −0.35 pp (−2.31 to +1.69). There is no clear W8-specific penalty or protection. QAT changes the weights and execution path. Neither model was trained with this pruning active. A drop in all three at r5 is consistent with discarded visual evidence. Extra context can also distract the model, but small opposing changes on 50-question suites could easily be sampling variation.

## What to test next

| Suite | Questions | BF16 full → r10 | QAT full → r10 | W8A8 full → r10 | BF16 wall s saved |
|---|---:|---:|---:|---:|---:|
| TempCompass | 600 | 364 → 337 | 363 → 343 | 356 → 331 | 44 |
| VideoMME | 100 | 61 → 54 | 61 → 56 | 59 → 55 | 2,452 |
| Video-MMMU combined | 150 | 50 → 57 | 42 → 52 | 51 → 50 | 5,013 |

**A simple length rule is the most informative next control.** TempCompass accounts for 70.6% of accuracy weight and just 0.58% of BF16 wall seconds saved. Across the other 250 questions BF16 exchanged 17 losses for 17 gains. VideoMME's seven losses net of gains were offset by seven net gains on Video-MMMU. Those gains need confirmation.

As a **post-hoc calculation**, take full predictions on TempCompass and r10 everywhere else. The largest TempCompass input has 10,080 visual slots and the smallest other input has 13,200. A 12,000-slot cutoff therefore gives the same split here. No new inference was run.

| Deployment | Always r10 | Short full, long r10 | Extra summed window time vs always r10 |
|---|---:|---:|---:|
| BF16 | 448 | 475/850 (55.88%) | 43.5 s |
| QAT W8A16 | 451 | 471/850 (55.41%) | 67.6 s |
| W8A8 | 436 | 461/850 (54.24%) | 70.3 s |

These combine existing suite windows and exclude routing overhead. They are neither live timings nor independent validation. The cutoff perfectly separates suites here, so this sample cannot separate length from task difficulty. At 4,096 / 8,192 / 16,384 slots the corresponding BF16 counts are 468 / 475 / 475 and QAT counts are 463 / 470 / 471. This sensitivity check cannot select an optimal threshold.

1. **For supervisor review**, agree on the reference, the acceptable loss and any actual memory limit. Use BF16 full for overall quality and BF16 r10 for uniform pruned speed. Keep QAT r10 as the sequential training reference. Do not spend another full run resolving a sub-1% QAT timing reversal unless it changes a deployment decision.
2. **If the priority is preserving accuracy at lower cost**, propose one frozen visual-length rule against full and always-r10 on untouched videos, initially BF16. Include lengths on both sides within suites where feasible. Separate by video identity, use the same timer and device per question, balance order and score every natural generation. Report per-suite changes, paired intervals, caps, peak memory and wall time including the decision. Price a pilot before requesting compute. A 12,000-slot cutoff is a development hypothesis only.
3. **If the priority is testing W4**, keep [EXP-031A+B](../../../plans/exp031_quantization_threshold.md) conditional on the proposed two-hour pilot and an agreed speed or capacity criterion. Neither trained W8 nor W8A8 substitutes for same-source PTQ W8A16. Stop before scaling if W4 offers neither benefit. For the FYP's training question, require a useful deployment with residual quality loss after simple routing and sequential QAT. Compare matched dense versus pruning-exposed CE-QAT at both full and pruned inference. A gain from training needs to beat the simple control. EXP-030 addresses preparation time separately.

## Evidence and replay

The [combined receipt](../reports/exp029bc_full_r10_850_01/result.json) records Distillation `26e1478`, GRACE `86aa7a2`, LLMC `61c9cca`. The return at `04e8c29` adds only the three bundle files. All six rounds exited successfully in 16.880 supervised hours per GPU on two A100-SXM4-40GB GPUs. Python 3.11.18, Torch 2.5.1+cu121, Transformers 5.9.0, Triton 3.1.0, lmms-eval `88b23e2`. Released BF16 SFT, frozen optimized group-128 CE-QAT W8A16 and retained Q2-D SmoothQuant W8A8. B+C2+D, batch one, seed 42, 2 fps, adaptive 576 cap, 512-position chunks, greedy EOS or 256 IDs. Model, pack, sample, package and scorer identities agree with the [scored r5 receipt](../../exp029/reports/exp029_r5_scored_850_01/result.json).

Both local CPU verifiers passed. Combined coverage was 5,100 natural answers, 30 scored cells and 24 excluded fixed probes. The worker checked processor digests against r5 after normalizing pruning metadata. Local replay checks the exported receipts, internal input consistency, schedule, cache and dispatch arithmetic, score reconciliation and summary. It cannot independently regenerate answers, inspect private assets or rescore predictions. All capped outputs scored incorrect. Fresh full BF16, full QAT and QAT r10 match historical correctness flags on all 850 questions each after identity and geometry checks. This does not imply identical answer text or comparable historical timing.

Following the [prior method](../../exp029/review_20261230.md#4--at-what-retention-does-accuracy-clearly-degrade), resample 571 sorted video identities jointly across all arms and suites, with replacement, for 50,000 draws using NumPy default_rng seed 42. Preserve each suite's original question weight. Use percentile intervals without multiplicity correction. They quantify sampling sensitivity on this development mix only. They exclude timing drift, protocol differences and training-seed variation.

Run from the parent with the project CPU interpreter. The script assumes both original verifiers passed and reads numeric evidence only.

```bash
python -B -m integration.exp029b.run verify integration/exp029b/reports/exp029bc_full_r10_850_01
python -B -m integration.exp029.scored.run verify integration/exp029/reports/exp029_r5_scored_850_01
OPENBLAS_NUM_THREADS=1 python -B integration/exp029b/review/paired.py
```
