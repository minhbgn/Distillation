# EXP-025V Q1 · Where the INT8 speedup went

**28 December 2026 · Partial recovery from a failed worker.** The original 2.5–2.9% advantage did not repeat with fresh controls. In the recovered run the seven scaled INT8 kernels together took 20.2% less device time in one trace. The normal pre-encoded path took 18.6–21.6% more elapsed time in the two event measurements. Calling the operators directly restored an INT8 advantage in both orders. This supports a shape-dependent kernel benefit that the implementation can lose before activation conversion even starts.

## Seven projections at 512 rows

Use BF16 time divided by INT8 time for the **same calling convention** in each order. The original printout's “vs BF16” column always used normal BF16, including for direct and preallocated rows. Values below are medians in µs per group, forward / reverse. Each sample averages 20 calls, with seven samples after five warmups.

| Comparison | BF16 µs | INT8 µs | Matched throughput ratio |
|---|---:|---:|---:|
| Normal, activations already encoded | 311.699 / 306.427 | 369.678 / 372.594 | 0.843× / 0.822× |
| Direct, fresh outputs | 305.518 / 308.530 | 273.043 / 271.627 | 1.119× / 1.136× |
| Direct, preallocated outputs | 307.962 / 312.077 | 251.262 / 240.626 | 1.226× / 1.297× |
| Normal, four shared conversions included | 311.699 / 306.427 | 587.709 / 590.000 | 0.530× / 0.519× |

The normal BF16 and encoded ranges were disjoint in each order (306.157–318.578 vs 367.291–375.954 µs, then 304.584–319.214 vs 366.997–374.494 µs). The ranges also separate for the direct and preallocated pairs. These are repeated samples on one input, without independent runs or confidence intervals.

- **Calling path.** Direct calls saved 96.64 / 100.97 µs on INT8. BF16 changed by +6.18 / −2.10 µs (normal minus direct). The [normal wrapper](../../reproduction/LLMC/experiments/exp025v/cutlass_probe.py) checks operands and allocates with `empty`. The [direct comparison](projection_worker.py) uses `empty_like` and calls the same scaled operator. This measures sensitivity to the calling path, including checks, Python and allocation API differences. It cannot price individual checks.
- **Output reuse.** Preallocating saved another 21.78 / 31.00 µs on direct INT8. Direct BF16 instead took 2.44 / 3.55 µs longer with reuse. The change includes buffer reuse and possible cache effects. Both direct paths already beat their BF16 controls before reuse.
- **Conversion.** Including the four shared encodes increased INT8 group time by 218.03 / 217.41 µs. That difference includes changed scheduling and intervening work. The pre-encoded comparison excludes conversion.

## Why even the kernels fall short of 2×

For 51.54 billion useful matrix operations the [dense A100 peaks](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) of 312 TFLOPS BF16 and 624 TOPS INT8 imply 165.19 and 82.60 µs at peak. To halve measured BF16 kernel time, INT8 would need to reach the same fraction of its own peak. In the single untimed trace, those effective fractions were 53.3% and 33.4%. INT8 took 247.62 µs versus a half-time target of 155.09 µs. These figures include scaling and BF16 output in the INT8 kernels. They do not measure hardware occupancy.

| Shape K×N | Projections | BF16 kernels µs | Encoded kernels µs | Kernel ratio | Isolated normal ratio, forward / reverse |
|---|---|---:|---:|---:|---:|
| 2048×1024 | K, V | 40.32 | 49.31 | 0.818× | 0.729× / 0.739× |
| 2048×2048 | Q, O | 68.35 | 50.37 | 1.357× | 1.212× / 0.628× |
| 2048×6144 | gate, up | 125.44 | 90.82 | 1.381× | 1.156× / 1.201× |
| 6144×2048 | down | 76.06 | 57.12 | 1.332× | 1.308× / 1.365× |
| Reported sum | seven | 310.18 | 247.62 | 1.253× | — |

The trace columns sum the actual projections in the group. Rounding the individual BF16 values changes the sum by 0.01 µs. The isolated tests time one representative each. Narrow K/V lost 8.99 µs together and remained slower with matched preallocation (0.803× / 0.804×). Even the faster shapes reached only 1.33–1.38× in the trace. The isolated 2048×2048 BF16 median shifted from 69.237 to 34.829 µs while encoded stayed near 56 µs. Treat that normal-path comparison as unresolved.

**Launch evidence.** Within the trace, the encoded kernels saved 62.56 µs but gaps between kernels grew from 132.00 to 293.03 µs. The portion of those gaps before the next host launch grew from 86.90 to 231.75 µs. That portion is already included in the gaps. Encoded had no copies or sets and BF16 had one lasting 1.15 µs. Profiling can perturb scheduling. Keep these observations separate from the event medians. No counters establish bandwidth saturation, tile occupancy or the cost of scaling alone.

## What this explains about V3

The [original screen](reports/v3_abc_20261227T161140_111392Z/stage-001.json) reused one 438.221 µs BF16 control against 427.523 / 425.768 µs encoded, giving 1.025× / 1.029×. Compared with those values, fresh BF16 took 29–30% less time and encoded INT8 took 12–14% less time. Q1 kept both formats resident and changed the timing sequence. The cause of the baseline shift is unresolved. Q1 demonstrates how launch overhead can erase a modest kernel gain. It cannot reconstruct the precise split in V3. The [verified complete video result](reports/v3_abc_20261227T161140_111392Z/summary.md) remains 0.991× BF16. Stop this diagnostic here. No rerun or tuning is needed for the qualitative supervisor explanation.

**Evidence boundary.** Operator-supplied rounded output for `projection_20261228T041440_285009Z`, original plan `f616310233d7504fe8607acf7b24427369307e031cedaf0905c173838a297b5b`, implementation `ff80d1b`, GRACE `86aa7a2`, LLMC `61c9cca`. [Protocol and recovery](PROJECTION.md) use the V3 released 2B BF16 SFT, RTN pack, TempCompass 0, seed 42 and one A100. The operator log reached signed launch and output checks before the original parser failed after timing. The operator recovered the tables by selecting CPU annotations. Local checks covered all 70 printed medians, ranges, effective rates and the trace arithmetic. The private raw samples, trace, final supervision checks, memory and elapsed time were unavailable for independent verification. No completed Q1 bundle or additional GPU run is claimed.
