# EXP-025V · Why did pre-encoded INT8 gain only 2.5–2.9%?

**28 December 2026 · Supervisor question 1**

## What the returned run establishes

For one 512-row group, [the seven Qwen projections](projection_analysis.py) do 51,539,607,552 useful matrix operations, counting a multiply and an add separately. At [dense A100 Tensor Core peaks](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) the arithmetic would take **165.19 µs BF16** at 312 TFLOPS and **82.60 µs INT8** at 624 TOPS. Equal fractions of peak would also give 2×. At the observed BF16 rate this would mean **219.11 µs** for INT8.

The [V3 screen](reports/v3_abc_20261227T161140_111392Z/stage-001.json) instead gives these per-call times. Each range spans seven samples, each averaging 20 calls. Both INT8 orders share the same earlier BF16 measurement.

| Path | Median µs | Range µs | Effective tera-ops/s | Fraction of own peak | Throughput vs BF16 |
|---|---:|---:|---:|---:|---:|
| BF16 | 438.221 | 438.118–443.699 | 117.61 | 37.70% | 1.000× |
| Encoded 1 | 427.523 | 425.421–495.782 | 120.55 | 19.32% | 1.025× |
| Encoded 2 | 425.768 | 423.037–429.026 | 121.05 | 19.40% | 1.029× |
| Including conversion 1 | 652.040 | 642.928–657.979 | 79.04 | 12.67% | 0.672× |
| Including conversion 2 | 651.858 | 642.072–653.541 | 79.07 | 12.67% | 0.672× |

**The gap to explain is 206.66–208.41 µs per group.** For the first order, 2 × 19.32% / 37.70% ≈ 1.025×. This is an accounting identity. Effective rates divide useful work by the entire event interval. They do not measure Tensor Core activity. The first encoded range overlaps BF16 and its first sample took 495.8 µs. Keep it in the distribution.

All four shapes bound to the same signed SM80 CUTLASS symbol. [The scaled call](../../reproduction/LLMC/experiments/exp025v/cutlass_probe.py) still checks arguments, allocates output, dispatches, applies FP32 scales and writes BF16. Only **10.70–12.45 µs** separates the encoded and BF16 medians. Including four shared conversions reverses the lead. Conversion is absent from the encoded interval and cannot explain that interval's shortfall. The [complete video result](reports/v3_abc_20261227T161140_111392Z/summary.md) remains 0.991× BF16, with other work including vision and attention. No change to the deployment decision.

Reproduce the table from the parent root with CPU Python.

```bash
python3 -B -m integration.exp025v.projection historical
```

## One bounded diagnostic

The [worker](projection_worker.py) reuses the released 2B BF16 SFT model, verified RTN pack, V3 environment and extension, seed 42 and the TempCompass 0 witness. The original B+C2+D full-retention, batch-one, two-step probe captures four first-layer activations. Only these 512-row projections enter timing. Both formats remain resident. This deliberately differs from the separate model loads in V3.

Measure K, Q, gate and down individually for the four K×N shapes, then the actual Q/K/V/O/gate/up/down group. Do not sum the isolated measurements to reconstruct the group. Before timing, check bias-free layouts, exact activation codes and scales, signed launches and finite BF16 writes. BF16 uses functional linear as the reference for module and direct calls. INT8 uses the independent FP64 integer-product reference. Equality across precisions is unnecessary.

- **bf16, encoded, inclusive** use the original guarded linear, scaled CUTLASS and scaled CUTLASS with matched Triton conversion. The group shares Q/K/V and gate/up conversion. Each isolated inclusive call pays its own conversion.
- **bf16_direct, int8_direct** use direct matrix operators with fresh output buffers. **bf16_out, int8_out** use the same calls with preallocated buffers. Checked direct paths omit some wrapper work. Normal minus direct includes wrapper and API differences. Direct minus preallocated measures sensitivity to output reuse, including allocator and cache effects.
- Reverse the entire seven-path order with a fresh BF16 measurement in each. Use five warmups and seven CUDA-event averages of 20 calls per cell. Report per-call ranges separately from illustrative group ×28 estimates. One additional synchronized group per path supplies the untimed trace. Raw event samples and numeric kernel, copy and launch intervals accompany the report. Missing host correlations show as n/a.

**Read the result in this order**

1. Compare encoded with BF16 by shape and group in each order. Flag order reversals and differences within observed spread as unresolved. Check whether the direct and preallocated ratios recover the missing advantage.
2. Compare the summed scaled kernel durations with the BF16 kernel sum. If the kernel advantage largely disappears in normal calls, inspect gaps before launches, copies and the paired wrapper/output changes. A host delay can overlap previous device work. Never add host and GPU intervals together or subtract a profiled time from an event median.
3. If the kernels themselves barely improve, identify which shapes contribute most using the seven individual trace entries. A single trace is descriptive. Without counters the data cannot separate bandwidth, tiling, occupancy or epilogue costs. Preserve the result and stop. Any width test belongs to the separate V4 decision.

## Recover the 28 December trace failure on CPU

The attempt at `ff80d1b` reached trace parsing after saving the CUDA timings and exporting the private trace. The old parser assumed a single complete event per label. The revised parser selects the CPU `user_annotation` range that encloses the launches and synchronization. It rejects ambiguous or missing CPU regions and reports unexpected kernel counts.

After approved synchronization, use the existing V3 Python from the parent root on the asset machine. Keep the original folder unchanged. No extension path, GPU or new experiment is needed.

```bash
ATTEMPT=integration/exp025v/outputs/projection_20261228T041440_285009Z
CUDA_VISIBLE_DEVICES='' "${PY:?Set PY to the V3 Python}" -B -m integration.exp025v.projection recover "$ATTEMPT"
```

This reads the original plan (digest `f616310233d7504fe8607acf7b24427369307e031cedaf0905c173838a297b5b`), device and exit records, timing samples and private trace. It prints partial timing tables first, then trace statistics if validation succeeds. Hashes identify files at recovery time. The failed worker never saved final allocation, source or completion checks. Keep the failure recorded even when the tables are readable. Share only the reviewed numeric output and any parser error. Do not transfer the raw trace, edit the old plan or rerun the GPU job to collect these numbers.

## Operator handoff after review

No GPU, asset access, synchronization or package change is authorized here. After separate approval for synchronization, use the [normal handoff](MANUAL.md#1a-check-the-synchronized-checkout-and-isolated-interpreter) with no dependent jobs. Check clean branches, reviewed parent and exact pins. Use the same isolated Python and trusted extension as A–C. Review access for the original GRACE preflight including video fixtures, both model inventories and gates. Only the released BF16 model is loaded for projection measurement. No calibration, scoring, benchmark repeat or training.

From the asset-machine parent root in Bash, after review of the private inputs, inspect without GPU dispatch.

```bash
umask 077
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
read -rp 'V3 isolated Python path > ' PY
read -rp 'V3 extension path > ' EXT
Q1=integration.exp025v.projection
EXT_SHA=1c9251c3ee0f38078e2362e5cbd43a8e26f719373af8e380739ae32872601b39
git status --short --branch
git submodule status
command -v cuobjdump && command -v cu++filt
CUDA_VISIBLE_DEVICES='' "$PY" -B -m unittest integration.exp025v.test_projection integration.exp025v.test_v3 &&
CUDA_VISIBLE_DEVICES='' "$PY" -B -m integration.exp025v.v3 inspect "$EXT" --sha256 "$EXT_SHA" &&
CUDA_VISIBLE_DEVICES='' "$PY" -B -m "$Q1" plan --binary "$EXT"
```

Stop on any failure, skip or identity drift. For a fresh run review the printed plan including 512 rows, both orders, A–C binary and pack, GRACE `86aa7a2`, LLMC `61c9cca` and digest `3c0ac7d2d346a2fd525f8cf70a4869862ab88536c0dce12d1de05bc0d63b4fb9`. One separately approved foreground attempt only, **10 minutes maximum supervised time** including worker setup, one idle A100-SXM4-40GB, six CPUs, >52 GiB available host memory, 48 GiB worker host cap and min(36 GiB, 90% VRAM) allocation cap. The V3 supervisor retains ownership locks and device monitoring.

```bash
read -rp 'Approved idle A100 index > ' GPU_INDEX
read -rp 'Reviewed diagnostic digest > ' DIGEST
"$PY" -B -u -m "$Q1" run --binary "${EXT:?}" --gpu "${GPU_INDEX:?}" --digest "${DIGEST:?}"
```

Stop on timeout, mismatched outputs, source drift, missing signed dispatch, trace count mismatch or resource pressure. Preserve private attempts in `integration/exp025v/outputs/`, including any partial timings. Do not retry automatically. The trace expects one kernel per projection and one per conversion on a single stream. Unexpected launches require private inspection before attributing times.

Only successful attempts produce `integration/exp025v/reports/projection_TIMESTAMP/`. Review its three files for scope, confidentiality and redistribution before any approved handoff. Leave the private trace, tensors, caches and logs on the asset machine. After approved return, verify from the parent root on CPU and record the outcome in the journal.

```bash
read -rp 'Returned projection report directory > ' REPORT
python3 -B -m integration.exp025v.projection verify "${REPORT:?}"
```

Replay checks the pinned V3 evidence, source identities, payload hashes, checks, samples and recomputed summary. It cannot independently verify private inputs, raw profiler events or CUDA execution.
