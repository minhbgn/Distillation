# EXP-025V3 · Matched Qwen3-VL video comparison

**26 December 2026 · Local implementation.** [EXP-025 evidence and design](../../plans/exp025v3_20261226.md) · [V0–V2 setup](../../reproduction/LLMC/experiments/exp025v/MANUAL.md) · [Decision protocol](../../plans/exp025_comparison_20261225.md)

Run from the **Distillation root**. Use one foreground command per reviewed GPU phase. The first phase ends with a bundle for local analysis. The second phase depends on that analysis, separate data approval and a fresh budget. Neither phase starts training. The commands below are for the operator after approval and synchronization. Preserve the original checkouts, environments and evidence.

| Phase | What runs | When to stop |
|---|---|---|
| A–C | Environment, signed operator checks, real inputs, matched RTN, ten natural requests and two fixed probes per arm, two orders | Stop on arithmetic or input drift. If the complete shared CUTLASS group misses optimized W8A16 in either order, return the screen. Otherwise return the four-arm comparison. |
| D–E | Calibrate once, compare two SmoothQuant exports and score eligible deployments if approved | Skip quality when no deployment qualifies. Stop after the pilot unless full scoring was approved and confirmed in the terminal. |

## 1. Prepare a common runtime

Use an isolated copy of the validated EXP-025 GRACE environment on the asset machine. Retain the original gate reports, data, released SFT and W8A16 model paths in the [GRACE packet](../../reproduction/GRACE/evaluation/docs/README_exp025_native_ptq.md). V0 must have a complete, verified group and both sibling worker bundles. V1 and V2 are independent. The V0 Torch 2.6 / CUDA 12.4 wheel is unsuitable as a presumed match for Torch 2.5.1+cu121. V3 loads only the reviewed vLLM extension with Torch and uses the same HF graph for every arm.

A possible **unverified** operator source is [vLLM 0.6.6](https://docs.vllm.ai/en/v0.6.6/getting_started/installation.html), whose [requirements](https://github.com/vllm-project/vllm/blob/v0.6.6/requirements-cuda.txt) specify Torch 2.5.1. Its binary, operator schemas, SM80 coverage, numerical behavior and compatibility still require validation. Record the provider, release or source commit, build flags and wheel/extension hashes in the private setup ledger. Review any acquisition or build separately. If no compatible extension is available, stop and review that dependency before proceeding. Do not relax the GRACE gate or install V0 into GRACE.

For an already approved local vLLM wheel, the following optional extraction writes only its main extension to a fresh private directory. Check the wheel and binary identities against the approved source before loading any native code.

```bash
cd /raid/bgnminh/Distillation
umask 077
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
export V3=integration.exp025v.v3
export PY=/absolute/path/to/isolated-grace/bin/python
export V0=/absolute/path/to/LLMC/reports/exp025v/group_v0_TIMESTAMP
command -v cuobjdump && command -v cu++filt
git submodule status
git ls-tree HEAD reproduction/GRACE reproduction/LLMC
"$PY" -B -m unittest integration.exp025v.test_v3
```

```bash
# Optional. Set WHEEL to the reviewed private wheel path.
sha256sum "${WHEEL:?approved local wheel}"
export V3_PRIVATE="$(mktemp -d /raid/bgnminh/v3-private-XXXXXXXX)"
export EXT="$V3_PRIVATE/vllm_C.so"
"$PY" -B - <<'PY'
import os, shutil, zipfile
with zipfile.ZipFile(os.environ['WHEEL']) as z:
    name, = [n for n in z.namelist() if n.startswith('vllm/_C.') and n.endswith('.so')]
    with z.open(name) as src, open(os.environ['EXT'],'xb') as dst:
        shutil.copyfileobj(src,dst)
PY
sha256sum "$EXT"
```

If the extension already exists, set `EXT` directly. Set `EXT_SHA` to its reviewed SHA-256. The import check hides GPUs. It loads the shared library, so use only trusted binaries. It also checks the pinned packages, Qwen and cache imports, and both CUDA registrations. A successful inspection gives no kernel performance evidence.

```bash
"$PY" -B -m "$V3" inspect "${EXT:?reviewed operator library}" --sha256 "${EXT_SHA:?reviewed digest}"
```

## 2. First run · V3-A through V3-C

Set `GPU_INDEX` to the approved idle physical A100-SXM4-40GB. Six CPU cores and over 52 GiB available host/cgroup memory are required. The supervisor retains the 48 GiB worker host cap, 36 GiB or 90% allocation cap, whole-device headroom check, ownership locks and timeout. The proposed 90-minute maximum includes setup and validation. Eight measured arm windows extrapolate to about 46 minutes including the original overhead. Review the actual budget before use.

```bash
FIRST=(abc --v0 "$V0" --binary "$EXT" --minutes 90)
"$PY" -B -m "$V3" plan "${FIRST[@]}"
```

Check the V0 source and extension receipts, A8 pack beginning `15e0bd68`, B+C2+D, seed 42, four arms and disabled scoring. Compare the printed binary digest with `EXT_SHA`. Copy the reviewed plan digest into `ABC_DIGEST`. Launch once after approval.

```bash
"$PY" -B -u -m "$V3" run "${FIRST[@]}" --gpu "${GPU_INDEX:?}" --digest "${ABC_DIGEST:?}"
```

The implementation preserves EXP-025's four Triton tiles, ±127 ties-away encoding and 112 conversions for 196 products per invocation. It measures pre-encoded and shared groups with five warmups and seven samples of 20 calls. A separate native conversion timing is diagnostic. The first-layer group estimate multiplies by 28. Real signed launches must map to the disassembled extension. The short gate uses the independent FP64 projection reference and per-layer hashes. The long gate checks independent conversion. Two brief chunk profiles stay outside measured windows. Short-probe endpoint counts measure extreme codes, including legitimate maxima. They do not establish clipping loss.

Fresh released BF16, optimized trained W8A16, RTN/Triton and RTN/CUTLASS run forward then backward. Preserve all ten EXP-025 cases and the two fixed-32 probes. Full retention, batch one, 2 fps, adaptive 576 cap, BF16 SDPA/vision/KV/head, 512-position chunks, 256 positions reserved. Reset lookahead between suites. The natural wall includes preparation through drain. The manifest gives per-suite prefill, waits, vision, TTFT, fixed decode, peak allocation and reservation, and direct backend ratios.

**Stop and review the returned bundle.** For each order require matching lengths, ≥1.02× throughput over both controls and ≥1 GiB saved allocation versus BF16 on 172. Compare saved allocation with 1.271484375 GiB. Require matching traces for identical exports. A negative result is useful. Review whether native conversion still merits the calibrated comparison. Avoid a kernel tuning sweep. Do not continue automatically.

## 3. Second run · V3-D and optional V3-E

Set `ABC` to the verified first bundle. Use the same V0 group, sources and extension. Set `EXP025V_EXPORT_PY` to the reviewed LLMC export Python from the [LLMC setup](../../reproduction/LLMC/experiments/exp025v/MANUAL.md). The subprocess receives CPU tensors only, with GPUs hidden. Allow private disk for 28 BF16 source blocks, INT8 deltas and raw results. Preserve these artifacts on the asset machine.

Set `CAL` to an approved private JSON file. It contains `source` as the SHA-256 of the sampling record, `seed` equal to 42, `confirmation` as a nonempty list of held-out media SHA-256 values and `rows` in approved order. Supply 64 images followed by 64 videos, each with exactly `kind` (image or video), absolute local `path`, file SHA-256 `media` and nonempty plain `prompt` without an answer. Use unique media. The loader checks actual media bytes against all 850 development questions and the declared holdout list before calibration. An omitted holdout cannot be independently detected. The approval must cover reading the development media for exclusions even if scoring is off.

The collection uses one unpadded BF16 forward per item. It reduces the 56 decoder RMSNorm outputs to channel maxima. The custom B8 path uses the GRACE FP32 fold. The adapted toolkit path invokes LightCompress's SmoothQuant scale search, norm fold, integer quantizer and vLLM packer on CPU using the same maxima and explicit Qwen consumer groups. BF16 factors, rounding and signed −128 are preserved. The latter deployment uses vLLM dynamic INT8 conversion with checked sharing. This is a Qwen adaptation, with no LLaVA text calibration or vLLM serving engine.

```bash
"$PY" -B -m "$V3" verify "${ABC:?first bundle}"
sha256sum "$ABC/manifest.json" "${CAL:?private ledger}" "${EXP025V_EXPORT_PY:?export interpreter}"
```

Set `REVIEW` to a new private JSON file. Fill the three hashes in the order above. Default to calibration and timing only.

```json
{
  "abc": "SHA256 of the reviewed first manifest",
  "calibration": "SHA256 of the calibration JSON",
  "export_python": "SHA256 of the export interpreter",
  "quality": "off",
  "pooled_pp": null,
  "priority_pp": {}
}
```

For separately approved quality work set `quality` to `pilot` or `development`, supply the agreed numeric `pooled_pp` and a nonempty `priority_pp` object mapping the approved suites to loss limits in percentage points. Suite names are `tempcompass`, `videomme`, `videommmu_perception`, `videommmu_comprehension` and `videommmu_adaptation`. No loss limits are assumed. Freeze the population, scorer, cutoff handling and priority suites before scoring.

Set `DE_MINUTES` after reviewing first-run costs. Include calibration, export, ten timing windows, quality and review time. Specify the approved ceiling for the whole command.

```bash
SECOND=(de --v0 "$V0" --binary "$EXT" --abc "$ABC" --review "${REVIEW:?}" \
        --calibration "$CAL" --export-python "$EXP025V_EXPORT_PY" --minutes "${DE_MINUTES:?}")
"$PY" -B -m "$V3" plan "${SECOND[@]}"
```

Check the selected RTN deployment, five timing arms and scoring status. Set `DE_DIGEST` to the reviewed digest. For `pilot` or `development` only, add `--allow-scoring` to this single launch.

```bash
"$PY" -B -u -m "$V3" run "${SECOND[@]}" --gpu "${GPU_INDEX:?}" --digest "${DE_DIGEST:?}" --allow-calibration
```

D times fresh controls, matched B8/Triton, matched B8/CUTLASS and adapted LightCompress/CUTLASS in reversed orders. E selects one qualified implementation per export by best worst-order throughput versus BF16, including eligible RTN from the first bundle. It generates fresh BF16 and candidate predictions on one case per suite. A cutoff stops expansion. For `development`, inspect the printed projection and remaining budget, then enter `DEVELOPMENT` to evaluate all 850 questions afresh or `STOP` to return the pilot. The projection uses one case per suite and can be inaccurate. Time and ownership monitoring continue at the prompt.

Report pooled, macro and suite accuracy, paired gains/losses, output lengths and cutoffs. Paired intervals use 10,000 seed-42 media-cluster draws shared across suites. The manifest discloses missing draws and timing overlap. Unresolved cutoffs, missing pairs or uncertainty preclude a training decision. Compare the best eligible PTQ quality and confirm any material deficit on disjoint data before proposing EXP-026.

## 4. Verify and hand off either phase

Ctrl+C stops the foreground run. Preserve partial attempts. There is no automatic retry or overwrite. Private inputs, activations, calibration statistics, model blocks, predictions, logs and caches stay under private storage or ignored `integration/exp025v/outputs/`. Each launch writes a fresh `integration/exp025v/reports/v3_PHASE_TIMESTAMP/` bundle. A failed attempt can have only a partial bundle. An abrupt kill may leave only the private directory.

```bash
"$PY" -B -m "$V3" verify "${BUNDLE:?printed bundle path}"
```

Review the exact bundle for confidentiality, redistribution and size before any approved parent sync. Return its entire directory. Replay with the same command locally using a CPU Python with NumPy. The verifier checks recorded identities, stage hashes, paired work, timing decisions and any paired analysis. It cannot rehash absent private assets, independently rescore missing predictions or certify a CUDA launch locally. A partial receipt carries no decision.

