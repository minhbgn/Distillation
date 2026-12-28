# EXP-025V3 · Matched Qwen3-VL video comparison

**27 December 2026 · Local launch review.** [Returned V0 evidence](review_v0_20261227.md) · [EXP-025 evidence and design](../../plans/exp025v3_20261226.md) · [V0–V2 setup](../../reproduction/LLMC/experiments/exp025v/MANUAL.md) · [Decision protocol](../../plans/exp025_comparison_20261225.md)

Run from the **Distillation root**. Use one foreground command per reviewed GPU phase. The first phase ends with a bundle for local analysis. The second phase depends on that analysis, separate data approval and a fresh budget. Neither phase starts training. The commands below are for the operator after approval and synchronization. Preserve the original checkouts, environments and evidence.

| Phase | What runs | When to stop |
|---|---|---|
| A–C | Environment, signed operator checks, real inputs, matched RTN, ten natural requests and two fixed probes per arm, two orders | Stop on arithmetic or input drift. If the complete shared CUTLASS group misses optimized W8A16 in either order, return the screen. Otherwise return the four-arm comparison. |
| D–E | Calibrate once, compare two SmoothQuant exports and score eligible deployments if approved | Skip quality when no deployment qualifies. Stop after the pilot unless full scoring was approved and confirmed in the terminal. |

## 1. Prepare a common runtime

Use an isolated copy of the validated EXP-025 GRACE environment on the asset machine. Retain the original gate reports, data, released SFT and W8A16 model paths in the [GRACE packet](../../reproduction/GRACE/evaluation/docs/README_exp025_native_ptq.md). Use the complete, verified V0 report directory with its nested `workers/` directory. Older groups use sibling worker bundles. V1 and V2 are independent. The V0 Torch 2.6 / CUDA 12.4 wheel is unsuitable as a presumed match for Torch 2.5.1+cu121. V3 loads only the reviewed vLLM extension with Torch and uses the same HF graph for every arm.

The [vLLM 0.6.6 installation guide](https://docs.vllm.ai/en/v0.6.6/getting_started/installation.html) describes CUDA 12.1 binaries. Its [requirements](https://github.com/vllm-project/vllm/blob/v0.6.6/requirements-cuda.txt) pin Torch 2.5.1. The [operator registrations](https://github.com/vllm-project/vllm/blob/v0.6.6/csrc/torch_bindings.cpp) take six arguments for scaled MM and four for dynamic INT8 conversion. The [SM80 implementation](https://github.com/vllm-project/vllm/blob/v0.6.6/csrc/quantization/cutlass_w8a8/scaled_mm_c2x.cu) includes BF16 output. These source checks leave the actual wheel, loader, hardware dispatch and numerical behavior unverified. Record the provider, release or source commit, build flags if known and wheel/extension hashes in the private setup ledger. Review acquisition or build separately. Stop on incompatibility and preserve the GRACE gate.

### 1a. Check the synchronized checkout and isolated interpreter

Use one Bash shell. Stop on any error. After reviewed commits and the approved parent push, run the normal `bash scripts/sync_pull.sh` preview and approved `--apply` from the asset-machine root while no job depends on the checkout. Expect GRACE `86aa7a2` and LLMC `61c9cca` for this review, both at the parent pins. Confirm the reviewed parent commit. The 27 December change is required for the live GRACE publication hashes and the six-argument operator. Discard any older plan digest.

```bash
cd /raid/bgnminh/Distillation
umask 077
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
export V3=integration.exp025v.v3
export V0="$PWD/reproduction/LLMC/reports/exp025v/group_v0_20261227T145119_751817Z"
git status --short --branch
command -v cuobjdump && command -v cu++filt
git submodule status
git ls-tree HEAD reproduction/GRACE reproduction/LLMC
sha256sum "$V0/complete.json"
```

Use the exact Python 3.11.18 build and packages from the successful A8 run. If an isolated GRACE copy already exists, skip cloning. Otherwise, only after environment approval, use this optional offline clone for an existing Conda installation. Keep the new prefix outside Git and verify private disk availability first.

```bash
read -rp 'Original EXP-025 Conda prefix > ' GRACE_ENV
CLONE_ROOT=$(mktemp -d /raid/bgnminh/v3-env-XXXXXXXX) &&
  conda create --offline --prefix "$CLONE_ROOT/grace" --clone "${GRACE_ENV:?}" &&
  echo "$CLONE_ROOT/grace/bin/python"
```

```bash
read -rp 'Absolute path to isolated GRACE bin/python > ' PY
export PY
CUDA_VISIBLE_DEVICES='' "$PY" -B -m unittest integration.exp025v.test_v3
```

Expect 21 CPU tests and V0 completion SHA-256 `adb732df8f49154a2a8a9814ce38a6da842cee657c92a04e44d5b29c3d7825ff`. Keep EXP-025 model path overrides and offline assets available for the worker. V1/V2 assets and the separate LLMC export environment are unnecessary for A–C.

### 1b. Prepare the extension

If you already have a trusted, reviewed extension, skip to 1c. Otherwise use the [PyPI vLLM 0.6.6 x86-64 wheel](https://pypi.org/project/vllm/0.6.6/#files) after approval. For a previously acquired copy, export `WHEEL` as its absolute path and skip the download block. The optional download uses the approved configured index, checks the published SHA-256 and installs nothing.

```bash
WHEEL_DIR=$(mktemp -d /raid/bgnminh/v3-wheel-XXXXXXXX) &&
  printf '%s\n' 'vllm==0.6.6 --hash=sha256:67391737826703bb50f8a3e610b8518e063ee8062026be2b030b7812f5d0765d' > "$WHEEL_DIR/wheel.txt" &&
  "$PY" -B -m pip download --no-cache-dir --no-deps --only-binary=:all: --require-hashes \
    -r "$WHEEL_DIR/wheel.txt" -d "$WHEEL_DIR" &&
  export WHEEL="$WHEEL_DIR/vllm-0.6.6-cp38-abi3-manylinux1_x86_64.whl"
```

This extraction verifies the archive again and writes only the main extension to fresh private storage. Set `EXT_SHA` from the hash you review after extraction. Keep the wheel and extension on the asset machine.

```bash
export WHEEL="${WHEEL:?approved wheel path}"
export V3_PRIVATE="$(mktemp -d /raid/bgnminh/v3-private-XXXXXXXX)"
export EXT="${V3_PRIVATE:?}/vllm_C.so"
"$PY" -B - <<'PY'
import hashlib, os, shutil, zipfile
with open(os.environ['WHEEL'],'rb') as wheel:
    if hashlib.file_digest(wheel,'sha256').hexdigest() != '67391737826703bb50f8a3e610b8518e063ee8062026be2b030b7812f5d0765d':
        raise SystemExit('Unexpected wheel hash')
    wheel.seek(0)
    with zipfile.ZipFile(wheel) as z:
        name, = [n for n in z.namelist() if n.startswith('vllm/_C.') and n.endswith('.so')]
        with z.open(name) as src, open(os.environ['EXT'],'xb') as dst:
            shutil.copyfileobj(src,dst)
print(os.environ['EXT'])
PY
sha256sum "$WHEEL" "$EXT"
```

### 1c. Verify the binary without GPU execution

For a pre-existing extension, set `EXT` to its absolute path. The import check loads native code. Use only a trusted binary. Expect the two operator signatures and `No dispatch.` It checks the pinned Python and packages, worker imports and both CUDA registrations. A successful inspection gives no kernel performance evidence.

```bash
read -rp 'Reviewed extension SHA-256 > ' EXT_SHA
CUDA_VISIBLE_DEVICES='' "$PY" -B -m "$V3" inspect "${EXT:?reviewed operator library}" --sha256 "${EXT_SHA:?reviewed digest}"
```

### Troubleshooting the EXP-025 runtime check

If `inspect` raises `Restore the EXP-025 runtime`, it stopped before loading the extension. Use the same shell and keep its environment settings. Set `GRACE_ENV` to the original environment's absolute prefix if available. The first check below covers the clone and the second covers the original. The comparison reads the archived A8 manifest, hides GPUs and loads no vLLM extension.

```bash
for py in "${PY:?Set PY to the cloned Python}" "${GRACE_ENV:+$GRACE_ENV/bin/python}"; do
  [ -x "$py" ] || { echo "Original GRACE interpreter unavailable: $py"; continue; }
  CUDA_VISIBLE_DEVICES='' "$py" -B - <<'PY'
import json, sys
from importlib import metadata
from integration.exp025v.v3_contract import BUNDLE

print("Checking", sys.executable, flush=True)
d = json.loads((BUNDLE / "manifest.json").read_text())["device"]
env = d["environment"]
want = dict(d["packages"], python=env["python"], cuda=env["cuda"], triton=env["triton"])
got = {"python": sys.version}
for name in d["packages"]:
    try:
        got[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        got[name] = "missing"
try:
    import torch, triton
    got.update(cuda=torch.version.cuda, triton=triton.__version__)
except Exception as exc:
    print("Import error:", exc)
for name, expected in want.items():
    if got.get(name) != expected:
        print(f"{name}: expected {expected!r}, found {got.get(name)!r}")
if got == want:
    print("All runtime fields match")
PY
done
```

Review the mismatches before changing packages. A difference confined to the clone points to its setup. If both environments differ, check which interpreter and package paths the original A8 run used. Preserve the original environment and receipts. Repeat section 1c after resolving the mismatch.

### Hub mismatch reported on 28 December

Both the original and clone reported `huggingface-hub==1.5.0`. A8 and the earlier GRACE smoke protocol require `1.33.0`. The [Transformers 5.9.0 dependency table](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/dependency_versions_table.py) accepts both. The previous import error is unresolved. Preserve the original and check for other constraints in the clone before repairing it. The commands below are specific to the reported clone. Run from the parent root. Stop on any failure.

```bash
export PY=/raid/bgnminh/v3-env-u9xDHRr1/grace/bin/python
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
CUDA_VISIBLE_DEVICES='' "$PY" -B - <<'PY'
import sys
from pathlib import Path
from importlib import metadata as md
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

prefix = Path(sys.prefix).resolve()
print("Checking", prefix)
if prefix != Path("/raid/bgnminh/v3-env-u9xDHRr1/grace"):
    raise SystemExit("STOP: wrong environment")
hub = md.distribution("huggingface-hub")
print("Current Hub", hub.version, hub.locate_file(""))
if not Path(hub.locate_file("")).resolve().is_relative_to(prefix):
    raise SystemExit("STOP: Hub is outside the clone")
for dist in md.distributions():
    for raw in dist.requires or ():
        if "huggingface" not in raw.lower():
            continue
        req = Requirement(raw)
        if canonicalize_name(req.name) != "huggingface-hub" or (req.marker and not req.marker.evaluate()):
            continue
        print(dist.name, dist.version, req)
        if req.url or "1.33.0" not in req.specifier:
            raise SystemExit("STOP: review the requirement above")
print("Hub requirements passed")
PY
```

After `Hub requirements passed`, use the approved index to download the [published wheel](https://pypi.org/project/huggingface-hub/1.33.0/#files) and verify its SHA-256. The offline preview tests whether the clone already satisfies the wheel's own dependencies.

```bash
HUB_DIR=$(mktemp -d /raid/bgnminh/v3-hub-XXXXXXXX) &&
  HUB_WHEEL="$HUB_DIR/huggingface_hub-1.33.0-py3-none-any.whl" &&
  "$PY" -B -m pip download --only-binary=:all: --no-deps -d "$HUB_DIR" 'huggingface-hub==1.33.0' &&
  echo "04e434b06e100eddbce9a6e817d72693a7884b10a79bd67ab48080d5c07eb899  $HUB_WHEEL" | sha256sum -c - &&
  "$PY" -B -m pip install --dry-run --no-index "$HUB_WHEEL"
```

Only for a reviewed single-package repair in this clone, after checksum success and a preview listing only Hub 1.33.0, run the following in the same shell. Preserve any errors for review. Keep the original environment, gates and historical records unchanged.

```bash
"$PY" -B -m pip install --no-index "${HUB_WHEEL:?}" &&
  "$PY" -B -m pip check
```

Repeat the runtime comparison above for the clone and then section 1c. The original may still differ. If the import fails again, capture the first full traceback before any further changes.

## 2. First run · V3-A through V3-C

Set `GPU_INDEX` to the approved idle physical A100-SXM4-40GB. Six CPU cores and over 52 GiB available host/cgroup memory are required. The supervisor retains the 48 GiB worker host cap, 36 GiB or 90% allocation cap, whole-device headroom check, ownership locks and timeout. The proposed 90-minute maximum includes setup and validation. Eight measured arm windows extrapolate to about 46 minutes including the original overhead. Review the actual budget before use.

```bash
FIRST=(abc --v0 "${V0:?}" --binary "${EXT:?}" --minutes 90)
CUDA_VISIBLE_DEVICES='' "$PY" -B -m "$V3" plan "${FIRST[@]}"
```

Check the V0 receipt above, A8 pack beginning `15e0bd68`, B+C2+D, seed 42, four arms, no calibration and disabled scoring. Compare the printed binary digest with `EXT_SHA`. Review the last `Plan digest` line separately. Either changed binary or source requires fresh inspection and planning. Launch once after approval.

```bash
read -rp 'Approved idle physical A100 index > ' GPU_INDEX
read -rp 'Reviewed ABC plan digest > ' ABC_DIGEST
"$PY" -B -u -m "$V3" run "${FIRST[@]}" --gpu "${GPU_INDEX:?}" --digest "${ABC_DIGEST:?}"
```

The implementation preserves EXP-025's four Triton tiles, ±127 ties-away encoding and 112 conversions for 196 products per invocation. It measures pre-encoded and shared groups with five warmups and seven samples of 20 calls. A separate native conversion timing is diagnostic. The first-layer group estimate multiplies by 28. Real signed launches must map to the disassembled extension. The short gate uses the independent FP64 projection reference and per-layer hashes. The long gate checks independent conversion. Two brief chunk profiles stay outside measured windows. Short-probe endpoint counts measure extreme codes, including legitimate maxima. They do not establish clipping loss.

Fresh released BF16, optimized trained W8A16, RTN/Triton and RTN/CUTLASS run forward then backward. Preserve all ten EXP-025 cases and the two fixed-32 probes. Full retention, batch one, 2 fps, adaptive 576 cap, BF16 SDPA/vision/KV/head, 512-position chunks, 256 positions reserved. Reset lookahead between suites. The natural wall includes preparation through drain. The manifest gives per-suite prefill, waits, vision, TTFT, fixed decode, peak allocation and reservation, and direct backend ratios.

**Stop and review the returned bundle.** For each order require matching lengths, ≥1.02× throughput over both controls and ≥1 GiB saved allocation versus BF16 on 172. Compare saved allocation with 1.271484375 GiB. Require matching traces for identical exports. A negative result is useful. Review whether native conversion still merits the calibrated comparison. Avoid a kernel tuning sweep. Do not continue automatically.

## 3. Second run · V3-D and optional V3-E

**28 December Q2 update.** Follow the [NExT-QA handoff](NEXTQA.md) for the approved 64+64 calibration, two time limits and conditional scoring. The generic commands below use one shared timer.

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

Ctrl+C stops the foreground run. Preserve partial attempts. There is no automatic retry or overwrite. Private inputs, activations, calibration statistics, model blocks, predictions, logs and caches stay under private storage or ignored `integration/exp025v/outputs/`. Each phase publishes one `integration/exp025v/reports/v3_PHASE_TIMESTAMP/` bundle only after successful replay and verification in ignored storage. Keep outputs and reports on the same filesystem for atomic publication. Valid negative decisions and a reviewed pilot stop are final results for their scope. Failures, interruptions and validation errors stay private. A hard kill can leave only partial private files.

```bash
read -rp 'Printed Bundle directory > ' BUNDLE
"$PY" -B -m "$V3" verify "${BUNDLE:?printed bundle path}"
```

Review the exact bundle for confidentiality, redistribution and size before any approved parent sync. Return its entire directory. Replay with the same command locally using a CPU Python with NumPy. The verifier checks recorded identities, stage hashes, paired work, timing decisions and any paired analysis. It cannot rehash absent private assets, independently rescore missing predictions or certify a CUDA launch locally. A partial receipt carries no decision.

