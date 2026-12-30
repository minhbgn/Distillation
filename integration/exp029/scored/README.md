# EXP-029 v2 · Matched r5 speed and accuracy

**30 December 2026 · Local implementation for operator review.** Run the scored module below for the rerun. The [original launcher](../README.md) remains available for historical verification and does not save predictions.

## Experiment

Keep the [original design](../../../plans/exp029_matched_r5.md) and change answer capture and scoring. This is a new run with a new name and digest. Use the same 2B released BF16 SFT (A), LightCompress Q2 SmoothQuant W8A8 (B) and optimized packed CE-QAT W8A16 (C). All use adaptive SparseVLM at nominal 0.05 per selection after blocks 2, 6 and 15. Retain B+C2+D, 2 fps, 576 cap, 512-position prefill, batch one, seed 42, greedy EOS or 256 IDs.

| Device | Forward control | Forward candidate | Reverse candidate | Reverse control |
|---|---|---|---|---|
| GPU 2 | A | B | C | A |
| GPU 4 | A | C | B | A |

Each candidate answers all 850 EXP-019 development questions once. The two halves contain different questions. Pair B with its own 850 same-device A answers and C with the other 850 A answers. Keep **both** BF16 measurements. Score 3,400 natural predictions across 20 suite and deployment combinations. Each set of 850 includes 600 TempCompass MC, 100 VideoMME short/medium and 50 each of Video-MMMU perception, comprehension and adaptation. Exclude warmups and all 16 fixed-32 probes from accuracy and natural throughput.

The window clock covers media preparation through decoded text and CUDA drain. CPU lookahead overlaps inference. Tensor checksums, answer writes and the scorer run outside that clock. Natural speedups are withheld on length mismatches. Preserve the original 1.02× rule and report actual work and cutoffs. Score every natural answer regardless of speed. The sample score counts questions equally. The two BF16 scores are never pooled into a larger sample.

This matrix answers the incremental precision question at r5. The report also shows historical full and r10 QAT W8 scores from [EXP-019](../../../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md) as context. The pipeline and packed execution changed. A matched degradation threshold cannot be established from this r5-only run. No unpruned evaluation, training, calibration or extra retention sweep is included.

## Local checks

From the Distillation root with the project CPU interpreter, run

```bash
PY=~/miniconda3/envs/sc4001/bin/python
OMP_NUM_THREADS=1 "$PY" -B -m unittest integration.exp029.scored.test_scored integration.exp029.test_exp029
"$PY" -B -m integration.exp029.scored.run preview
"$PY" -B -m integration.exp029.run verify integration/exp029/reports/exp029_r5_850_01
```

## Manual handoff

After review, authorized commit and synchronization, use the original clean branches, exact pins, Q2 Python environment, extension, retained pack, harness, model and dataset locations from the [v1 handoff](../README.md#operator-handoff). Use the parent sync preview and apply workflow only with approval. Do not update a checkout during inference or scoring.

### 1. Check the private assets without dispatching inference

On the asset machine, from the parent root, use

```bash
cd /raid/bgnminh/Distillation
umask 077
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
read -rp 'Absolute isolated Q2 Python path > ' PY
read -rp 'Absolute trusted Q2 vllm_C.so path > ' EXT
PACKS="$PWD/integration/exp025v/outputs/v3_de_20261228T145943_138930Z/llmc"
EXP=integration.exp029.scored.run
NAME=exp029_r5_scored_850_01
ARGS=(--binary "${EXT:?}" --packs "$PACKS")
CUDA_VISIBLE_DEVICES='' "${PY:?}" -B -m "$EXP" plan "${ARGS[@]}"
```

The plan checks the original evidence, source identities, binary and ordered pack hashes. Full model, scorer, sample, gate and device checks occur in the workers. Stop on any mismatch. The printed historical model diagnostics are unrelated to this run. Confirm the **scored** digest below against the local preview. Never reuse the timing-only digest or run name.

### 2. Run only after data and GPU approval

Check that both assigned A100-SXM4-40GB devices are idle, with 12 assigned CPU slots and over 100 GiB of available host and cgroup memory. The earlier timing run used 7.258 hours per GPU. The ceiling remains 12 cumulative hours per GPU across resumptions. CPU scoring follows successful inference after the GPU locks are released.

```bash
nvidia-smi
free -h
DIGEST=7ad3eb5eb7ab34c903b9f31310ced452983d8ae42e9882a044c1b1f33a477e22
"$PY" -B -m "$EXP" run "${ARGS[@]}" --name "$NAME" --digest "$DIGEST" --allow-video
```

On an operator interruption or session timeout, restore the same shell variables and repeat the run command. An optional `--minutes 360` limits one session. Only accepted window pairs are restored. Any incomplete pair is repeated. Do not change the plan or reset the budget. Stop on worker, GPU memory, coverage, integrity or parity failure. Preserve the private launch files and inspect the worker logs before considering a new attempt.

### 3. Recover a scoring failure without inference

The run command scores automatically. Once all four rounds exit successfully, the explicit CPU-only command below can replay the saved responses if scoring or report creation failed. Run it on the original asset machine with the same clean sources, environment, data and name. It requires neither GPU allocation nor the extension or pack arguments. It refuses incomplete or corrupt journals and completed destinations.

```bash
CUDA_VISIBLE_DEVICES='' "$PY" -B -m "$EXP" score --name "$NAME" --digest "$DIGEST"
```

The [worker](worker.py) writes each private `answers-N.json` before publishing the corresponding timing window. Files under `integration/exp029/outputs/$NAME/launch-*/{2,4}/` include raw text, IDs, question and timing bindings. Keep this entire tree and any scoring scratch or logs private. Never stage them. The [scorer](scoring.py) restores manifest order from the balanced halves, checks document, target and prompt identities and runs the pinned offline lmms-eval tasks. TempCompass uses the GRACE deterministic choice scorer. VideoMME and Video-MMMU use their pinned scoring rules. Per-question flags must reproduce the native aggregate within 0.00051 percentage points. Unsupported, missing or inconsistent scores block publication. A cap alone does not remove a question.

### 4. Verify the numeric report

```bash
"$PY" -B -m "$EXP" verify "integration/exp029/reports/$NAME"
```

Only `summary.md`, `result.json` and `complete.json` from this new report directory are candidates for a reviewed return. Check confidentiality, file sizes and redistribution before any authorized staging. Verify again on receipt with the same source version. The verifier checks transferred hashes, schedule, matching, arithmetic receipts, score coverage and report arithmetic. Independent rescoring of private predictions requires the asset machine.
