# EXP-029 · Matched adaptive r5 on GPUs 2 and 4

**For the scored rerun, use the [v2 speed and accuracy handoff](scored/README.md).** The commands below describe the frozen timing-only experiment.

[Study design](../../plans/exp029_matched_r5.md) · [Runner](run.py) · [Offline checks and report](analysis.py)

One foreground invocation measures all three deployments. Each candidate sees the same 850 EXP-019 questions once, paired with a fresh BF16 control on its own device. Two fixed-32 probes follow each pass. The ten earlier EXP-022/Q2 cases serve as untimed input checks. The runner performs no scoring, training, calibration or tuning.

| Physical GPU | Round 1, forward | Round 2, forward | Round 3, reverse | Round 4, reverse |
|---|---|---|---|---|
| 2 | A · BF16 SFT | B · LightCompress W8A8 | C · optimized QAT W8A16 | A · BF16 SFT |
| 4 | A · BF16 SFT | C · optimized QAT W8A16 | B · LightCompress W8A8 | A · BF16 SFT |

Each half contains 300 TempCompass MC, 50 VideoMME short/medium and 25 each for Video-MMMU perception, comprehension and adaptation. The halves use different questions. The 1.02× rule is directional because GPU, sample and order change together. Interpret C as a trained deployment. The historical [EXP-019 report](../../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.md) used r10 and a different timing boundary.

## Local CPU checks

Run from Distillation with Python 3.11+, NumPy and PyTorch. Preview uses public receipts in the repository. The local interpreter is shown below.

```bash
PY=~/miniconda3/envs/sc4001/bin/python
OMP_NUM_THREADS=1 "$PY" -B -m unittest integration.exp029.test_exp029
"$PY" -B -m integration.exp029.run preview
```

The preview checks Q2-D, the EXP-025 control plan, all four EXP-023 tuning selections and the 850-question sample. Historical preflight output is unrelated to EXP-029 performance.

## Operator handoff

Use reviewed, committed sources after separately approved synchronization. In the parent, preview with `bash scripts/sync_push.sh` and apply with `bash scripts/sync_push.sh --apply` after approval. On the receiving server, manually preview with `bash scripts/sync_pull.sh`, then apply with `bash scripts/sync_pull.sh --apply` when safe. Check clean branches and exact pins. Stop on conflicts or partial sync. Keep the checkout and assets unchanged until the experiment finishes.

### Check private assets without GPU dispatch

Use the existing trusted Q2 inference environment and extension. The original GRACE smoke gates, SFT and learned QAT W8 export, datasets and pinned lmms-eval harness must still be present. As in Q2, leave `BASE_MODEL_DIR` and `QAT_W8_MODEL_DIR` unset for the defaults under `reproduction/GRACE/models/`, or use their approved original locations.

```bash
cd /raid/bgnminh/Distillation
umask 077
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
read -rp 'Absolute isolated Q2 Python path > ' PY
read -rp 'Absolute trusted Q2 vllm_C.so path > ' EXT
PACKS="$PWD/integration/exp025v/outputs/v3_de_20261228T145943_138930Z/llmc"
EXP=integration.exp029.run
NAME=exp029_r5_850_01
ARGS=(--binary "${EXT:?}" --packs "$PACKS")
CUDA_VISIBLE_DEVICES='' "${PY:?}" -B -m "$EXP" plan "${ARGS[@]}"
```

If relocated, point `PACKS` at the original private directory containing `output-0.safetensors` through `output-27.safetensors`. The ordered digest must be `ab66d23cdffaf532bea156d3be9606f486eb1c541ad7cc5d07bbc3a792958da6`. The plan hashes those files and the binary. The worker checks the runtime, model and data identities, gate, projection codes and numerical parity on the asset machine. Stop on missing or changed assets.

Review the two sets of 48 windows, 425 natural questions per half, r5 at [1, 5, 14], 43,200 seconds per GPU and the local plan digest below. Any digest difference requires review before launch.

### One launch for the full comparison

After data and GPU approval, check both assigned A100-SXM4-40GB devices are idle. The supervisor needs 12 assigned CPU slots, over 100 GiB available host/cgroup memory and writable private storage under `integration/exp029/outputs/`. It uses one host lock, per-device locks, isolated CUDA UUIDs, six disjoint CPU slots per worker and separate caches. It stops both workers on failure, loss of headroom, interruption or timeout.

```bash
nvidia-smi
free -h
DIGEST=082900c0f0626eaeec8435fe1ce08e08847f5bc4b0c2cd082d4c1bca8244e915
"$PY" -B -m "$EXP" run "${ARGS[@]}" --name "$NAME" --digest "$DIGEST" --allow-video
```

The runner prints each paired window and the final report. **Repeat the same run command and name to resume** after Ctrl+C, hangup, SIGTERM or a shorter session timeout. Restore the same shell variables after reconnecting. An optional `--minutes 360` on the run command bounds that session to six hours. The default is 720 minutes, always limited by the remaining cumulative budget. Rerunning after success refuses to overwrite the report.

- The parent records verified pairs of windows. A restart checks plan, commits, device hashes, receipts and budget. Both workers reload and warm up. They repeat the first uncommitted window. Each round's final window requires both processes to exit successfully.
- Worker startup, preflight, loads, hashing, synchronization, failed work and shutdown consume time. The supervisor reserves ten seconds for cancellation. After an abrupt parent kill, recovery conservatively charges elapsed time through restart up to the session allowance. An exhausted 12-hour budget cannot be reset by resuming. Preserve any incomplete run privately and stop for review. A complete result within the ceiling is unproven.
- A worker error, bad input, arithmetic failure or memory violation stops the study. Inspect `outputs/$NAME/launch-*/{2,4}/worker.log` and the attempt receipts privately. No automatic retries, pruning changes, pack substitutions or partial reports.

## Measurement and verification

Each pass uses a new model and fresh request caches. Both short and long gates compare optimized r5 with the host reference and full-retention no-op with dense decoding. B checks independent integer products on the short probe and independent activation conversion on the long probe. C checks the original packed arithmetic. Frozen input witnesses differ from Q2 only in selector metadata.

One-item lookahead resets at each window. The clock starts after CUDA drain and readiness synchronization, before the first media read. It ends after decoded strings, queue drain and CUDA completion. Finiteness, dispatch counts, greedy decisions, lineage, cache validation and TTFT synchronization remain in the measured path. Keep up to 64 questions or 360,000 original visual slots of host inputs for processor tensor hashing after the clock. Comprehension 172 is its own reverse window. Each worker has an independent clock. The 384 windows contain 3,400 natural requests and 16 fixed probes.

The final directory contains `summary.md` for supervisor review, `result.json` for analysis and `complete.json` for integrity. After completion and again on the receiving machine, run from the parent with the matching source version and CPU interpreter.

```bash
"$PY" -B -m integration.exp029.run verify "integration/exp029/reports/$NAME"
```

Review the three files for confidentiality and redistribution before any authorized staging or return via the parent sync workflow. Keep raw inputs, predictions, logs, checkpoints and private attempts on the server. Local verification recomputes the schedule, paired comparisons and report from transferred receipts. It cannot independently remeasure GPU operations or attest to absent assets.
