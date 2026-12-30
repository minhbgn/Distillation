# EXP-029B · Three unpruned video evaluations

**30 December 2026 · Local implementation for review.** Run BF16 SFT, optimized QAT W8A16 and LightCompress W8A8 exactly once each on the same 850 questions. Use the fresh BF16 evaluation for both speed ratios and accuracy differences. This supersedes the earlier proposed four-round design. No pruning passes are repeated.

## Manual operator commands

After source review, commit and synchronization approval, follow the [parent workflow](../../CODEX.md#development-and-synchronization-contract). Preview with `bash scripts/sync_push.sh` and apply with `bash scripts/sync_push.sh --apply` after approval. On the receiving machine, when no job depends on the checkout, the operator previews with `bash scripts/sync_pull.sh` and applies with `bash scripts/sync_pull.sh --apply`. Stop on divergence, conflicts or partial sync. Keep clean checkouts, exact child pins and all assets unchanged through scoring.

Use the existing Q2 environment, CUDA extension, SFT checkpoint, learned QAT W8 export, W8 gate, pinned harness and video datasets from [scored EXP-029](../exp029/scored/README.md). Preserve any approved model path overrides. The wrapper defaults to the retained Q2-D pack at `integration/exp025v/outputs/v3_de_20261228T145943_138930Z/llmc`. Set `PACKS` only if those same files moved.

### Check the plan

On the asset machine, in Bash, set the two absolute paths once. The [launcher](run_three.sh) prompts for missing paths if these variables are unset.

```bash
cd /raid/bgnminh/Distillation
read -rp 'Absolute isolated Q2 Python path > ' PY
read -rp 'Absolute trusted Q2 vllm_C.so path > ' EXT
export PY EXT
bash integration/exp029b/run_three.sh plan
```

Expect one pass each for BF16, W8A16 and W8A8, 2,550 natural answers, 12 fixed probes excluded, and plan digest `efc218f69ae55fe3ed2ad82aa250fe9b3946a7f0c0e8b36566e50c522446cdcd`. Stop on any mismatch. The plan checks the binary and pack hashes without launching inference. The workers verify the actual model, runtime, package, processor and data identities.

### Run after GPU, data and time approval

Check that A100-SXM4-40GB GPUs 2 and 4 are idle, with 12 CPU slots, over 100 GiB available host and cgroup memory and room for private checkpoints. The historical [EXP-019](../../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.csv) unpruned request totals of about 31,000 seconds suggest 1.5 × 31,000 / 3,600 ≈ 12.9 hours per GPU before loading, gates, window synchronization and retries. The new pipeline, W8A8 runtime and host contention introduce uncertainty. The proposed limit is 18 cumulative supervised hours per GPU across resumptions, 36 GPU-hours total. Scoring follows inference on CPU.

```bash
nvidia-smi
free -h
bash integration/exp029b/run_three.sh run
```

The launcher pins the digest, hours and name `exp029b_three_850_01`. After an operator interruption, repeat the same command within the remaining allowance. Only completed window pairs resume. Preserve the journal and logs on any worker, memory, coverage, parity or integrity failure. Inspect the failure before continuing. Never reset the allowance by changing the name.

### Verify the return

If all three rounds completed but scoring failed, retry without GPU work using `bash integration/exp029b/run_three.sh score`. This reads the original private predictions on the same asset machine. It rejects incomplete or damaged journals and existing completed reports.

```bash
bash integration/exp029b/run_three.sh verify
```

Keep the entire ignored `integration/exp029b/outputs/exp029b_three_850_01/` tree private, including text, generated IDs, scoring scratch, worker logs and caches. Review only `summary.md`, `result.json` and `complete.json` under `integration/exp029b/reports/exp029b_three_850_01/` for confidentiality, size and redistribution. Return all three together only with explicit authorization. Repeat verification locally on receipt. The verifier checks the transferred hashes, schedule, timings, dispatch, score coverage and summary arithmetic. Independent rescoring requires the original asset machine.

## Workload and interpretation

| Device | Fixed question subset | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| GPU 2 | First 425 | BF16 SFT | LightCompress W8A8 | Optimized QAT W8A16 |
| GPU 4 | Other 425 | Optimized QAT W8A16 | LightCompress W8A8 | BF16 SFT |

Each model processes each question on the same GPU. Each half contains 300 TempCompass MC, 50 VideoMME short/medium and 25 each of Video-MMMU perception, comprehension and adaptation. Model order reverses across GPUs. The two workers synchronize before each window. Timing excludes time waiting for the peer at that barrier. The independent question mixes and concurrent host activity can affect comparisons.

- Use the released Qwen3-VL-2B BF16 SFT, its retained Q2-D SmoothQuant LightCompress pack with shared CUTLASS projections, and the trained CE-QAT W8A16 checkpoint with learned group-128 scales and EXP-023 optimized tiles. Check short and long two-token parity, actual dispatch counts and cache lengths. No training, calibration or tuning.
- Keep seed 42, batch one, B+C2+D with one-ahead preparation, 2 fps, adaptive 576 cap, 512-position prefill chunks and greedy EOS or 256 generated IDs. All 28 layers retain every post-processor visual position. Check Q2 witnesses and compare the input tensors to scored r5 after normalizing only the two pruning metadata fields in a copy.
- **Model speed** divides total BF16 model seconds by candidate model seconds. The continuous GRACE timer covers vision, embeddings, staging, prefill and generation. Report observed ratios including any changes in output lengths. Report length mismatches separately.
- **End-to-end timing** includes media preparation, overlap, text decoding and CUDA drain. Report wall seconds, requests per hour and peak allocation. Withhold the throughput ratio if generated lengths differ. Require at least 1.02× in each GPU half for a throughput gain. Keep fixed-32 probes, warmups and parity checks separate.
- **Accuracy** uses the same timed predictions after GPU locks are released. The [scorer](scoring.py) restores original order for 15 pinned lmms-eval cells. Reconcile per-question flags with native aggregates. Keep capped answers in the denominator. Report paired losses, gains, coverage and caps. Each question has equal weight.
- The [report](report.py) compares the previous [r5 results](../exp029/reports/exp029_r5_scored_850_01/summary.md) to the fresh unpruned BF16 reference separately. The r5 model ratios remain cross-session estimates because EXP-029 recorded individual phases.

## Local checks

```bash
PY=~/miniconda3/envs/sc4001/bin/python
OMP_NUM_THREADS=1 "$PY" -B -m unittest integration.exp029b.test_exp029b integration.exp029.scored.test_scored integration.exp029.test_exp029
"$PY" -B -m integration.exp029b.run preview --hours 18
```
