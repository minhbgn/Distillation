# EXP-029B + EXP-029C · Full context and adaptive r10

**30 December 2026 · Local implementation for review.** Use [run_all.sh](run_all.sh) once for both stages. It runs the three full-context controls followed by their three adaptive SparseVLM r10 counterparts. The primary reference throughout is fresh unpruned BF16. Both W8A8 passes use the retained Q2-D LightCompress SmoothQuant pack from scored EXP-029 r5. The completed r5 runs stay separate.

**Order relative to [EXP-030](../exp030/README.md).** Run the six configurations together on the current B+C2+D pipeline for a matched comparison. EXP-030 is a separate 78-question CPU pilot with simulated consumers. It changes no defaults. Its shared mode requires identical inputs on both devices while this schedule uses different question halves. Avoid concurrent CPU contention. If adopting a new scheduler is the priority, pilot EXP-030 first, review input parity and the independent parallel results, then validate and pin any approved change before starting all six. Never switch pipelines mid-journal.

## Manual operator commands

After source review, commit and synchronization approval, follow the [parent workflow](../../CODEX.md#development-and-synchronization-contract). Preview with `bash scripts/sync_push.sh` and apply with `bash scripts/sync_push.sh --apply` after approval. On the receiving machine, when no job depends on the checkout, the operator previews with `bash scripts/sync_pull.sh` and applies with `bash scripts/sync_pull.sh --apply`. Stop on divergence, conflicts or partial sync. Keep clean checkouts, exact child pins and all assets unchanged through scoring.

Use the existing Q2 environment, CUDA extension, SFT checkpoint, learned QAT W8 export, W8 gate, pinned harness and video datasets from [scored EXP-029](../exp029/scored/README.md). Preserve any approved model path overrides. The wrapper defaults to the retained Q2-D pack at `integration/exp025v/outputs/v3_de_20261228T145943_138930Z/llmc`. Set `PACKS` only if those same files moved.

### Check the plan

On the asset machine, in Bash, set the two absolute paths once. The [launcher](run_all.sh) prompts for missing paths if these variables are unset.

```bash
cd /raid/bgnminh/Distillation
read -rp 'Absolute isolated Q2 Python path > ' PY
read -rp 'Absolute trusted Q2 vllm_C.so path > ' EXT
export PY EXT
bash integration/exp029b/run_all.sh plan
```

Expect 5,100 natural answers, 24 fixed probes excluded, 24 h combined and plan digest `2472140c05d1093529d76b5d384dc03673cff2a1152c8560df9c5597619d89f7`. Stop on any mismatch. The plan checks the binary and pack hashes without launching inference. The workers verify the actual model, runtime, package, processor and data identities.

### Run after GPU, data and time approval

Check that A100-SXM4-40GB GPUs 2 and 4 are idle, with 12 CPU slots, over 100 GiB available host and cgroup memory and room for private checkpoints. The historical [EXP-019](../../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/video_r010_results_20261220.csv) request totals suggest roughly 1.5 × (31,000 s full + 17,617 s adaptive QAT r10) / 3,600 ≈ 20.3 hours per GPU before overhead. The earlier pipeline, different precisions and synchronized windows make this a rough planning estimate. Completion within 24 hours is uncertain.

```bash
nvidia-smi
free -h
bash integration/exp029b/run_all.sh run
```

**One cumulative 24-hour wall-time allowance** covers both GPUs together, up to 48 GPU-hours. The private session clock starts after initial plan reconstruction and journal locking. It covers asset checks, GPU work, retries, CPU scoring and publication. Separate plan and verify commands are outside the allowance. The supervisor reserves time for cancellation. The report lists supervised GPU launch time separately.

Repeat the same `run` command after interruption. Keep the same checkout, GPUs, assets and name `exp029bc_full_r10_850_01`. Each accepted pair of windows is preserved. An unfinished pair may run again. Scoring resumes from verified cells without GPU allocation once inference completion is recorded. A hard kill without an elapsed-time receipt charges downtime as well. When the allowance expires, preserve the journal for review. Never restart under another name to reset it. Inspect any worker, parity, coverage or integrity failure before proceeding.

### Verify the return

If all six rounds completed but scoring failed, retry without GPU work using `bash integration/exp029b/run_all.sh score`. This reads the original private predictions on the same asset machine. It rejects incomplete or damaged journals and existing completed reports.

```bash
bash integration/exp029b/run_all.sh verify
```

Keep the entire ignored `integration/exp029b/outputs/exp029bc_full_r10_850_01/` tree private, including text, generated IDs, scoring scratch, worker logs and caches. Review only `summary.md`, `result.json` and `complete.json` under `integration/exp029b/reports/exp029bc_full_r10_850_01/` for confidentiality, size and redistribution. Return all three together only with explicit authorization. Repeat verification locally on receipt. The verifier checks the transferred hashes, schedule, timings, dispatch, score coverage and summary arithmetic. Independent rescoring requires the original asset machine.

## Workload and interpretation

| Device | Fixed subset | B1 full | B2 full | B3 full | C1 r10 | C2 r10 | C3 r10 |
|---|---|---|---|---|---|---|---|
| GPU 2 | First 425 | BF16 | W8A8 | W8A16 | BF16 | W8A8 | W8A16 |
| GPU 4 | Other 425 | W8A16 | W8A8 | BF16 | W8A16 | W8A8 | BF16 |

Each model processes each question on the same GPU. Each half contains 300 TempCompass MC, 50 VideoMME short/medium and 25 each of Video-MMMU perception, comprehension and adaptation. Model order reverses across GPUs. The two workers synchronize before each window. Timing excludes time waiting for the peer at that barrier. The independent question mixes and concurrent host activity can affect comparisons.

- Use the released Qwen3-VL-2B BF16 SFT, its retained Q2-D SmoothQuant LightCompress pack with shared CUTLASS projections, and the trained CE-QAT W8A16 checkpoint with learned group-128 scales and EXP-023 optimized tiles. Check short and long two-token parity, actual dispatch counts and cache lengths. No training, calibration or tuning.
- Keep seed 42, batch one, B+C2+D with one-ahead preparation, 2 fps, adaptive 576 cap, 512-position prefill chunks and greedy EOS or 256 generated IDs. B retains every visual position. C uses adaptive SparseVLM at blocks 2, 6 and 15 with a 0.10 setting at each selection. The report measures actual retention after ranking and merging. Check Q2 witnesses and compare the input tensors to scored r5 after normalizing only the two pruning metadata fields in a copy.
- **Model speed** divides total BF16 model seconds by candidate model seconds. The continuous GRACE timer covers vision, embeddings, staging, prefill and generation. Report observed ratios including any changes in output lengths. Report length mismatches separately. Also compare each r10 result against its own unpruned precision for model speed and accuracy change in percentage points. Full runs occur first, so time drift may affect this comparison.
- **End-to-end timing** includes media preparation, overlap, text decoding and CUDA drain. Report wall seconds, requests per hour and peak allocation. Withhold the throughput ratio if generated lengths differ. Require at least 1.02× in each GPU half for a throughput gain. Keep fixed-32 probes, warmups and parity checks separate.
- **Accuracy** uses the same timed predictions after GPU locks are released. The [scorer](scoring.py) restores original order for 30 pinned lmms-eval cells. Reconcile per-question flags with native aggregates. Keep capped answers in the denominator. Report paired losses, gains, coverage and caps. Each question has equal weight.
- The [report](report.py) compares the previous [r5 results](../exp029/reports/exp029_r5_scored_850_01/summary.md) to the fresh unpruned BF16 reference separately. The r5 model ratios remain cross-session estimates because EXP-029 recorded individual phases.

## Standalone EXP-029B only

Skip this option for the combined study. [run_three.sh](run_three.sh) keeps the three unpruned passes available under their own 18-hour cumulative inference limit per GPU. Use the same four actions with that script only. Expect 2,550 natural answers, 12 excluded fixed probes, name `exp029b_three_850_01` and digest `832b3f2b5302f11f9c4f9f686fe39f01994c521243940e8a4d395b5e9684f00c`. The combined study has a separate journal and does not import standalone passes. Finish or resume any earlier standalone job on its original checkout before synchronization.

## Local checks

```bash
PY=~/miniconda3/envs/sc4001/bin/python
OMP_NUM_THREADS=1 "$PY" -B -m unittest integration.exp029b.test_r10 integration.exp029b.test_exp029b integration.exp029.scored.test_scored integration.exp029.test_exp029 integration.exp030.test_exp030
"$PY" -B -m integration.exp029b.run preview --hours 24 --with-r10
"$PY" -B -m integration.exp029b.run preview --hours 18
```
