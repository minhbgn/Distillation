# EXP-029D · Matched adaptive r5 video rerun

**1 January 2027.** Measure whether reducing the SparseVLM setting from 10% to 5% at each selection changes accuracy, model time, end-to-end time and peak memory. Use the [returned EXP-029C arms](../exp029b/reports/exp029bc_full_r10_850_01/summary.md) as the time and memory reference. Retain the [first scored r5 session](../exp029/reports/exp029_r5_scored_850_01/summary.md) for repeatability checks. This is a separate session on the same development videos.

## Comparison contract

| Item | EXP-029D relative to EXP-029C |
|---|---|
| Intended change | Per-stage SparseVLM retention becomes 0.05. Rank adjustment, recycling fraction 0.30, clustering fraction 0.10 and blocks 2, 6, 15 stay fixed. Report actual counts. |
| Deployments | Same Qwen3-VL-2B released BF16 SFT (A), retained Q2-D SmoothQuant W8A8 (B), and optimized CE-QAT W8A16 with learned scales (C). Same packs, dispatch, BF16 vision and pinned software. |
| Schedule | Only the three pruned rounds. GPU 2 runs A/B/C and GPU 4 runs C/B/A. Each retains its exact EXP-029C half of 425 questions, window order, synchronization and device identity. No full rerun. |
| Inputs | Same 850 questions across five suites, prompts, video tensors, B+C2+D one-ahead preparation, two Decord threads, 2 fps, adaptive 576 cap, batch one, 512-position chunks, seed 42, greedy EOS or 256 IDs. |
| Execution | The [versioned adapter](runtime.py) passes one explicit retention to the GRACE media builder and selector. It keeps the C feature lifetimes, releasing consumed DeepStack levels, and uses the same TrialFeatures, cache, staging, vision, prefill, generation and synchronized timer boundaries. The source-pinned historical adapters and their original checks remain intact. |
| Remaining differences | Separate session, no preceding full passes, extra untimed checks, and more host timestamps for transfer, output conversion and drain. Preparation components already timed by GRACE are retained. Minor overhead and machine load can affect small differences. |
| Scoring | Score the 2,550 timed natural predictions in 15 pinned lmms-eval cells after inference. Check each flag against native aggregate arithmetic. Exclude 12 fixed-32 probes, forced checks and warmups. Keep capped answers. |

The historical Q2 preflight authenticates the original assets and policy. The new selector setting then drives preparation, generation, rank and merge validation, replay and reporting. The Python entry point requires `--retention` in (0, 1). For example, `python -B -m integration.exp029d.run preview --retention 0.10` previews the alternate setting without running it. A different setting changes the reviewed plan digest and requires a separate journal. The overnight wrapper pins r5 only.

Before the first timed window, GPU 2 checks **BF16 TempCompass 0 and Video-MMMU comprehension 224** at both r10 and r5, using the same new path. Both historical arms generated two IDs here. Force two tokens, verify normalized input, output digest, selection lineage, retained work, dispatch, cache and KV bytes, and record model time and peak allocation. Failure stops the launch. These four checks test correctness and memory behavior, with no accuracy or speed claim. A resume of round one repeats them. Every worker also checks the ten Q2 inputs and short/long two-token logit parity within its precision. Every natural input is checked against both earlier bundles.

## Overnight handoff

Only the operator runs server commands. After approved parent commit and [synchronization](../../CODEX.md#development-and-synchronization-contract), use the same isolated Q2 Python, trusted extension, model overrides, pinned harness, video assets and retained pack as B+C. No new calibration, installation or submodule change. On the receiving machine, when no job depends on the checkout, run the following commands in order. Inspect the sync preview before applying. Stop on divergence or partial sync.

```bash
cd /raid/bgnminh/Distillation
bash scripts/sync_pull.sh
bash scripts/sync_pull.sh --apply
git submodule status
git status --short --branch
nvidia-smi
free -h
read -rp 'Absolute isolated Q2 Python path > ' PY
read -rp 'Absolute trusted Q2 vllm_C.so path > ' EXT
export PY EXT
bash integration/exp029d/run_r5.sh plan
```

The wrapper uses the B+C pack location by default. Set `PACKS` only if the exact retained pack moved. Require clean pinned checkouts, the same idle A100-SXM4-40GB GPUs 2 and 4, 12 assigned CPU slots, over 100 GiB available host and cgroup memory, and space for the private journal. Keep the checkout and media pipeline unchanged. Avoid concurrent EXP-030 or other input-intensive jobs during timing.

Expect 2,550 natural answers, 15 cells and **`fb637a245f5e8f1cc1240c43bd106bf50dc30b51757983f29dbbc80fac68da49`**. The six initial method timing lines come from historical fixture checks. Stop if the digest or workload differs. Run in a persistent operator terminal.

```bash
bash integration/exp029d/run_r5.sh run
```

**Seven cumulative hours across both GPUs**, at most 14 GPU-hours. The prior C launches took 24,601.7 s (6 h 50 min) before scoring. The remaining margin is about ten minutes for variation, extra checks and scoring. Completion is uncertain. The active session clock covers admission, retries, inference, scoring and publication after initial plan reconstruction and journal locking. An unclean exit without an elapsed receipt charges downtime. Preserve the private journal on timeout. Never reset the budget by renaming the run.

Use the same `run` command to resume an interruption with budget left. Completed paired windows are retained. A partial pair may repeat. Inspect any failed check before retrying. If inference completed but scoring failed, use `bash integration/exp029d/run_r5.sh score` within the remaining budget. It reuses private predictions without GPU allocation. The score command cannot repair incomplete inference. If the cap expires, retain the evidence for review.

After success, run

```bash
bash integration/exp029d/run_r5.sh verify
```

Keep `integration/exp029d/outputs/exp029d_r5_850_01/` private, including all answers, generated IDs, logs and score scratch. Review only `summary.md`, `result.json` and `complete.json` in `integration/exp029d/reports/exp029d_r5_850_01/` for return through the approved sync workflow. Repeat verification locally. The numeric verifier checks the plan, reference, schedule, input identities, timings, selector budgets, dispatch, cache, score coverage and report arithmetic. Independent rescoring requires the private asset machine.

## Readout

Use same-precision C versus D as the primary retention comparison. Report natural model and wall seconds and observed ratios separately by suite and pooled. Model time includes vision, initial feature staging, selection within prefill, and generation. Wall time includes input preparation with overlap, visible wait, text conversion and drain. The initial input transfer excludes streamed video transfers inside vision. Compare peak allocated and reserved memory, final KV, token-layers, caps and paired losses and gains. Report each half, repeat differences from old r5, and any output-length mismatches. Withhold matched wall claims when lengths differ. Treat small cross-session differences cautiously even on equal lengths. Review discrepancies before using the new measurements in a paper.

Local checks from the parent root use a CPU interpreter with the existing project dependencies.

```bash
PY=~/miniconda3/envs/sc4001/bin/python
OMP_NUM_THREADS=1 "$PY" -B -m unittest integration.exp029d.test_exp029d integration.exp029b.test_r10 integration.exp029b.test_exp029b integration.exp029.scored.test_scored integration.exp029.test_exp029 integration.exp030.test_exp030
PY="$PY" bash integration/exp029d/run_r5.sh preview
```
