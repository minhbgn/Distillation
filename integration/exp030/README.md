# EXP-030 · Can faster video preparation shorten paired evaluation?

**30 December 2026 · Local replay and CPU pilot.** The [scored EXP-029 run](../exp029/scored/README.md) remains unchanged. Keep its server checkout and resources undisturbed until inference and scoring finish. This study uses the original [timing bundle](../exp029/reports/exp029_r5_850_01/summary.md) and the paired LightCompress W8A8 and GRACE QAT W8A16 workload. It changes no GRACE or LLMC defaults.

## What the experiment can establish

1. **Experiment cycle time.** Can two ordered CPU preparation workers feed each consumer faster? Can the two consumers share one preparation without changing a single tensor? Count shared work once when reporting the time to finish both evaluations. Sharing has value for repeated evaluation of identical videos, questions and input policies.
2. **Pruning benefit.** Faster preparation could expose savings in model execution. With overlapping work the effect depends on which stage finishes last. The r5-only trace cannot measure this interaction. A prepared-input benchmark would also omit part of a user's latency.

The first stage tests scheduling without GPU expense. It produces no model answers, so accuracy is inapplicable. Fixed harness responses during the source checks carry no accuracy information. The second stage below is a design for review and needs separate approval. No speedup or accuracy result from a live optimized deployment is claimed.

## Local trace analysis

[design.py](design.py) checks the exact SHA-256 and replays the original EXP-029 contract, schedule, input hashes and timings. It excludes warmups and all 16 fixed probes. Across 3,400 natural requests in 184 paired windows, visible preparation wait was **58.76%** of summed worker wall time. The original paired duration was **23,423.32 s** when summing the slower worker in each synchronized pair. This excludes startup, inter-window overhead, probes, shutdown and scoring. The historical 7.258 h supervised run per GPU used a wider clock.

For each worker, use recorded CPU preparation duration and service duration equal to request time minus visible wait. Simulate independent preparation lanes in round-robin order. Start the next item on a lane when its previous result reaches the consumer. Reset the queue every window. The shared scenario uses the slower preparation and slower service of each pair per question. The one-worker reconstruction gives 23,422.70 s. The sum of absolute window discrepancies divided by observed paired time is 0.003%. This checks clock accounting. It cannot validate performance under contention.

| Assumed cost of each preparation relative to its recorded cost | Two workers per consumer | Two workers shared by both consumers |
|---|---:|---:|
| Unchanged | 19,618 s · 1.194× | 19,663 s · 1.191× |
| 25% longer | 22,639 s · 1.035× | 22,690 s · 1.032× |
| 50% longer | 25,746 s · 0.910× | 25,801 s · 0.908× |

**Sensitivity estimates only.** At unchanged cost, parallel preparation saves about 63 minutes of the historical paired windows. About 54 of those minutes come from Video-MMMU. Sharing halves the number of preparations relative to independent streams, but the two baseline streams already ran concurrently. Any wall-time advantage from sharing depends on reducing contention enough to offset synchronization and eventual transport costs. No estimate includes changes to kernel speed, service timing, filesystem cache state or GPU utilization.

## CPU pilot with real videos

The first complete multi-question window in each suite of EXP-029 round 2 fixes the sample before comparing new timings. The five windows contain 64 TempCompass, 6 VideoMME and 3, 3, 2 Video-MMMU perception, comprehension and adaptation requests. These 78 questions exercise the real queue boundaries and represent a limited convenience sample. They do not cover all extreme clips. No extrapolation from this sample to 850 questions.

| Mode | Independent streams | Preparation workers per stream | Consumer behavior |
|---|---:|---:|---|
| base | 2 | 1 | Each follows the original one-ahead rule |
| parallel | 2 | 2 | Each can prepare two questions concurrently |
| shared | 1 | 2 | Two consumers receive the same host object and advance together |

Run base → parallel → shared, then shared → parallel → base. Keep suite order and question order fixed. The shared-to-parallel contrast measures the incremental effect of sharing with two workers. The comparison also includes the cost of waiting for the slower consumer. Each producer owns its mutable processor. [pipeline.py](pipeline.py) bounds outstanding work and drains each window before starting another.

Use the pinned EXP-029 seed 42, 2 fps, adaptive 576 cap, r5 metadata, B+C2+D and two Decord threads per producer. Resolve the shared defaults through the historical contract. Only CPU scheduling and sharing vary. Verify the original SFT and QAT identities and use compatible SFT processors for both streams. [run.py](run.py) calls the same media reader, frame sampling, geometry, resize, processor and token checks as EXP-029. Every delivered input must reproduce its original complete host tensor and metadata digest. Shared mode also verifies object identity.

Each consumer sleeps for the recorded service time of its own arm. The pilot measures real CPU preparation and paired elapsed time under **simulated consumer demand**. It uses one process and a common pool of 12 assigned CPU slots. It does not measure GPU execution, cross-process transfer or the cost of production isolation. A fresh base in both orders controls for this difference. No prepared tensors cross windows or modes. Filesystem caching, thread contention, cold initialization and order remain possible influences.

- The paired clock starts before producer creation for the window and first media read, after processor initialization. It ends after both consumers finish and the queue drains. Sum the five paired times per mode and order. Processor initialization, preflight, post-window hashes and evidence writes stay outside this clock.
- Report paired elapsed seconds, process CPU seconds, mean visible stream wait, run-wide peak RSS and per-question prep and wait. In shared mode both streams report the same producer wait. Avoid adding overlapping times. Retain both orders and all cases.
- **Proposed screening rule.** Require exact inputs and at least 1.05× paired speed versus base in both orders to justify a scored GPU comparison. Prefer independent parallel preparation if both pass unless sharing adds at least another 5% in each order. This practical threshold limits work on small gains and is separate from EXP-029's precision criterion. Keep a miss or mixed result and stop for review. No automatic change to the deployed pipeline.
- Budget approximately 42–48 minutes of modeled paired windows across six passes, plus setup and hashing. Allow at most 90 minutes for the operator command. Require more than 100 GiB available host and cgroup memory at admission, 4 GiB continuing headroom and a 96 GiB process peak limit. Monitor once a second. A hard deadline, failed parity check, partial coverage or resource failure invalidates the pilot. Preserve incomplete private outputs. Review before any new attempt.

## Commands

Local synthetic tests and preview from the parent root use no private assets.

```bash
PY=~/miniconda3/envs/sc4001/bin/python
OMP_NUM_THREADS=1 "$PY" -B -m unittest integration.exp030.test_exp030
"$PY" -B -m integration.exp030.run preview
```

**Manual asset-machine handoff after review, authorization and synchronization.** Wait for EXP-029 to finish before any pull or CPU pilot. Follow the [project synchronization workflow](../../CODEX.md#development-and-synchronization-contract). Keep clean branches, exact pins, existing private assets and the isolated Q2 interpreter from EXP-029. No extension, GPU allocation, new model download or dependency change is needed. The CPU preflight still checks the historical harness, original smoke gates, datasets and model exports. Ignore historical model diagnostics printed by that preflight.

```bash
cd /raid/bgnminh/Distillation
umask 077
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
read -rp 'Absolute isolated Q2 Python path > ' PY
EXP=integration.exp030.run
"$PY" -B -m "$EXP" preview
```

Compare the printed digest with the reviewed local preview. Stop on mismatch. After separate CPU and data approval, confirm the assigned CPUs and host memory and use a fresh name.

```bash
free -h
read -rp 'Reviewed local plan digest > ' DIGEST
NAME=exp030_cpu_01
timeout --kill-after=15s 90m "$PY" -B -m "$EXP" pilot --name "$NAME" --digest "$DIGEST"
```

Only after a successful exit, verify the saved record.

```bash
"$PY" -B -m "$EXP" verify "integration/exp030/outputs/$NAME/result.json"
```

The operator keeps scratch, logs and intermediate receipts private. Review the numeric result for scope, confidentiality and redistribution before any approved return. Only the verified `result.json` is a candidate for copying into a fresh `integration/exp030/reports/$NAME/` and synchronizing via the parent workflow. Re-run `verify` on the returned path. Verification checks the payload digest, protocol, pins, ordered coverage, input receipts, timing bounds and recomputed ratios. It cannot remeasure the private media or establish actual GPU performance.

## What a follow-up would need to show

First compare the winning schedule to the original on the same deployment, sample, hardware and two orders. Measure the whole job including startup, validation, journaling and scoring separately from inference windows. Count saved CPU work, wall hours and total GPU-hours. Test real transport and memory isolation before recommending sharing. Sharing applies only to paired evaluation of identical inputs.

For the report's pruning claim, use a matched **original versus optimized preparation × full versus r5** comparison with one frozen checkpoint and an independent input stream per deployment. Predeclare a fit-checked sample, reverse the order and hold decoding and input policy fixed. Include media preparation in each end-to-end clock. Report isolated latency and queued throughput separately. For each pipeline compute full seconds divided by r5 seconds and the absolute seconds saved. Compare the two ratios and keep the original control visible. Withhold matched-work attribution where output lengths differ. A higher ratio alone does not establish greater absolute savings.

Every natural generation needs private answer and token checkpoints, scoring outside the inference clock, retry without inference, per-question correctness, native aggregate agreement, cutoffs and coverage. Check exact generated IDs and accuracy across schedules at each retention. Report actual retention, memory and any quality tradeoff across retentions. Only a useful measured resource saving with an accuracy deficit would motivate a recovery experiment. Joint training would still need a matched sequential QAT control at the same resource budget. Any more aggressive retention requires a separate decision.

## Which deferred experiment follows?

**Recommend [EXP-026](../../plans/exp026_028_quantized_inference.md#exp-026) first**, subject to supervisor review. Its two-case pilot keeps the 2B student, uses the retained Q2 export and separates the answer path from research instrumentation. Keep preparation equal across precision arms and preserve the existing full-retention plan. The current estimate is one engineering day and up to 45 A100 minutes for the pilot, before any extra scoring or review costs. Verify output parity and score every natural answer. Review the timing boundary and pilot before deciding on a larger study. This does not substitute for measuring full versus r5.

| Alternative | When it would change the decision |
|---|---|
| [EXP-028](../../plans/exp026_028_quantized_inference.md#exp-028) | A complete serving engine is a candidate deployment and can preserve the input, precision and scoring contracts. Resolve equivalence and budget before changing environments. |
| [EXP-025V1](../../plans/exp025v_followup_20261229.md) | The supervisor prioritizes an external pruning × INT8 interaction check. LLaVA-NeXT 7B with prepared inputs and fixed vision answers a different question from Qwen video end-to-end latency. |
| [EXP-027](../../plans/exp026_028_quantized_inference.md#exp-027) | An 8B deployment or the short-answer crossover matters. The [Q3 video comparison](../../plans/q3_video_review_20261230.md) already found 1.00424× natural speedup at 8B on its limited sample. |
| [EXP-025V2](../../reproduction/LLMC/experiments/exp025v/MANUAL.md) | A separate LLaVA-1.5 quality reproduction becomes a stated goal. It cannot establish a Qwen video speedup. |
