# Q2 · Calibrated Qwen throughput on one A100

**28 December 2026.** The approved sequence starts with V3-D throughput and memory (up to 3 hours). If any deployment qualifies in both orders, V3-E has a separate 48-hour ceiling including its five-question pilot, operator review and possible fresh 850-question comparison. The combined maximum is 51 hours. Unused D time is not added to E. Accuracy-loss limits are review flags only. No training is authorized.

## 1. Prepare a private server directory

Run manually from the asset-machine parent after approved synchronization. Do not pull while another job depends on this checkout. Use Bash in one terminal. Stop at the first failure. Review dataset access, attribution, storage quota and permission to read the 850 development questions and media for exclusions. Keep all raw inputs, prompts, hashes of individual clips, annotations and predictions private. The [source](https://github.com/doc-doc/NExT-QA) is Xiao et al., *NExT-QA: Next Phase of Question-Answering to Explaining Temporal Actions*, CVPR 2021.

```bash
cd /raid/bgnminh/Distillation
umask 077
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 Q2_QUALITY=development
Q2=integration/exp025v/q2.sh
git status -sb
git submodule status
df -h /raid/bgnminh
read -rp 'Absolute isolated A–C Python path > ' PY
read -rp 'Absolute reviewed A–C vllm_C.so path > ' EXT
export PY EXT
export EXP025V_EXPORT_PY="${EXP025V_EXPORT_PY:-/raid/bgnminh/envs/exp025v-export/bin/python}"
CUDA_VISIBLE_DEVICES='' "$PY" -B -m unittest integration.exp025v.test_nextqa \
  integration.exp025v.test_prepare_calibration integration.exp025v.test_v3 integration.exp025v.test_projection
```

Check the reviewed parent and unchanged GRACE `86aa7a2` and LLMC `61c9cca` pins. Require passing tests without skips. Check the [official archive](https://drive.google.com/file/d/1jTcRCrVHS66ckOUfWRb-rXdzJ52XAWQH/view) size before acquisition. Allow space for the complete ZIP, 64 extracted clips, temporary media, the BF16 source blocks, packed exports and private results.

```bash
Q2_PRIVATE=$(mktemp -d /raid/bgnminh/exp025v-nextqa-XXXXXXXX) &&
  export Q2_PRIVATE && printf 'Keep this path privately: %s\n' "$Q2_PRIVATE" &&
  bash "$Q2" annotations
```

The [wrapper](q2.sh) requests train.csv, val.csv and map_vid_vidorID.json from the [authors' annotation directory](https://github.com/doc-doc/NExT-QA/tree/2432e9724f88ed9f40010e2989f104570a91de4e/dataset/nextqa) at the indicated revision. It saves local SHA-256 receipts. The [authors' project page](https://doc-doc.github.io/docs/nextqa.html) lists 3,870 training videos with 34,132 multiple-choice questions and 570 validation videos with 4,996 questions. The loader checks these counts. It does not fetch test annotations.

## 2. Obtain the video archive once

If an approved `gdown` is already available, the next command requests the authors' complete NExTVideo.zip, including unused clips. It installs nothing.

```bash
bash "$Q2" video
```

Alternatively, have the authorized operator place the [original archive](https://drive.google.com/file/d/1jTcRCrVHS66ckOUfWRb-rXdzJ52XAWQH/view) directly at `$Q2_PRIVATE/source/NExTVideo.zip` on the server via an approved transfer. For an existing approved server copy, use `cp -n -- "$ARCHIVE" "$Q2_PRIVATE/source/NExTVideo.zip"` with a fresh destination. Do not substitute features, mirrors or extracted test data. Preserve partial attempts on a quota or download failure. Review the archive origin and checksum locally on that machine. No publisher checksum has been verified here.

## 3. Build and check on CPU

```bash
bash "$Q2" build && bash "$Q2" check
```

The [builder](nextqa.py) uses the pinned 32K training subset with `$SHAREGPT4V_ROOT/data` or GRACE's default ShareGPT4V/data. It retains only the first human turn, stripping the image placeholder. It verifies disjoint train and validation IDs and unique archive member resolution, hashes all validation media and checks the frozen development set via the existing V3 loader. It takes one training question per video using the lowest SHA-256 rank over seed 42, video ID, question ID and question text. It omits answers and options. A single seed-42 generator shuffles the image pool and then sorted training video IDs. Selection skips duplicate or excluded media bytes.

Only the selected 64 training clips are extracted, under generated names. Validation is reserved solely for exclusions. The test split is unused. Byte hashes cannot establish that differently encoded clips or prior pretraining examples are independent. This reserve covers the approved NExT-QA validation population. Stop for review if other protected populations are identified.

Inspect `$Q2_PRIVATE/sample/` privately. Expect `inventory.json`, `confirmation.json`, `sampling.json`, `calibration.json` and `clips/`. Verify the 64+64 selection, 570 unique validation byte hashes, inputs and prompt construction. The check rehashes selected media, opens images, probes first and last frames on CPU, reports durations and checks the V0 export package digest and A–C extension registration. It does not prove full clip decoding, CUDA dispatch or numerical parity. Stop on missing files, changed counts, archive ambiguity, overlap, decode failure, package drift or resource concerns. No automatic substitutions.

## 4. Review and launch

```bash
bash "$Q2" review && bash "$Q2" plan
```

The review file is created once. To repeat a preview use only `bash "$Q2" plan`. Expect `phase=de`, five arms, B+C2+D, seed 42, `qualified_rtn=[]`, `minutes=3060`, `quality=development`, `scoring=true`, pooled 1 pp, all five suites 3 pp, no answer import and no training. The [Q2 supervisor](q2_runtime.py) enforces 180 minutes for D and rearms the timer for 2,880 minutes at the worker's first eligible quality call. Use the wrapper for both preview and launch. The base V3 command alone has only a single timer. Use the new printed digest. Offline acquisition and CPU preparation are outside the supervised timer. The D timer includes setup, exclusions, 128 calibration forwards, both exports, checks and both arm orders. The estimate of 62 minutes covers the ten passes with A–C-like overhead. It excludes additional calibration and export work. The limit is a ceiling with no completion guarantee.

After separate GPU approval use one idle A100-SXM4-40GB, six CPU cores and over 52 GiB available host memory. The worker cap is 48 GiB host and the lesser of 36 GiB or 90% of device memory. Retain the foreground terminal.

```bash
read -rp 'Approved idle physical A100 index > ' GPU_INDEX
read -rp 'Reviewed DE digest > ' DE_DIGEST
export GPU_INDEX DE_DIGEST
bash "$Q2" run
```

The [V3 protocol](MANUAL.md#3-second-run--v3-d-and-optional-v3-e) requires matched work, at least 1.02× both BF16 and optimized W8A16 throughput and at least 1 GiB less peak allocation than BF16 on 172 in both orders. If no deployment qualifies, E is skipped and accuracy is unknown. If a deployment qualifies, stay at the foreground prompt. The pilot scores fresh BF16 and the selected implementation of each qualified export on one question per suite. A pilot cutoff or insufficient time stops expansion. The estimate is rough. Type `STOP` to preserve the pilot if the budget is tight, or `DEVELOPMENT` only after reviewing the remaining time to score all 850 questions afresh. The 48-hour timer keeps running at the prompt. A timeout can leave D and E private without a published bundle.

Keep invalid or timed-out attempts private and separate from verified negative results. On success verify the exact printed bundle.

```bash
read -rp 'Printed bundle path > ' BUNDLE
bash "$Q2" verify "$BUNDLE"
```

Review only the curated result directory for an approved handoff. No automatic retries, commits or transfers.

## How to interpret E

Review BF16 accuracy minus each PTQ accuracy in percentage points. The 1 pp pooled and 3 pp per-suite flags never select deployments or stop scoring. Inspect paired gains and losses and 95% intervals from 10,000 seed-42 video-cluster draws. An interval entirely above a limit flags a potential QAT recovery opportunity. An interval crossing a limit, missing pairs or unresolved cutoffs leave the comparison inconclusive. Confirm a material deficit on disjoint data before proposing QAT. Do not use NExT-QA validation to tune the recipe.

An explicitly chosen `Q2_QUALITY=off` is a separate timing-only alternative with a 180-minute timeout. It requires its own review and digest. The original launcher cannot resume E independently.
