# Q2 · Prepare the V3-D calibration sample

**Approved Q2 procedure.** Use the [NExT-QA acquisition, exclusion and launch handoff](NEXTQA.md) for the 64+64 sample. The instructions below describe the generic input route.

The first private JSON search returned zero matches in the locations checked. The [V3 launcher](MANUAL.md#3-second-run--v3-d-and-optional-v3-e) consumes an existing ledger. The [CPU builder](prepare_calibration.py) creates one from approved local inputs. It leaves the source-bound V3 files and A–C evidence unchanged.

## Locate candidate sources

Run this metadata check from the server in Bash. It needs no synchronization or GPU. Keep private paths on that machine.

```bash
cd /raid/bgnminh/Distillation || exit
G="$PWD/reproduction/GRACE"
SUBSET="$G/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/subset.json"
IMAGES="${SHAREGPT4V_ROOT:-$G/ShareGPT4V}/data"
for item in "$SUBSET" "$IMAGES" "$G/evaluation/video_benchmarks"; do
    if test -r "$item"; then echo "Readable $item"; else echo "Missing or unreadable $item"; fi
done
find /raid/bgnminh -maxdepth 2 -type d \
    \( -iname '*video*' -o -iname '*train*' -o -iname '*dataset*' -o -iname '*calib*' \) -print
find /raid/bgnminh -maxdepth 3 -type f \
    \( -iname '*holdout*' -o -iname '*held*out*' -o -iname '*confirmation*' -o -iname '*calib*.json' \) -print
```

These are search hints. A missing match cannot establish absence elsewhere. The documented GRACE video benchmarks are evaluation assets. Keep all existing development and reserved confirmation media out of calibration. Do not assign unselected benchmark clips to training by default.

## Agree on the inputs first

- One image option is the prior 32,768-record GRACE training subset with the current ShareGPT4V data root. The builder ignores historical machine paths, takes the first human turn and removes the image placeholder. This reuses previous QAT training inputs. Review this choice and the source identity first.
- Provide a separate authorized training video pool. Use an ordered private JSON array of objects with exactly `path` (absolute local filename) and `prompt` (plain user request without answer or media marker). The same format is available for an alternative image pool by omitting `--image-root`. Supply enough eligible files for 64 distinct byte hashes per kind. Review source, split, license, media types and prompts. A free-text answer inside a prompt cannot be detected reliably.
- Provide a complete, nonempty private JSON array of lowercase SHA-256 hashes of held-out media bytes. Verify against the authoritative reserve inventory. Do not use question IDs, filenames, dummy digests or the development inventory in its place. If the reserve has not been defined, agree on it before proceeding.
- Obtain permission to read these inputs and the pinned 850 development questions and media. The builder reuses the worker's offline prompt and media checks. It hashes video bytes, including temporary extraction of archived clips. Allow private scratch space. It cannot detect near-duplicates, omitted holdouts or unrecorded training overlap.

## Build after review and synchronization

Use the isolated V3 Python on the asset machine after the parent changes have been reviewed and synchronized. Preserve the shell variables above. No model loading, extension, predictions or scoring are needed. Use a new directory outside Git with an existing private parent.

```bash
read -rp 'Approved video pool JSON > ' VIDEOS
read -rp 'Complete confirmation hashes JSON > ' HOLDOUT
read -rp 'Fresh private output directory > ' DEST
CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 "${PY:?V3 Python}" -B \
  -m integration.exp025v.prepare_calibration \
  --images "${SUBSET:?}" --image-root "${IMAGES:?}" --videos "${VIDEOS:?}" \
  --confirmation "${HOLDOUT:?}" --output "${DEST:?}" &&
  CAL="$DEST/calibration.json" && sha256sum "$DEST/sampling.json" "$CAL"
```

Stop on any failure. Preserve partial attempts. The builder shuffles the two input lists in order with one seed-42 generator, skips duplicate and excluded byte hashes and writes 64 images followed by 64 videos. The ledger binds the private sampling record by file hash. Review both files privately, including input hashes, selected prompts, video durations, permissions and exclusion coverage. Keep the inputs, both JSON files and all media off Git. The GPU worker rechecks media bytes.

For the [combined launch](MANUAL.md#3-second-run--v3-d-and-optional-v3-e), the user selected `quality=development`. The [Q2 wrapper](NEXTQA.md) sets separate 3-hour and 48-hour ceilings. The 1 pp pooled and 3 pp per-suite limits flag results for review only. No qualifying deployment means no scoring. After a clean five-question pilot, review the time projection and remaining ceiling. Enter `DEVELOPMENT` only to approve all 850 fresh questions, or `STOP` to retain the pilot. The timer continues at the prompt.
