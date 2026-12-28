#!/usr/bin/env bash
# One explicit operator action at a time. Only "run" dispatches the GPU worker.
set -euo pipefail
umask 077
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
cd "$(dirname "$0")/../.."
action=${1:-help}
if [[ "$action" == help ]]; then
    echo 'Read integration/exp025v/NEXTQA.md. Actions: annotations, video, build, check, review, plan, run, verify.'
    exit 0
fi
if [[ "$action" != run ]]; then export CUDA_VISIBLE_DEVICES=''; fi
if [[ "$action" == verify ]]; then
    exec "${PY:?V3 Python}" -B -m integration.exp025v.v3 verify "${2:?Bundle path}"
fi
private=${Q2_PRIVATE:?Absolute private path outside Git}
[[ "$private" == /* ]] || { echo 'Expected an absolute Q2_PRIVATE path'; exit 1; }
private=$(realpath -m "$private")
[[ "$private" != "$PWD" && "$private" != "$PWD/"* ]] || exit 1
src="$private/source"
folder="$private/sample"
[[ ! -L "$src" && ! -L "$folder" ]] || exit 1
case "$action" in
    annotations)
        mkdir -m 700 "$src"
        rev=2432e9724f88ed9f40010e2989f104570a91de4e
        cd "$src"
        for file in train.csv val.csv map_vid_vidorID.json; do
            curl --fail --location --proto '=https' --show-error --silent \
                "https://raw.githubusercontent.com/doc-doc/NExT-QA/$rev/dataset/nextqa/$file" \
                --output "$file"
        done
        sha256sum train.csv val.csv map_vid_vidorID.json | tee annotations.sha256
        exit 0 ;;
    video)
        cd "$src"
        [[ ! -e NExTVideo.zip && ! -L NExTVideo.zip ]] || { echo 'Preserve existing archive'; exit 1; }
        command -v gdown >/dev/null || { echo 'Use the manual archive instructions in NEXTQA.md'; exit 1; }
        gdown 'https://drive.google.com/uc?id=1jTcRCrVHS66ckOUfWRb-rXdzJ52XAWQH' -O NExTVideo.zip
        exit 0 ;;
esac
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
quality=${Q2_QUALITY:-development}
case "$quality" in
    off) minutes=180; module=integration.exp025v.v3 ;;
    development) minutes=3060; module=integration.exp025v.q2_runtime ;;
    *) echo 'Expected off or development'; exit 2 ;;
esac
py=${PY:?Absolute isolated V3 Python path}
xp=${EXP025V_EXPORT_PY:-/raid/bgnminh/envs/exp025v-export/bin/python}
abc="$PWD/integration/exp025v/reports/v3_abc_20261227T161140_111392Z"
v0="$PWD/reproduction/LLMC/reports/exp025v/group_v0_20261227T145119_751817Z"
case "$action" in
    build)
        (cd "$src" && sha256sum -c annotations.sha256)
        exec "$py" -B -m integration.exp025v.nextqa build --source "$src" \
            --image-root "${SHAREGPT4V_ROOT:-$PWD/reproduction/GRACE/ShareGPT4V}/data" --output "$folder" ;;
    check)
        "$py" -B -m integration.exp025v.nextqa check --folder "$folder"
        (cd reproduction/LLMC && "$xp" -B - "$v0/group.json" <<'PY'
import json, sys
from experiments.exp025v.environment import inventory
from llmc.compression.quantization import SmoothQuant, IntegerQuantizer
from llmc.compression.quantization.module_utils import VllmRealQuantLinear
env = inventory('export')
print('LLMC export inventory', env)
if env['errors'] or env['package_digest'] != json.load(open(sys.argv[1]))['packages']['export']:
    raise SystemExit('Review export environment against V0')
PY
        )
        command -v cuobjdump >/dev/null
        command -v cu++filt >/dev/null
        exec "$py" -B -m integration.exp025v.v3 inspect "${EXT:?A-C extension}" \
            --sha256 1c9251c3ee0f38078e2362e5cbd43a8e26f719373af8e380739ae32872601b39 ;;
    review)
        limits=()
        if [[ "$quality" == development ]]; then
            limits=(--pooled-pp 1 --priority-pp '{"tempcompass":3,"videomme":3,"videommmu_perception":3,"videommmu_comprehension":3,"videommmu_adaptation":3}')
        fi
        exec "$py" -B -m integration.exp025v.nextqa review --folder "$folder" --export-python "$xp" \
            --quality "$quality" "${limits[@]}" ;;
    plan|run)
        args=(de --v0 "$v0" --binary "${EXT:?A-C extension}" --abc "$abc" --review "$folder/review-$quality.json"
              --calibration "$folder/calibration.json" --export-python "$xp" --minutes "$minutes")
        if [[ "$action" == plan ]]; then
            exec "$py" -B -m "$module" plan "${args[@]}"
        fi
        permissions=(--allow-calibration)
        if [[ "$quality" == development ]]; then permissions+=(--allow-scoring); fi
        exec "$py" -B -u -m "$module" run "${args[@]}" \
            --gpu "${GPU_INDEX:?Approved idle A100}" --digest "${DE_DIGEST:?Reviewed DE digest}" \
            "${permissions[@]}" ;;
    *) echo 'Unknown action. See q2.sh help'; exit 2 ;;
esac
