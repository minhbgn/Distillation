#!/usr/bin/env bash
# Shared operator entry point. The combined plan always includes the three full controls.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
umask 077
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
module=integration.exp029b.run
if [[ ${1:-} == --with-r10 ]]; then
    shift
    name=exp029bc_full_r10_850_01
    digest=2472140c05d1093529d76b5d384dc03673cff2a1152c8560df9c5597619d89f7
    mode=(--hours 24 --with-r10)
else
    name=exp029b_three_850_01
    digest=832b3f2b5302f11f9c4f9f686fe39f01994c521243940e8a4d395b5e9684f00c
    mode=(--hours 18)
fi
action=${1:-plan}
case "$action" in
    plan|run|score|verify) ;;
    *) echo 'Usage: bash integration/exp029b/run_three.sh [--with-r10] [plan|run|score|verify]' >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    echo 'Expected one action only.' >&2
    exit 2
fi
if [[ -z ${PY:-} ]]; then
    read -r -p 'Absolute isolated Q2 Python path > ' PY
fi
journal=(--name "$name" --digest "$digest")
if [[ "$action" == verify ]]; then
    exec "${PY:?}" -B -m "$module" verify "integration/exp029b/reports/$name"
fi
if [[ "$action" == score ]]; then
    exec "${PY:?}" -B -m "$module" score "${mode[@]}" "${journal[@]}"
fi
if [[ -z ${EXT:-} ]]; then
    read -r -p 'Absolute trusted Q2 vllm_C.so path > ' EXT
fi
packs=${PACKS:-"$PWD/integration/exp025v/outputs/v3_de_20261228T145943_138930Z/llmc"}
assets=(--binary "${EXT:?}" --packs "$packs")
if [[ "$action" == plan ]]; then
    exec "${PY:?}" -B -m "$module" plan "${mode[@]}" "${assets[@]}"
fi
exec "${PY:?}" -B -m "$module" run "${mode[@]}" "${assets[@]}" "${journal[@]}" --allow-video
