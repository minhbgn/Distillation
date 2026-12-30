#!/usr/bin/env bash
# Operator entry point for the three full-context evaluations. One BF16 pass.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
umask 077
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
action=${1:-plan}
case "$action" in
    plan|run|score|verify) ;;
    *) echo 'Usage: bash integration/exp029b/run_three.sh [plan|run|score|verify]' >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    echo 'Expected one action only.' >&2
    exit 2
fi
if [[ -z ${PY:-} ]]; then
    read -r -p 'Absolute isolated Q2 Python path > ' PY
fi
module=integration.exp029b.run
name=exp029b_three_850_01
digest=efc218f69ae55fe3ed2ad82aa250fe9b3946a7f0c0e8b36566e50c522446cdcd
mode=(--hours 18)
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
