#!/usr/bin/env bash
# One pinned overnight plan. Other retentions need their own plan and journal.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
umask 077
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
action=${1:-plan}
if (( $# > 1 )) || [[ ! $action =~ ^(preview|plan|run|score|verify)$ ]]; then
    echo 'Usage: bash integration/exp029d/run_r5.sh [preview|plan|run|score|verify]' >&2
    exit 2
fi
if [[ -z ${PY:-} ]]; then
    read -r -p 'Absolute isolated Q2 Python path > ' PY
fi
name=exp029d_r5_850_01
digest=fb637a245f5e8f1cc1240c43bd106bf50dc30b51757983f29dbbc80fac68da49
run=("${PY:?}" -B -m integration.exp029d.run)
mode=(--retention 0.05)
journal=(--name "$name" --digest "$digest")
case "$action" in
    verify) exec "${run[@]}" verify "integration/exp029d/reports/$name" ;;
    preview) exec "${run[@]}" preview "${mode[@]}" ;;
    score) exec "${run[@]}" score "${mode[@]}" "${journal[@]}" ;;
esac
if [[ -z ${EXT:-} ]]; then
    read -r -p 'Absolute trusted Q2 vllm_C.so path > ' EXT
fi
packs=${PACKS:-"$PWD/integration/exp025v/outputs/v3_de_20261228T145943_138930Z/llmc"}
assets=(--binary "${EXT:?}" --packs "$packs")
if [[ $action == plan ]]; then
    exec "${run[@]}" plan "${mode[@]}" "${assets[@]}"
fi
exec "${run[@]}" run "${mode[@]}" "${assets[@]}" "${journal[@]}" --allow-video
