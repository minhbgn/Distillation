#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/sync_common.sh"
start pull "$@"
preflight
fetch_all

section 'Pull plan (parent pins, not latest child tips)'
ancestor "$ROOT" "${HEADS[0]}" "${REMOTE[0]}" || fail 'Parent has local-only or divergent commits. Review before pulling.'
validate_mapping "${REMOTE[0]}"
TARGETS=("${REMOTE[0]}")
for i in 1 2; do
    wanted=$(pin "${REMOTE[0]}" "${PATHS[i-1]}")
    ancestor "${REPOS[i]}" "$wanted" "${REMOTE[i]}" || fail "${NAMES[i]} pin is not reachable from its fetched development branch."
    ancestor "${REPOS[i]}" "${HEADS[i]}" "$wanted" || fail "${NAMES[i]} is ahead of or diverged from the parent pin. Review before pulling."
    TARGETS[i]=$wanted
    printf '%s: %s -> %s (remote branch tip %s)\n' "${NAMES[i]}" "${HEADS[i]}" "$wanted" "${REMOTE[i]}"
done
printf 'Distillation: %s -> %s\n' "${HEADS[0]}" "${TARGETS[0]}"
if (( ! APPLY )); then
    echo 'Preview only. Use --apply to fast-forward to the parent and its pinned children.'
    exit 0
fi

section 'Fast-forward parent first (no recursive checkout)'
[[ "$(git -C "$ROOT" rev-parse HEAD)" == "${HEADS[0]}" ]] || fail 'Parent HEAD changed during sync.'
git -C "$ROOT" diff --cached --quiet || fail 'Parent staging changed during sync.'
if [[ "${HEADS[0]}" != "${TARGETS[0]}" ]]; then
    git -C "$ROOT" -c submodule.recurse=false merge --ff-only "${TARGETS[0]}"
fi

section 'Fast-forward existing child branches to pinned commits'
for i in 1 2; do
    [[ "$(git -C "${REPOS[i]}" rev-parse HEAD)" == "${HEADS[i]}" ]] || fail 'Child HEAD changed during sync.'
    [[ -z "$(git -C "${REPOS[i]}" status --porcelain --ignore-submodules=none)" ]] || fail 'Child working tree changed during sync.'
    if [[ "${HEADS[i]}" != "${TARGETS[i]}" ]]; then
        git -C "${REPOS[i]}" -c submodule.recurse=false merge --ff-only "${TARGETS[i]}"
    fi
done
verify_final
echo 'Pull synchronization complete.'
