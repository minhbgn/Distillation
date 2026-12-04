#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/sync_common.sh"
start push "$@"
preflight
fetch_all

section 'Push plan'
for i in 0 1 2; do
    ancestor "${REPOS[i]}" "${REMOTE[i]}" "${HEADS[i]}" || fail "${NAMES[i]} is behind or diverged from origin. Pull/reconcile first."
    check_outgoing_sizes "${REPOS[i]}" "${REMOTE[i]}" "${HEADS[i]}"
    printf '\n%s outgoing commits:\n' "${NAMES[i]}"
    git -C "${REPOS[i]}" log --oneline "${REMOTE[i]}..${HEADS[i]}"
done
# Check each outgoing parent commit's recorded child identities, not just final HEAD.
while IFS= read -r commit; do
    validate_mapping "$commit"
    for i in 1 2; do
        wanted=$(pin "$commit" "${PATHS[i-1]}")
        ancestor "${REPOS[i]}" "$wanted" "${HEADS[i]}" || fail "Outgoing parent commit $commit references unavailable/divergent ${NAMES[i]} commit $wanted"
    done
done < <(git -C "$ROOT" rev-list "${REMOTE[0]}..${HEADS[0]}")
for i in 1 2; do
    old=$(pin HEAD "${PATHS[i-1]}")
    printf '%s Gitlink: %s -> %s\n' "${NAMES[i]}" "$old" "${HEADS[i]}"
    ancestor "${REPOS[i]}" "$old" "${HEADS[i]}" || fail "Refusing to move ${NAMES[i]} Gitlink backwards or across histories."
done
if (( ! APPLY )); then
    echo 'Preview only. Use --apply to push reviewed commits and update Gitlinks.'
    exit 0
fi

section 'Push child repositories first'
for i in 1 2; do
    [[ "$(git -C "${REPOS[i]}" rev-parse HEAD)" == "${HEADS[i]}" ]] || fail 'Child HEAD changed during sync.'
    if [[ "${HEADS[i]}" != "${REMOTE[i]}" ]]; then
        git -C "${REPOS[i]}" push --recurse-submodules=no origin "HEAD:refs/heads/${BRANCHES[i]}"
    fi
    verify_remote_tip "$i" "${HEADS[i]}"
done

section 'Update parent Gitlinks only'
[[ "$(git -C "$ROOT" rev-parse HEAD)" == "${HEADS[0]}" ]] || fail 'Parent HEAD changed during sync.'
git -C "$ROOT" diff --cached --quiet || fail 'Parent staging changed during sync.'
for i in 1 2; do
    [[ "$(git -C "${REPOS[i]}" rev-parse HEAD)" == "${HEADS[i]}" ]] || fail 'Child HEAD changed during sync.'
    [[ -z "$(git -C "${REPOS[i]}" status --porcelain --ignore-submodules=none)" ]] || fail 'Child working tree changed during sync.'
done
git -C "$ROOT" add -- "${PATHS[@]}"
if ! git -C "$ROOT" diff --cached --quiet; then
    git -C "$ROOT" diff --cached --submodule=short
    git -C "$ROOT" commit -m 'Synchronize GRACE and LLMC submodule references'
fi

section 'Push parent repository last'
for i in 1 2; do verify_remote_tip "$i" "${HEADS[i]}"; done
new_head=$(git -C "$ROOT" rev-parse HEAD)
check_outgoing_sizes "$ROOT" "${REMOTE[0]}" "$new_head"
if [[ "$new_head" != "${REMOTE[0]}" ]]; then
    git -C "$ROOT" push --recurse-submodules=no origin HEAD:refs/heads/main
fi
verify_remote_tip 0 "$new_head"
verify_final
echo 'Push synchronization complete.'
