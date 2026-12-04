#!/usr/bin/env bash
# Shared helpers. Source from sync_push.sh / sync_pull.sh.
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
REPOS=("$ROOT" "$ROOT/reproduction/GRACE" "$ROOT/reproduction/LLMC")
NAMES=(Distillation GRACE LLMC)
BRANCHES=(main qat-int4-token-reduction fyp-integration)
URLS=(https://github.com/minhbgn/Distillation.git https://github.com/minhbgn/GRACE.git https://github.com/minhbgn/LightCompress.git)
PATHS=(reproduction/GRACE reproduction/LLMC)
LIMIT=$((50 * 1024 * 1024))
REMOTE=()
HEADS=()

fail() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
section() { printf '\n=== %s ===\n' "$*"; }

start() {
    MODE=$1; shift
    case "${1:-}" in
        ''|--dry-run) APPLY=0 ;;
        --apply) APPLY=1 ;;
        *) fail "Usage: bash scripts/sync_$MODE.sh [--dry-run|--apply]" ;;
    esac
    (( $# <= 1 )) || fail "Too many arguments."
    umask 077
    LOG=$(mktemp "${TMPDIR:-/tmp}/distillation_${MODE}_XXXXXX.log")
    exec > >(tee "$LOG") 2>&1
    trap 'rc=$?; printf "\nLog: %s (exit %s)\n" "$LOG" "$rc"' EXIT
    printf 'Project: %s\nMachine: %s\nMode: %s\n' "$ROOT" "$(hostname)" "$([[ $APPLY == 1 ]] && echo APPLY || echo PREVIEW)"
}

# Only inspect; never stage or discard user files.
preflight() {
    section 'Repository checks'
    local i repo branch head
    for i in 0 1 2; do
        repo=${REPOS[i]}; branch=${BRANCHES[i]}
        [[ -d "$repo" ]] || fail "Missing $repo"
        [[ "$(git -C "$repo" rev-parse --show-toplevel)" == "$repo" ]] || fail "Wrong repository root: $repo"
        [[ "$(git -C "$repo" branch --show-current)" == "$branch" ]] || fail "${NAMES[i]} must be on $branch (not detached)."
        [[ "$(git -C "$repo" remote get-url --all origin)" == "${URLS[i]}" ]] || fail "Unexpected origin fetch URL: ${NAMES[i]}"
        [[ "$(git -C "$repo" remote get-url --push --all origin)" == "${URLS[i]}" ]] || fail "Unexpected origin push URL: ${NAMES[i]}"
        [[ "$(git -C "$repo" config --get core.hooksPath || true)" == .githooks ]] || fail "Activate .githooks in ${NAMES[i]} first."
        [[ -x "$repo/.githooks/pre-commit" ]] || fail "Missing executable pre-commit hook in ${NAMES[i]}."
        for marker in MERGE_HEAD CHERRY_PICK_HEAD REVERT_HEAD rebase-merge rebase-apply sequencer; do
            # Resolve relative Git metadata paths inside the repository.
            if (cd "$repo" && test -e "$(git rev-parse --git-path "$marker")"); then
                fail "Unfinished Git operation in ${NAMES[i]}: $marker"
            fi
        done
        git -C "$repo" diff --cached --quiet || fail "Staged changes in ${NAMES[i]}; review and commit separately first."
        if (( i > 0 )); then
            [[ -z "$(git -C "$repo" status --porcelain --ignore-submodules=none)" ]] || fail "Uncommitted changes in ${NAMES[i]}; review them first."
        fi
        head=$(git -C "$repo" rev-parse HEAD)
        HEADS[i]=$head
        printf '%s: %s (%s)\n' "${NAMES[i]}" "$head" "$branch"
    done
    # Parent local documents may remain unstaged; .gitmodules is not allowed to drift.
    git -C "$ROOT" diff --quiet -- .gitmodules || fail 'Uncommitted .gitmodules changes.'
    validate_mapping "${HEADS[0]}"
    for path in "${PATHS[@]}"; do
        [[ -n "$(git -C "$ROOT" config --local --get "submodule.$path.url" || true)" ]] || fail "Run git submodule init for $path first."
    done
    section 'Parent local changes (not automatically staged)'
    git -C "$ROOT" status --short --ignore-submodules=all
}

validate_mapping() {
    local ref=$1 j path
    for j in 0 1; do
        path=${PATHS[j]}
        [[ "$(git -C "$ROOT" config --blob "$ref:.gitmodules" --get "submodule.$path.path")" == "$path" ]] || fail "Invalid submodule path in $ref: $path"
        [[ "$(git -C "$ROOT" config --blob "$ref:.gitmodules" --get "submodule.$path.url")" == "${URLS[j+1]}" ]] || fail "Invalid submodule URL in $ref: $path"
        pin "$ref" "$path" >/dev/null
    done
    [[ "$(git -C "$ROOT" ls-tree -r "$ref" | awk '$1=="160000" {n++} END{print n+0}')" == 2 ]] || fail "Unexpected top-level submodule layout in $ref."
}

pin() {
    local oid
    oid=$(git -C "$ROOT" ls-tree "$1" -- "$2" | awk '$1=="160000" && $2=="commit" {print $3}')
    [[ -n "$oid" ]] || fail "Missing Gitlink for $2 in $1"
    printf '%s\n' "$oid"
}

fetch_all() {
    section 'Fetch remote branches (no recursive checkout)'
    local i repo branch
    for i in 0 1 2; do
        repo=${REPOS[i]}; branch=${BRANCHES[i]}
        git -C "$repo" fetch --no-recurse-submodules origin "refs/heads/$branch"
        REMOTE[i]=$(git -C "$repo" rev-parse FETCH_HEAD)
        printf '%s remote: %s\n' "${NAMES[i]}" "${REMOTE[i]}"
    done
}

ancestor() { git -C "$1" merge-base --is-ancestor "$2" "$3"; }

check_outgoing_sizes() {
    local repo=$1 from=$2 to=$3
    git -C "$repo" rev-list --objects "$from..$to" |
        git -C "$repo" cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' |
        awk -v limit="$LIMIT" '$1=="blob" && $3>limit {print "Oversized outgoing blob:", $0; bad=1} END{exit bad+0}' || fail "Outgoing history size check failed: $repo"
}

verify_remote_tip() {
    local i=$1 expected=$2 actual
    actual=$(git -C "${REPOS[i]}" ls-remote --exit-code origin "refs/heads/${BRANCHES[i]}" | awk '{print $1}')
    [[ "$actual" == "$expected" ]] || fail "Remote changed unexpectedly: ${NAMES[i]}. Fetch and review before continuing."
}

verify_final() {
    section 'Final verification'
    local i actual expected
    for i in 1 2; do
        actual=$(git -C "${REPOS[i]}" rev-parse HEAD)
        expected=$(pin HEAD "${PATHS[i-1]}")
        [[ "$actual" == "$expected" ]] || fail "Parent Gitlink mismatch: ${NAMES[i]}"
    done
    git -C "$ROOT" submodule status -- "${PATHS[@]}"
    git -C "$ROOT" status --short
    for i in 0 1 2; do
        printf '%s %s %s\n' "${NAMES[i]}" "$(git -C "${REPOS[i]}" branch --show-current)" "$(git -C "${REPOS[i]}" rev-parse HEAD)"
    done
}
