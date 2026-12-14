# Transfer the completed static FastV 004 audit

13 December 2026. Run each block in Bash on the indicated machine. Use one
terminal per machine so the variables persist. Stop on any failure, unexpected
commit, unrelated staged change, or conflict. Never run the apply step after
a failed preview. Do not change a checkout used by a running job.

The expected common starting points are Distillation `e7233f0`, GRACE
`9d9d6b9` and LLMC `b765ab1`. GitHub matched those tips at inspection.
Local GRACE already contains the additional `29e9199` DART/SparseVLM commit.
The following route publishes that commit too. Use it only with approval
for those contents and the new gzip rule and handoff guide. No other pending
development files need to be published. Run the local steps once only.

## 1. Server, inspect first

From the server, check the branch and commits on all three repositories.
Only the untracked audit folder is expected in GRACE. Review the complete
bundle for confidentiality and permission to redistribute before staging,
including the compressed numeric records. Keep the manifest SHA-256 in a
separate note to compare on the local machine.

```bash
cd /raid/bgnminh/Distillation
G=reproduction/GRACE
NAME=postquant_static_004_20261213T050159_935831Z
B=reports/run_audits/$NAME
H=experiments/qat_w8a16_fastv_576_seed42/outputs/transfer_hold_004
for R in . "$G" reproduction/LLMC; do
    git -C "$R" status --short --branch
    git -C "$R" log -1 --oneline --decorate
done
git submodule status
python "$G/evaluation/audits/export_postquant_static.py" verify "$G/$B"
sha256sum "$G/$B/manifest.json"
```

If a server commit is unfamiliar, diagnose it using section 6 before continuing.
Leave the original raw experiment in place. Do not stash the untracked
compressed evidence through the old Git text filter.

## 2. Local WSL, publish the transfer fix first

From the local Distillation root, inspect the outgoing commit and the two files.
Check that the index is empty and that the remaining GRACE files are the
expected pending development work. A stash with `-u` saves tracked changes
and nonignored untracked files. It leaves ignored assets in place.

```bash
G=reproduction/GRACE
git -C "$G" status --short --branch --untracked-files=all
git -C "$G" show --stat 29e9199
git -C "$G" diff -- reports/.gitattributes evaluation/docs/README_run_audit_handoff.md
git -C "$G" diff --cached --stat
```

After review and approval, commit only the handoff files and save the rest
of GRACE temporarily. The parent documents stay in the working tree.

```bash
(
    set -eu
    cd reproduction/GRACE
    test "$(git rev-parse HEAD)" = 29e91990ee0833bc496b61292a1bc74148af5340
    git diff --cached --quiet
    git add -- reports/.gitattributes evaluation/docs/README_run_audit_handoff.md
    git diff --cached --check
    git diff --cached --stat
    git commit -m "Preserve gzipped telemetry bytes during audit transfer" -- reports/.gitattributes evaluation/docs/README_run_audit_handoff.md
    git stash push --include-untracked -m "Pending local GRACE work before static FastV 004 transfer"
    git stash show --include-untracked --stat 'stash@{0}'
    git rev-parse 'stash@{0}'
    git status --short --branch
)
```

Save the printed stash ID. Confirm the saved file list and clean GRACE status.
Preview from the parent root. Expect the two GRACE commits and the updated
GRACE pin. LLMC must stay unchanged.

```bash
bash scripts/sync_push.sh
```

After a successful, reviewed preview and explicit approval, run

```bash
bash scripts/sync_push.sh --apply
git ls-tree HEAD reproduction/GRACE reproduction/LLMC
```

## 3. Server, receive the gzip rule

The pull script needs clean children. Temporarily park only the untracked
curated folder in a fresh, ignored sibling of the original output. The commands
refuse a pre-existing holding directory. If interrupted, inspect both paths.
Do not repeat the move or recreate the export.

```bash
(
    set -eu
    cd "${G:?}"
    git diff --cached --quiet
    test -z "$(git ls-files -- "${B:?}")"
    test -d "$B"
    test ! -L "$B"
    git check-ignore -q -- "${H:?}/$NAME"
    mkdir -m 700 -- "$H"
    mv -nT -- "$B" "$H/$NAME"
    test ! -e "$B"
    python evaluation/audits/export_postquant_static.py verify "$H/$NAME"
)
```

Preview from the server Distillation root.

```bash
bash scripts/sync_pull.sh
```

After a successful preview, check the target pins against step 2. Apply
only when they match and the checkout is idle.

```bash
bash scripts/sync_pull.sh --apply
```

Once synchronization succeeds, restore the same bundle and check it.

```bash
(
    set -eu
    cd "${G:?}"
    test ! -e "${B:?}"
    test ! -L "$B"
    mv -nT -- "${H:?}/${NAME:?}" "$B"
    test ! -e "$H/$NAME"
    python evaluation/audits/export_postquant_static.py verify "$B"
    sha256sum "$B/manifest.json"
    git check-attr text eol -- "$B/qat_w8/videommmu_perception/fastv_r050/telemetry-000.jsonl.gz"
)
```

Expect the original digest, 190 verified payloads, `text: unset` and
`eol: unspecified`. Stop if any check differs.

## 4. Server, return the approved evidence only

After the full confidentiality and redistribution review, stage exactly
the bundle. Inspect the file list and verify each staged blob against the
working bytes. There should be 191 files including the manifest.

```bash
(
    set -eu
    cd "${G:?}"
    git diff --cached --quiet
    python evaluation/audits/export_postquant_static.py verify "${B:?}"
    git add -- "$B"
    git diff --cached --stat
    test "$(git ls-files -- "$B" | wc -l)" -eq 191
    test "$(git diff --cached --name-only | wc -l)" -eq 191
    while IFS= read -r -d '' file; do
        test "$(git rev-parse ":$file")" = "$(git hash-object --no-filters -- "$file")" ||
            { echo "Staged byte mismatch: $file"; exit 1; }
    done < <(git ls-files -z -- "$B")
    echo 'Verified the staged bundle bytes.'
)
```

After reviewing the staged set and approving the commit, run from the
server Distillation root

```bash
git -C "${G:?}" diff --quiet -- "${B:?}" &&
git -C "$G" commit -m "Record completed static FastV 004 audit" -- "$B" &&
bash scripts/sync_push.sh
```

Check the preview for only the new GRACE result commit and updated pin.
After explicit sync approval, run

```bash
bash scripts/sync_push.sh --apply
git ls-tree HEAD reproduction/GRACE reproduction/LLMC
```

## 5. Local WSL, receive and verify

From the local Distillation root, with the other GRACE work still saved,
preview first and compare with the pins printed by step 4.

```bash
bash scripts/sync_pull.sh
```

After a successful preview and approval, run

```bash
bash scripts/sync_pull.sh --apply
```

After success verify the transferred bytes. Compare the digest with step 1.

```bash
G=reproduction/GRACE
B=reports/run_audits/postquant_static_004_20261213T050159_935831Z
git submodule status
python3 "$G/evaluation/audits/export_postquant_static.py" verify "$G/$B"
sha256sum "$G/$B/manifest.json"
git -C "$G" stash list --format='%H %s'
```

Once the digest and verification match, apply the specific stash ID saved
in step 2. Keep the stash as a backup. Stop if application reports conflicts.

```bash
git -C "$G" stash apply SAVED_STASH_COMMIT_ID
git -C "$G" status --short --branch
```

The restored local readers can now analyze the complete bundle. Verification
on receipt covers transferred bytes. Raw artifacts remain on the server.

## 6. If a branch is ahead, behind or divergent

Stop the synchronization. Preserve the preview log and the bundle at its
current location. Run the following from the affected Distillation root
using the user-operated machine. These commands update remote tracking
information only and display each branch's unique commits.

```bash
(
    set -eu
    for R in . reproduction/GRACE reproduction/LLMC; do
        git -C "$R" fetch --no-recurse-submodules origin
        git -C "$R" status --short --branch
        git -C "$R" rev-list --left-right --count 'HEAD...@{upstream}'
        git -C "$R" log --left-right --oneline --max-count=20 'HEAD...@{upstream}'
    done
    git ls-tree HEAD reproduction/GRACE reproduction/LLMC
    git ls-tree origin/main reproduction/GRACE reproduction/LLMC
)
```

The counts are local-only then upstream-only. Two zeros mean equal tips.
Only upstream commits normally require the pull preview. Only local commits
need review before a push. Check the parent's exact pins in either case.
If either side has unexpected commits or a prior sync stopped partway, review
the logs and graph before continuing.

For **confirmed two-sided GRACE divergence only**, use the following merge
after reviewing both histories, obtaining approval, and confirming a clean
GRACE checkout with no live job. First verify that the fetched upstream
commit is exactly the intended parent pin. Stop for separate review if the
parent or LLMC also diverged or if the branch tip differs from the pin.

```bash
(
    set -eu
    G=reproduction/GRACE
    test "$(git -C "$G" branch --show-current)" = qat-int4-token-reduction
    test -z "$(git -C "$G" status --porcelain)"
    target=$(git rev-parse origin/main:reproduction/GRACE)
    test "$target" = "$(git -C "$G" rev-parse '@{upstream}')"
    git -C "$G" branch "backup/fastv004-$(date -u +%Y%m%dT%H%M%SZ)" HEAD
    git -C "$G" merge --no-ff --no-commit "$target"
    git -C "$G" diff --cached --stat
    git -C "$G" diff --cached --check
)
```

On conflicts, inspect `git -C reproduction/GRACE diff --name-only --diff-filter=U`
and stop for a file-specific resolution. Never select a whole side for the
bundle or Gitlink. For a clean reviewed merge, verify any transferred bundle
and its original manifest digest, test affected code, then with approval
run `git -C reproduction/GRACE commit -m "Merge reviewed GRACE histories for FastV 004"`.
If the parent is strictly behind and the incoming changes are only the
reviewed GRACE pin, first verify the merged child contains it, then use
`git -c submodule.recurse=false merge --ff-only origin/main` from the parent
after approval. This exceptional reconciliation retains the merged child
checkout. Resume with the parent push preview to pin that child. Never
force-push, reset, automatically initialize submodules or guess a conflict
resolution.
