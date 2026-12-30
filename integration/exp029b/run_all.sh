#!/usr/bin/env bash
# EXP-029B and C share one budget and one resumable journal.
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_three.sh" --with-r10 "$@"
