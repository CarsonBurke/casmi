#!/usr/bin/env bash
# Install the per-process thread cap (scripts/host/casmi_threads.pth) into every casmi venv. Libraries default to one
# thread per core (24) in every process; with several lines running, that oversubscribes the machine and freezes the
# desktop. Override per job with CASMI_THREADS=<n> (or the library's own variable). See common.md, agents.slice.
set -euo pipefail
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
root=$(dirname "$(git -C "$root" rev-parse --path-format=absolute --git-common-dir)")
for py in "$root"/.venv/bin/python "$root"/.worktrees/*/.venv/bin/python; do
  [ -x "$py" ] || continue
  sp=$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  install -m 644 "$root/scripts/host/casmi_threads.pth" "$sp/casmi_threads.pth"
  echo "$sp"
done
