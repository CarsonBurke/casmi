#!/usr/bin/env bash
# Install casmi's interpreter-start hooks into every casmi venv (the main tree's and any worktree's own):
#   casmi_threads.pth  caps library thread pools per process. Libraries default to one thread per core (24) in every
#                      process; with several lines running, that oversubscribes the machine and freezes the desktop.
#                      Override per job with CASMI_THREADS=<n> (or the library's own variable). See common.md,
#                      agents.slice.
#   _casmi_tree.pth    imports casmi_tree, which puts the process's own tree's src on sys.path (its docstring), in
#                      place of the editable install's fixed path to one tree, which made worktrees, snapshots and
#                      `python -I` silently run the main tree's code. The editable install's .pth is removed; if a
#                      reinstall restores it, _casmi_tree.pth still sorts and so applies first.
# Re-run after editing either hook: the venv holds copies, so a branch checkout never changes them.
set -euo pipefail
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
root=$(dirname "$(git -C "$root" rev-parse --path-format=absolute --git-common-dir)")
here=$(cd "$(dirname "$0")" && pwd)  # the hooks of the tree this is run from
for py in "$root"/.venv/bin/python "$root"/.worktrees/*/.venv/bin/python; do
  [ -x "$py" ] || continue
  sp=$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  install -m 644 "$here/casmi_threads.pth" "$sp/casmi_threads.pth"
  install -m 644 "$here/casmi_tree.py" "$sp/casmi_tree.py"
  install -m 644 "$here/_casmi_tree.pth" "$sp/_casmi_tree.pth"
  rm -f "$sp/_editable_impl_casmi.pth"
  echo "$sp"
done
