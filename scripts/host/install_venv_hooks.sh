#!/usr/bin/env bash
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
