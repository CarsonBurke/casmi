"""Which checkout's `casmi` a Python process imports, decided at interpreter start (installed into the venv by
scripts/host/install_venv_hooks.sh, which `_casmi_tree.pth` imports).

The venv's editable install points at one checkout's src (the main tree's). Every worktree and every snapshot
(`.snap/<hash>`) shares that venv, so a process that doesn't set PYTHONPATH, and any `python -I` (which ignores
PYTHONPATH), would silently run the main tree's code instead of its own. This hook appends the src of the
process's own tree to sys.path instead, chosen by the first that applies:
  1. `CASMI_SRC` in the environment (read even under -I; the test suite sets it for its subprocesses);
  2. the tree holding the script run (`python path/to/x.py`, symlinks resolved as Python resolves them for
     `sys.path[0]`), unless the script sits under the tree's shared `data/` or `runs/` (scratch there belongs to no
     tree) or under the venv (`.venv/bin/pytest`, torchrun, a compile worker: the venv's tree is no choice of theirs);
  3. the tree holding the working directory, as the shell names it (`$PWD`, where it is the working directory), so
     `cd .worktrees/x/data/tmp` stays in x though the kernel's path is the main tree's `data/tmp`;
  4. the tree holding the venv (the editable install's).
A tree is a directory with `pyproject.toml` and `src/casmi/__init__.py`, found walking up the path. PYTHONPATH still
goes first where Python reads it: an explicit path wins. Chosen by the script in another tree than the working
directory's, the choice is exported as `CASMI_SRC`, so subprocesses (`sys.executable -m casmi...`, spawn and
forkserver children, which start as `-c`) run the parent's tree too. `casmi` checks at import that it was imported
from `SRC` or from an explicit PYTHONPATH entry (`casmi._check_tree`; `PYTHONPATH` is the environment's entries
made absolute here, at start, before a process can chdir). Check a process with
`python -c 'import casmi, casmi_tree; print(casmi.__file__, casmi_tree.SRC, casmi_tree.WHY)'`.
"""

from __future__ import annotations

import os
import sys

SHARED = ("data", "runs")  # a tree's links to the shared stores: scripts under them belong to no tree


def tree_of(path: str) -> str | None:
    """The tree (module docstring) holding `path`, or None."""
    d = os.path.abspath(path)
    while True:
        if os.path.isfile(os.path.join(d, "pyproject.toml")) and os.path.isfile(os.path.join(d, "src", "casmi",
                                                                                              "__init__.py")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


def _within(path: str, root: str) -> bool:
    return os.path.commonpath([path, root]) == root


def _script_tree() -> str | None:
    script = sys.argv[0] if sys.argv else ""
    if not script or script.startswith("-") or not os.path.isfile(script):
        return None
    script = os.path.realpath(script)  # Python puts the resolved script's directory first on sys.path
    if any(_within(script, os.path.realpath(p)) for p in {sys.prefix, sys.base_prefix}):
        return None
    tree = tree_of(os.path.dirname(script))
    if tree is None:
        return None
    return None if os.path.relpath(script, tree).split(os.sep)[0] in SHARED else tree


def _cwd() -> str:
    """The working directory as the shell names it (through symlinks), where `$PWD` is it."""
    cwd, pwd = os.getcwd(), os.environ.get("PWD", "")
    try:
        return pwd if pwd and os.path.isabs(pwd) and os.path.samefile(pwd, cwd) else cwd
    except OSError:
        return cwd


def choose() -> tuple[str, str]:
    """(src directory, why) of this process's tree."""
    given = os.environ.get("CASMI_SRC")
    if given:
        return os.path.abspath(given), "CASMI_SRC"
    cwd = tree_of(_cwd())
    for why, tree in (("script", _script_tree()), ("cwd", cwd), ("venv", tree_of(os.path.dirname(sys.prefix)))):
        if tree is not None:
            if why == "script" and tree != cwd:
                os.environ["CASMI_SRC"] = os.path.join(tree, "src")  # children: the parent's tree, not their cwd's
            return os.path.join(tree, "src"), why
    return "", "none"


# PYTHONPATH's entries as Python resolved them at start (relative ones against the start directory)
PYTHONPATH = () if sys.flags.ignore_environment else tuple(
    os.path.abspath(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p)
SRC, WHY = choose()
if SRC and SRC not in sys.path:
    sys.path.append(SRC)
