"""Which checkout's `casmi` a Python process imports, decided at interpreter start (installed into the venv by
scripts/host/install_venv_hooks.sh, which `_casmi_tree.pth` imports).

The venv's editable install points at one checkout's src (the main tree's). Every worktree and every snapshot
(`.snap/<hash>`) shares that venv, so a process that doesn't set PYTHONPATH, and any `python -I` (which ignores
PYTHONPATH), would silently run the main tree's code instead of its own. This hook appends the src of the
process's own tree to sys.path instead, chosen by the first that applies:
  1. `CASMI_SRC` in the environment (read even under -I);
  2. the tree holding the script run (`python path/to/x.py`, symlinks resolved as Python resolves them for
     `sys.path[0]`), unless the script sits under the tree's shared `data/` or `runs/` (scratch there belongs to no
     tree) or under the venv (`.venv/bin/pytest`, torchrun, a compile worker: the venv's tree is no choice of theirs);
  3. `CASMI_PARENT_SRC`: the src the parent process imported casmi from (every process exports its own, below), so
     `sys.executable -m casmi...` children, spawn and forkserver children (which start as `-c`) and children started
     in another directory (`cwd="data/tmp"`, which is the main tree's through a worktree's link) run the parent's code;
  4. the tree holding the working directory, as the shell names it (`$PWD`, where it is the working directory), so
     `cd .worktrees/x/data/tmp` stays in x though the kernel's path is the main tree's `data/tmp`;
  5. the tree holding the venv (the editable install's).
A tree is a directory with `pyproject.toml` and `src/casmi/__init__.py`, found walking up the path. PYTHONPATH still
goes first where Python reads it: an explicit path wins, and is what children inherit as `CASMI_PARENT_SRC`. A
child running another tree's script gets that tree (2 before 3); one meant to run another tree's code by its cwd
alone names it (CASMI_SRC or PYTHONPATH).

`casmi` checks at import that it was imported from `SRC`, from a start-time PYTHONPATH entry (`PYTHONPATH`, made
absolute here, before a process can chdir), or from what CASMI_SRC names by then (`casmi._check_tree`); a process
that puts its tree on sys.path itself (the test conftest) sets `SRC` to it. The hook never stops an interpreter
from starting: on any error it chooses the venv's tree. Check a process with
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


def _cwd() -> str | None:
    """The working directory as the shell names it (through symlinks), where `$PWD` is it; None if it was deleted."""
    try:
        cwd = os.getcwd()
    except OSError:
        return None
    pwd = os.environ.get("PWD", "")
    try:
        return pwd if pwd and os.path.isabs(pwd) and os.path.samefile(pwd, cwd) else cwd
    except OSError:
        return cwd


def choose() -> tuple[str, str]:
    """(src directory, why) of this process's tree."""
    for why, var in (("CASMI_SRC", "CASMI_SRC"), ("script", None), ("parent", "CASMI_PARENT_SRC")):
        if var is None:
            tree = _script_tree()
            if tree is not None:
                return os.path.join(tree, "src"), why
        elif os.environ.get(var):
            return os.path.abspath(os.environ[var]), why
    cwd = _cwd()
    for why, tree in (("cwd", cwd and tree_of(cwd)), ("venv", tree_of(os.path.dirname(sys.prefix)))):
        if tree is not None:
            return os.path.join(tree, "src"), why
    return "", "none"


def _imported_from() -> str:
    """The sys.path entry `import casmi` will load from (PYTHONPATH's come before SRC), or ""."""
    for entry in sys.path:
        if entry and os.path.isfile(os.path.join(entry, "casmi", "__init__.py")):
            return os.path.abspath(entry)
    return ""


def _start() -> tuple[tuple[str, ...], str, str]:
    pythonpath = () if sys.flags.ignore_environment else tuple(
        os.path.abspath(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p)
    src, why = choose()
    if src and src not in sys.path:
        sys.path.append(src)
    if imported := _imported_from():
        os.environ["CASMI_PARENT_SRC"] = imported  # for this process's children: rule 3
    return pythonpath, src, why


try:
    PYTHONPATH, SRC, WHY = _start()  # PYTHONPATH: its entries as Python resolved them at start
except Exception as error:  # noqa: BLE001 (a hook must not stop the interpreter: fall back to the venv's tree)
    _venv = tree_of(os.path.dirname(sys.prefix))
    PYTHONPATH, SRC, WHY = (), os.path.join(_venv, "src") if _venv else "", f"venv (hook failed: {error!r})"
    if SRC and SRC not in sys.path:
        sys.path.append(SRC)
