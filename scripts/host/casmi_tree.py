from __future__ import annotations

import os
import sys

SHARED = ("data", "runs")


def tree_of(path: str) -> str | None:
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
    script = os.path.realpath(script)
    if any(_within(script, os.path.realpath(p)) for p in {sys.prefix, sys.base_prefix}):
        return None
    tree = tree_of(os.path.dirname(script))
    if tree is None:
        return None
    return None if os.path.relpath(script, tree).split(os.sep)[0] in SHARED else tree


def _cwd() -> str | None:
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
        os.environ["CASMI_PARENT_SRC"] = imported
    return pythonpath, src, why


try:
    PYTHONPATH, SRC, WHY = _start()
except Exception as error:  # noqa: BLE001 (a hook must not stop the interpreter: fall back to the venv's tree)
    _venv = tree_of(os.path.dirname(sys.prefix))
    PYTHONPATH, SRC, WHY = (), os.path.join(_venv, "src") if _venv else "", f"venv (hook failed: {error!r})"
    if SRC and SRC not in sys.path:
        sys.path.append(SRC)
