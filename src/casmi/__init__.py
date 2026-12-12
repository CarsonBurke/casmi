"""CASMI: candidate ranking for small-molecule MS/MS."""

import os
import sys
import warnings
from pathlib import Path

from casmi import _moved

_moved.install()  # before any import of a module by its former name (`casmi._moved`), this file's own included

# By former name: it imports before and after `casmi.lab.layout move`, which runs on a tree not yet moved.
from casmi import compile_cache, numba_cache  # noqa: E402


def _check_tree() -> None:
    """Warn when this `casmi` is neither the one the venv's path hook chose for the process's tree
    (scripts/host/casmi_tree.py) nor named by PYTHONPATH (at start) or CASMI_SRC (now): a worktree, snapshot or test
    subprocess silently running another checkout's code (e.g. a restored static editable .pth, or a stray casmi
    beside a script). A process that puts its tree on sys.path itself sets the hook's `SRC` to it (the test
    conftest). Silent where the hook is not installed (a Kaggle kernel, another venv)."""
    hook = sys.modules.get("casmi_tree")
    if hook is None or not getattr(hook, "SRC", ""):
        return
    here, chosen = Path(__file__).resolve().parents[1], Path(hook.SRC).resolve()
    explicit = getattr(hook, "PYTHONPATH", None)  # the hook's record at start; an older hook keeps none
    if explicit is None:
        explicit = () if sys.flags.ignore_environment else os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if here != chosen and here not in {Path(p).resolve() for p in (*explicit, os.environ.get("CASMI_SRC")) if p}:
        warnings.warn(f"casmi is imported from {here}, but this process's tree is {chosen} (by {hook.WHY}); name the "
                      f"tree whose code should run for this command alone (CASMI_SRC=<tree>/src or "
                      f"PYTHONPATH=<tree>/src before it)", RuntimeWarning, stacklevel=2)


_check_tree()

# Every process stamps the persistent compile cache entries it uses, whichever site compiles, and compiles with the
# workers its CPU grant pays for (`casmi.compile_cache`).
compile_cache.track()
compile_cache.size_compile_pool()
# casmi's numba caches are kept by their sources' bytes, not the tree's path (`casmi.numba_cache`).
numba_cache.install()
