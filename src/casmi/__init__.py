import os
import sys
import warnings
from pathlib import Path

from casmi import _moved

_moved.install()

from casmi import compile_cache, numba_cache  # noqa: E402


def _check_tree() -> None:
    hook = sys.modules.get("casmi_tree")
    if hook is None or not getattr(hook, "SRC", ""):
        return
    here, chosen = Path(__file__).resolve().parents[1], Path(hook.SRC).resolve()
    explicit = getattr(hook, "PYTHONPATH", None)
    if explicit is None:
        explicit = () if sys.flags.ignore_environment else os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if here != chosen and here not in {Path(p).resolve() for p in (*explicit, os.environ.get("CASMI_SRC")) if p}:
        warnings.warn(f"casmi is imported from {here}, but this process's tree is {chosen} (by {hook.WHY}); name the "
                      f"tree whose code should run for this command alone (CASMI_SRC=<tree>/src or "
                      f"PYTHONPATH=<tree>/src before it)", RuntimeWarning, stacklevel=2)


_check_tree()

compile_cache.track()
compile_cache.size_compile_pool()
numba_cache.install()
