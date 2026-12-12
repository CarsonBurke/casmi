"""Numba's on-disk cache for `casmi`'s jitted functions, kept by what they compile from rather than where the tree is.

Numba's default locator caches a function in the `__pycache__` beside its source file. A snapshot
(`scripts/omni/snap_submit.py`: a fresh copy of the tree for each new code state), a new worktree or a test's tree
starts with that directory empty, so every job compiled every jitted function it called: 13 s at the start of a
GPU-test session (2026-11-22, `test_control_and_matching_end_to_end`'s profile: kpack's packers, which every
training run also calls).

`TreeLocator` caches a function of a file under src/casmi in one user-wide directory instead, at
<ROOT>/<the file's path below src, without .py>/<digest>, where the digest is a hash of the file's bytes and of
every `casmi` module it imports, transitively (`_closure`). Numba freezes the globals a jitted function reads
(constants and other jitted functions, wherever they are defined) into its compiled code, and its own source
stamp covers the defining file alone. A cache keyed by the file alone could therefore serve code compiled against
an older constant or callee from another module. That never happened in-tree only because each snapshot started
empty. Keyed by the import closure, a hit is code compiled from the same bytes of every module the function could
have read. Within one directory numba still checks its own stamp, its version and the function's signatures.

`install` puts the locator ahead of numba's own when `numba.core.caching` is first imported (a meta path hook):
importing `casmi` does not import numba, and no environment variable reaches a subprocess that could not import
this module. A file outside src/casmi (a script) falls through to numba's locators.

ROOT is $CASMI_NUMBA_CACHE, else ~/.cache/casmi/numba. Each file's directory holds one entry per state of its import
closure, and nothing prunes them: an entry is a few hundred KB, and a directory untouched for a day can be deleted
(the cost is one recompile; a directory deleted under a process saving into it fails that save).

A test that monkeypatches a global a jitted function reads would compile the patched value into this shared cache
under the unpatched file's key. No test does today; one that needs to should point $CASMI_NUMBA_CACHE elsewhere.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import importlib.abc
import importlib.util
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]  # the tree's src/, which holds casmi/
ROOT = Path(os.environ.get("CASMI_NUMBA_CACHE") or Path.home() / ".cache/casmi/numba")


def _module_file(name: str) -> Path | None:
    """The source file of the casmi module `name` in this tree, without importing it. A former name
    (`casmi._moved`) is that module's: an import by it reaches the same file."""
    from casmi import _moved

    parts = _moved.canonical(name).split(".")
    if parts[0] != "casmi":
        return None
    base = SRC.joinpath(*parts)
    for p in (base.with_suffix(".py"), base / "__init__.py"):
        if p.is_file():
            return p
    return None


@functools.cache
def _imports(path: Path) -> frozenset[Path]:
    """The casmi modules `path` imports (any `import` or `from` statement, at any depth of the file), as files. A
    `from casmi.x import y` names casmi/x/y.py too when y is a submodule."""
    try:
        tree = ast.parse(path.read_bytes(), str(path))
    except SyntaxError:  # a module that cannot import: its bytes still key the closure, it reaches nothing
        return frozenset()
    package = path.relative_to(SRC).parts[:-1]  # the package a relative import starts from
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                up = package[: len(package) - node.level + 1]
                mod = ".".join((*up, *([node.module] if node.module else [])))
            else:
                mod = node.module or ""
            names.add(mod)
            names.update(f"{mod}.{a.name}" for a in node.names)
    out = set()
    for n in names:
        parts = n.split(".")
        for i in range(2, len(parts) + 1):  # a module's packages run their __init__ too
            if (f := _module_file(".".join(parts[:i]))) is not None:
                out.add(f)
    return frozenset(out)


@functools.cache
def _closure_digest(path: Path) -> str:
    """A hash of `path`'s bytes and those of every casmi module it reaches through imports."""
    seen, todo = set(), [path]
    while todo:
        p = todo.pop()
        if p not in seen:
            seen.add(p)
            todo.extend(_imports(p) - seen)
    h = hashlib.sha256()
    for p in sorted(seen):
        h.update(str(p.relative_to(SRC)).encode() + b"\0" + _file_digest(p) + b"\0")
    return h.hexdigest()[:20]


@functools.cache
def _file_digest(path: Path) -> bytes:
    return hashlib.sha256(path.read_bytes()).digest()


def _locator():
    from numba.core.caching import _CacheLocator, _SourceFileBackedLocatorMixin

    class TreeLocator(_SourceFileBackedLocatorMixin, _CacheLocator):
        """A casmi function's cache directory by its file's import closure (the module docstring)."""

        def __init__(self, py_func, py_file):
            path = Path(py_file).resolve()
            self._py_file = py_file
            self._lineno = py_func.__code__.co_firstlineno
            self._cache_path = str(ROOT / path.relative_to(SRC).with_suffix("") / _closure_digest(path))

        def get_cache_path(self):
            return self._cache_path

        @classmethod
        def from_function(cls, py_func, py_file):
            try:
                Path(py_file).resolve().relative_to(SRC / "casmi")
            except ValueError:
                return None
            return super().from_function(py_func, py_file)  # None when ROOT is not writable: numba's own then

    return TreeLocator


class _Hook(importlib.abc.MetaPathFinder):
    """Puts `TreeLocator` first in numba's locators as `numba.core.caching` finishes loading."""

    def find_spec(self, name, path=None, target=None):
        if name != "numba.core.caching":
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        run = loader.exec_module

        def exec_module(module):
            run(module)
            module.CacheImpl._locator_classes.insert(0, _locator())
            sys.meta_path.remove(self)

        loader.exec_module = exec_module
        return spec


def install() -> None:
    """Route casmi's numba caches through `TreeLocator`, now if numba's caching is loaded, else as it loads."""
    caching = sys.modules.get("numba.core.caching")
    if caching is not None:
        if not any(c.__name__ == "TreeLocator" for c in caching.CacheImpl._locator_classes):
            caching.CacheImpl._locator_classes.insert(0, _locator())
    elif not any(isinstance(f, _Hook) for f in sys.meta_path):
        sys.meta_path.insert(0, _Hook())
