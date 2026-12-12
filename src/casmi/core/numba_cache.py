from __future__ import annotations

import ast
import fcntl
import functools
import hashlib
import importlib.abc
import importlib.util
import os
import pickle
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CASMI_NUMBA_CACHE") or Path.home() / ".cache/casmi/numba")
LAYOUT = "keyed-v1"


def _module_file(name: str) -> Path | None:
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
    try:
        tree = ast.parse(path.read_bytes(), str(path))
    except SyntaxError:
        return frozenset()
    package = path.relative_to(SRC).parts[:-1]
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
        for i in range(2, len(parts) + 1):
            if (f := _module_file(".".join(parts[:i]))) is not None:
                out.add(f)
    return frozenset(out)


@functools.cache
def _closure_digest(path: Path) -> str:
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
        def __init__(self, py_func, py_file):
            path = Path(py_file).resolve()
            self._py_file = py_file
            self._lineno = py_func.__code__.co_firstlineno
            self._cache_path = str(ROOT / LAYOUT / path.relative_to(SRC).with_suffix("") / _closure_digest(path))

        def get_cache_path(self):
            return self._cache_path

        @classmethod
        def from_function(cls, py_func, py_file):
            try:
                Path(py_file).resolve().relative_to(SRC / "casmi")
            except ValueError:
                return None
            return super().from_function(py_func, py_file)

    return TreeLocator


def _cache_file(base):
    class KeyedCacheFile(base):
        def save(self, key, data):
            if not Path(self._cache_path).is_relative_to(ROOT / LAYOUT):
                return super().save(key, data)
            stem = self._index_name.removesuffix(".nbi")
            token = hashlib.sha256(pickle.dumps((self._source_stamp, key), protocol=4)).hexdigest()[:24]
            name = f"{stem}.{token}.nbc"
            self._save_data(name, data)
            with open(f"{self._index_path}.lock", "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                overloads = self._load_index()
                if overloads.get(key) != name:
                    overloads[key] = name
                    self._save_index(overloads)

    return KeyedCacheFile


def _patch(caching) -> None:
    if not any(c.__name__ == "TreeLocator" for c in caching.CacheImpl._locator_classes):
        caching.CacheImpl._locator_classes.insert(0, _locator())
    if caching.IndexDataCacheFile.__name__ != "KeyedCacheFile":
        caching.IndexDataCacheFile = _cache_file(caching.IndexDataCacheFile)


class _Hook(importlib.abc.MetaPathFinder):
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
            _patch(module)
            sys.meta_path.remove(self)

        loader.exec_module = exec_module
        return spec


def install() -> None:
    caching = sys.modules.get("numba.core.caching")
    if caching is not None:
        _patch(caching)
    elif not any(isinstance(f, _Hook) for f in sys.meta_path):
        sys.meta_path.insert(0, _Hook())
