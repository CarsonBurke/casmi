import json
import os
import subprocess
import sys
from pathlib import Path

from casmi.core import numba_cache

PROBE = """
import json, sys
import casmi.models.e2s.kpack as kp
from numba.core.caching import CacheImpl
f = next(v for v in vars(kp).values() if hasattr(v, "py_func") and v.py_func.__module__ == kp.__name__
         and type(v._cache).__name__ == "FunctionCache")
print(json.dumps({"locator": type(f._cache._impl.locator).__name__, "path": f._cache._cache_path,
                  "first": CacheImpl._locator_classes[0].__name__}))
"""


def _probe(env):
    out = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_casmi_functions_cache_under_the_root_by_their_import_closure(tmp_path):
    env = os.environ | {"CASMI_NUMBA_CACHE": str(tmp_path), "PYTHONPATH": str(numba_cache.SRC)}
    got = _probe(env)
    assert got["first"] == "TreeLocator" and got["locator"] == "TreeLocator"
    rel = Path(got["path"]).relative_to(tmp_path)
    kpack = numba_cache.SRC / "casmi/models/e2s/kpack.py"
    assert rel.parent == Path(numba_cache.LAYOUT, "casmi/models/e2s/kpack") and rel.name == numba_cache._closure_digest(kpack.resolve())
    assert _probe(env)["path"] == got["path"]


def test_the_digest_follows_every_module_the_file_reaches(tmp_path, monkeypatch):
    src = tmp_path / "src"
    (src / "casmi/sub").mkdir(parents=True)
    for f in ("casmi/__init__.py", "casmi/sub/__init__.py"):
        (src / f).write_text("")
    (src / "casmi/consts.py").write_text("K = 3\n")
    (src / "casmi/sub/helper.py").write_text("from casmi.consts import K\n")
    (src / "casmi/sub/fn.py").write_text("from . import helper\nimport numpy\n")
    (src / "casmi/other.py").write_text("X = 1\n")
    monkeypatch.setattr(numba_cache, "SRC", src)

    def digest():
        numba_cache._imports.cache_clear()
        numba_cache._file_digest.cache_clear()
        return numba_cache._closure_digest.__wrapped__(src / "casmi/sub/fn.py")

    before = digest()
    (src / "casmi/other.py").write_text("X = 2\n")
    assert digest() == before
    (src / "casmi/consts.py").write_text("K = 4\n")
    assert digest() != before
    assert numba_cache._imports.__wrapped__(src / "casmi/sub/fn.py") == {
        src / "casmi/sub/__init__.py", src / "casmi/sub/helper.py"}


def _race(caching, path):
    first, second = (caching.IndexDataCacheFile(str(path), "m.f-1.py312", (1.0, 10)) for _ in range(2))
    stale = second._load_index()
    second._load_index = lambda: dict(stale)
    write = first._save_data

    def interleaved(name, data):
        second.save(("F",), b"f-code")
        write(name, data)

    first._save_data = interleaved
    first.save(("C",), b"c-code")
    return caching.IndexDataCacheFile(str(path), "m.f-1.py312", (1.0, 10))


def test_writers_that_race_on_one_index_keep_each_overload_with_its_own_code(tmp_path, monkeypatch):
    from numba.core import caching

    monkeypatch.setattr(numba_cache, "ROOT", tmp_path)
    numba_cache.install()
    path = tmp_path / numba_cache.LAYOUT / "f"
    path.mkdir(parents=True)
    reader = _race(caching, path)
    assert reader.load(("F",)) == b"f-code" and reader.load(("C",)) == b"c-code"
    stock = tmp_path / "stock"
    stock.mkdir()
    assert _race(caching, stock).load(("F",)) == b"c-code"
