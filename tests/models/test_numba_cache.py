"""`casmi.numba_cache`: casmi's jitted functions cache by their import closure's bytes in one user-wide directory, so
a second process (another snapshot of the same code) loads what the first compiled, and an edit to a module the
function's file imports moves it to a fresh entry. CPU only."""

import json
import os
import subprocess
import sys
from pathlib import Path

from casmi import numba_cache

PROBE = """
import json, sys
import casmi.e2s.kpack as kp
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
    assert rel.parent == Path("casmi/models/e2s/kpack") and rel.name == numba_cache._closure_digest(kpack.resolve())
    assert _probe(env)["path"] == got["path"]  # another process, the same entry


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

    def digest():  # as a fresh process computes it
        numba_cache._imports.cache_clear()
        numba_cache._file_digest.cache_clear()
        return numba_cache._closure_digest.__wrapped__(src / "casmi/sub/fn.py")

    before = digest()
    (src / "casmi/other.py").write_text("X = 2\n")  # outside the closure
    assert digest() == before
    (src / "casmi/consts.py").write_text("K = 4\n")  # two imports away
    assert digest() != before
    assert numba_cache._imports.__wrapped__(src / "casmi/sub/fn.py") == {
        src / "casmi/sub/__init__.py", src / "casmi/sub/helper.py"}
