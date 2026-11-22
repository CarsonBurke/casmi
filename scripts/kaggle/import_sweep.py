"""Import every `casmi` module of a source tree in this interpreter (the Kaggle-image venv: scripts/kaggle/kaggle_env.sh)
and report the ones that fail, with the error's last line. One fresh process per tree, so trees don't share modules.

usage: import_sweep.py SRC_DIR [SRC_DIR ...]   (each a directory holding casmi/; ahead of any inherited PYTHONPATH)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROBE = r"""
import importlib, json, pkgutil, sys, traceback
import casmi
failed = {}
names = [m.name for m in pkgutil.walk_packages(casmi.__path__, "casmi.")]
for name in names:
    try:
        importlib.import_module(name)
    except BaseException as error:
        failed[name] = traceback.format_exception_only(error)[-1].strip()[:300]
print(json.dumps({"casmi": casmi.__file__, "modules": len(names), "failed": failed}))
"""


def main() -> None:
    # numba's `cache=True` functions otherwise create __pycache__ beside their source, i.e. inside the tree; an
    # inherited NUMBA_CACHE_DIR is kept.
    with tempfile.TemporaryDirectory(prefix="import-sweep-numba-") as numba:
        for src in map(Path, sys.argv[1:]):
            path = os.pathsep.join(filter(None, (str(src), os.environ.get("PYTHONPATH"))))
            out = subprocess.run([sys.executable, "-c", PROBE], cwd=src, capture_output=True, text=True,
                                 env={"PYTHONPATH": path, "PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "",
                                      "PYTHONDONTWRITEBYTECODE": "1",
                                      "NUMBA_CACHE_DIR": os.environ.get("NUMBA_CACHE_DIR", numba)})
            if out.returncode:
                print(json.dumps({"src": str(src), "error": out.stderr[-2000:]}))
                continue
            report = json.loads(out.stdout.strip().splitlines()[-1])
            assert Path(report["casmi"]).resolve().is_relative_to(src.resolve()), report["casmi"]
            print(json.dumps({"src": str(src), **report}, indent=1))


if __name__ == "__main__":
    main()
