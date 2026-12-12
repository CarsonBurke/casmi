"""Every `casmi` module imports under the Kaggle image's packages, not only the project venv's.

A module that imports here but not under the image breaks the kernel's served path at run time. Before 1ccc6571, for
example, casmi.optim called torch.compile with a keyword the image's torch lacks, so every module that imported it
failed (100 of 383). The image venv comes from scripts/kaggle/kaggle_env.sh, and the wheels the kernel installs come
from the staged assets. The test runs scripts/kaggle/import_sweep.py on this tree's src, the sweep the pre-flight runs.
It skips where the venv or the assets aren't built. A pass is recorded beside the venv per hash of (source, venv, wheels),
so it costs about 14 CPU-s once per source change, in any tree, and nothing after.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parents[2]
VENV = TREE / "data/kaggle_env/venv"
WHEELS = TREE / "data/kaggle/assets/wheels"
REQUIREMENTS = TREE / "kaggle/image-requirements.txt"


def _digest(*parts: bytes) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(hashlib.sha256(part).digest())
    return h.hexdigest()[:16]


def _wheels_on_path(wheels: list[Path], python: Path) -> Path:
    """The assets' wheels unpacked once, beside the venv (which stays the bare image, as kaggle_env.sh keeps it)."""
    target = VENV.parent / f"wheels-{_digest(*(w.name.encode() for w in wheels))}"
    if not target.is_dir():
        scratch = Path(tempfile.mkdtemp(prefix=f"{target.name}.", dir=VENV.parent))
        subprocess.run([python, "-m", "pip", "install", "--no-index", "--no-deps", "-q", "--target", scratch,
                        *wheels], check=True)
        try:
            scratch.rename(target)
        except OSError:  # another run got there first
            subprocess.run(["rm", "-rf", scratch], check=True)
    return target


@pytest.mark.slow(reason="imports every casmi module in a fresh image-venv interpreter, about 14 CPU-s, "
                         "once per source change")
def test_every_module_imports_under_the_kaggle_image():
    python = VENV / "bin/python"
    wheels = sorted(WHEELS.glob("*.whl"))
    if not python.is_file() or not wheels:
        pytest.skip(f"needs {VENV} (scripts/kaggle/kaggle_env.sh) and {WHEELS} (kaggle/build_assets.py)")
    stamp = (VENV / ".image-requirements.sha256").read_text().strip()
    if stamp != hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest():
        pytest.skip(f"{VENV} predates kaggle/image-requirements.txt: rerun scripts/kaggle/kaggle_env.sh {VENV}")
    src = TREE / "src"
    sources = sorted(src.rglob("*.py"))
    key = _digest(stamp.encode(), *(w.name.encode() for w in wheels),
                  *(str(p.relative_to(src)).encode() + b"\0" + p.read_bytes() for p in sources))
    passed = VENV.parent / "import-sweep-passed" / key  # shared by every tree: a key names its source
    if passed.exists():
        return
    with open(f"{VENV}.lock", "a") as lock:  # kaggle_env.sh's: a sync mid-sweep would uninstall packages under it
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pytest.skip(f"{VENV} is in use by a local kernel run")
        path = os.pathsep.join(filter(None, (str(_wheels_on_path(wheels, python)), os.environ.get("PYTHONPATH"))))
        run = subprocess.run([python, TREE / "scripts/kaggle/import_sweep.py", src], capture_output=True, text=True,
                             env={**os.environ, "PYTHONPATH": path, "OMP_NUM_THREADS": "1"}, check=True)
    report = json.loads(run.stdout)
    assert "error" not in report, report["error"]
    assert report["modules"] > 0
    assert report["failed"] == {}, f"{len(report['failed'])} of {report['modules']} modules fail under the image:\n" + \
        "\n".join(f"  {m}: {e}" for m, e in sorted(report["failed"].items()))
    passed.parent.mkdir(exist_ok=True)
    passed.touch()
