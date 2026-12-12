"""The pre-flight's import closure (scripts/kaggle/preflight.py): what the kernel can reach in a staged tree."""

import fcntl
import importlib.util
import os
import signal
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("preflight", Path(__file__).parents[2] / "scripts/kaggle/preflight.py")
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


def tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


@pytest.fixture
def src(tmp_path):
    return tree(tmp_path, {
        "casmi/__init__.py": "",
        "casmi/serve.py": "import numpy\nfrom casmi import util\n\ndef load():\n    from casmi.heavy import train\n",
        "casmi/util.py": "from . import base\n",
        "casmi/base.py": "",
        "casmi/heavy/__init__.py": "",
        "casmi/heavy/train.py": "import casmi.optim\n",
        "casmi/optim.py": "",
        "casmi/cli.py": "def main():\n    from casmi.studies import table\n",
    })


def test_closure_follows_deferred_and_relative_imports(src):
    reach = preflight.Tree("t", (src,), ("casmi.serve",))
    # function-level `from casmi.heavy import train` reaches optim, as fserve's ftrain import does
    assert reach.closure() == ["casmi", "casmi.base", "casmi.heavy", "casmi.heavy.train", "casmi.optim",
                               "casmi.serve", "casmi.util"]
    assert reach.chain("casmi.optim") == "casmi.optim <- casmi.heavy.train <- casmi.serve:load"


def test_a_missing_module_stays_in_but_an_attribute_does_not(src):
    tree(src, {"casmi/serve.py": "from casmi.util import helper\nimport casmi.gone\n"})
    assert preflight.Tree("t", (src,), ("casmi.serve",)).closure() == ["casmi", "casmi.base", "casmi.gone",
                                                                       "casmi.serve", "casmi.util"]


def test_off_path_cuts_only_the_reviewed_function(src, monkeypatch):
    monkeypatch.setattr(preflight, "OFF_PATH", {("casmi.serve", "load", "casmi.heavy"): "reviewed",
                                                ("casmi.serve", "load", "casmi.heavy.train"): "reviewed"})
    reach = preflight.Tree("t", (src,), ("casmi.serve",))
    assert "casmi.optim" not in reach.closure()
    assert reach.cut == {("casmi.serve", "load", "casmi.heavy"), ("casmi.serve", "load", "casmi.heavy.train")}
    tree(src, {"casmi/serve.py": "def read():\n    from casmi.heavy import train\n"})  # the import moved
    assert "casmi.optim" in preflight.Tree("t", (src,), ("casmi.serve",)).closure()


def test_seed_files_and_further_roots(src, tmp_path_factory):
    bench = tree(tmp_path_factory.mktemp("bench"), {"scripts/__init__.py": "", "scripts/run.py": "import casmi.cli\n"})
    entry = tree(tmp_path_factory.mktemp("entry"), {"w1.py": "from scripts import run\n"})
    reach = preflight.Tree("t", (src, bench), (), (entry / "w1.py",))
    # casmi.studies is absent, so `table` may be its attribute: the missing package stays, its member doesn't
    assert reach.closure() == ["casmi.cli", "casmi.studies", "scripts", "scripts.run"]
    assert reach.chain("casmi.studies") == "casmi.studies <- casmi.cli:main <- scripts.run <- w1.py"


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    """A built mirror venv (stamped with the image requirements' digest) and a no-op `uv` ahead on the path, so
    `kaggle_env.sh` runs its real lock and sync logic without building or installing anything."""
    import hashlib
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").write_text("#!/bin/sh\ncat >/dev/null\n")
    (venv / "bin/python").chmod(0o755)
    req = Path(preflight.HERE) / "kaggle/image-requirements.txt"
    (venv / ".image-requirements.sha256").write_text(hashlib.sha256(req.read_bytes()).hexdigest() + "\n")
    (venv / ".image-packages.txt").write_text("numpy==2.0.0\n")
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "uv").write_text("#!/bin/sh\nexit 0\n")
    (stub / "uv").chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub}:{os.environ['PATH']}")
    monkeypatch.setattr(preflight, "VENV", venv)
    return venv


def test_the_preflight_gets_the_mirror_python_under_its_own_venv_lock(mirror):
    # kaggle_env.sh flocks the venv again; only the inherited descriptor keeps it from waiting on its parent forever
    with preflight.hold_venv() as lock:
        assert preflight.mirror_python(lock, timeout=30) == f"{mirror}/bin/python"


def test_kaggle_env_opening_the_lock_afresh_would_wait_on_the_preflight(mirror):
    # the control: without the inherited descriptor the same call blocks behind the preflight's own hold
    with preflight.hold_venv():
        proc = subprocess.Popen([preflight.HERE / "scripts/kaggle/kaggle_env.sh", mirror], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            with pytest.raises(subprocess.TimeoutExpired):
                proc.communicate(timeout=3)
        finally:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()


def test_a_venv_another_run_holds_exits_busy_at_once(mirror):
    with Path(f"{mirror}.lock").open("w") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        with pytest.raises(SystemExit) as busy, preflight.hold_venv():
            pass
    assert busy.value.code == preflight.BUSY


@pytest.mark.parametrize("compressed", [False, True])
def test_a_site_runtime_is_unpacked_once_by_its_receipts_digest(tmp_path, monkeypatch, compressed):
    import io
    import json
    import tarfile

    runtime = tmp_path / "casmi-torch-site"
    runtime.mkdir()
    with tarfile.open(runtime / "torch-site.bin", "w:gz" if compressed else "w") as tar:
        info = tarfile.TarInfo("torch/__init__.py")
        info.size = 4
        tar.addfile(info, io.BytesIO(b"x=1\n"))
    manifest = {"site": "torch-site.bin", "packages": {}}
    if compressed:
        manifest["site_codec"] = "gzip"
    (runtime / preflight.RUNTIME).write_text(json.dumps(manifest))
    (runtime / "casmi-release.json").write_text("{}")
    monkeypatch.setattr(preflight, "RUNTIMES", tmp_path / "runtimes")
    verified = []
    target = preflight.unpacked("python-unused", runtime, lambda root, what: verified.append(what))
    assert (target / "torch/__init__.py").read_bytes() == b"x=1\n" and verified == ["casmi-torch-site"]
    assert preflight.unpacked("python-unused", runtime, lambda root, what: verified.append(what)) == target
    assert verified == ["casmi-torch-site"]  # cached: neither verified nor unpacked again
    assert sorted(p.name for p in (tmp_path / "runtimes").iterdir()) == sorted([target.name, ".lock"])  # no scratch
