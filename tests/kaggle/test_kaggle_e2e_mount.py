"""The staged files keep their modes when a job dies with private read-only mounts."""

import subprocess
import sys
from pathlib import Path

import pytest

MOUNT = Path(__file__).resolve().parents[2] / "scripts/kaggle/e2e_mount.py"


def test_private_mount_views_do_not_change_source_modes(tmp_path, monkeypatch):
    import shutil

    if not shutil.which("bwrap"):
        pytest.skip("bubblewrap is unavailable")
    probe = subprocess.run(["bwrap", "--bind", "/", "/", "--", "true"], capture_output=True)
    if probe.returncode:
        pytest.skip(probe.stderr.decode())
    source = tmp_path / "dataset"
    source.mkdir()
    member = source / "spectrum.txt"
    member.write_text("original")
    before = member.stat().st_mode
    mount = tmp_path / "input"
    mount.mkdir()
    link = mount / "data"
    link.symlink_to(source, target_is_directory=True)
    monkeypatch.setenv("CASMI_INPUT", str(mount))
    command = [sys.executable, "-c", """
import errno, os, pathlib, signal, sys
p = pathlib.Path(sys.argv[1])
assert p.read_text() == "original"
try:
    p.write_text("changed")
except OSError as e:
    assert e.errno == errno.EROFS, e
else:
    raise AssertionError("the child wrote to the mount")
print("protected", flush=True)
os.kill(os.getpid(), signal.SIGKILL)
""", str(link / member.name)]
    run = subprocess.run([sys.executable, str(MOUNT), *command], capture_output=True, text=True, timeout=30)
    assert run.stdout.strip() == "protected", run.stderr
    assert run.returncode in (-9, 137)
    assert member.stat().st_mode == before
    assert member.read_text() == "original"
    member.write_text("after")
