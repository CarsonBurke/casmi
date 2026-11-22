"""scripts/host/gpuscope: a GPU job's scope must land in mlq-jobs.slice with its caps, or the shared GPU-job memory
cap silently holds nothing (a host drop-in on run-*.scope moved every bare `systemd-run --scope` to agents.slice)."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

GPUSCOPE = Path(__file__).resolve().parents[1] / "scripts/host/gpuscope"
_REPORT = ("import pathlib; d = pathlib.Path('/sys/fs/cgroup') / open('/proc/self/cgroup').read().split('0::')[1]"
           ".strip().lstrip('/'); print(d); print((d / 'memory.max').read_text().strip()); "
           "print((d / 'memory.high').read_text().strip()); print((d / 'memory.swap.max').read_text().strip())")


def test_scope_lands_in_the_gpu_slice_with_its_caps():
    if shutil.which("systemd-run") is None or subprocess.run(
            ["systemd-run", "--user", "--scope", "-q", "true"], capture_output=True).returncode != 0:
        pytest.skip("no user systemd")
    out = subprocess.run([str(GPUSCOPE), "--mem", "2G", "--", sys.executable, "-c", _REPORT],
                         capture_output=True, text=True, check=True, env={"PATH": "/usr/bin:/bin"})
    path, high_max, high, swap = out.stdout.split()
    assert "mlq-jobs.slice" in Path(path).parts and Path(path).name.startswith("casmi-gpu-")
    assert (int(high_max), int(high), int(swap)) == (2 * 2**30, int(0.8 * 2 * 2**10) * 2**20, 0)
