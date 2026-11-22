"""scripts/host/gpuscope: a GPU job's scope must land in mlq-jobs.slice with its caps, or the shared GPU-job memory
cap silently holds nothing (a host drop-in on run-*.scope moved every bare `systemd-run --scope` to agents.slice).
And the command must keep gpuscope's pid, which holds its admission entry: a pid that died at the exec would free
the job's share while it runs."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

GPUSCOPE = Path(__file__).resolve().parents[1] / "scripts/host/gpuscope"
_REPORT = ("import os, pathlib; d = pathlib.Path('/sys/fs/cgroup') / open('/proc/self/cgroup').read().split('0::')[1]"
           ".strip().lstrip('/'); print(d); print((d / 'memory.max').read_text().strip()); "
           "print((d / 'memory.high').read_text().strip()); print((d / 'memory.swap.max').read_text().strip()); "
           "print(os.getpid())")


def test_scope_lands_in_the_gpu_slice_with_its_caps_under_gpuscopes_pid(tmp_path):
    if shutil.which("systemd-run") is None or subprocess.run(
            ["systemd-run", "--user", "--scope", "-q", "true"], capture_output=True).returncode != 0:
        pytest.skip("no user systemd")
    env = {"PATH": "/usr/bin:/bin", "CASMI_GPU_LEDGER": str(tmp_path), "CASMI_GPU_MEM_BUDGET": "1e6",
           "CASMI_GPU_VRAM_BUDGET": "1e6"}  # a ledger of its own, and budgets no running job can fill
    proc = subprocess.Popen([str(GPUSCOPE), "--mem", "2G", "--vram", "0", "--", sys.executable, "-c", _REPORT],
                            stdout=subprocess.PIPE, text=True, env=env)
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0
    path, high_max, high, swap, pid = out.split()
    assert "mlq-jobs.slice" in Path(path).parts and Path(path).name.startswith("casmi-gpu-")
    assert (int(high_max), int(high), int(swap)) == (2 * 2**30, int(0.8 * 2 * 2**10) * 2**20, 0)
    assert int(pid) == proc.pid
