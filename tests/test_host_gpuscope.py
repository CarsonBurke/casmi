"""scripts/host/gpuscope: a GPU job's scope must land in mlq-jobs.slice with its caps, or the shared GPU-job memory
cap silently holds nothing (a host drop-in on run-*.scope moved every bare `systemd-run --scope` to agents.slice).
And the command must keep gpuscope's pid, which holds its admission entry: a pid that died at the exec would free
the job's share while it runs."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

GPUSCOPE = Path(__file__).resolve().parents[1] / "scripts/host/gpuscope"
_REPORT = ("import os, pathlib; d = pathlib.Path('/sys/fs/cgroup') / open('/proc/self/cgroup').read().split('0::')[1]"
           ".strip().lstrip('/'); print(d); print((d / 'memory.max').read_text().strip()); "
           "print((d / 'memory.high').read_text().strip()); print((d / 'memory.swap.max').read_text().strip()); "
           "print(os.getpid()); print((d / 'cpu.max').read_text().split()[0]); "
           "print(os.environ['CASMI_THREADS'], os.environ['OMP_NUM_THREADS'], os.environ['MKL_NUM_THREADS'])")


def test_scope_lands_in_the_gpu_slice_with_its_caps_under_gpuscopes_pid(tmp_path):
    if shutil.which("systemd-run") is None or subprocess.run(
            ["systemd-run", "--user", "--scope", "-q", "true"], capture_output=True).returncode != 0:
        pytest.skip("no user systemd")
    env = {"PATH": "/usr/bin:/bin", "CASMI_GPU_LEDGER": str(tmp_path), "CASMI_GPU_MEM_BUDGET": "1e6",
           "CASMI_GPU_VRAM_BUDGET": "1e6"}  # a ledger of its own, and budgets no running job can fill
    env["MKL_NUM_THREADS"] = "1"  # a caller's smaller pool is kept, a larger one capped
    env["OMP_NUM_THREADS"] = "16"
    proc = subprocess.Popen([str(GPUSCOPE), "--mem", "2G", "--vram", "0", "--threads", "3", "--", sys.executable,
                             "-c", _REPORT], stdout=subprocess.PIPE, text=True, env=env)
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0
    path, high_max, high, swap, pid, quota, *pools = out.split()
    assert "mlq-jobs.slice" in Path(path).parts and Path(path).name.startswith("casmi-gpu-")
    assert (int(high_max), int(high), int(swap)) == (2 * 2**30, (2048 - 128) * 2**20, 0)  # 128 MiB, the slack's floor
    assert int(pid) == proc.pid
    assert int(quota) == 3 * 100_000  # cpu.max over its default 100 ms period: 3 cores
    assert pools == ["3", "3", "1"]


def test_memory_high_leaves_headroom_at_the_declared_peak():
    """Under the 1.25x declaration rule a job running at its measured anon peak must sit below MemoryHigh, or it is
    throttled rather than killed and slows silently (22885)."""
    import importlib.machinery
    import importlib.util
    loader = importlib.machinery.SourceFileLoader("gpuscope", str(GPUSCOPE))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("gpuscope", loader))
    loader.exec_module(mod)
    for peak_mib in (2400, 8000, 20000):
        high = int(mod.memory_high(f"{int(peak_mib * 1.25)}M")[:-1])
        assert high >= peak_mib * 1.15
