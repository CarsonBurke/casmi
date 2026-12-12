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

GPUSCOPE = Path(__file__).resolve().parents[2] / "scripts/host/gpuscope"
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
    assert (int(high_max), int(high), int(swap)) == (2 * 2**30, (2048 - 128) * 2**20, 0)  # 128 MiB, the slack's floor
    assert int(pid) == proc.pid
    # and tests/conftest.py takes a run in this scope for one admitted to the card: its GPU tests run
    assert path.rpartition("/")[2].startswith(load().SCOPE_PREFIX)
    conftest = next(m for m in list(sys.modules.values())
                    if Path(getattr(m, "__file__", None) or "/").resolve() == GPUSCOPE.parents[2] / "tests/conftest.py")
    assert conftest.gpu_admitted({}, f"0::{path.removeprefix('/sys/fs/cgroup')}\n")
    assert not conftest.gpu_admitted({}, "0::/user.slice/user-1000.slice/user@1000.service/app.slice/run-u7.scope\n")
    assert conftest.gpu_admitted({"MLQ_JOB_ID": "7"}, "")


def load():
    import importlib.machinery, importlib.util
    loader = importlib.machinery.SourceFileLoader("gpuscope", str(GPUSCOPE))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("gpuscope", loader))
    loader.exec_module(mod)
    return mod


def test_a_bad_flag_prints_the_usage_not_a_traceback():
    """argparse %-formats a usage, and the docstring holds a "%": as the usage it turned every argument error into
    "TypeError: %o requires an integer"."""
    out = subprocess.run([str(GPUSCOPE), "--mem", "2G", "--vram", "0", "--bogus", "--", "true"], capture_output=True, text=True)
    assert out.returncode == 2 and "Traceback" not in out.stderr
    assert out.stderr.startswith("usage: gpuscope --mem SIZE --vram GIB") and "unrecognized arguments: --bogus" in out.stderr
    out = subprocess.run([str(GPUSCOPE), "--help", "--", "true"], capture_output=True, text=True)
    assert out.returncode == 0 and "about 19% of headroom" in out.stdout


def test_memory_high_leaves_headroom_at_the_declared_peak():
    """Under the 1.25x declaration rule a job running at its measured anon peak must sit below MemoryHigh, or it is
    throttled rather than killed and slows silently (22885)."""
    mod = load()
    for peak_mib in (2400, 8000, 20000):
        high = int(mod.memory_high(f"{int(peak_mib * 1.25)}M")[:-1])
        assert high >= peak_mib * 1.15


def test_declarations_may_come_from_the_environment_and_do_not_reach_the_command(monkeypatch):
    """snap_submit passes them so, to keep them out of mlq's history key (the job's argv). A flag still wins, and the
    command does not inherit them: a gpuscope it runs declares its own."""
    mod = load()
    seen = {}

    def execvp(file, argv):
        seen["argv"], seen["env"] = argv, dict(os.environ)
        raise SystemExit(0)

    checked = []
    monkeypatch.setattr(mod.admission, "undeclared", lambda mib, cap: checked.append(mib))
    monkeypatch.setattr(mod.admission, "clamp_cpus", lambda env: None)
    monkeypatch.setattr(mod.os, "execvp", execvp)
    monkeypatch.setenv("MLQ_ADMISSION", "controlled")
    for var, value in (("CASMI_GPUSCOPE_MEM", "6G"), ("CASMI_GPUSCOPE_VRAM", "3"), ("CASMI_GPUSCOPE_TIME_LIMIT", "35m")):
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(sys, "argv", ["gpuscope", "--", "true"])
    with pytest.raises(SystemExit):
        mod.main()
    assert checked == [6144] and seen["argv"] == ["true"]
    assert not any(k.startswith("CASMI_GPUSCOPE_") for k in seen["env"])
    monkeypatch.setenv("CASMI_GPUSCOPE_MEM", "6G")
    monkeypatch.setenv("CASMI_GPUSCOPE_VRAM", "3")
    monkeypatch.setattr(sys, "argv", ["gpuscope", "--mem", "2G", "--", "true"])
    with pytest.raises(SystemExit):
        mod.main()
    assert checked[-1] == 2048
    for var in ("CASMI_GPUSCOPE_MEM", "CASMI_GPUSCOPE_VRAM", "CASMI_GPUSCOPE_TIME_LIMIT"):
        monkeypatch.delenv(var, raising=False)
    out = subprocess.run([str(GPUSCOPE), "--", "true"], capture_output=True, text=True,
                         env={k: v for k, v in os.environ.items() if not k.startswith("CASMI_GPUSCOPE_")})
    assert out.returncode == 2 and "the following arguments are required: --mem, --vram" in out.stderr
