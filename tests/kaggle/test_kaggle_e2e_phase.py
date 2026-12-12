"""scripts/kaggle/e2e_phase.py: the writer kernel's setup and stages in two processes, as one run. The faults it
guards against fail quietly: a kernel whose `main` does more than setup-then-serve split anyway, the setup's state or
the mount lane's record lost between the phases, or the queue wait between them on the kernel's clock (its stamps and
the qualification's budget)."""
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT / "scripts/kaggle/e2e_phase.py"
spec = importlib.util.spec_from_file_location("e2e_phase_under_test", PHASE)
e2e_phase = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e2e_phase)

# A kernel with the release kernel's shape: a lane, a clock, `_setup` on the lane and `_serve(*setup)`.
KERNEL = '''
import json, os, sys, time
from pathlib import Path

START = time.monotonic()
OUT = Path(os.environ["FAKE_OUT"])


class Lane:
    def __init__(self):
        self.spans, self.strays = [], []

    def audit(self, event, args):
        pass

    def held(self, what):
        import contextlib

        @contextlib.contextmanager
        def hold():
            t0 = time.monotonic()
            yield
            self.spans.append((what, t0, time.monotonic()))
        return hold()


LANE = Lane()


def stamp(what):
    print(f"[{time.monotonic() - START:8.0f}s] {what}", flush=True)


def _setup():
    LANE.strays.append("/input/x")
    if "FAKE_PTH" in os.environ:  # as install_runtime's .pth: every later interpreter starts with it
        Path(os.environ["FAKE_PTH"]).write_text("import sys; sys.path.insert(0, '/runtime/site')\\n")
    time.sleep(0.3)
    return (Path("/tree/test.parquet"), {"torch": "2.9"}, None, True)


def _serve(test, runtime, check, marked):
    OUT.write_text(json.dumps({"args": [str(test), runtime, check, marked], "clock": time.monotonic() - START,
                               "spans": [s[0] for s in LANE.spans], "strays": LANE.strays,
                               "sys_path0": sys.path[0], "sys_path": sys.path, "argv": sys.argv}))


def main() -> None:
    """The docstring differs from the release's; the body is the same."""
    sys.addaudithook(LANE.audit)
    with LANE.held("setup"):
        setup = _setup()
    _serve(*setup)
'''


@pytest.fixture
def kernel(tmp_path):
    path = tmp_path / "kernel" / "kernel.py"
    path.parent.mkdir()
    path.write_text(KERNEL)
    return path


def phase(*args, env):
    return subprocess.run([sys.executable, str(PHASE), *map(str, args)], env=env, capture_output=True, text=True,
                          timeout=60)


def test_the_release_kernel_splits():
    out = subprocess.run([sys.executable, str(PHASE), "check", str(ROOT / "kaggle/writer/casmi_w1_writer.py")],
                         env={**os.environ, "CASMI_INPUT": "/nonexistent", "CASMI_TREE": "/nonexistent",
                              "CASMI_WORK": "/nonexistent"}, capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "phased", out.stderr


def test_a_kernel_whose_main_does_more_runs_whole(kernel, tmp_path):
    env = {**os.environ, "FAKE_OUT": str(tmp_path / "out.json")}
    assert phase("check", kernel, env=env).stdout.strip() == "phased"
    kernel.write_text(KERNEL.replace("    _serve(*setup)\n", "    print('between')\n    _serve(*setup)\n"))
    assert phase("check", kernel, env=env).stdout.strip() == "whole"
    refused = phase("setup", kernel, tmp_path / "state.pkl", env=env)
    assert refused.returncode != 0 and "run it whole" in refused.stderr


def test_serve_sees_the_setup_and_the_kernels_clock_without_the_wait(kernel, tmp_path):
    env = {**os.environ, "FAKE_OUT": str(tmp_path / "out.json")}
    state = tmp_path / "state.pkl"
    assert phase("setup", kernel, state, env=env).returncode == 0
    time.sleep(4)  # the queue wait for the GPU lease
    served = phase("serve", kernel, state, env=env)
    assert served.returncode == 0, served.stderr
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["args"] == ["/tree/test.parquet", {"torch": "2.9"}, None, True]
    assert out["spans"] == ["setup"] and out["strays"] == ["/input/x"]
    assert 0.3 <= out["clock"] < 3  # the setup's 0.3 s and the serve's start, not the 4 s between
    assert out["sys_path0"] == str(kernel.parent) and out["argv"] == [str(kernel)]  # as `python kernel.py` has them
    assert "setup ran 0 s in its own process, then waited 4 s for the GPU lease" in served.stdout


def test_whole_is_the_kernel_run_directly(kernel, tmp_path):
    kernel.write_text(KERNEL + "\nif __name__ == '__main__':\n    main()\n")
    env = {**os.environ, "FAKE_OUT": str(tmp_path / "out.json")}
    assert phase("whole", kernel, env=env).returncode == 0
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["spans"] == ["setup"] and out["argv"] == [str(kernel)]


@pytest.mark.parametrize("given, allowed, want", [
    (None, set(range(16)), {12, 13, 14, 15}),
    (None, {2, 3}, {2, 3}),
    ("2-3,14-15", set(range(16)), {2, 3, 14, 15}),
    ("5", set(range(16)), {5}),
])
def test_the_kernel_runs_on_kaggles_four_cpus(given, allowed, want):
    assert e2e_phase.cpus(given, allowed) == want


def test_the_docstring_is_not_part_of_the_body():
    assert e2e_phase.body(textwrap.dedent('''
        def main() -> None:
            """Words."""
            sys.addaudithook(LANE.audit)
            with LANE.held("setup"):
                setup = _setup()
            _serve(*setup)
    ''')) == e2e_phase.body(e2e_phase.MAIN)


def test_serve_keeps_the_setups_path_when_the_setup_adds_a_pth(kernel, tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    env = {**os.environ, "FAKE_OUT": str(tmp_path / "out.json"), "FAKE_PTH": str(site / "zz_runtime.pth"),
           "PYTHONPATH": str(site)}
    (site / "sitecustomize.py").write_text("import site, os; site.addsitedir(os.path.dirname(__file__))\n")
    state = tmp_path / "state.pkl"
    assert phase("setup", kernel, state, env=env).returncode == 0
    probe = subprocess.run([sys.executable, "-c", "import sys; print('/runtime/site' in sys.path)"], env=env,
                           capture_output=True, text=True)
    assert probe.stdout.strip() == "True"  # a fresh interpreter now starts with the runtime on its path
    assert phase("serve", kernel, state, env=env).returncode == 0
    assert "/runtime/site" not in json.loads((tmp_path / "out.json").read_text())["sys_path"]


def test_from_a_shell_an_e2e_refuses_a_venv_outside_its_scratch(tmp_path):
    """Run from a shell, local_e2e.sh holds its venv's lock across its GPU job's queue wait; on a shared venv, an e2e
    queued as a GPU job that waits on that lock holding its lease could keep it queued for good."""
    scratch, test, overlay = (tmp_path / n for n in ("scratch", "test", "overlay"))
    for d in (test, overlay):
        d.mkdir()
    env = {k: v for k, v in os.environ.items() if k != "MLQ_JOB_ID"} | {"VENV": str(tmp_path / "shared/venv")}
    out = subprocess.run(["bash", str(ROOT / "scripts/kaggle/local_e2e.sh"), str(scratch), str(test), str(overlay)],
                         env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 2 and "VENV must be under" in out.stderr
    assert not scratch.exists() and not (tmp_path / "shared").exists()  # refused before anything was made
