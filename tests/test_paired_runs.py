"""Tiny subprocess fixtures for paired-track ordering, isolation and complete cleanup."""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

from casmi.studies.paired_runs import read_plan

MARK = """
import json, os, sys, time
from pathlib import Path
start = time.monotonic()
time.sleep(float(sys.argv[2]))
Path(sys.argv[1]).write_text(json.dumps({'start': start, 'end': time.monotonic()}))
print(os.environ.get('PAIRED_TEST_VALUE', ''), flush=True)
print(sys.argv[3] if len(sys.argv) > 3 else '', file=sys.stderr, flush=True)
"""
GRANDCHILD = """
import os, signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
signal.signal(signal.SIGINT, signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(os.getpid()))
while True: time.sleep(.05)
"""
IGNORE = f"""
import os, signal, subprocess, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
signal.signal(signal.SIGINT, signal.SIG_IGN)
if len(sys.argv) > 2:
    subprocess.Popen([sys.executable, '-c', {GRANDCHILD!r}, sys.argv[2]], start_new_session=True)
Path(sys.argv[1]).write_text(str(os.getpid()))
while True: time.sleep(.05)
"""


def command(name, script, *args, env=None):
    return {"name": name, "argv": [sys.executable, "-c", script, *map(str, args)], "env": env or {}}


def plan_file(tmp_path, cpu, gpu, deadline=5):
    out = tmp_path / "paired logs"
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"cpu": cpu, "gpu": gpu, "out": str(out), "deadline_seconds": deadline}))
    return path, out


def argv(plan):
    return [sys.executable, "-m", "casmi.studies.paired_runs", "--plan", str(plan)]


def wait_for(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("subprocess fixture did not become ready")
        time.sleep(.01)


def assert_gone(paths):
    for path in paths:
        assert path.exists(), f"fixture never launched: {path}"
        pid = int(path.read_text())
        assert not Path(f"/proc/{pid}").exists(), f"child or zombie remains: {pid}"


def cleanup(process, paths):
    for path in paths:
        if path.exists():
            with suppress(ProcessLookupError):
                os.kill(int(path.read_text()), signal.SIGKILL)
    if process.poll() is None:
        process.kill()
    process.communicate(timeout=3)


def test_tracks_overlap_but_each_track_is_serial_and_status_is_atomic(tmp_path):
    markers = {name: tmp_path / f"{name}.json" for name in ("c0", "c1", "g0", "g1")}
    literal = f"$(touch {tmp_path / 'must-not-exist'})"
    cpu = [command("CPU / first", MARK, markers["c0"], .25, literal, env={"PAIRED_TEST_VALUE": "explicit"}),
           command("CPU second", MARK, markers["c1"], .15)]
    gpu = [command("GPU first", MARK, markers["g0"], .25), command("GPU second", MARK, markers["g1"], .15)]
    plan, out = plan_file(tmp_path, cpu, gpu)
    process = subprocess.Popen(argv(plan), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    observed = 0
    while process.poll() is None:
        status = out / "status.json"
        if status.exists():
            assert set(json.loads(status.read_text())["tracks"]) == {"cpu", "gpu"}
            observed += 1
        time.sleep(.005)
    stdout, stderr = process.communicate(timeout=2)
    assert process.returncode == 0, (stdout, stderr)
    assert observed > 1
    timing = {name: json.loads(path.read_text()) for name, path in markers.items()}
    assert timing["c0"]["end"] <= timing["c1"]["start"]
    assert timing["g0"]["end"] <= timing["g1"]["start"]
    assert max(timing["c0"]["start"], timing["g0"]["start"]) < min(timing["c0"]["end"], timing["g0"]["end"])
    status = json.loads((out / "status.json").read_text())
    assert status["state"] == "succeeded" and status["unreaped_groups"] == []
    first = status["tracks"]["cpu"][0]
    assert (out / first["stdout"]).read_text().strip() == "explicit"
    assert (out / first["stderr"]).read_text().strip() == literal
    assert not (tmp_path / "must-not-exist").exists()
    for rows in status["tracks"].values():
        for record in rows:
            assert record["state"] == "succeeded" and record["returncode"] == 0
            assert record["duration_seconds"] > 0
            assert json.loads((out / record["status_file"]).read_text()) == record


@pytest.mark.parametrize("spawn_failure", [False, True])
def test_track_failure_skips_its_tail_but_independent_track_finishes(tmp_path, spawn_failure):
    skipped, first_gpu, second_gpu = [tmp_path / name for name in ("skipped", "g0", "g1")]
    fail = ({"name": "missing executable", "argv": ["/nonexistent-paired-runs-command"]} if spawn_failure
            else command("nonzero exit", "import sys; print('expected failure', file=sys.stderr); sys.exit(7)"))
    plan, out = plan_file(tmp_path,
        [fail, command("must skip", MARK, skipped, 0)],
        [command("gpu0", MARK, first_gpu, .08), command("gpu1", MARK, second_gpu, .05)])
    result = subprocess.run(argv(plan), capture_output=True, text=True, timeout=5)
    assert result.returncode == 1, result.stderr
    status = json.loads((out / "status.json").read_text())
    assert status["state"] == "failed" and status["cancellation"] is None
    assert status["tracks"]["cpu"][0]["state"] == "failed"
    if spawn_failure:
        assert status["tracks"]["cpu"][0]["returncode"] == 127
        assert "paired_runs command:" in (out / status["tracks"]["cpu"][0]["stderr"]).read_text()
    else:
        assert status["tracks"]["cpu"][0]["returncode"] == 7
    assert status["tracks"]["cpu"][1]["state"] == "skipped"
    assert not skipped.exists() and first_gpu.exists() and second_gpu.exists()
    assert [row["state"] for row in status["tracks"]["gpu"]] == ["succeeded", "succeeded"]


def test_rapid_leader_exit_drains_escaped_child_before_next_command(tmp_path):
    escaped, observed, gpu = [tmp_path / name for name in ("escaped.pid", "observed.json", "gpu.json")]
    spawn = """
import subprocess, sys
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'], start_new_session=True)
Path(sys.argv[1]).write_text(str(child.pid))
"""
    observe = """
import json, sys
from pathlib import Path
pid = int(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text(json.dumps({'alive': Path(f'/proc/{pid}').exists()}))
"""
    plan, out = plan_file(tmp_path,
        [command("rapid exit", spawn, escaped), command("next CPU", observe, escaped, observed)],
        [command("concurrent GPU", MARK, gpu, .5)])
    result = subprocess.run(argv(plan), capture_output=True, text=True, timeout=5)
    try:
        assert result.returncode == 0, result.stderr
        assert json.loads(observed.read_text()) == {"alive": False}
        assert_gone([escaped])
        status = json.loads((out / "status.json").read_text())
        assert status["tracks"]["cpu"][0]["ended_unix"] <= status["tracks"]["cpu"][1]["started_unix"]
        assert status["tracks"]["cpu"][1]["started_unix"] < status["tracks"]["gpu"][0]["ended_unix"]
    finally:
        if escaped.exists():
            with suppress(ProcessLookupError):
                os.kill(int(escaped.read_text()), signal.SIGKILL)


def test_deadline_kills_and_reaps_both_groups_and_escaped_grandchild(tmp_path):
    cpu, grandchild, gpu, skipped = [tmp_path / name for name in ("cpu.pid", "grand.pid", "gpu.pid", "skip")]
    plan, out = plan_file(tmp_path,
        [command("cpu parent", IGNORE, cpu, grandchild), command("must skip", MARK, skipped, 0)],
        [command("gpu parent", IGNORE, gpu)], deadline=.8)
    process = subprocess.Popen(argv(plan), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        stdout, stderr = process.communicate(timeout=6)
        assert process.returncode == 124, (stdout, stderr)
        assert_gone([cpu, grandchild, gpu])
        status = json.loads((out / "status.json").read_text())
        assert status["cancellation"] == {"kind": "deadline"}
        assert status["unreaped_groups"] == [] and not skipped.exists()
        assert status["tracks"]["cpu"][0]["state"] == "cancelled"
        assert status["tracks"]["cpu"][0]["returncode"] == -signal.SIGKILL
        assert status["tracks"]["cpu"][0]["duration_seconds"] >= .8
        assert status["tracks"]["cpu"][1]["state"] == "skipped"
        assert status["tracks"]["gpu"][0]["state"] == "cancelled"
    finally:
        cleanup(process, [cpu, grandchild, gpu])


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
def test_signal_publishes_partial_results_and_reaps_all_groups(tmp_path, number):
    cpu, grandchild, gpu = [tmp_path / name for name in ("cpu.pid", "grand.pid", "gpu.pid")]
    plan, out = plan_file(tmp_path, [command("cpu", IGNORE, cpu, grandchild)], [command("gpu", IGNORE, gpu)])
    process = subprocess.Popen(argv(plan), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_for(lambda: all(path.exists() for path in (cpu, grandchild, gpu)))
        cancelled = time.monotonic()
        process.send_signal(number)
        stdout, stderr = process.communicate(timeout=5)
        assert process.returncode == 128 + number, (stdout, stderr)
        assert time.monotonic() - cancelled < 4.5
        assert_gone([cpu, grandchild, gpu])
        status = json.loads((out / "status.json").read_text())
        assert status["cancellation"] == {"kind": "signal", "signal": number}
        assert status["unreaped_groups"] == []
        assert all(rows[0]["state"] == "cancelled" for rows in status["tracks"].values())
    finally:
        cleanup(process, [cpu, grandchild, gpu])


@pytest.mark.parametrize("deadline", [871, True, float("nan"), 0])
def test_invalid_deadline_rejected_before_any_command(tmp_path, deadline):
    marker = tmp_path / "not-started"
    plan, out = plan_file(tmp_path, [command("must not run", MARK, marker, 0)], [], deadline)
    result = subprocess.run(argv(plan), capture_output=True, text=True, timeout=3)
    assert result.returncode == 2
    assert not marker.exists() and not out.exists()


def test_plan_defaults_and_shell_string_rejection(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"out": str(tmp_path / "out"), "cpu": [], "gpu": []}))
    assert read_plan(plan)[0]["deadline_seconds"] == 840
    plan.write_text(json.dumps({"out": "out", "cpu": [{"name": "bad", "argv": "echo not-an-argv-array"}]}))
    with pytest.raises(ValueError, match="argv"):
        read_plan(plan)
