"""scripts/host/cpujob, a foreground front for mlq, against a fake `mlq` on PATH. The faults it guards against fail
quietly: output or an exit code lost, a job left running after Ctrl-C, a job run outside mlq when mlqd is down, or a
caller's environment, pool sizes or niceness not reaching the job."""
import importlib.machinery
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

CPUJOB = Path(__file__).resolve().parents[2] / "scripts/host/cpujob"
loader = importlib.machinery.SourceFileLoader("cpujob_under_test", str(CPUJOB))
cpujob = importlib.util.module_from_spec(importlib.util.spec_from_loader("cpujob_under_test", loader))
loader.exec_module(cpujob)

# A fake mlq: `follow` runs the submitted job itself (as mlqd would, with its environment and pool sizes: a given
# one kept at or below the grant), `logs` prints its captured output once it has ended, `cancel` SIGTERMs it.
# Switches are files in $FAKE_MLQ: `nostart` keeps `follow` from announcing the start, as it does for a job that
# started before it subscribed.
POOLS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
FAKE = r'''#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
from pathlib import Path
d = Path(os.environ["FAKE_MLQ"])
args = sys.argv[1:]
with open(d / "calls", "a") as f:
    f.write(json.dumps(args) + "\n")
verb = args[0]
if verb == "status":
    if (d / "down").exists():
        sys.exit(print("Error: cannot reach mlqd at /x/mlqd.sock", file=sys.stderr) or 1)
    print(json.dumps({"jobs": []} if (d / "count").exists() else {"jobs": [], "controller": {"window": 1}}))
elif verb == "submit":
    split = args.index("--")
    opts, cmd = args[1:split], args[split + 1:]
    env = dict(o.removeprefix("--env=").split("=", 1) for o in opts if o.startswith("--env="))
    (d / "job.json").write_text(json.dumps({"opts": opts, "cmd": cmd, "env": env,
                                            "cpus": opts[opts.index("--cpus") + 1]}))
    print(json.dumps({"id": 7, "state": "queued"}))
elif verb == "follow":
    n = len(list(d.glob("follow.*"))); (d / f"follow.{n}").touch()
    if (d / "follow_rc").exists() and n == 0:
        sys.exit(int((d / "follow_rc").read_text()))
    job = json.loads((d / "job.json").read_text())
    given = job["env"]
    pools = {v: str(min(int(given.get(v, job["cpus"])), int(job["cpus"])))
             for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    env = {**job["env"], **pools, "MLQ_ADMISSION": "controlled", "MLQ_JOB_ID": "7", "MLQ_CPUS": job["cpus"]}
    with open(d / "out", "w") as out, open(d / "err", "w") as err:
        p = subprocess.Popen(job["cmd"], env=env, stdout=out, stderr=err)
        (d / "pid").write_text(str(p.pid))
        if not (d / "nostart").exists():
            print(json.dumps({"event": "started", "job": 7}), flush=True)
        rc = p.wait()
    rc = 128 - rc if rc < 0 else rc
    (d / "rc").write_text(str(rc))
    state = "cancelled" if (d / "cancels").exists() else "succeeded" if rc == 0 else "failed"
    print(json.dumps({"event": "finished", "job": 7, "exitCode": rc, "state": state}), flush=True)
    sys.exit(rc)
elif verb == "show":
    started = (d / "pid").exists()
    usage = {"wallMs": 1000, "anonPeak": 2**29, "residentPeak": 2**29, "memoryPeak": 2**30, "oomKills": 0}
    print(json.dumps({"id": 7, "state": "running" if started else "queued", "eligibility": "waiting_for_cpus",
                      "resources": {"declared": {"memoryBytes": 3 * 2**30}},
                      "attempts": [{"createdAt": 1000, "finishedAt": 3000,
                                    "resources": {"forecast": {"memoryBytes": 2**30}, "usage": usage}}] * started}))
elif verb == "logs":
    while not (d / "rc").exists():
        time.sleep(0.02)
    sys.stdout.write((d / ("err" if "--stderr" in args else "out")).read_text())
    print("[mlq] attempt 1 finished", file=sys.stderr)
    sys.exit(int((d / "rc").read_text()))
elif verb == "cancel":
    with open(d / "cancels", "a") as f:
        f.write(" ".join(args) + "\n")
    if (d / "pid").exists():
        os.kill(int((d / "pid").read_text()), signal.SIGTERM)
'''


@pytest.fixture
def mlq(tmp_path):
    """The fake's state directory, and the environment that puts it first on PATH (no MLQ_*: the tests may run in
    an mlq job, where cpujob would exec straight through)."""
    (tmp_path / "bin").mkdir()
    (fake := tmp_path / "bin/mlq").write_text(FAKE)
    fake.chmod(0o755)
    state = tmp_path / "mlq"
    state.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("MLQ_") and k not in POOLS}
    env |= {"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "FAKE_MLQ": str(state)}
    return state, env


def run(env: dict, *args: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", str(CPUJOB), *args], env=env, capture_output=True, text=True,
                          timeout=60, **kw)


def calls(state: Path, verb: str) -> list[list[str]]:
    lines = (state / "calls").read_text().splitlines() if (state / "calls").exists() else []
    return [c for c in map(json.loads, lines) if c[0] == verb]


def test_the_job_runs_in_mlq_with_the_callers_environment_and_its_output_and_exit_code(mlq):
    state, env = mlq
    env |= {"FOO": "bar", "SOME_API_TOKEN": "s3cret", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "9"}
    out = run(env, "--mem", "1G", "--threads", "3", "--name", "t x", "--", sys.executable, "-c",
              "import os, sys; print(os.environ['CASMI_THREADS'], os.environ['OMP_NUM_THREADS'],"
              " os.environ['MKL_NUM_THREADS'], os.environ.get('FOO'), os.environ.get('SOME_API_TOKEN'));"
              " print('to stderr', file=sys.stderr); sys.exit(3)")
    assert out.returncode == 3, out.stderr
    assert out.stdout == "3 1 3 bar None\n"  # the caller's smaller pool kept, its larger one capped at the grant
    assert "to stderr" in out.stderr and "[mlq] attempt" not in out.stderr
    assert "failed, exit 3" in out.stderr and "ran 2 s" in out.stderr and "peak anon 0.50 GB" in out.stderr
    assert "of 3 declared" in out.stderr  # the job's cap, not mlq's forecast
    (submit,) = calls(state, "submit")
    opts = submit[1:submit.index("--")]
    for flag, value in (("--name", "cpujob-t-x"), ("--memory", "1024M"), ("--cpus", "3"), ("--vram", "0"),
                        ("--priority", "2"), ("--cwd", os.getcwd())):
        assert opts[opts.index(flag) + 1] == value
    assert "--max-parallel-runs" not in opts and "--time-limit" not in opts
    assert f"--env=PATH={env['PATH']}" in opts and "--env=FOO=bar" in opts
    assert not any("TOKEN" in o or o.startswith("--env=MLQ_") for o in opts)
    job = submit[submit.index("--") + 1:]  # mlq's history key: a rerun under another cap or name keeps its history
    assert "--mem" not in job[:job.index("--")] and "--name" not in job[:job.index("--")]


def test_a_gpu_stage_declares_its_vram_and_runs_as_any_other_job(mlq):
    state, env = mlq
    out = run(env, "--mem", "1G", "--vram", "15", "--name", "e2e", "--", "true")
    assert out.returncode == 0, out.stderr
    opts = calls(state, "submit")[0]
    assert opts[opts.index("--vram") + 1] == "15G" and "15G VRAM" in out.stderr


@pytest.mark.parametrize("given, declared", [("0", "0"), ("0G", "0"), ("15", "15G"), ("7.5g", "7.5G"),
                                             ("6000M", "6000M")])
def test_vram_is_declared_as_mlq_takes_it(given, declared):
    assert cpujob.vram(given) == declared


def test_vram_without_a_size_is_refused():
    with pytest.raises(Exception):
        cpujob.vram("lots")


def test_a_time_limit_and_priority_pass_through_and_a_tiny_cap_is_raised_to_mlqs_floor(mlq):
    state, env = mlq
    out = run(env, "--mem", "64M", "--threads", "1", "--time-limit", "30m", "--priority", "3", "--minutes", "2",
              "--", "true")
    assert out.returncode == 0, out.stderr
    opts = calls(state, "submit")[0]
    assert opts[opts.index("--memory") + 1] == "256M" and opts[opts.index("--time-limit") + 1] == "30m"
    assert opts[opts.index("--priority") + 1] == "3"


def test_an_unreachable_mlqd_fails_loudly_and_runs_nothing(mlq):
    state, env = mlq
    (state / "down").touch()
    out = run(env, "--mem", "1G", "--", "touch", str(state / "ran"))
    assert out.returncode == cpujob.DAEMON_GONE and "unreachable" in out.stderr
    assert not calls(state, "submit") and not (state / "ran").exists()


def test_count_admission_is_refused(mlq):
    state, env = mlq
    (state / "count").touch()
    out = run(env, "--mem", "1G", "--", "true")
    assert out.returncode == 1 and "controlled admission" in out.stderr and not calls(state, "submit")


def test_mlqd_lost_while_following_exits_200_and_says_the_job_may_run_on(mlq):
    state, env = mlq
    (state / "follow_rc").write_text("200")
    out = run(env, "--mem", "1G", "--", "true")
    assert out.returncode == 200 and "may still be running" in out.stderr and "mlq show 7" in out.stderr


def test_a_follow_that_times_out_is_restarted(mlq):
    state, env = mlq
    (state / "follow_rc").write_text("124")
    out = run(env, "--mem", "1G", "--", "sh", "-c", "echo done")
    assert out.returncode == 0 and out.stdout == "done\n" and len(calls(state, "follow")) == 2, out.stderr


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_cancels_the_mlq_job_and_cpujob_exits_with_its_outcome(mlq, signum):
    state, env = mlq
    p = subprocess.Popen([sys.executable, "-I", str(CPUJOB), "--mem", "1G", "--", "sleep", "30"], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, process_group=0)
    deadline = time.monotonic() + 30
    while not (state / "pid").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    os.killpg(p.pid, signum)  # the whole group, as a terminal's Ctrl-C: mlq's clients are out of it
    _, err = p.communicate(timeout=30)
    assert p.returncode == 128 + signal.SIGTERM, err  # the job's own exit: mlq's cancel SIGTERMs it
    assert (state / "cancels").read_text() == "cancel 7\n" and "cancelled mlq job 7" in err


def test_inside_an_mlq_job_the_command_runs_sized_to_the_grant(monkeypatch):
    got, nices = [], []
    monkeypatch.setattr(cpujob.os, "nice", lambda inc: nices.append(inc) or 2)
    environ = {"MLQ_JOB_ID": "7", "MLQ_CPUS": "2.5", "OMP_NUM_THREADS": "1", cpujob.NICE: "5", cpujob.LOCAL: "1"}
    cpujob.inside(4, ["cmd", "x"], environ, execvpe=lambda *a: got.append(a), clamp=lambda env: None)
    (_, cmd, env), = got
    assert cmd == ["cmd", "x"] and env["CASMI_THREADS"] == "2"
    assert env["OMP_NUM_THREADS"] == "1"
    assert nices == [0, 3]  # from the job's nice 2 up to the caller's 5
    assert not {cpujob.NICE, cpujob.LOCAL} & env.keys()


def test_the_callers_niceness_and_pools_are_carried_into_the_job(monkeypatch):
    monkeypatch.setattr(cpujob.os, "nice", lambda inc: 10)
    entries = cpujob.forwarded({"OMP_NUM_THREADS": "1", "PWD": "/x", "A": "1", "BASH_FUNC_f%%": "() {}"})
    assert entries == ["--env=A=1", f"--env={cpujob.NICE}=10", "--env=OMP_NUM_THREADS=1"]


def test_a_short_job_started_before_follow_subscribed_still_shows_its_output(mlq):
    state, env = mlq
    (state / "nostart").touch()
    out = run(env, "--mem", "1G", "--", "sh", "-c", "echo quick; echo oops >&2")
    assert out.returncode == 0 and out.stdout == "quick\n" and "oops" in out.stderr, out.stderr


def test_a_name_may_come_before_the_double_dash_and_a_missing_command_exits_127(mlq):
    state, env = mlq
    out = run(env, "--mem", "1G", "smoke", "--", "no-such-command-anywhere")
    assert out.returncode == 127 and "cannot run 'no-such-command-anywhere'" in out.stderr, out.stderr
    opts = calls(state, "submit")[0]
    assert opts[opts.index("--name") + 1] == "cpujob-smoke"


@pytest.mark.parametrize("text", ["3000", "6", "1.5"])
def test_a_cap_without_its_unit_is_refused(text):
    """A bare number once meant 3000M to its caller and queued a 3000G job that never started."""
    import argparse

    with pytest.raises(argparse.ArgumentTypeError, match="6G or 1500M"):
        cpujob.mib(text)


def test_a_cap_above_the_hosts_memory_is_refused():
    import argparse

    assert cpujob.mib("1500M") == 1500 and cpujob.mib("2G") == 2048
    with pytest.raises(argparse.ArgumentTypeError, match="more than this host"):
        cpujob.mib("100000G")


def test_more_threads_than_the_hosts_limit_are_refused_without_the_leads_approval(mlq):
    """The lead's rule of 2026-11-23 (an 8-process pool and a 6-worker serve thrashed the host together)."""
    state, env = mlq
    out = run(env, "--mem", "1G", "--threads", "8", "--", "true")
    assert out.returncode == 2 and "--lead-approved" in out.stderr and not calls(state, "submit")
    out = run({**env, cpujob.admission.APPROVAL: "inherited"}, "--mem", "1G", "--threads", "8", "--", "true")
    assert out.returncode == 2, "only the flag approves, not an inherited variable"
    out = run(env, "--mem", "1G", "--threads", "8", "--lead-approved", "quiet host, lead 14:10", "--", "true")
    assert out.returncode == 0, out.stderr
    opts = calls(state, "submit")[0]
    assert opts[opts.index("--cpus") + 1] == "8"
    assert f"--env={cpujob.admission.APPROVAL}=quiet host, lead 14:10" in opts


def test_an_inherited_approval_does_not_reach_the_job(monkeypatch):
    monkeypatch.setattr(cpujob.os, "nice", lambda inc: 0)
    assert cpujob.forwarded({cpujob.admission.APPROVAL: "x", "A": "1"}) == ["--env=A=1"]


def test_inside_a_job_granted_more_than_the_limit_the_command_is_narrowed(monkeypatch):
    got = []
    monkeypatch.setattr(cpujob.os, "nice", lambda inc: 0)

    def clamp(env):
        env["MLQ_CPUS"] = "4"
        return "8 CPUs, grant 8"

    cpujob.inside(8, ["cmd"], {"MLQ_JOB_ID": "7", "MLQ_CPUS": "8"}, execvpe=lambda *a: got.append(a), clamp=clamp)
    (_, _, env), = got
    assert env["CASMI_THREADS"] == "4"
