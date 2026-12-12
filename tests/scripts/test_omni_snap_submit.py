"""`scripts/omni/snap_submit.py`'s provenance: a snapshot is stamped with the commit and exact patch it was built
from, so HEAD plus WORKTREE.diff rebuilds its code byte for byte, untracked files included and ignored ones never."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/omni/snap_submit.py"


def run(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True).stdout


@pytest.fixture
def snap(tmp_path, monkeypatch):
    """The script, pointed at a throwaway repository with one commit of code, data/ and runs/ ignored."""
    spec = importlib.util.spec_from_file_location("snap_submit_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tree = tmp_path / "tree"
    (tree / "src/pkg").mkdir(parents=True)
    (tree / "data").mkdir()
    (tree / "runs").mkdir()
    (tree / ".gitignore").write_text("/data/\n/runs/\n/.snap/\n__pycache__/\n")
    (tree / "src/pkg/a.py").write_text("A = 1\n")
    (tree / "src/pkg/gone.py").write_text("G = 1\n")
    (tree / "pyproject.toml").write_text("[project]\nname = 'pkg'\n")
    run(tree, "init", "-q")
    run(tree, "add", "-A")
    run(tree, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    monkeypatch.setattr(module, "TREE", tree)
    monkeypatch.setattr(module, "SNAP", tree / ".snap")
    return module


def frozen(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and p.relative_to(root).parts[0] in ("src", "pyproject.toml")
            and "__pycache__" not in p.parts}


def test_clean_tree_records_head_and_no_patch(snap):
    head = run(snap.TREE, "rev-parse", "HEAD").strip()
    out = snap.snapshot()
    assert snap.stamp(out) == {"head": head, "dirty": False}
    assert not (out / "WORKTREE.diff").exists()
    assert (out / "data").resolve() == (snap.TREE / "data").resolve()


def test_dirty_patch_rebuilds_the_snapshot_exactly(snap, tmp_path):
    tree = snap.TREE
    (tree / "src/pkg/a.py").write_text("A = 2\n")  # modified
    (tree / "src/pkg/gone.py").unlink()  # deleted
    (tree / "src/pkg/new.py").write_bytes(b"N = '\xc3\xa9'\n\x00binary tail")  # untracked, not text
    (tree / "src/pkg/__pycache__").mkdir()
    (tree / "src/pkg/__pycache__/a.cpython-312.pyc").write_bytes(b"cache")  # ignored: never frozen or patched
    index = run(tree, "rev-parse", "--git-path", "index").strip()
    before = (tree / index).read_bytes()
    out = snap.snapshot()

    record = snap.stamp(out)
    patch = (out / "WORKTREE.diff").read_bytes()
    assert record["head"] == run(tree, "rev-parse", "HEAD").strip() and record["dirty"] is True
    assert record["diff_sha256"] == hashlib.sha256(patch).hexdigest()
    assert record["untracked"] == ["src/pkg/new.py"]
    assert (tree / index).read_bytes() == before  # the worktree's own index is untouched
    assert not (out / "src/pkg/__pycache__").exists()

    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(tree), str(clone)], check=True)
    run(clone, "checkout", "-q", record["head"])
    run(clone, "apply", "--binary", str(out / "WORKTREE.diff"))
    assert frozen(clone) == frozen(out) == frozen(tree)


def test_reuse_keeps_the_build_stamp_across_a_commit(snap):
    """A checkpoint commit moves HEAD but not the code: the unchanged tree reuses its snapshot, and the snapshot's
    stamp (the commit and patch that built it) still rebuilds it, so it is not overwritten."""
    tree = snap.TREE
    (tree / "src/pkg/a.py").write_text("A = 3\n")
    first = snap.snapshot()
    stamp = snap.stamp(first)
    run(tree, "add", "-A")
    run(tree, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "checkpoint")
    assert snap.snapshot() == first
    assert snap.stamp(first) == stamp and stamp["dirty"] is True


def test_moving_tree_is_retried_and_then_refused(snap, monkeypatch):
    """A stamp that differs across the copy means the patch may not describe what was copied: rebuild, and give up
    rather than stamp a snapshot wrongly."""
    calls = iter(range(100))
    real = snap.provenance

    def drifting():
        record, patch = real()
        return record | {"head": str(next(calls))}, patch

    monkeypatch.setattr(snap, "provenance", drifting)
    with pytest.raises(SystemExit, match="kept changing"):
        snap.snapshot(tries=2)
    assert not [p for p in (snap.TREE / ".snap").iterdir() if p.is_dir()]  # nothing half-stamped is left


def test_jobs_record_carries_the_stamp(snap, monkeypatch, capsys):
    (snap.TREE / "src/pkg/a.py").write_text("A = 4\n")

    def mlq(args, **kw):
        if args[:2] == ["mlq", "submit"]:
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"id": 7}), stderr="")
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="")

    real = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: mlq(args, **kw) if args[0] == "mlq" else real(args, **kw))
    snap.submit(["n", "1m", "--memory-max", "2G", "--vram", "1", "--", "true"])
    row = json.loads((snap.TREE / ".snap/jobs.jsonl").read_text().splitlines()[-1])
    out = snap.SNAP / row["hash"]
    assert row["job"] == 7 and {k: row[k] for k in snap.stamp(out)} == snap.stamp(out)
    assert row["diff_sha256"] == hashlib.sha256((out / "WORKTREE.diff").read_bytes()).hexdigest()


def test_a_bare_python_in_the_job_is_the_venvs(snap, monkeypatch):
    """The job's PATH puts the venv's bin first, so COMMAND's `python` (or one in a `bash -c`) has the project's
    packages; the system python has none of them."""
    seen = {}

    def mlq(args, **kw):
        seen["args"] = args
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"id": 8}), stderr="")

    real = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: mlq(args, **kw) if args[0] == "mlq" else real(args, **kw))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    snap.submit(["n", "1m", "--memory-max", "2G", "--vram", "1", "--", "python", "-c", "pass"])
    env = dict(a.split("=", 1) for a, flag in zip(seen["args"][1:], seen["args"]) if flag == "--env")
    path = env["PATH"].split(":")
    assert path[0] == str(Path(snap.PYTHON).parent) and path[1:] == ["/usr/bin", "/bin"]
    assert Path(shutil.which("python", path=env["PATH"])).parent == Path(snap.PYTHON).parent


def test_a_score_is_checked_on_the_cpu_before_it_is_queued(snap, monkeypatch, capsys):
    """A `casmi.omni.evaluate score` runs with `--check` under cpujob, from the snapshot and in the job's environment
    with no GPU visible, before `mlq submit`; a pass prints its plan, a failure queues nothing, `--no-check` skips
    it, a declaration past CHECK_MEM_CAP is capped, other commands are not checked, a score in a form the check
    cannot read is refused, and a snapshot from before the check is queued unchecked."""
    (snap.TREE / "src/casmi/models/omni").mkdir(parents=True)
    (snap.TREE / "src/casmi/models/omni/evaluate.py").write_text('ARGS = ["--check"]\n')
    (snap.TREE / "scripts/host").mkdir(parents=True)
    (snap.TREE / "scripts/host/cpujob").write_text("")
    calls = []

    def fake(args, **kw):
        if args[0] == "mlq" and args[1] != "submit":  # prune's `mlq show`: no such job
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="")
        calls.append((args, kw))
        if args[0] == "mlq":
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"id": 9}), stderr="")
        said = "[ 3s] check passed: 1 networks\n[ 3s]   a.pt | t: {'reuse': True}" if fake.check_exit == 0 else \
            "AssertionError: edges.npz counts other"
        return subprocess.CompletedProcess(args, fake.check_exit, stdout=said, stderr="")

    real = subprocess.run
    monkeypatch.setattr(subprocess, "run",
                        lambda args, **kw: fake(args, **kw) if args[0] == "mlq" or args[0].endswith("cpujob") else real(args, **kw))
    score = ["python", "-m", "casmi.omni.evaluate", "score", "--table", "t", "--read", "a=a.pt"]
    fake.check_exit = 0
    snap.submit(["n", "1m", "--memory-max", "3G", "--vram", "1", "--", *score])
    (check, kw), (queued, _) = calls
    assert check[0].endswith("scripts/host/cpujob") and check[check.index("--") + 1:] == [*score, "--check"]
    assert check[check.index("--mem") + 1] == "3G"
    snap_dir = Path(kw["cwd"])
    assert snap_dir.parent == snap.SNAP and kw["env"]["CUDA_VISIBLE_DEVICES"] == ""
    job_env = dict(a.split("=", 1) for a, flag in zip(queued[1:], queued, strict=False) if flag == "--env")
    assert job_env["PYTHONPATH"] == str(snap_dir / "src") and all(kw["env"][k] == v for k, v in job_env.items())
    assert queued[:2] == ["mlq", "submit"] and "--no-check" not in queued
    assert "a.pt | t: {'reuse': True}" in capsys.readouterr().err
    calls.clear()
    fake.check_exit = 1
    with pytest.raises(SystemExit, match="score check failed.*\n.*counts other"):
        snap.submit(["n", "1m", "--memory-max", "16G", "--vram", "1", "--", *score])
    assert len(calls) == 1 and calls[0][0][calls[0][0].index("--mem") + 1] == "8192M"
    calls.clear()
    snap.submit(["n", "1m", "--memory-max", "6G", "--vram", "1", "--no-check", "--", *score])
    snap.submit(["n", "1m", "--memory-max", "6G", "--vram", "1", "--", "python", "-m", "casmi.omni.train"])
    assert [c[0][0] for c in calls] == ["mlq", "mlq"] and all("--no-check" not in c[0] for c in calls)
    with pytest.raises(SystemExit, match="cannot read"):
        snap.submit(["n", "1m", "--memory-max", "6G", "--vram", "1", "--", "bash", "-c", "python -m casmi.omni.evaluate score"])
    assert snap.is_score(["python", "-m", "casmi.omni.evaluate", "--table", "t", "score"])
    assert snap.is_score(["python", "-m", "casmi.omni.evaluate", "report"]) is False
    calls.clear()
    (snap.TREE / "src/casmi/models/omni/evaluate.py").write_text("ARGS = []\n")  # a new snapshot, from before the check
    snap.submit(["n", "1m", "--memory-max", "3G", "--vram", "1", "--", *score])
    assert [c[0][0] for c in calls] == ["mlq"] and "queued unchecked" in capsys.readouterr().err


def test_concurrency_is_left_to_mlq_unless_the_caller_asks(snap, monkeypatch):
    """Under controlled admission mlq sizes concurrency from measured headroom, so snap_submit passes no
    --max-parallel-runs of its own; a caller's value is passed through unchanged."""
    seen = []

    def mlq(args, **kw):
        if args[:2] != ["mlq", "submit"]:
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="")
        seen.append(args)
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"id": 9}), stderr="")

    real = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: mlq(args, **kw) if args[0] == "mlq" else real(args, **kw))
    snap.submit(["n", "1m", "--memory-max", "2G", "--vram", "1", "--", "true"])
    snap.submit(["n", "1m", "--memory-max", "2G", "--vram", "1", "--max-parallel-runs", "1", "--", "true"])
    heads = [args[:args.index("--")] for args in seen]
    assert "--max-parallel-runs" not in heads[0]
    assert heads[1][heads[1].index("--max-parallel-runs") + 1] == "1"


def test_declarations_reach_gpuscope_through_the_environment_and_stay_out_of_the_history_key(snap, monkeypatch):
    """mlq keys a command's measured history by its argv. With --memory-max, --vram and LIMIT in it, w1support's
    rerun under a 30m limit (24146) was a command mlq never saw, charged its declaration; through the environment
    the rerun keeps the argv and so the measured peaks. A snapshot whose gpuscope predates that still gets flags."""
    seen = []

    def mlq(args, **kw):
        if args[:2] != ["mlq", "submit"]:
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="")
        seen.append(args)
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"id": 9}), stderr="")

    real = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: mlq(args, **kw) if args[0] == "mlq" else real(args, **kw))
    (snap.TREE / "scripts/host").mkdir(parents=True)
    (snap.TREE / "scripts/host/casmi_admission.py").write_text("")
    gpuscope = snap.TREE / "scripts/host/gpuscope"
    gpuscope.write_text("DECLARE_ENV = {}\n")
    for limit, mem in (("35m", "8G"), ("30m", "9G")):
        snap.submit(["w1", limit, "--memory-max", mem, "--vram", "7", "--", "python", "support.py"])
    jobs = [args[args.index("--") + 1:] for args in seen]
    assert jobs[0][jobs[0].index("--") + 1:] == jobs[1][jobs[1].index("--") + 1:]  # the gpuscope call, unchanged
    scope = jobs[0][jobs[0].index("--") + 1:]
    assert scope[0].endswith("scripts/host/gpuscope") and scope[1:] == ["--", "python", "support.py"]
    env = dict(a.split("=", 1) for a, flag in zip(seen[1][1:], seen[1]) if flag == "--env")
    assert (env["CASMI_GPUSCOPE_MEM"], env["CASMI_GPUSCOPE_VRAM"], env["CASMI_GPUSCOPE_TIME_LIMIT"]) == ("9G", "7", "30m")
    seen.clear()
    gpuscope.write_text("# before DECLARE_ENV's day\n".replace("DECLARE_ENV", "the environment"))
    snap.submit(["w1", "35m", "--memory-max", "8G", "--vram", "7", "--", "python", "support.py"])
    job = seen[0][seen[0].index("--") + 1:]
    assert job[job.index("--") + 1:][1:5] == ["--mem", "8G", "--vram", "7"]
    assert not any(a.startswith("CASMI_GPUSCOPE_") for a in seen[0])


def test_more_cpus_than_the_hosts_limit_need_the_leads_approval(snap, monkeypatch):
    """23741 declared --cpus 6 for a 6-worker serve; the lead's rule is 4 or fewer without an explicit OK, which then
    reaches the job (gpuscope narrows a job without it)."""
    seen = []

    def mlq(args, **kw):
        if args[:2] != ["mlq", "submit"]:
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="")
        seen.append(args)
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"id": 9}), stderr="")

    real = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: mlq(args, **kw) if args[0] == "mlq" else real(args, **kw))
    for cpus in (["--cpus", "6"], ["--cpus=6"]):
        with pytest.raises(SystemExit, match="--lead-approved"):
            snap.submit(["n", "1m", "--memory-max", "2G", "--vram", "1", *cpus, "--", "true"])
    with pytest.raises(SystemExit, match="takes a value"):
        snap.submit(["n", "1m", "--memory-max", "2G", "--vram", "1", "--lead-approved", "--", "true"])
    assert not seen
    snap.submit(["n", "1m", "--memory-max", "2G", "--vram", "1", "--cpus", "4", "--", "true"])
    snap.submit(["n", "1m", "--memory-max", "2G", "--vram", "1", "--cpus", "6", "--lead-approved=lead ok", "--",
                 "true"])
    approval = snap.gpuscope().admission.APPROVAL
    assert f"{approval}=lead ok" not in seen[0] and f"{approval}=lead ok" in seen[1]
    assert "--lead-approved" not in seen[1]
