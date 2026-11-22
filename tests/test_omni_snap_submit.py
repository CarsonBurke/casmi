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

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/omni/snap_submit.py"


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
    env = dict(a.split("=", 1) for a, flag in zip(seen["args"][1:], seen["args"], strict=False) if flag == "--env")
    path = env["PATH"].split(":")
    assert path[0] == str(Path(snap.PYTHON).parent) and path[1:] == ["/usr/bin", "/bin"]
    assert Path(shutil.which("python", path=env["PATH"])).parent == Path(snap.PYTHON).parent


def submitted(snap, monkeypatch, *extra: str) -> tuple[list[str], dict[str, str]]:
    """The gpuscope arguments and the mlq environment a submit with `extra` options queues."""
    seen = {}

    def mlq(args, **kw):
        if args[:2] != ["mlq", "submit"]:  # `mlq show` of an earlier submit's job: gone
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="")
        seen["args"] = args
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"id": 9}), stderr="")

    real = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: mlq(args, **kw) if args[0] == "mlq" else real(args, **kw))
    snap.submit(["n", "1m", "--memory-max", "2G", "--vram", "1", *extra, "--", "true"])
    args = seen["args"]
    env = dict(a.split("=", 1) for a, flag in zip(args[1:], args, strict=False) if flag == "--env")
    scope = next(i for i, a in enumerate(args) if a.endswith("scripts/host/gpuscope"))
    return args[scope + 1 : args.index("--", scope)], env


def with_gpuscope(snap) -> None:
    """Give the fixture tree this checkout's gpuscope and admission module, as every real snapshot has."""
    host = snap.TREE / "scripts/host"
    host.mkdir(parents=True)
    for name in ("gpuscope", "casmi_admission.py"):
        shutil.copy2(Path(snap.GPUSCOPE).parent / name, host / name)
    run(snap.TREE, "add", "-A")
    run(snap.TREE, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "host")


def test_threads_reach_the_scope_and_the_whole_job(snap, monkeypatch):
    """--threads is gpuscope's quota and the mlq job's CASMI_THREADS: rss.py's venv python fills unset pools from
    CASMI_THREADS before gpuscope starts, so without it a 12-thread job ran its pools at the .pth's 8."""
    with_gpuscope(snap)
    scope, env = submitted(snap, monkeypatch, "--threads", "12")
    assert scope[scope.index("--threads") + 1] == "12" and env["CASMI_THREADS"] == "12"
    scope, env = submitted(snap, monkeypatch)
    assert scope[scope.index("--threads") + 1] == "4" and env["CASMI_THREADS"] == "4"
    with pytest.raises(SystemExit, match="compile-threads"):
        submitted(snap, monkeypatch, "--threads", "2", "--compile-threads", "3")
    with pytest.raises(SystemExit, match="at least 1"):
        submitted(snap, monkeypatch, "--threads", "0")


def test_a_snapshot_whose_gpuscope_predates_threads_refuses_them(snap, monkeypatch):
    scope, env = submitted(snap, monkeypatch)  # the fixture tree has no gpuscope of its own
    assert "--threads" not in scope and env["CASMI_THREADS"] == "4"
    with pytest.raises(SystemExit, match="predates --threads"):
        submitted(snap, monkeypatch, "--threads", "8")
