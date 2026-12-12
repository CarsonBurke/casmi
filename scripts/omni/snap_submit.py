from __future__ import annotations

import argparse
import getpass
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_HOME = Path(__file__).resolve().parents[2]
TREE = _HOME.parents[1] if _HOME.parent.name == ".snap" else _HOME
FROZEN = ("src", "tests", "scripts", "configs", "pyproject.toml", "kaggle/image-requirements.txt")
LINKS = ("data", "runs")
SNAP = TREE / ".snap"
KEEP = 24 * 3600
LIVE = {"queued", "held", "running"}
PYTHON = "/home/marvin/Documents/repositories/casmi/.venv/bin/python"
GPUSCOPE = _HOME / "scripts/host/gpuscope"
DECLARE = ("declare the job's peak host memory and VRAM: --memory-max SIZE (anon peak plus at least 25%, e.g. 5G; the "
           "admission charge and the hard cap) and --vram GIB (as nvidia-smi counts it, 0 for no GPU). "
           "scripts/chain_sf/rss.py prints both peaks at the end of every job")


def gpuscope():
    loader = importlib.machinery.SourceFileLoader("gpuscope", str(GPUSCOPE))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("gpuscope", loader))
    loader.exec_module(module)
    return module


def job_path() -> str:
    rest = [p for p in os.environ.get("PATH", "/usr/bin:/bin").split(os.pathsep) if p and p != str(Path(PYTHON).parent)]
    return os.pathsep.join([str(Path(PYTHON).parent), *rest])


def compiler_cache() -> Path:
    configured = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    return Path(configured or f"/var/tmp/torchinductor_{getpass.getuser()}").resolve()


def files() -> list[Path]:
    listed = git("ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", *FROZEN).decode().split("\0")
    return sorted({Path(f) for f in listed if f and (TREE / f).is_file()})


def content_hash(paths: list[Path], base: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(str(p).encode() + b"\0" + (base / p).read_bytes() + b"\0")
    return h.hexdigest()[:12]


def git(*args: str, env: dict | None = None) -> bytes:
    return subprocess.run(["git", "-C", str(TREE), *args], capture_output=True, check=True,
                          env=None if env is None else os.environ | env).stdout


def provenance() -> tuple[dict, bytes]:
    head = git("rev-parse", "HEAD").decode().strip()
    with tempfile.TemporaryDirectory() as d:
        index = {"GIT_INDEX_FILE": str(Path(d) / "index")}
        git("read-tree", "HEAD", env=index)
        git("add", "-A", env=index)
        patch = git("diff", "--cached", "--binary", "HEAD", env=index)
    record = {"head": head, "dirty": bool(patch)}
    if patch:
        untracked = git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0")
        record |= {"diff_sha256": hashlib.sha256(patch).hexdigest(), "untracked": sorted(filter(None, untracked))}
    return record, patch


def snapshot(tries: int = 3) -> Path:
    for _ in range(tries):
        paths = files()
        dst = SNAP / content_hash(paths, TREE)
        if dst.exists():
            os.utime(dst)
            return dst
        SNAP.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=SNAP, prefix=".build-"))
        tmp.chmod(0o755)
        record, patch = provenance()
        for p in paths:
            (tmp / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(TREE / p, tmp / p)
        dst = SNAP / content_hash(paths, tmp)
        if provenance() != (record, patch):
            shutil.rmtree(tmp)
            continue
        for name in LINKS:
            (tmp / name).symlink_to((TREE / name).resolve())
        (tmp / "WORKTREE.json").write_text(json.dumps(record, indent=1) + "\n")
        if patch:
            (tmp / "WORKTREE.diff").write_bytes(patch)
        try:
            tmp.rename(dst)
        except OSError:
            shutil.rmtree(tmp)
        return dst
    raise SystemExit(f"the tree kept changing during {tries} snapshot attempts")


def stamp(snap: Path) -> dict:
    return json.loads((snap / "WORKTREE.json").read_text())


def state(job: int) -> str | None:
    out = subprocess.run(["mlq", "show", str(job), "--json"], capture_output=True, text=True)
    return json.loads(out.stdout)["state"] if out.returncode == 0 else None


def prune() -> list[str]:
    if not SNAP.exists():
        return []
    record = SNAP / "jobs.jsonl"
    rows = [json.loads(x) for x in record.read_text().splitlines()] if record.exists() else []
    used = {r["hash"] for r in rows if state(r["job"]) in LIVE}
    now, gone = time.time(), []
    for d in SNAP.iterdir():
        if d.is_dir() and d.name != "logs" and d.name not in used and now - d.stat().st_mtime > KEEP:
            shutil.rmtree(d)
            gone.append(d.name)
    return gone


CHECK_MEM_CAP = 8 * 1024


def is_score(cmd: list[str]) -> bool | None:
    for i in range(len(cmd) - 1):
        if cmd[i : i + 2] == ["-m", "casmi.omni.evaluate"]:
            return "score" in cmd[i + 2 :]
    return None if any("casmi.omni.evaluate" in a or "casmi/omni/evaluate" in a for a in cmd) else False


def precheck(name: str, cmd: list[str], snap: Path, memory_max: str, mib: float, env: dict[str, str]) -> None:
    if '"--check"' not in (snap / "src/casmi/models/omni/evaluate.py").read_text() or not (snap / "scripts/host/cpujob").exists():
        print(f"snap_submit: snapshot {snap.name} predates `score --check`; {name} is queued unchecked", file=sys.stderr)
        return
    mem = memory_max if mib <= CHECK_MEM_CAP else f"{CHECK_MEM_CAP}M"
    job = [str(snap / "scripts/host/cpujob"), "--mem", mem, "--threads", "2", "--name", f"check-{name}", "--", *cmd,
           "--check"]
    out = subprocess.run(job, cwd=snap, env=os.environ | env | {"CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True)
    lines = (out.stdout + out.stderr).splitlines()
    if out.returncode:
        tail = "\n".join(lines[-25:])
        raise SystemExit(f"snap_submit: {name}'s score check failed (exit {out.returncode}), not queued "
                         f"(--no-check skips it):\n{tail}")
    plan = [x for x in lines if "check passed" in x or " | " in x]
    print("\n".join([f"snap_submit: {name}'s score check passed", *plan]), file=sys.stderr)


def take(opts: list[str], flag: str, default=None):
    for i, o in enumerate(opts):
        if o.startswith(f"{flag}="):
            del opts[i]
            return o.split("=", 1)[1]
        if o == flag:
            if i + 1 == len(opts):
                raise SystemExit(f"snap_submit: {flag} takes a value")
            value = opts[i + 1]
            del opts[i : i + 2]
            return value
    return default


def submit(argv: list[str]) -> None:
    name, limit, rest = argv[0], argv[1], argv[2:]
    split = rest.index("--")
    opts, cmd = rest[:split], rest[split + 1 :]
    memory_max, vram = take(opts, "--memory-max"), take(opts, "--vram")
    if memory_max is None or vram is None:
        raise SystemExit(f"snap_submit: {DECLARE}")
    line = take(opts, "--line", "omni")
    compile_threads = take(opts, "--compile-threads")
    pool = "" if compile_threads is None else f"export TORCHINDUCTOR_COMPILE_THREADS={int(compile_threads)}; "
    skip_check = "--no-check" in opts
    if skip_check:
        opts.remove("--no-check")
    check = gpuscope()
    approved = take(opts, "--lead-approved")
    if (given := take(opts, "--cpus")) is not None:
        try:
            cpus = float(given)
        except ValueError:
            raise SystemExit("snap_submit: --cpus takes a number of CPUs") from None
        if (refused := check.admission.over_limit("--cpus", cpus, approved)) is not None:
            raise SystemExit(f"snap_submit: {refused}")
        opts += ["--cpus", given]
    try:
        check.mib(memory_max), check.vram_gib(vram)
    except argparse.ArgumentTypeError as e:
        raise SystemExit(f"snap_submit: {e}; {DECLARE}") from None
    try:
        own_limit = ["--time-limit", limit] if check.seconds(limit) else []
    except argparse.ArgumentTypeError:
        own_limit = []
    prune()
    if (given := take(opts, "--snapshot")) is not None:
        snap = SNAP / given
        if not snap.is_dir():
            raise SystemExit(f"no snapshot {snap.name} under {SNAP}")
        os.utime(snap)
    else:
        snap = snapshot()
    record = stamp(snap)
    env = {"PYTHONPATH": str(snap / "src"), "TORCHINDUCTOR_CACHE_DIR": str(compiler_cache()), "PATH": job_path()}
    if approved:
        env[check.admission.APPROVAL] = approved
    scored = is_score(cmd)
    if scored is None and not skip_check:
        raise SystemExit("snap_submit: COMMAND names casmi.omni.evaluate in a form the score check cannot read (a "
                         "`bash -c` string?); run it as `python -m casmi.omni.evaluate score ...`, or pass --no-check")
    if scored and not skip_check:
        precheck(name, cmd, snap, memory_max, check.mib(memory_max), env)
    if "--priority" not in opts:
        opts += ["--priority", "2"]
    if (snap / "scripts/host/casmi_admission.py").exists() and "--vram" not in opts:
        opts += ["--vram", f"{vram}G"]
    if "--memory" not in opts:
        opts += ["--memory", memory_max]
    logs = SNAP / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    uid = os.getuid()
    cache = compiler_cache()
    declare_env = {}
    if "DECLARE_ENV" in ((snap / "scripts/host/gpuscope").read_text() if (snap / "scripts/host/gpuscope").exists()
                         else ""):
        declare, declare_env = [], {"CASMI_GPUSCOPE_MEM": memory_max, "CASMI_GPUSCOPE_VRAM": vram,
                                    **({"CASMI_GPUSCOPE_TIME_LIMIT": limit} if own_limit else {})}
    elif (snap / "scripts/host/casmi_admission.py").exists():
        declare = ["--mem", memory_max, "--vram", vram, *own_limit]
    else:
        declare = ["--mem", memory_max]
        print(f"snap_submit: snapshot {snap.name} predates GPU admission; its job runs unadmitted", file=sys.stderr)
    scope = [str(snap / "scripts/host/gpuscope"), *declare, "--"]
    run = ['bash', '-c', f'set -o pipefail; {pool}'
           '"$@" 2>&1 | tee -a "$0"', str(logs / f"{name}.log"),
           PYTHON, str(snap / "scripts/chain_sf/rss.py"), f"{line}/{name}", str(SNAP / "rss.jsonl"), "--", *scope, *cmd]
    out = subprocess.run(["mlq", "submit", "--json", "--name", f"casmi-{line}-{name}", "--time-limit", limit,
                          "--cwd", str(snap),
                          *(x for k, v in {**env, **declare_env}.items() for x in ("--env", f"{k}={v}")),
                          "--env", f"XDG_RUNTIME_DIR=/run/user/{uid}",
                          "--env", f"DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/{uid}/bus", *opts, "--", *run],
                         capture_output=True, text=True, check=True)
    job = json.loads(out.stdout)["id"]
    with open(SNAP / "jobs.jsonl", "a") as f:
        f.write(json.dumps({"job": job, "hash": snap.name, "name": name, "time": time.time(),
                            "compiler_cache": str(cache), **record}) + "\n")
    print(json.dumps({"job": job, "snapshot": snap.name, "cwd": str(snap), "log": str(logs / f"{name}.log"),
                      "compiler_cache": str(cache), "head": record["head"], "dirty": record["dirty"]}))


if __name__ == "__main__":
    if sys.argv[1:] == ["--prune"]:
        print(json.dumps({"pruned": prune()}))
    elif len(sys.argv) < 4 or "--" not in sys.argv:
        raise SystemExit(
            "usage: snap_submit.py NAME LIMIT --memory-max SIZE --vram GIB [--snapshot HASH] [--compile-threads N]"
            " [--line LINE] [--no-check] [--lead-approved REASON] [mlq submit options ...] -- COMMAND ... | --prune"
        )
    else:
        submit(sys.argv[1:])
