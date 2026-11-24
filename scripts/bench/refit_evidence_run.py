"""Prepare and lease guarded donor evidence in bounded, resumable parts."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from casmi import receipt
from casmi.cache import locked
from scripts.bench.incumbent_drive import lease_receipt

ROOT = Path(__file__).resolve().parents[2]
REFIT_PRIORITY = 2
LIVE = {"queued", "held", "running"}
GPUSCOPE = ROOT / "scripts/host/gpuscope"
# Inverse reads on the clean W1 stack (2026-11-21, 52 parts): anon peak 2.23 GB, reserved VRAM 9.44 GiB.
INVERSE_READ = {"memory_max": "2800M", "vram": 10}
# Forward peaks, readout and stage-2 shortlist scoring have no GPU measurement yet: the old 4 GiB scope cap and a VRAM
# bound above the forward model's batch working set. Their manifests record gpu_peak_bytes; tighten after the first.
FORWARD_SCORE = {"memory_max": "4G", "vram": 12}
# What each lease declares to mlq, which admits on measured and declared memory, VRAM and CPU (controlled admission,
# 2026-11-22). `memory` is the attempt's hard cap over gpuscope's scope, the wrapper and page cache: about 1.3x the
# peak with page cache. An inverse read peaked at 4.5 GB with page cache (job 23035, at the lead's 7G); forward and
# training are unmeasured. VRAM is gpuscope's bound, charged in full until a run confirms it.
INVERSE_READ_JOB = {"memory": "7G", "vram": INVERSE_READ["vram"], "cpus": 2}
FORWARD_JOB = {"memory": "8G", "vram": FORWARD_SCORE["vram"], "cpus": 2}
INVERSE_TRAIN_JOB = {"memory": "8G", "vram": 28, "cpus": 4}
# No compile directory of its own: Inductor's is the host's one shared cache (`casmi.compile_cache`), keyed by
# content, and Numba's is its default (beside the source, or the user's cache for a read-only snapshot).


JOB_SCOPES = ("/agents-casmi.slice/cpujob-", "/mlqueue.slice/mlq-")


def in_job_scope() -> bool:
    """Whether this process runs in a job's own scope: a `scripts/host/cpujob` scope or an mlq attempt's. A CPU stage
    started from one stays in it: a transient scope of its own would sit outside the job's cgroup, uncapped by its
    declaration and unseen by its measurement (np-rank, 2026-11-22: cpujob measured 0.2 GB of a 13G job)."""
    cgroup = Path("/proc/self/cgroup").read_text()
    return any(scope in cgroup for scope in JOB_SCOPES)


def scoped(module: str, *args, gpu: bool = False, memory_max: str | None = None, vram: float | None = None,
           source: Path = ROOT / "src", polars_threads: int = 2, job_scope: bool | None = None) -> list[str]:
    """A bounded command for one stage. A GPU stage declares its measured host memory and VRAM to gpuscope, which
    admits it beside other mlq jobs and runs it in its own capped scope. A CPU stage gets an idle-weight scope of its
    own, or, inside a cpujob, runs in the job's scope. `job_scope` says the command will run in a job's scope (a
    cpujob this process submits) whatever this process's own."""
    target = 10 if gpu else 19
    if gpu:
        if memory_max is None or vram is None:
            raise ValueError(f"GPU stage {module} must declare its measured host memory and VRAM")
        scope = [str(GPUSCOPE), "--mem", memory_max, "--vram", str(vram), "--"]
    elif job_scope or job_scope is None and in_job_scope():
        scope = []  # the job's own scope caps and measures the stage; its declaration covers the largest stage
    else:
        scope = ["systemd-run", "--user", "--scope", "--slice=agents.slice", "--property=CPUWeight=idle",
                 "--property=IOWeight=1", f"--property=MemoryMax={memory_max or '6G'}", "--property=MemorySwapMax=0"]
    return [*scope, "env",
            f"PYTHONPATH={source}:{ROOT}", f"POLARS_MAX_THREADS={polars_threads}", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1",
            "NUMBA_NUM_THREADS=2",
            sys.executable, str(Path(__file__).with_name("run_priority.py")), str(target),
            sys.executable, "-m", module, *map(str, args)]


def _terminate(signum, _frame):
    raise SystemExit(128 + signum)


def exit_on_sigterm() -> None:
    """mlq cancels a job with SIGTERM, whose default action skips every `finally` and context exit. As SystemExit it
    unwinds them, so a cancelled stage removes its scratch and temporary directories."""
    signal.signal(signal.SIGTERM, _terminate)


def stage(command: list[str], out: Path) -> None:
    """Run a CPU stage unless its output is signed. If the driver is stopped, the child gets SIGTERM (its own
    cleanup runs), not subprocess.run's SIGKILL."""
    if (out / "manifest.json").is_file():
        return
    with subprocess.Popen(command, cwd=ROOT) as child:
        try:
            code = child.wait()
        except BaseException:
            child.terminate()
            try:
                child.wait(120)
            except subprocess.TimeoutExpired:
                child.kill()
            raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def submission(key: str, name: str, limit_s: int, command: list, *, memory: str, vram: int, cpus: int,
               priority: int = REFIT_PRIORITY) -> list[str]:
    """The `mlq submit` argv of a refit GPU lease. No job-count cap: mlq sizes concurrency from the declarations."""
    uid = os.getuid()
    return ["mlq", "--idempotency-key", key, "submit", "--json", "--name", name, "--priority", str(priority),
            "--memory", memory, "--vram", f"{vram}G", "--cpus", str(cpus), "--cwd", str(ROOT),
            "--time-limit", f"{limit_s}s", "--env", f"XDG_RUNTIME_DIR=/run/user/{uid}",
            "--env", f"DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/{uid}/bus", "--", *map(str, command)]


# How long `job_state` waits out an unreachable mlqd (a restart takes seconds) before it gives up.
REACH_TRIES, REACH_EVERY_S = 60, 10


def job_state(job: int) -> str | None:
    """The job's mlq state, or None if mlq does not know it (never submitted, or pruned: in neither case running).
    An unreachable daemon is waited out for REACH_TRIES checks, then an error: never taken for either answer."""
    for _ in range(REACH_TRIES):
        shown = subprocess.run(["mlq", "show", str(job), "--json"], capture_output=True, text=True, check=False)
        if shown.returncode == 0:
            return json.loads(shown.stdout)["state"]
        if "not_found" in shown.stderr:
            return None
        time.sleep(REACH_EVERY_S)
    raise RuntimeError(f"mlqd stayed unreachable for {REACH_TRIES * REACH_EVERY_S} s while showing job {job}")


def follow(job: int) -> subprocess.CompletedProcess:
    """`mlq follow` until the job is terminal. A daemon restart ends a subscription with an error while the job lives
    on, so an exit is believed only once `mlq show` reports a terminal state. A job mlq does not know is an error."""
    while True:
        finished = subprocess.run(["mlq", "follow", str(job)], check=False)
        state = job_state(job)
        if state is None:
            raise RuntimeError(f"mlq does not know job {job} (pruned, or a stale receipt): it cannot be followed")
        if state not in LIVE:
            return finished
        time.sleep(10)


def read_part(data: Path, root: Path, part: dict, idx: int, pack: Path, out: Path, checkpoint: Path,
              spectra: Path | None = None, label: str | None = None, *,
              prepared_fit: Path | None = None,
              priority: int = REFIT_PRIORITY) -> dict:
    record = root / "leases" / f"{idx:04d}.json"
    if (out / "manifest.json").exists() and not record.exists():
        raise ValueError("signed inverse output has no lease receipt")
    runtime = receipt.file_digest(prepared_fit / "manifest.json") if prepared_fit else None
    checkpoint_id = receipt.file_digest(checkpoint)
    pack_id = receipt.file_digest(pack / "manifest.json")
    source = prepared_fit / "runtime/src" if prepared_fit else ROOT / "src"
    command = scoped("scripts.bench.refit_inverse_scores", "read", "--data", data, "--pack", pack,
                     "--checkpoint", checkpoint, "--out", out, gpu=True, source=source, **INVERSE_READ)
    if prepared_fit is not None:
        command.extend(["--prepared-fit", str(prepared_fit)])
    if spectra is not None:
        command.extend(["--spectra", str(spectra)])
    bound = round(65 + 35e-6 * part["pairs"])
    if bound > 900:
        raise ValueError("inverse scoring part exceeds the maximum lease")
    if record.exists():
        saved = json.loads(record.read_text())
        if saved.get("runtime") != runtime:
            raise ValueError("inverse lease was bound to a different scoring runtime")
        job = saved["job"]
    else:
        job_name = f"casmi-bench-clean-{label or root.name}-inv-{idx:04d}"
        plan_id = receipt.file_digest(root / "plan/manifest.json")["sha256"]
        key = f"{job_name}-{plan_id[:16]}-{checkpoint_id['sha256'][:16]}"
        if runtime is not None:
            key += f"-{runtime['sha256'][:16]}"
        made = subprocess.check_output(submission(key, job_name, bound, command, priority=priority, **INVERSE_READ_JOB), text=True)
        job = int(json.loads(made)["id"])
        receipt.write(record, {"part": part, "job": job, "limit_s": bound, "runtime": runtime})
    completed = out / "manifest.json"
    if not completed.exists():
        finished = follow(job)
        if not completed.exists():
            finished.check_returncode()
            raise RuntimeError(f"job {job} exited before publishing signed inverse scores")
    actual = json.loads(completed.read_text())
    expected = {"runtime": runtime, "checkpoint": checkpoint_id, "pack": pack_id, "part": part}
    if any(actual.get(name) != value for name, value in expected.items()):
        raise ValueError(f"inverse job {job} published an unexpected score manifest: {completed}")
    measured = lease_receipt(job)
    if measured["job_state"] == "running":
        follow(job)
        measured = lease_receipt(job)
    if receipt.file_digest(out / "inverse.parquet") != actual["outputs"]["inverse.parquet"]:
        raise ValueError(f"inverse job {job} published a damaged score parquet: {out}")
    receipt.write(record, {"part": part, "limit_s": bound, "runtime": runtime, **measured})
    shutil.rmtree(pack / "blocks", ignore_errors=True)
    return measured


def evidence(a) -> None:
    next_path = a.root / "plan"
    queries = a.donors / "queries.parquet"
    common = ["--data", a.data, "--roster", a.roster, "--donors", queries]
    binding = a.root / "leases"
    binding.mkdir(parents=True, exist_ok=True)
    stage(scoped("scripts.bench.refit_inverse_scores", "plan", *common, "--out", next_path), next_path)
    parts = json.loads((next_path / "manifest.json").read_text())["parts"]
    common += ["--plan", next_path, "--workers", a.workers]

    def prepare(i):
        serial = f"{i:04d}"
        pack, reference = a.root / "packs" / serial, a.root / "reference-scores" / serial
        score_path = a.root / "inverse-scores" / serial
        with locked(pack.with_suffix(".lock")):
            stage(scoped("scripts.bench.refit_reference", "features", *common, "--reference", a.reference,
                         "--hits", a.hits, "--part", i, "--out", reference), reference)
            if not (score_path / "manifest.json").is_file():
                source = a.prepared_fit / "runtime/src" if a.prepared_fit is not None else ROOT / "src"
                mode = ["--compact-cache-reads"] if a.prepared_fit is not None else []
                stage(scoped("scripts.bench.refit_inverse_scores", "pack", *common, "--recipe", a.recipe,
                             "--part", i, "--out", pack, *mode, source=source, memory_max="4G" if mode else None), pack)
        return pack, score_path

    if not parts:
        raise ValueError("there are no candidate–scan requests for this donor stage")
    if a.prepare_only:
        for i in range(min(a.prepare_only, len(parts))):
            prepare(i)
        return
    if a.prepared_fit is not None and (a.out / "manifest.json").exists():
        origin = json.loads((a.out / "manifest.json").read_text())["provenance"]
        if origin.get("runtime") != receipt.file_digest(a.prepared_fit / "manifest.json"):
            raise ValueError("donor scores used a different inverse runtime")
    leased = 0.0
    with ThreadPoolExecutor(max_workers=1) as pool:
        current = pool.submit(prepare, 0)
        for i, part in enumerate(parts):
            pack, out = current.result()
            if i + 1 < len(parts):
                current = pool.submit(prepare, i + 1)
            charged = read_part(a.data, a.root, part, i, pack, out, a.checkpoint, prepared_fit=a.prepared_fit)
            leased += charged["leased_gpu_s"]
    extra = ["--without-library"] if a.without_library else []
    stage(scoped("scripts.bench.refit_evidence", "--donors", a.donors, "--roster", a.roster, "--plan", next_path,
                 "--inverse", a.root / "inverse-scores", "--reference", a.root / "reference-scores",
                 "--out", a.out, *extra), a.out)
    costs = {}
    for name in ("packs", "reference-scores", "inverse-scores"):
        scopes = [json.loads(path.read_text())["scope"] for path in (a.root / name).glob("*/manifest.json")]
        costs[name] = {"cpu_s": sum(r["cpu_s"] for r in scopes), "anon_peak_gb": max(r["anon_peak_gb"] for r in scopes)}
    receipt.write(a.root / "cost.json", {"lease_s": leased, "parts": len(parts), "scope": costs})


def main() -> None:
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "root", "donors", "roster", "reference", "hits", "recipe", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--prepared-fit", type=Path, help="score with the fit’s sealed source")
    p.add_argument("--workers", type=int, default=2, choices=range(1, 5))  # the host's worker limit
    p.add_argument("--without-library", action="store_true")
    p.add_argument("--prepare-only", type=int, default=0, metavar="PARTS", help="stage bounded CPU inputs without a lease")
    a = p.parse_args()
    if a.prepare_only < 0 or (not a.prepare_only and a.checkpoint is None):
        p.error("give a checkpoint for GPU reads, or a positive number of CPU-only parts")
    for name, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, name, value.resolve())
    a.root.mkdir(parents=True, exist_ok=True)
    with locked(a.root / "controller.lock"):
        evidence(a)


if __name__ == "__main__":
    main()
