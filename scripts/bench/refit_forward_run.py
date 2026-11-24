"""Fit the guarded forward stack and refit the full W1 stage-two ensemble."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from casmi import receipt
from casmi.cache import locked
from casmi.forward.refit import lease_command
from scripts.bench.incumbent_drive import lease_receipt
from scripts.bench.refit_evidence_run import (
    FORWARD_JOB,
    FORWARD_SCORE,
    LIVE,
    REFIT_PRIORITY,
    ROOT,
    exit_on_sigterm,
    follow,
    job_state,
    scoped,
    stage,
    submission,
)

TERMINAL = {"completed", "culled"}
# Streamed peaks run in GPU leases of at most LEASE_CAP_S, each a contiguous slice of the shuffled blocks: as few as
# fit under the cap (`peak_leases`, at least 2), so a timeout costs one slice. Lease 0's limit and memory come from
# the warm stage's collation probe (`refit_forward_scores.probe_collation`, LOADER_WORKERS workers on the warm job's
# CPUs); every later lease's from lease 0's own measurement (its timing in `started.json`, its peak in mlq).
LEASE_CAP_S = 900
# The probe plans the leases to this share of the cap, so a lease 0 slower than its probe leaves the later leases,
# declared from its measurement, room under the cap.
PLAN_SHARE = 0.85
PEAK_SETUP_S = 48  # checkpoint, stores and the CUDA graph's capture (staged reads)
PEAK_BLOCK_S = 1.4  # GPU time per full block (staged reads): the floor however fast the collation
MARGIN = 1.2
# The last lease validates and hashes the whole export: about 9 bytes a peak pair (density, noise, written), read
# at no less than VALIDATE_BPS from a cold page cache.
VALIDATE_BYTES_PER_PAIR, VALIDATE_BPS = 9, 200e6
# A recovery lease re-signs a complete export (reuse, the host binding's hashes): no scoring.
RECOVER_S = 300
# A streamed lease's CPUs: the scorer and LOADER_WORKERS collation workers, one CPU each (the 4-CPU host cap).
LOADER_WORKERS = 3
# The scorer's host memory beyond the warm probe's process (the plan and stores it also holds): torch's CUDA context,
# pinned staging and the model, a bound until lease 0 measures it.
CUDA_HOST_GB = 2.0
# A job's mlq `--memory` covers gpuscope's scope plus the wrapper and page cache.
JOB_OVER_SCOPE_GB = 2
# A lease whose job ended without its slice is resubmitted at most this often before the driver asks for diagnosis.
MAX_RETRIES = 2
# Packed leases (the default): each slice is collated ahead by a CPU job (`refit_forward_scores pack`, LOADER_WORKERS
# workers on PACK_CPUS) while the lease before it scores, so the GPU lease reads blocks rather than waiting on the
# collation, which the warm probe measured slower than the GPU (2.2 s a block on 3 workers against 1.4 s).
PACK_CPUS = 4
# The pack job's cap: the warm probe's scope peaked at 11.4 GB with page cache (1.6 GB anon) under 12G.
PACK_MEMORY = "12G"
PACK_CAP_S = 1800  # a CPU job stays under 30 minutes
PACK_SETUP_S = 60  # stores, the plan and the workers' start (the warm stage: 66 s with its own work)
RSS = Path(__file__).resolve().parents[2] / "scripts/chain_sf/rss.py"
CPUJOB = Path(__file__).resolve().parents[2] / "scripts/host/cpujob"


def peak_leases(native: dict, packed: bool = False) -> int:
    """How many leases the export takes: the fewest (at least 2) whose every slice fits PLAN_SHARE of LEASE_CAP_S at
    the probe's rate (and, packed, whose pack job fits PACK_CAP_S). Fixed by the warm manifest, so every rerun
    splits alike."""
    if "probe" not in native:
        raise ValueError("the warm plan predates the collation probe: remove forward-warm and run it again")
    for n in range(2, 16):
        if (max(lease_limit(native, k, n, packed=packed) for k in range(n)) <= PLAN_SHARE * LEASE_CAP_S
                and (not packed or max(pack_limit(native, k, n) for k in range(n)) <= PACK_CAP_S)):
            return n
    raise ValueError("the streamed export would need more than 15 leases under the cap; profile the collation")


def slice_blocks(blocks: int, k: int, n: int) -> int:
    return (k + 1) * blocks // n - k * blocks // n


def validation_s(native: dict) -> float:
    return native["peak_pairs"] * VALIDATE_BYTES_PER_PAIR / VALIDATE_BPS


def pack_limit(native: dict, k: int, n: int) -> int:
    """Slice k's pack job: its setup and its blocks at the probe's collation rate."""
    return math.ceil(MARGIN * (PACK_SETUP_S + native["probe"]["block_s"] * slice_blocks(native["blocks"], k, n)))


def lease_limit(native: dict, k: int, n: int, measured: tuple | None = None, *, packed: bool = False) -> int:
    """Lease k's time limit. From the warm probe: setup, the plan, the loader's start, and the slice at the slower of
    the GPU (PEAK_BLOCK_S) and the probed collation. From a measured lease (its `started.json` timing and mlq
    receipt): its own setup (its attempt's wall but its block loop) and its block rate. The last lease adds the
    validation. A measured limit above the cap is held at it: a lease that then runs out ends in MAX_RETRIES and
    diagnosis, not a driver that refuses every rerun."""
    size = slice_blocks(native["blocks"], k, n)
    if measured is None and packed:
        setup, rate = PEAK_SETUP_S, PEAK_BLOCK_S  # no live plan or loader: the GPU reads the packed blocks
    elif measured is None:
        probe = native["probe"]
        setup = PEAK_SETUP_S + native["plan_s"] + probe["first_block_s"]
        rate = max(PEAK_BLOCK_S, probe["block_s"])
    else:
        timing, saved = measured
        loop = timing["loader_wait_s"] + timing["compute_s"]
        # the attempt's wall also holds the imports, the checkpoint and stores before the export's own clock starts
        wall = max(timing["seconds"], saved.get("leased_gpu_s", 0.0))
        setup, rate = wall - loop, loop / timing["blocks"]
    final = validation_s(native) if k == n - 1 else 0.0
    limit = math.ceil(MARGIN * (setup + rate * size + final))
    return limit if measured is None else min(limit, LEASE_CAP_S)


def lease_memory(native: dict, measured: dict | None = None, *, packed: bool = False) -> tuple[dict, dict]:
    """(gpuscope's scope, mlq's job) declarations of a streamed lease: from the warm probe's collation peak (packed:
    its process before the workers started) plus CUDA_HOST_GB, or from an earlier lease's mlq-measured anonymous and
    total (page cache included) peaks. A packed lease has no loader workers: FORWARD_JOB's CPUs."""
    cpus = FORWARD_JOB["cpus"] if packed else LOADER_WORKERS + 1
    if measured is None or measured.get("anon_peak_bytes") is None:
        host = native["probe"]["scope"]["anon_start_gb"] if packed else native["probe"]["anon_peak_gb"]
        scope_gb = math.ceil(MARGIN * (host + CUDA_HOST_GB))
        job_gb = scope_gb + JOB_OVER_SCOPE_GB
    else:
        scope_gb = math.ceil(MARGIN * measured["anon_peak_bytes"] / 2**30)
        job_gb = max(scope_gb + JOB_OVER_SCOPE_GB, math.ceil(MARGIN * measured["memory_peak_bytes"] / 2**30))
    score = {"memory_max": f"{scope_gb}G", "vram": FORWARD_SCORE["vram"]}
    job = FORWARD_JOB | {"memory": f"{job_gb}G", "cpus": cpus}
    return score, job


def booked(path: Path, argv: list[str]) -> int:
    """The job of a lease receipt, submitting it first if need be. The intent (argv with its idempotency key) is
    written before `mlq submit`, so a driver stopped in between leaves a record a rerun completes: the same key
    returns the job mlq already made, or makes it if the first submit never arrived."""
    record = json.loads(path.read_text()) if path.exists() else {}
    if "job" in record:
        return record["job"]
    argv = record.get("intent", argv)
    if "intent" not in record:
        receipt.write(path, {"intent": argv})
    job = int(json.loads(subprocess.check_output(argv, cwd=ROOT, text=True))["id"])
    receipt.write(path, {"job": job})
    return job


def fit_forward(a, history: Path) -> float:
    status = a.run / "run_state.json"
    total = 0.0
    number = 0
    while True:
        number += 1
        record = history / f"fit-{number:03d}.json"
        state = json.loads(status.read_text()) if status.exists() else {"status": "new", "step": 0}
        if record.exists():
            saved = json.loads(record.read_text())
            if "leased_gpu_s" in saved:
                if not saved["valid"]:
                    raise RuntimeError(f"forward lease {saved['job']} requires diagnosis")
                total += saved["leased_gpu_s"]
                continue
        elif state["status"] in TERMINAL:
            break
        elif total >= a.fit_budget * 60:
            raise RuntimeError(f"forward fitting reached its review threshold at {total / 60:.2f} GPU-min")
        job = booked(record, lease_command(a.prepared, a.run, number, REFIT_PRIORITY, a.resident))
        follow(job)
        resource = a.run / "leases" / f"{number:03d}.json"
        after = json.loads(status.read_text()) if status.exists() else {}
        valid = resource.is_file() and after.get("status") in (TERMINAL | {"paused"})
        measured = lease_receipt(job)
        receipt.write(record, measured | {"valid": valid, "state": after})
        total += measured["leased_gpu_s"]
        if not valid:
            raise RuntimeError(f"forward lease {job} has no durable pause or terminal checkpoint receipt")
    if not (a.run / "best.pt").is_file():
        raise ValueError("the forward outcome did not select a best checkpoint")
    return total


def donor_phase(a, history: Path, phase: str, done, limit: int, common: list, *, key: str | None = None,
                extra: tuple = (), job: dict = FORWARD_JOB, score: dict = FORWARD_SCORE,
                recover: bool = False) -> float:
    """One signed donor phase as an mlq GPU lease, receipted under `history/{key}.json`. `done()` says whether the
    phase's output exists; `recover` re-signs a complete peak export on the CPU when the lease died after it."""
    key = key or phase
    record = history / f"{key}.json"
    if done() and record.exists():
        previous = json.loads(record.read_text())
        if "leased_gpu_s" in previous:
            return previous["leased_gpu_s"]
    if done() and not record.exists():
        raise ValueError("the signed donor forward phase has no lease receipt")
    attempt = len(list(history.glob(f"{key}.failed-*.json")))
    if attempt > MAX_RETRIES and not record.exists():
        raise RuntimeError(f"{key} failed {attempt} times; diagnose it before another lease")
    if limit > LEASE_CAP_S:
        raise ValueError(f"{key} needs a bounded forward stage smaller than its current plan")
    name = f"casmi-bench-clean-forward-{key}"
    shortlist = receipt.file_digest(a.work / "fit-guided/shortlist.parquet")["sha256"]
    model = receipt.file_digest(a.run / "best.pt")["sha256"]
    # rss.py measures the lease (wall, memory, VRAM and the GPU's busy share) into the history's rss.jsonl
    command = [sys.executable, str(RSS), key, str(history / "rss.jsonl"), "--",
               *scoped("scripts.bench.refit_forward_scores", phase, *common, *extra, gpu=True, **score)]
    args = submission(f"{name}-{shortlist[:16]}-{model[:16]}" + (f"-retry{attempt}" if attempt else ""), name, limit,
                      command, **job)
    number = booked(record, args)
    known = job_state(number) is not None  # a job mlq pruned has ended: nothing to follow or measure
    if not done():
        result = follow(number) if known else None
        # The export is complete and its manifest is not: re-sign it from the reused export. Its bindings name the
        # GPU, so this is a short GPU lease of its own, not a CPU pass. A recovery that failed is followed by the next.
        for r in range(MAX_RETRIES + 1) if recover else ():
            if done() or not exported(a.work):
                break
            again = submission(f"{name}-{shortlist[:16]}-{model[:16]}-recover{r}", f"{name}-recover", RECOVER_S,
                               command, **job)
            recovery = booked(history / f"{key}-recover{r}.json", again)
            if job_state(recovery) is not None:
                follow(recovery)
        if not done():
            if result is not None:
                result.check_returncode()
            raise RuntimeError(f"{key} exited without its signed output")
    measured = lease_receipt(number) if known else {"job": number, "job_state": "pruned", "leased_gpu_s": 0.0}
    receipt.write(record, measured)
    return measured["leased_gpu_s"]


def exported(work: Path) -> bool:
    """The export is complete (`complete.json`, published or about to be renamed into place by the next lease),
    whether or not its manifest was signed after it."""
    root = work / "forward-peaks"
    return any((root / name).is_file() for name in ("manifest.json", "peaks/complete.json", "peaks.partial/complete.json"))


def lease_done(work: Path, k: int) -> bool:
    """Lease k's slice is in the export: the export is published, or the `.partial` export records k as done."""
    if exported(work):
        return True
    started = work / "forward-peaks/peaks.partial/started.json"
    return started.is_file() and k in json.loads(started.read_text()).get("done", [])


def job_live(record: Path) -> bool:
    """The receipted mlq job may still run (or be admitted): its files are not ours to remove. A job mlq does not
    know (pruned) is not running; an unreachable mlqd is an error (`job_state`), never an answer."""
    if not record.is_file():
        return False
    saved = json.loads(record.read_text())
    if "job" not in saved:
        return True  # an intent never resolved: perhaps submitted, so not ours to clean under
    return job_state(saved["job"]) in LIVE


def reconcile_leases(work: Path, history: Path, n: int) -> None:
    """Before the lease loop, settle what an earlier run left.

    - A receipt holding only an intent (the driver stopped around `mlq submit`) is completed first, under its own
      idempotency key, so a lease mlq admitted is never invisible.
    - Nothing is touched while a receipted lease or recovery job may still run (the loop follows it), nor once the
      export is published (the last lease's recovery signs it).
    - A `.partial` with no readable record, or no finished slice, holds nothing to keep: it is removed.
    - Otherwise the first lease not done, and every later one, has its receipt set aside: it is submitted again and
      (a retry) resumes the `.partial`, clearing its own positions and keeping the earlier leases' slices."""
    records = [history / f"peaks-{k}.json" for k in range(n)]
    pending = [*records, *history.glob("peaks-*-recover*.json")]
    for record in pending:
        if record.is_file() and "intent" in (intent := json.loads(record.read_text())) and "job" not in intent:
            booked(record, intent["intent"])
    if exported(work) or any(map(job_live, pending)):
        return
    partial = work / "forward-peaks/peaks.partial"
    if partial.exists():
        try:
            started = json.loads((partial / "started.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            started = {"done": []}
        if not started.get("done"):
            shutil.rmtree(partial)
    first = next((k for k in range(n) if not lease_done(work, k)), n)
    for record in records[first:]:
        if record.is_file():
            job = json.loads(record.read_text())["job"]
            record.rename(record.with_name(f"{record.stem}.failed-{job}.json"))


def measured_lease(work: Path, history: Path) -> tuple[dict, dict] | None:
    """Lease 0's timing (from the `.partial` export's record) and its mlq receipt (measured peaks), once done."""
    started = work / "forward-peaks/peaks.partial/started.json"
    record = history / "peaks-0.json"
    if not (started.is_file() and record.is_file()):
        return None
    timing = json.loads(started.read_text()).get("leases", [])
    saved = json.loads(record.read_text())
    return (timing[0], saved) if timing else None


def pack_dir(work: Path, k: int) -> Path:
    return work / f"forward-pack-{k}"


def pack_command(a, history: Path, native: dict, k: int, n: int) -> list[str]:
    """Slice k's pack as a cpujob of PACK_CPUS, measured by rss.py beside the lease receipts."""
    minutes = math.ceil(pack_limit(native, k, n) / 60)
    return [str(CPUJOB), "--mem", PACK_MEMORY, "--threads", str(PACK_CPUS), "--name", f"genrank-donor-pack-{k}",
            "--time-limit", f"{minutes}m", "--", sys.executable, str(RSS), f"pack-{k}", str(history / "rss.jsonl"),
            "--", *scoped("scripts.bench.refit_forward_scores", "pack", "--work", a.work, "--data", a.data,
                          "--prepared", a.prepared, "--workers", LOADER_WORKERS, "--lease", f"{k}/{n}",
                          "--max-pack-gib", a.max_pack_gib, "--min-free-gb", a.min_free_gb, job_scope=True)]


def stream_peaks(a, history: Path, native: dict, common: list) -> float:
    """The streamed export as `peak_leases` leases in order, each a slice of the plan's blocks, declared from the
    warm probe (lease 0) or lease 0's measurement (the rest). Packed (the default), slice k + 1 is collated by its
    CPU job while lease k scores, and each slice's pack is removed once its lease has scored it."""
    packed = not a.live
    n = peak_leases(native, packed)
    reconcile_leases(a.work, history, n)
    packs: dict[int, subprocess.Popen] = {}

    warm = json.loads((a.work / "forward-warm/manifest.json").read_text())

    def current(k: int) -> bool:
        """Slice k's pack is signed for this lease of this warm plan and donor shortlist."""
        signed, header = pack_dir(a.work, k) / "manifest.json", pack_dir(a.work, k) / "native/manifest.json"
        if not (signed.is_file() and header.is_file()):
            return False
        signed, header = json.loads(signed.read_text()), json.loads(header.read_text())
        return (signed.get("lease") == [k, n] and all(signed.get(key) == warm.get(key) for key in ("donors", "folds", "roster"))
                and (header.get("parts"), header.get("recipe"), header.get("shuffle_seed"))
                == (native["blocks"], native["recipe"], native["shuffle_seed"]))

    def start(k: int) -> None:
        if k < n and k not in packs and not lease_done(a.work, k) and not current(k):
            # a stale or partial pack (a killed job's temporary directory too) is scratch: packed again
            for stale in (pack_dir(a.work, k), *a.work.glob(f".forward-pack-{k}.*")):
                shutil.rmtree(stale, ignore_errors=True)
            packs[k] = subprocess.Popen(pack_command(a, history, native, k, n), cwd=ROOT)

    def finish(k: int) -> None:
        if k in packs and (code := packs.pop(k).wait()):
            raise RuntimeError(f"the pack of slice {k} failed (exit {code}); see {history / 'rss.jsonl'}")

    total = 0.0
    try:
        for k in range(n):
            final = k == n - 1
            done = ((lambda: (a.work / "forward-peaks/manifest.json").is_file()) if final
                    else (lambda k=k: lease_done(a.work, k)))
            if packed:
                start(k)
                finish(k)
                start(k + 1)  # collated while lease k scores: one pack at a time, so one disk floor holds
            measured = measured_lease(a.work, history) if k else None
            if measured is None:
                limit = lease_limit(native, k, n, packed=packed)
                score, job = lease_memory(native, packed=packed)
            else:
                limit = lease_limit(native, k, n, measured)
                score, job = lease_memory(native, measured[1], packed=packed)
            mode = ("--packed",) if packed else ("--loader-workers", LOADER_WORKERS)
            total += donor_phase(a, history, "peaks", done, limit, common, key=f"peaks-{k}", recover=final,
                                 job=job, score=score, extra=("--lease", f"{k}/{n}", *mode))
            if packed and lease_done(a.work, k) and not job_live(history / f"peaks-{k}.json"):
                shutil.rmtree(pack_dir(a.work, k), ignore_errors=True)
    finally:
        for child in packs.values():  # a stopped driver stops its packs (their own cleanup runs)
            child.terminate()
            child.wait()
    return total


def run(a, history: Path) -> None:
    budget = json.loads((a.work / "inverse-driven-cost.json").read_text())
    if budget["total_gpu_s"] > 73 * 60 * 1.25 or budget["total_cpu_s"] > 15 * 3600 * 1.25:
        raise ValueError("the inverse-driven refit exceeded the approved band by more than 25%")
    history.mkdir(exist_ok=True)
    common = ["--work", a.work, "--data", a.data, "--prepared", a.prepared, "--model-run", a.run, "--workers", a.workers]
    warm = a.work / "forward-warm"
    pack = (["--stage", "--max-pack-gib", a.max_pack_gib, "--min-free-gb", a.min_free_gb] if a.stage
            else ["--loader-workers", LOADER_WORKERS])  # the probe collates as a lease will
    stage(scoped("scripts.bench.refit_forward_scores", "warm", *common, *pack), warm)
    native = json.loads((warm / "manifest.json").read_text())["native"]
    peaks_done = (a.work / "forward-peaks/manifest.json").is_file
    if native["mode"] == "stream":
        costs = {"fit": fit_forward(a, history), "peaks": stream_peaks(a, history, native, common)}
    else:
        # The staged pack (warm/native/blocks) is scratch of about 100 GB: it is removed once peaks has read it, and
        # on any failure before that the whole warm stage goes with it (a rerun stages it again). Never while the
        # peaks job may still read it: a driver stopped mid-lease leaves the pack for its rerun to follow.
        try:
            cap = round(PEAK_SETUP_S + PEAK_BLOCK_S * native["blocks"])
            if cap > 900:
                raise ValueError("the staged forward export needs more than a 15-minute lease; stream it in leases")
            costs = {"fit": fit_forward(a, history)}
            costs["peaks"] = donor_phase(a, history, "peaks", peaks_done, cap, common, recover=True)
        except BaseException:
            if not peaks_done() and not job_live(history / "peaks.json"):
                shutil.rmtree(warm, ignore_errors=True)
            raise
        finally:
            if not job_live(history / "peaks.json"):
                shutil.rmtree(warm / "native/blocks", ignore_errors=True)
    costs["readout"] = donor_phase(a, history, "readout", (a.work / "forward-scores/manifest.json").is_file, 180, common)
    stage(scoped("scripts.bench.refit_rank", "fit-stage2", "--data", a.data, "--work", a.work, "--workers", 4,
                 memory_max="12G"),
          a.work / "fit-stage2")
    receipt.write(a.work / "full-w1-cost.json", {"inverse_driven": budget, "forward_gpu_s": costs,
                                                "total_gpu_s": budget["total_gpu_s"] + sum(costs.values())})


def main() -> None:
    exit_on_sigterm()
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "work", "prepared", "run"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 7))
    p.add_argument("--fit-budget", type=float, default=32.5, help="forward fit review threshold in leased GPU-minutes")
    p.add_argument("--fit-only", action="store_true", help="prepare the selected guarded forward checkpoint")
    p.add_argument("--fit-history", type=Path, help="reuse the existing guarded forward lease receipts")
    p.add_argument("--resident", type=Path, help="signed compact forward inputs for on-device expansion")
    p.add_argument("--stage", action="store_true", help="stage the packed peaks input on disk (about 100 GB for the "
                   "donor roster) and read it in one lease, instead of streaming it in bounded leases")
    p.add_argument("--max-pack-gib", type=int, default=96, help="--stage, and each packed slice: the scratch budget")
    p.add_argument("--min-free-gb", type=int, default=150, help="--stage and packed slices: disk a pack must leave "
                   "free")
    p.add_argument("--live", action="store_true", help="collate each streamed slice inside its GPU lease instead of "
                   "packing it ahead in a CPU job")
    a = p.parse_args()
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.resolve())
    history = a.fit_history or a.work / ("forward-resident-leases" if a.resident is not None else "forward-leases")
    with locked(history / "controller.lock"):
        if a.fit_only:
            history.mkdir(parents=True, exist_ok=True)
            leased = fit_forward(a, history)
            receipt.write(history / "complete.json", {
                "inputs": receipt.file_digest(a.prepared / "manifest.json"),
                "checkpoint": receipt.file_digest(a.run / "best.pt"),
                "run": str(a.run),
                "status": json.loads((a.run / "run_state.json").read_text()),
                "leased_gpu_s": leased,
            })
        else:
            run(a, history)


if __name__ == "__main__":
    main()
