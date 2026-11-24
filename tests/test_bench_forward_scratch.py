"""The refit forward's peaks input: streamed in bounded leases by default, or (opt-in) a staged pack of about 100 GB
of scratch that never outlives the phase that reads it."""

import json
import math
from argparse import Namespace

import pytest

from scripts.bench import refit_forward_run

# a warm stage's stream plan: 768 blocks, a 100 s plan, and a probe collating 1.0 s a block on 3 workers
STREAM = {"mode": "stream", "blocks": 768, "shuffle_seed": 0, "recipe": None, "plan_s": 100.0, "peak_pairs": 4 * 10**8,
          "probe": {"first_block_s": 10.0, "block_s": 1.0, "anon_peak_gb": 3.0, "scope": {"anon_start_gb": 1.0}}}


@pytest.fixture
def work(tmp_path, monkeypatch):
    (tmp_path / "inverse-driven-cost.json").write_text(json.dumps({"total_gpu_s": 0, "total_cpu_s": 0}))
    staged = []

    def stage(command, output):
        staged.append(list(map(str, command)))
        if output.name == "forward-warm":
            output.mkdir(parents=True)
            if "--stage" in staged[-1]:
                (output / "native/blocks").mkdir(parents=True)
                (output / "native/blocks/000000.pt").write_bytes(b"x")
                native = {"mode": "staged", "blocks": 1}
            else:
                native = STREAM
            (output / "manifest.json").write_text(json.dumps({"native": native}))
        else:
            output.mkdir(parents=True)

    monkeypatch.setattr(refit_forward_run, "stage", stage)
    monkeypatch.setattr(refit_forward_run, "scoped", lambda *args, **_: list(args))
    monkeypatch.setattr(refit_forward_run, "fit_forward", lambda *_: 1.0)
    monkeypatch.setattr(refit_forward_run.receipt, "write", lambda *_: None)
    a = Namespace(work=tmp_path, data=tmp_path, prepared=tmp_path, run=tmp_path, workers=2,
                  stage=False, max_pack_gib=120, min_free_gb=150, live=True)
    return a, staged


def test_the_pack_budget_reaches_a_staged_warm_stage(work, monkeypatch):
    a, staged = work
    a.stage = True
    monkeypatch.setattr(refit_forward_run, "donor_phase", lambda *_, **__: 1.0)
    refit_forward_run.run(a, a.work / "history")
    warm = staged[0]
    assert warm[warm.index("--max-pack-gib") + 1] == "120" and warm[warm.index("--min-free-gb") + 1] == "150"


def test_a_successful_staged_peaks_keeps_the_warm_manifest_and_drops_the_pack(work, monkeypatch):
    a, _ = work
    a.stage = True
    monkeypatch.setattr(refit_forward_run, "donor_phase", lambda *_, **__: 1.0)
    refit_forward_run.run(a, a.work / "history")
    assert (a.work / "forward-warm/manifest.json").is_file()
    assert not (a.work / "forward-warm/native/blocks").exists()


def test_a_staged_failure_before_peaks_completes_removes_the_whole_warm_stage(work, monkeypatch):
    a, _ = work
    a.stage = True

    def failed(*_, **__):
        raise RuntimeError("peaks lease failed")

    monkeypatch.setattr(refit_forward_run, "donor_phase", failed)
    with pytest.raises(RuntimeError, match="peaks lease failed"):
        refit_forward_run.run(a, a.work / "history")
    assert not (a.work / "forward-warm").exists()


def test_streamed_peaks_run_in_ordered_leases_under_the_cap(work, monkeypatch):
    a, staged = work
    calls = []

    def phase(_a, _history, phase, _done, limit, _common, **kw):
        calls.append((phase, kw.get("key", phase), limit, kw.get("extra", ()), kw.get("job"), kw.get("score")))
        return 1.0

    monkeypatch.setattr(refit_forward_run, "donor_phase", phase)
    refit_forward_run.run(a, a.work / "history")
    assert "--stage" not in staged[0] and "--max-pack-gib" not in staged[0]
    warm = staged[0]
    assert warm[warm.index("--loader-workers") + 1] == str(refit_forward_run.LOADER_WORKERS)
    peaks = [c for c in calls if c[0] == "peaks"]
    # 2 leases would plan 835 s and 857 s, over 85% of the cap: 3 leases of 256 blocks
    assert [c[1] for c in peaks] == ["peaks-0", "peaks-1", "peaks-2"]
    assert [c[3][:2] for c in peaks] == [("--lease", "0/3"), ("--lease", "1/3"), ("--lease", "2/3")]
    # 1.2 x (48 s setup + the 100 s plan + the probe's 10 s start + 256 blocks at the GPU's 1.4 s), and the last
    # lease's validation of 4e8 pairs (18 s)
    assert [c[2] for c in peaks] == [620, 620, 642]
    # the probe's 3.0 GB and the CUDA context's 2.0 GB, at 1.2; the job adds the wrapper and page cache; one CPU
    # for the scorer and each loader worker
    assert peaks[0][4] == {"memory": "8G", "vram": 12, "cpus": refit_forward_run.LOADER_WORKERS + 1}
    assert peaks[0][5]["memory_max"] == "6G"
    assert [c[0] for c in calls] == ["peaks", "peaks", "peaks", "readout"]


def test_later_leases_declare_from_lease_zeros_measurement(tmp_path):
    history = tmp_path / "history"
    history.mkdir()
    started = tmp_path / "forward-peaks/peaks.partial/started.json"
    started.parent.mkdir(parents=True)
    timing = {"blocks": 384, "loader_wait_s": 100.0, "compute_s": 476.0, "seconds": 636.0}
    started.write_text(json.dumps({"done": [0], "leases": [timing]}))
    (history / "peaks-0.json").write_text(json.dumps({"job": 7, "anon_peak_bytes": 5 * 2**30, "leased_gpu_s": 650.0,
                                                       "memory_peak_bytes": 9 * 2**30}))
    measured = refit_forward_run.measured_lease(tmp_path, history)
    # its own setup (the attempt's 650 s wall less its 576 s loop) and 1.5 s a block, plus the validation, at 1.2
    assert refit_forward_run.lease_limit(STREAM, 1, 3, measured) == math.ceil(1.2 * (74 + 1.5 * 256))
    assert refit_forward_run.lease_limit(STREAM, 2, 3, measured) == math.ceil(1.2 * (74 + 1.5 * 256 + 18))
    # a lease 0 far slower than its probe: the later leases are held at the cap, never refused for good
    slow = (timing | {"compute_s": 1100.0, "seconds": 1260.0}, measured[1])
    assert refit_forward_run.lease_limit(STREAM, 1, 3, slow) == refit_forward_run.LEASE_CAP_S
    score, job = refit_forward_run.lease_memory(STREAM, measured[1])
    assert score["memory_max"] == "6G" and job["memory"] == "11G"


def test_a_slow_probe_splits_the_export_into_more_leases():
    slow = STREAM | {"probe": STREAM["probe"] | {"block_s": 2.5}}
    n = refit_forward_run.peak_leases(slow)
    plan = refit_forward_run.PLAN_SHARE * refit_forward_run.LEASE_CAP_S
    fits = [max(refit_forward_run.lease_limit(slow, k, m) for k in range(m)) <= plan for m in (n - 1, n)]
    assert n > refit_forward_run.peak_leases(STREAM) == 3 and fits == [False, True]
    with pytest.raises(ValueError, match="predates the collation probe"):
        refit_forward_run.peak_leases({k: v for k, v in STREAM.items() if k != "probe"})


def test_a_driver_stopped_mid_lease_leaves_the_export_for_its_rerun(work, monkeypatch):
    a, _ = work
    partial = a.work / "forward-peaks/peaks.partial"

    def phase(*_, key="", **__):
        partial.mkdir(parents=True, exist_ok=True)
        if key == "peaks-1":
            raise SystemExit(143)  # the driver's own SIGTERM, while lease 1's job runs on
        return 1.0

    monkeypatch.setattr(refit_forward_run, "donor_phase", phase)
    monkeypatch.setattr(refit_forward_run, "job_live", lambda _: True)
    with pytest.raises(SystemExit):
        refit_forward_run.run(a, a.work / "history")
    assert partial.exists() and (a.work / "forward-warm/manifest.json").is_file()


def leases(tmp_path, monkeypatch, started, live=False, published=False):
    history = tmp_path / "history"
    history.mkdir()
    for k, job in enumerate((7, 8)):
        (history / f"peaks-{k}.json").write_text(json.dumps({"job": job}))
    partial = tmp_path / "forward-peaks/peaks.partial"
    partial.mkdir(parents=True, exist_ok=True)
    if started is not None:
        (partial / "started.json").write_text(started if isinstance(started, str) else json.dumps(started))
    if published:  # the last lease renamed its export into place, and no manifest was signed after it
        (tmp_path / "forward-peaks/peaks").mkdir()
        (tmp_path / "forward-peaks/peaks/complete.json").write_text("{}")
    monkeypatch.setattr(refit_forward_run, "job_live", lambda _: live)
    refit_forward_run.reconcile_leases(tmp_path, history, 2)
    return partial, sorted(p.name for p in history.iterdir())


def test_a_lease_that_died_part_way_is_retried_alone_on_the_kept_slices(tmp_path, monkeypatch):
    partial, names = leases(tmp_path, monkeypatch, {"done": [0], "running": 1})
    assert partial.exists() and names == ["peaks-0.json", "peaks-1.failed-8.json"]


def test_a_first_lease_that_died_before_any_slice_restarts_the_export(tmp_path, monkeypatch):
    partial, names = leases(tmp_path, monkeypatch, {"done": [], "running": 0})
    assert not partial.exists() and names == ["peaks-0.failed-7.json", "peaks-1.failed-8.json"]


def test_an_unreadable_lease_record_restarts_the_export(tmp_path, monkeypatch):
    partial, names = leases(tmp_path, monkeypatch, '{"done": [0], "runn')
    assert not partial.exists() and names == ["peaks-0.failed-7.json", "peaks-1.failed-8.json"]


def test_a_last_lease_that_died_validating_is_retried_alone(tmp_path, monkeypatch):
    partial, names = leases(tmp_path, monkeypatch, {"done": [0], "running": 1, "scored": 1})
    assert partial.exists() and names == ["peaks-0.json", "peaks-1.failed-8.json"]


def test_an_export_that_died_before_its_rename_is_left_to_finish(tmp_path, monkeypatch):
    (tmp_path / "forward-peaks/peaks.partial").mkdir(parents=True)
    (tmp_path / "forward-peaks/peaks.partial/complete.json").write_text("{}")
    _, names = leases(tmp_path, monkeypatch, None)
    assert (tmp_path / "forward-peaks/peaks.partial/complete.json").is_file()
    assert names == ["peaks-0.json", "peaks-1.json"]


def test_a_published_export_without_its_manifest_keeps_every_receipt(tmp_path, monkeypatch):
    _, names = leases(tmp_path, monkeypatch, None, published=True)
    assert names == ["peaks-0.json", "peaks-1.json"]
    assert refit_forward_run.lease_done(tmp_path, 0) and refit_forward_run.lease_done(tmp_path, 1)


def test_a_live_recovery_lease_is_never_settled_under(tmp_path, monkeypatch):
    history = tmp_path / "history"
    history.mkdir()
    (history / "peaks-1-recover0.json").write_text(json.dumps({"job": 9}))
    (tmp_path / "forward-peaks/peaks.partial").mkdir(parents=True)
    monkeypatch.setattr(refit_forward_run, "job_live", lambda record: record.name == "peaks-1-recover0.json")
    refit_forward_run.reconcile_leases(tmp_path, history, 2)
    assert (tmp_path / "forward-peaks/peaks.partial").exists()


def test_a_submission_the_driver_never_receipted_is_resolved_before_settling(tmp_path, monkeypatch):
    """Stopped between `mlq submit` and its receipt: the rerun completes the submission under the same key (mlq
    returns the job it made), and that job, still running, keeps its `.partial`."""
    history = tmp_path / "history"
    history.mkdir()
    (history / "peaks-0.json").write_text(json.dumps({"job": 7}))
    argv = ["mlq", "--idempotency-key", "k-1", "submit"]
    (history / "peaks-1.json").write_text(json.dumps({"intent": argv}))
    partial = tmp_path / "forward-peaks/peaks.partial"
    partial.mkdir(parents=True)
    (partial / "started.json").write_text(json.dumps({"done": [0], "running": 1}))
    submitted = []
    monkeypatch.setattr(refit_forward_run.subprocess, "check_output",
                        lambda args, **_: submitted.append(args) or json.dumps({"id": 8}))
    monkeypatch.setattr(refit_forward_run, "job_state", lambda job: "running" if job == 8 else "failed")
    refit_forward_run.reconcile_leases(tmp_path, history, 2)
    assert submitted == [argv] and json.loads((history / "peaks-1.json").read_text()) == {"job": 8}
    assert partial.exists() and sorted(p.name for p in history.iterdir()) == ["peaks-0.json", "peaks-1.json"]


def test_booked_records_its_intent_before_it_submits(tmp_path, monkeypatch):
    record = tmp_path / "peaks-0.json"

    def submit(args, **_):
        assert json.loads(record.read_text()) == {"intent": args}  # durable before mlq sees it
        raise SystemExit(143)  # the driver stopped mid-submit

    monkeypatch.setattr(refit_forward_run.subprocess, "check_output", submit)
    with pytest.raises(SystemExit):
        refit_forward_run.booked(record, ["mlq", "--idempotency-key", "k", "submit"])
    monkeypatch.setattr(refit_forward_run.subprocess, "check_output", lambda args, **_: json.dumps({"id": 5}))
    assert refit_forward_run.booked(record, ["other"]) == 5  # the recorded argv, not a new one
    assert json.loads(record.read_text()) == {"job": 5}


def test_a_lease_that_keeps_failing_asks_for_diagnosis(tmp_path):
    history = tmp_path / "history"
    history.mkdir()
    for job in range(refit_forward_run.MAX_RETRIES + 1):
        (history / f"peaks-1.failed-{job}.json").write_text("{}")
    a = Namespace(work=tmp_path, run=tmp_path)
    with pytest.raises(RuntimeError, match="diagnose"):
        refit_forward_run.donor_phase(a, history, "peaks", lambda: False, 600, [], key="peaks-1")


def test_a_lease_that_failed_before_scoring_is_retried_alone(tmp_path, monkeypatch):
    partial, names = leases(tmp_path, monkeypatch, {"done": [0], "running": None})
    assert partial.exists() and names == ["peaks-0.json", "peaks-1.failed-8.json"]


def test_nothing_is_touched_while_a_lease_job_may_run(tmp_path, monkeypatch):
    partial, names = leases(tmp_path, monkeypatch, {"done": [0], "running": 1}, live=True)
    assert partial.exists() and names == ["peaks-0.json", "peaks-1.json"]


def test_donor_phase_resubmits_under_a_fresh_key_and_recovers_on_a_gpu_lease(tmp_path, monkeypatch):
    for name in ("fit-guided/shortlist.parquet", "best.pt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    history = tmp_path / "history"
    history.mkdir()
    (history / "peaks-1.failed-8.json").write_text("{}")
    booked, raw = [], tmp_path / "forward-peaks/peaks/complete.json"

    def book(record, argv):
        booked.append((record.name, argv))
        return 9 + len(booked)

    def follow(job):
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text("{}")  # the lease published its export, then died before the manifest
        if job == 11:  # the recovery lease signs it
            (tmp_path / "forward-peaks/manifest.json").write_text("{}")
        return None

    monkeypatch.setattr(refit_forward_run, "booked", book)
    monkeypatch.setattr(refit_forward_run, "follow", follow)
    monkeypatch.setattr(refit_forward_run, "job_state", lambda _: "succeeded")
    monkeypatch.setattr(refit_forward_run, "scoped", lambda *args, **kw: [*args, kw])
    monkeypatch.setattr(refit_forward_run, "lease_receipt", lambda job: {"job": job, "leased_gpu_s": 5.0})
    monkeypatch.setattr(refit_forward_run.receipt, "write", lambda *_: None)
    a = Namespace(work=tmp_path, run=tmp_path)
    done = (tmp_path / "forward-peaks/manifest.json").is_file
    assert refit_forward_run.donor_phase(a, history, "peaks", done, 600, [], key="peaks-1", recover=True,
                                         extra=("--lease", "1/2")) == 5.0
    (first, lease), (second, recovery) = booked
    key = lambda argv: argv[argv.index("--idempotency-key") + 1]  # noqa: E731
    assert first == "peaks-1.json" and key(lease).endswith("-retry1")
    # rss.py measures the lease and hands gpuscope its whole command, declarations and all
    wrapped = lease[lease.index("--") + 1:]
    assert wrapped[1:5] == [str(refit_forward_run.RSS), "peaks-1", str(history / "rss.jsonl"), "--"]
    assert second == "peaks-1-recover0.json" and key(recovery).endswith("-recover0")
    assert recovery[recovery.index("--time-limit") + 1] == f"{refit_forward_run.RECOVER_S}s"
    assert recovery[recovery.index("--vram") + 1] != "0G"


def test_lease_done_reads_the_partial_exports_record(tmp_path):
    started = tmp_path / "forward-peaks/peaks.partial/started.json"
    started.parent.mkdir(parents=True)
    started.write_text(json.dumps({"done": [0]}))
    assert refit_forward_run.lease_done(tmp_path, 0) and not refit_forward_run.lease_done(tmp_path, 1)
    (tmp_path / "forward-peaks/manifest.json").write_text("{}")
    assert refit_forward_run.lease_done(tmp_path, 1)


def test_a_sigterm_unwinds_the_temporary_stage(tmp_path):
    """mlq cancels with SIGTERM; with the handler installed, the warm stage's TemporaryDirectory is removed."""
    import subprocess
    import sys

    script = (
        "import os, signal, sys, tempfile, time\n"
        "from scripts.bench.refit_evidence_run import exit_on_sigterm\n"
        "exit_on_sigterm()\n"
        f"with tempfile.TemporaryDirectory(prefix='.forward-warm.', dir={str(tmp_path)!r}) as d:\n"
        "    print(d, flush=True)\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        "    time.sleep(30)\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 128 + 15 and done.stdout.strip()
    assert not list(tmp_path.glob(".forward-warm.*"))


def test_the_collation_probe_times_its_blocks_and_reads_the_scope():
    from scripts.bench.refit_forward_scores import probe_collation

    pulled = []

    class Loader:
        def __iter__(self):
            for i in range(10):
                pulled.append(i)
                yield {"block": i}

    probe = probe_collation(Loader(), 4)
    assert pulled == [0, 1, 2, 3] and probe["blocks"] == 4
    assert probe["first_block_s"] >= 0 and probe["block_s"] >= 0
    assert probe["anon_peak_gb"] is None or probe["anon_peak_gb"] > 0


def donor(tmp_path, monkeypatch, follow, state=lambda _: "succeeded"):
    for name in ("fit-guided/shortlist.parquet", "best.pt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    history = tmp_path / "history"
    history.mkdir()
    booked = []

    def book(record, argv):
        booked.append(record.name)
        return 10 + len(booked)

    monkeypatch.setattr(refit_forward_run, "booked", book)
    monkeypatch.setattr(refit_forward_run, "follow", follow)
    monkeypatch.setattr(refit_forward_run, "job_state", state)
    monkeypatch.setattr(refit_forward_run, "scoped", lambda *args, **kw: [*args, kw])
    monkeypatch.setattr(refit_forward_run, "lease_receipt", lambda job: {"job": job, "leased_gpu_s": 5.0})
    monkeypatch.setattr(refit_forward_run.receipt, "write", lambda *_: None)
    return Namespace(work=tmp_path, run=tmp_path), history, booked


def test_a_failed_recovery_is_followed_by_the_next(tmp_path, monkeypatch):
    raw = tmp_path / "forward-peaks/peaks/complete.json"
    raw.parent.mkdir(parents=True)
    raw.write_text("{}")
    manifest = tmp_path / "forward-peaks/manifest.json"

    def follow(job):
        if job == 13:  # the second recovery signs it; the first failed
            manifest.write_text("{}")

    a, history, booked = donor(tmp_path, monkeypatch, follow)
    assert refit_forward_run.donor_phase(a, history, "peaks", manifest.is_file, 600, [], key="peaks-1",
                                         recover=True) == 5.0
    assert booked == ["peaks-1.json", "peaks-1-recover0.json", "peaks-1-recover1.json"]


def test_a_lease_job_mlq_pruned_is_not_followed_forever(tmp_path, monkeypatch):
    def follow(job):
        raise AssertionError("a pruned job is not followed")

    a, history, _ = donor(tmp_path, monkeypatch, follow, state=lambda _: None)
    with pytest.raises(RuntimeError, match="exited without its signed output"):
        refit_forward_run.donor_phase(a, history, "peaks", lambda: False, 600, [], key="peaks-0")


def test_packed_slices_are_collated_ahead_and_removed_once_scored(work, monkeypatch):
    """Slice k + 1 is packed by its CPU job while lease k scores; the GPU lease reads its slice (no loader
    workers, FORWARD_JOB's CPUs) and the slice is removed once scored."""
    a, _ = work
    a.live = False
    events, scored = [], set()

    class Pack:
        def __init__(self, argv, **_):
            k = int(argv[argv.index("--lease") + 1].split("/")[0])
            events.append(("pack", k, argv))
            (a.work / f"forward-pack-{k}").mkdir()
            (a.work / f"forward-pack-{k}/manifest.json").write_text("{}")

        def wait(self):
            return 0

    def phase(_a, _history, phase, _done, limit, _common, **kw):
        if phase == "peaks":
            k = int(kw["key"].split("-")[1])
            assert (a.work / f"forward-pack-{k}/manifest.json").is_file()
            events.append(("lease", k, limit, kw["extra"], kw["job"]))
            scored.add(k)
        return 1.0

    monkeypatch.setattr(refit_forward_run.subprocess, "Popen", Pack)
    monkeypatch.setattr(refit_forward_run, "donor_phase", phase)
    monkeypatch.setattr(refit_forward_run, "lease_done", lambda _work, k: k in scored)
    monkeypatch.setattr(refit_forward_run, "job_live", lambda _: False)
    refit_forward_run.run(a, a.work / "history")
    # 1.2 x (48 s + 384 blocks at 1.4 s + the last's 18 s): 2 leases fit; each pack 1.2 x (60 s + 384 s)
    assert [e[:2] for e in events] == [("pack", 0), ("pack", 1), ("lease", 0), ("lease", 1)]
    leases = [e for e in events if e[0] == "lease"]
    assert [e[2] for e in leases] == [703, 725]
    assert all(e[3][2:] == ("--packed",) for e in leases)
    assert leases[0][4]["cpus"] == refit_forward_run.FORWARD_JOB["cpus"] and leases[0][4]["memory"] == "6G"
    pack = events[0][2]
    assert pack[pack.index("--threads") + 1] == "4" and pack[pack.index("--time-limit") + 1] == "9m"
    assert "systemd-run" not in pack  # it runs in the cpujob's own scope
    assert not any((a.work / f"forward-pack-{k}").exists() for k in range(2))


def test_a_stale_pack_and_a_killed_jobs_temporary_one_are_packed_again(work, monkeypatch):
    a, _ = work
    a.live = False
    stale = a.work / "forward-pack-0"
    (stale / "native").mkdir(parents=True)
    (stale / "manifest.json").write_text(json.dumps({"lease": [0, 2]}))
    (stale / "native/manifest.json").write_text(json.dumps({"parts": 768, "recipe": None, "shuffle_seed": 1}))
    (a.work / ".forward-pack-1.abc").mkdir()
    packed = []

    class Pack:
        def __init__(self, argv, **_):
            k = int(argv[argv.index("--lease") + 1].split("/")[0])
            assert not (a.work / f"forward-pack-{k}").exists() and not list(a.work.glob(f".forward-pack-{k}.*"))
            packed.append(k)

        def wait(self):
            return 0

    monkeypatch.setattr(refit_forward_run.subprocess, "Popen", Pack)
    monkeypatch.setattr(refit_forward_run, "donor_phase", lambda *_, **__: 1.0)
    monkeypatch.setattr(refit_forward_run, "job_live", lambda _: False)
    refit_forward_run.run(a, a.work / "history")
    assert packed == [0, 1]
