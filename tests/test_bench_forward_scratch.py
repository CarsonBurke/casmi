"""The refit forward's peaks input: streamed in bounded leases by default, or (opt-in) a staged pack of about 100 GB
of scratch that never outlives the phase that reads it."""

import json
from argparse import Namespace

import pytest

from scripts.bench import refit_forward_run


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
                native = {"mode": "stream", "blocks": 768, "shuffle_seed": 0, "plan_s": 100.0}
            (output / "manifest.json").write_text(json.dumps({"native": native}))
        else:
            output.mkdir(parents=True)

    monkeypatch.setattr(refit_forward_run, "stage", stage)
    monkeypatch.setattr(refit_forward_run, "scoped", lambda *args, **_: list(args))
    monkeypatch.setattr(refit_forward_run, "fit_forward", lambda *_: 1.0)
    monkeypatch.setattr(refit_forward_run.receipt, "write", lambda *_: None)
    a = Namespace(work=tmp_path, data=tmp_path, prepared=tmp_path, run=tmp_path, workers=2,
                  stage=False, max_pack_gib=120, min_free_gb=150)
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
        calls.append((phase, kw.get("key", phase), limit, kw.get("extra", ())))
        return 1.0

    monkeypatch.setattr(refit_forward_run, "donor_phase", phase)
    refit_forward_run.run(a, a.work / "history")
    assert "--stage" not in staged[0] and "--max-pack-gib" not in staged[0]
    peaks = [c for c in calls if c[0] == "peaks"]
    assert [c[1] for c in peaks] == ["peaks-0", "peaks-1"]
    assert [c[3][:2] for c in peaks] == [("--lease", "0/2"), ("--lease", "1/2")]
    # 48 s setup + the warm plan's 100 s + 384 blocks at 1.4 s
    assert [c[2] for c in peaks] == [686, 686]
    assert [c[0] for c in calls] == ["peaks", "peaks", "readout"]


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


def leases(tmp_path, monkeypatch, started, live=False):
    history = tmp_path / "history"
    history.mkdir()
    for k, job in enumerate((7, 8)):
        (history / f"peaks-{k}.json").write_text(json.dumps({"job": job}))
    partial = tmp_path / "forward-peaks/peaks.partial"
    partial.mkdir(parents=True)
    if started is not None:
        (partial / "started.json").write_text(started if isinstance(started, str) else json.dumps(started))
    monkeypatch.setattr(refit_forward_run, "job_live", lambda _: live)
    refit_forward_run.reconcile_leases(tmp_path, history)
    return partial, sorted(p.name for p in history.iterdir())


def test_a_lease_that_died_part_way_restarts_the_export(tmp_path, monkeypatch):
    partial, names = leases(tmp_path, monkeypatch, {"done": [0], "running": 1})
    assert not partial.exists() and names == ["peaks-0.failed-7.json", "peaks-1.failed-8.json"]


def test_an_unreadable_lease_record_restarts_the_export(tmp_path, monkeypatch):
    partial, names = leases(tmp_path, monkeypatch, '{"done": [0], "runn')
    assert not partial.exists() and names == ["peaks-0.failed-7.json", "peaks-1.failed-8.json"]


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
    assert second == "peaks-1-recover1.json" and key(recovery).endswith("-recover1")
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
