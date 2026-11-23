"""The refit forward's staged pack (about 100 GB of scratch) never outlives the phase that reads it."""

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
            (output / "native/blocks").mkdir(parents=True)
            (output / "native/blocks/000000.pt").write_bytes(b"x")
            (output / "manifest.json").write_text(json.dumps({"native": {"blocks": 1}}))
        else:
            output.mkdir(parents=True)

    monkeypatch.setattr(refit_forward_run, "stage", stage)
    monkeypatch.setattr(refit_forward_run, "scoped", lambda *args, **_: list(args))
    monkeypatch.setattr(refit_forward_run, "fit_forward", lambda *_: 1.0)
    monkeypatch.setattr(refit_forward_run.receipt, "write", lambda *_: None)
    a = Namespace(work=tmp_path, data=tmp_path, prepared=tmp_path, run=tmp_path, workers=2,
                  max_pack_gib=120, min_free_gb=150)
    return a, staged


def test_the_pack_budget_reaches_the_warm_stage(work, monkeypatch):
    a, staged = work
    monkeypatch.setattr(refit_forward_run, "donor_phase", lambda *_: 1.0)
    refit_forward_run.run(a, a.work / "history")
    warm = staged[0]
    assert warm[warm.index("--max-pack-gib") + 1] == "120" and warm[warm.index("--min-free-gb") + 1] == "150"


def test_a_successful_peaks_keeps_the_warm_manifest_and_drops_the_pack(work, monkeypatch):
    a, _ = work
    monkeypatch.setattr(refit_forward_run, "donor_phase", lambda *_: 1.0)
    refit_forward_run.run(a, a.work / "history")
    assert (a.work / "forward-warm/manifest.json").is_file()
    assert not (a.work / "forward-warm/native/blocks").exists()


def test_a_failure_before_peaks_completes_removes_the_whole_warm_stage(work, monkeypatch):
    a, _ = work

    def failed(*_):
        raise RuntimeError("peaks lease failed")

    monkeypatch.setattr(refit_forward_run, "donor_phase", failed)
    with pytest.raises(RuntimeError, match="peaks lease failed"):
        refit_forward_run.run(a, a.work / "history")
    assert not (a.work / "forward-warm").exists()
