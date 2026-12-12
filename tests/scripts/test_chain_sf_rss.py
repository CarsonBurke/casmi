"""scripts/chain_sf/rss.py: a GPU job's end-of-run summary must say how much of its lease it used the card, and warn
when it mostly held the card idle or declared far more VRAM than it used. On 2026-11-23, 3.6 of 8.3 GPU lease-hours
were jobs the card ran 6% of the time or less, which no admission policy could recover."""
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "scripts/chain_sf/rss.py"
_spec = spec_from_loader("rss", SourceFileLoader("rss", str(_PATH)))
rss = module_from_spec(_spec)
_spec.loader.exec_module(rss)


def test_a_lease_under_the_busy_floor_and_an_inflated_vram_declaration_warn():
    assert rss.lease_warnings(8.0, 7.5, 0.6) == ""
    idle = rss.lease_warnings(15.0, 12.5, 0.02)
    assert "WARNING: the card ran this job's kernels 2% of its lease" in idle and "declared" not in idle
    over = rss.lease_warnings(22.0, 7.1, 0.5)
    assert "WARNING: 22 GiB VRAM declared for a 7.1 GiB peak" in over and "--vram 9" in over
    assert "for a 0.0 GiB peak" in rss.lease_warnings(16.0, 0.0, None)  # declared, never touched the card
    assert rss.lease_warnings(None, 0.0, None) == ""  # a CPU job


def test_a_jobs_share_sums_its_cgroup_and_the_cgroups_under_it():
    by = {"/a/mlq-1.scope": 30.0, "/a/mlq-1.scope/w": 20.0, "/a/mlq-1.scopex": 50.0, "/b": 9.0}
    assert rss.mine(by, "/a/mlq-1.scope") == 50.0


def test_an_unwatched_job_says_its_vram_and_busy_share_were_not_measured_not_zero(monkeypatch):
    monkeypatch.setenv("MLQ_JOB_ID", "24414")
    assert rss.vram_claim(10.0, 4.0) == ", 10 GiB VRAM (peak 40% of it)"
    unwatched = rss.vram_claim(10.0, None)
    assert "0%" not in unwatched and "not measured" in unwatched and "gpulog busy 24414" in unwatched
    assert rss.vram_claim(None, None) == ""
