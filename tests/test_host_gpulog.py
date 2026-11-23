"""scripts/host/gpulog: the report's idle-while-queued share must count awake GPU-queue time only. A suspend once
read as a single 9 h, 25 W sample and as most of a day's idle; queued CPU jobs read as GPU work waiting."""
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts/host/gpulog"
_spec = spec_from_loader("gpulog", SourceFileLoader("gpulog", str(_PATH)))
gpulog = module_from_spec(_spec)
_spec.loader.exec_module(gpulog)


def _row(dt, w, running=(), queued_gpu=(), gate=None, queued=None):
    return {"t": 0, "dt": dt, "w": w, "util": 0, "mem_gib": 0, "running": list(running), "names": {},
            "queued": len(queued_gpu) if queued is None else queued, "queued_gpu": list(queued_gpu), "gate": gate}


def test_gaps_are_not_idle_and_cpu_only_queues_are_not_gpu_work():
    rows = [_row(32900, 25, running=[1], queued_gpu=[2]),          # suspended: a gap
            _row(10, 30, running=[1], queued_gpu=[2]),             # idle beside a lease, gate open
            _row(10, 30, queued_gpu=[2], gate="jobs memory full 24.76% >= 10.00%"),
            _row(10, 30, queued=3),                                 # only CPU jobs queued
            _row(10, 400, running=[1], queued_gpu=[2])]            # busy
    s = gpulog.summarise(rows)
    assert s["gap"] == 32900 and s["awake"] == 40
    assert s["gpu_queued"] == 30 and s["idle_gpu_queued"] == 20
    assert dict(s["idle_by"]) == {"GPU lease running; gate open": 10, "nothing running; gate jobs memory full": 10}


def test_old_samples_without_queued_gpu_count_every_queued_job():
    row = _row(10, 30, queued=2)
    del row["queued_gpu"], row["gate"]
    s = gpulog.summarise([row])
    assert s["idle_gpu_queued"] == 10 and dict(s["idle_by"]) == {"nothing running; gate unrecorded": 10}


def test_snapshot_fields_keep_gpu_queue_and_gate():
    snap = {"jobs": [{"id": 1, "state": "running", "name": "a"},
                     {"id": 2, "state": "queued", "name": "b", "resources": {"declared": {"vramBytes": 1 << 30}}},
                     {"id": 3, "state": "queued", "name": "c", "resources": {"declared": {"memoryBytes": 1}}},
                     {"id": 4, "state": "held", "name": "d"}],
            "controller": {"gate": "1 attempts ramping; window is 1", "memoryHeadroom": 3 << 30}}
    f = gpulog.snapshot_fields(snap)
    assert f["running"] == [1] and f["queued"] == [2, 3] and f["queued_gpu"] == [2]
    assert f["gate"] == "1 attempts ramping; window is 1" and f["headroom_gib"] == 3.0
    assert gpulog.gate_kind("desktop io full 23.12% >= 20.00%") == "desktop io full"
    assert gpulog.gate_kind(None) == "open"
    assert gpulog.gate_kind(f["gate"]) == "attempts ramping; window is"
