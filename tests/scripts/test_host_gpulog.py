"""scripts/host/gpulog: the report's idle-while-queued share must count awake GPU-queue time only. A suspend once
read as a single 9 h, 25 W sample and as most of a day's idle; queued CPU jobs read as GPU work waiting."""
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "scripts/host/gpulog"
_spec = spec_from_loader("gpulog", SourceFileLoader("gpulog", str(_PATH)))
gpulog = module_from_spec(_spec)
_spec.loader.exec_module(gpulog)


def _row(dt, w, running=(), queued_gpu=(), gate=None, queued=None, stalls=None):
    row = {"t": 0, "dt": dt, "w": w, "util": 0, "mem_gib": 0, "running": list(running), "names": {},
           "queued": len(queued_gpu) if queued is None else queued, "queued_gpu": list(queued_gpu), "gate": gate}
    return row if stalls is None else {**row, "stalls": stalls}


def test_gaps_are_not_idle_and_cpu_only_queues_are_not_gpu_work():
    rows = [_row(32900, 25, running=[1], queued_gpu=[2]),          # suspended: a gap
            _row(10, 30, running=[1], queued_gpu=[2]),             # idle beside a lease, gate open
            _row(10, 30, queued_gpu=[2], gate="jobs memory full 24.76% >= 10.00%"),
            _row(10, 30, queued=3),                                 # only CPU jobs queued
            _row(10, 400, running=[1], queued_gpu=[2])]            # busy
    s = gpulog.summarise(rows)
    assert s["gap"] == 32900 and s["awake"] == 40
    assert s["gpu_queued"] == 30 and s["idle_gpu_queued"] == 20
    assert dict(s["idle_by"]) == {"jobs running; gate open": 10, "nothing running; gate jobs memory full": 10}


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
            "controller": {"gate": "1 attempts ramping; window is 1", "memoryHeadroom": 3 << 30, "vramFree": 20 << 30,
                           "memoryCharges": [{"job": 1, "charge": 5 << 30, "resident": 4 << 30}]}}
    f = gpulog.snapshot_fields(snap)
    assert f["running"] == [1] and f["queued"] == [2, 3] and f["queued_gpu"] == [2]
    assert f["gate"] == "1 attempts ramping; window is 1" and f["headroom_gib"] == 3.0
    assert f["charges"] == {"1": [5.0, 4.0]} and f["vram_free_gib"] == 20.0
    assert gpulog.gate_kind("desktop io full 23.12% >= 20.00%") == "desktop io full"
    assert gpulog.gate_kind(None) == "open"
    assert gpulog.gate_kind(f["gate"]) == "attempts ramping; window is"


def _scope(root, slice_, name, full, current, cap, anon):
    d = root / slice_ / name
    d.mkdir(parents=True)
    (d / "memory.pressure").write_text(f"some avg10={full + 1:.2f} avg60=0 avg300=0 total=1\n"
                                       f"full avg10={full:.2f} avg60=0 avg300=0 total=1\n")
    (d / "memory.max").write_text(f"{cap}\n" if cap else "max\n")
    (d / "memory.current").write_text(f"{current}\n")
    (d / "memory.stat").write_text(f"anon {anon}\nfile 1\nshmem 0\n")


def test_stalls_name_each_job_scope_stalling_with_its_anon_share_and_cap(tmp_path):
    g = 2**30
    _scope(tmp_path, "mlqueue.slice", "mlq-24146-19157-bee3b5e5.scope", 23.0, int(7.7 * g), 8 * g, int(3.6 * g))
    _scope(tmp_path, "mlqueue.slice", "mlq-24150-19160-aaaaaaaa.scope", 2.0, g, 4 * g, g)  # below STALL_PCT
    _scope(tmp_path, "mlq.slice/mlq-jobs.slice", "casmi-gpu-24151-1.scope", 12.0, g, 4 * g, 3 * g)
    _scope(tmp_path, "mlqueue.slice", "mlq-24152-1-bbbbbbbb.scope", 30.0, g, None, g)  # uncapped
    (tmp_path / "mlqueue.slice" / "other.scope").mkdir()  # no job's
    assert gpulog.stalls(tmp_path) == {"24146": [23.0, 0.45, True], "24151": [12.0, 0.75, False],
                                       "24152": [30.0, None, False]}


def test_gated_idle_time_goes_to_the_job_stalling_most():
    gate = "jobs memory full 13.69% >= 10.00%"
    rows = [_row(10, 30, running=[1, 2], queued_gpu=[3], gate=gate, stalls={"1": [23.0, 0.45, True], "2": [13.7, .2, False]}),
            _row(10, 30, running=[1], queued_gpu=[3], gate=gate, stalls={}),
            _row(10, 30, running=[1], queued_gpu=[3], gate=gate),            # recorded before stalls
            _row(10, 30, running=[1], queued_gpu=[3], stalls={"1": [23.0, 0.45, True]})]  # gate open
    assert dict(gpulog.summarise(rows)["gated_by"]) == {("jobs memory full", 1, True): 10,
                                                       ("jobs memory full", None, None): 10}


def test_the_lease_table_puts_each_lines_idle_lease_hours_on_it_from_per_job_sm():
    assert gpulog.job_of("/user.slice/x/mlqueue.slice/mlq-24202-19300-ab12cd34.scope") == "24202"
    assert gpulog.job_of("/user.slice/x/mlq.slice/mlq-jobs.slice/casmi-gpu-24151-1.scope/sub") == "24151"
    assert gpulog.job_of("/user.slice/x/app.slice/kitty.scope") is None
    assert gpulog.sm_by_job({"/a/mlq-7-1-aa.scope": 60.0, "/a/mlq-7-1-aa.scope/w": 70.0, "/a/x.scope": 9.0}) == \
        {"7": 100.0}
    assert [gpulog.line_of(n) for n in ("casmi-inverse2-bagfast-v2", "cpujob-kaggle-tests", "kaggle-fsi-risky",
                                        "msgrpo_kda_v1")] == ["inverse2", "kaggle", "kaggle", "msgrpo"]
    rows = [{**_row(3600, 300, running=[1, 2]), "running_gpu": [1, 2], "sm": {"1": 80.0},
             "names": {"1": "casmi-omni-train", "2": "kaggle-e2e"}},
            {**_row(3600, 300, running=[2]), "running_gpu": [2], "sm": {"2": 10.0}, "names": {"2": "kaggle-e2e"}},
            {**_row(3600, 300, running=[2]), "running_gpu": [2], "names": {"2": "kaggle-e2e"}}]  # no sm: skipped
    rows = [{**r, "dt": 10} for r in rows]
    t = gpulog.lease_table(rows)
    h = 10 / 3600
    assert t["omni"][0] == 1 and abs(t["omni"][1] - h) < 1e-12 and abs(t["omni"][2] - 0.8 * h) < 1e-12
    assert t["kaggle"][0] == 1 and abs(t["kaggle"][1] - 2 * h) < 1e-12 and abs(t["kaggle"][2] - 0.1 * h) < 1e-12


def test_snapshot_fields_name_the_running_jobs_that_declare_vram():
    snap = {"jobs": [{"id": 1, "state": "running", "name": "a", "resources": {"declared": {"vramBytes": 1 << 30}}},
                     {"id": 2, "state": "running", "name": "b", "resources": {"declared": {"memoryBytes": 1}}}]}
    assert gpulog.snapshot_fields(snap)["running_gpu"] == [1]


def test_one_jobs_busy_share_is_its_sm_over_the_samples_it_ran_in_whatever_code_it_ran():
    rows = [{**_row(10, 300, running=[7, 8]), "sm": {"7": 50.0}, "names": {"7": "casmi-inverse2-devbatch"}},
            {**_row(10, 300, running=[7]), "sm": {}, "names": {"7": "casmi-inverse2-devbatch"}},  # 0%: "-" in pmon
            {**_row(10, 300, running=[7]), "names": {}},  # before per-job SM: left out
            {**_row(9999, 25, running=[7]), "sm": {"7": 100.0}},  # a gap: left out
            {**_row(10, 300, running=[8]), "sm": {"8": 90.0}}]
    lease, ran, name = gpulog.job_busy(rows, "7")
    assert (lease, ran, name) == (20, 5.0, "casmi-inverse2-devbatch")
    assert gpulog.job_busy(rows, "9")[0] == 0
