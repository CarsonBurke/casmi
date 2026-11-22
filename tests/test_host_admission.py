"""The admission shared by scripts/host/cpujob and scripts/host/gpuscope (`casmi_admission`), and gpuscope's rule.
A fault here raises no error: it oversubscribes host memory or VRAM (an OOM kill of another line's job), lets a
newer job overtake an older one for ever, or idles the card behind a share nobody holds."""
import importlib.machinery
import importlib.util
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

HOST = Path(__file__).resolve().parents[1] / "scripts/host"


def load(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    loader.exec_module(module)
    return module


admission = load("casmi_admission", HOST / "casmi_admission.py")
gpuscope = load("gpuscope_under_test", HOST / "gpuscope")


def test_a_younger_job_waits_while_the_oldest_fits_and_a_dead_pid_frees_its_place(tmp_path):
    book = admission.Ledger(tmp_path)
    older = subprocess.Popen(["sleep", "60"])
    with book as s:
        s["waiting"]["000000000"], s["next"] = {"pid": older.pid, "since": time.time()}, 1
    got = []
    waiter = threading.Thread(target=lambda: got.append(admission.admit(
        book, {"pid": os.getpid(), "since": time.time()}, lambda s, t: ((lambda j: "main"), len(s["waiting"])),
        lambda n, _w: got.append(n), poll=0.02)))
    waiter.start()
    time.sleep(0.3)
    assert got and set(got) == {2}  # it fits, but so does the older job, which goes first
    older.kill()
    older.wait()
    waiter.join(5)
    assert got[-1] == "000000001"
    with book as s:
        assert s["running"]["000000001"]["pool"] == "main" and not s["waiting"]
    admission.release(book, "000000001")
    with book as s:
        assert not s["running"]


def queue(*jobs: dict) -> dict:
    return {"waiting": {f"{i:09d}": j for i, j in enumerate(jobs)}, "running": {}}


NOW = 10_000.0


@pytest.mark.parametrize(("head_waited", "head_fits", "starts"), [
    (60, False, "main"),  # backfill: the head can't start, so the younger job that fits does
    (60, True, None),  # the head fits: it goes first
    (admission.STARVE_S, False, None),  # the head has waited past the bound: nothing overtakes it
])
def test_backfill_is_bounded_by_the_heads_wait(head_waited, head_fits, starts):
    state = queue({"name": "head", "since": NOW - head_waited}, {"name": "small", "since": NOW})
    place = lambda j: "main" if j["name"] == "small" or head_fits else None  # noqa: E731
    assert admission.may_start(state, "000000001", place, NOW) == starts
    assert admission.may_start(state, "000000000", place, NOW) == ("main" if head_fits else None)


def test_the_lane_starts_past_even_a_starved_head():
    state = queue({"name": "head", "since": NOW - 10 * admission.STARVE_S}, {"name": "test", "since": NOW})
    place = lambda j: admission.LANE if j["name"] == "test" else None  # noqa: E731
    assert admission.may_start(state, "000000001", place, NOW) == admission.LANE


cpujob = load("cpujob_under_test", HOST / "cpujob")


def cpu(mem: float, threads: int, minutes: float | None = None, pool: str = "main") -> dict:
    return {"mem": mem, "threads": threads, "minutes": minutes, "pool": pool}


def test_cpujob_holds_the_lane_reserve_for_small_short_jobs():
    full = [cpu(14, 22)]  # the main pool's 18 - 4 GB and 24 - 2 threads, all taken
    assert cpujob.place(cpu(1, 1), full, 18, 24, 100) is None
    assert cpujob.place(cpu(1, 2, minutes=5), full, 18, 24, 100) == admission.LANE
    assert cpujob.place(cpu(1, 2, minutes=6), full, 18, 24, 100) is None  # too long for the lane
    assert cpujob.place(cpu(1, 3, minutes=2), full, 18, 24, 100) is None  # too wide
    assert cpujob.place(cpu(1, 1, minutes=2), full + [cpu(3, 2, 5, admission.LANE)], 18, 24, 100) is None  # lane full
    assert cpujob.place(cpu(4, 2, minutes=2), [], 18, 24, 3.9) is None  # the desktop reserve binds every pool


def test_cpujob_main_pool_counts_only_main_jobs_and_runs_a_big_job_alone():
    lane = [cpu(4, 2, 5, admission.LANE)]
    assert cpujob.place(cpu(14, 22), lane, 18, 24, 100) == "main"
    assert cpujob.place(cpu(14.5, 4), lane, 18, 24, 100) == "main"  # alone in the main pool
    assert cpujob.place(cpu(1, 1), lane + [cpu(14.5, 4)], 18, 24, 100) is None
    assert cpujob.place(cpu(1, 1), [{"mem": 2.0, "threads": 2}], 18, 24, 100) == "main"  # an old entry is main's


def test_a_finished_job_releases_its_share_without_cleanup(tmp_path):
    gone = subprocess.Popen(["true"])
    gone.wait()
    book = admission.Ledger(tmp_path)
    with book as s:
        s["running"]["000000000"] = {"pid": gone.pid, "mem": 10.0}
        s["running"]["000000001"] = {"pid": os.getpid(), "mem": 2.0}
    with book as s:
        assert list(s["running"]) == ["000000001"]


BUDGETS = {"mem": 18.0, "vram": 30.0}


def job(mem: float, vram: float = 0.0, unit: str = "new") -> dict:
    return {"mem": mem, "vram": vram, "unit": unit}


def readings(mem: tuple = (0.0, {}), vram: tuple = (0.0, {}), fixed_vram: float = 0.0) -> dict:
    return {"mem": (*mem, 0.0), "vram": (*vram, fixed_vram)}


def fits(new: dict, running: list[dict], seen: dict) -> bool:
    return gpuscope.decide(new, running, seen, BUDGETS)[0]


@pytest.mark.parametrize(("running", "seen", "largest", "too_big"), [
    ([job(10, unit="a")], readings(), 8, 8.5),  # declarations sum
    ([job(4, unit="a")], readings(mem=(9.0, {"a": 9.0})), 9, 9.5),  # a job over its declaration counts its use
    ([job(8, unit="a")], readings(mem=(5.0, {"a": 5.0})), 10, 10.5),  # under it, its declaration, counted once
    ([], readings(mem=(12.0, {})), 6, 6.5),  # memory the ledger cannot see (an old snapshot's job) counts
    ([job(5, unit="a")], readings(mem=(9.0, {"a": 3.0})), 7, 7.5),  # both together: 5 declared + 6 unseen
])
def test_host_admission_counts_declared_measured_and_unseen(running, seen, largest, too_big):
    assert fits(job(largest), running, seen) and not fits(job(too_big), running, seen)


def test_vram_binds_on_its_own_and_counts_other_processes():
    running = [job(2, vram=12, unit="a")]
    seen = readings(vram=(16.0, {"a": 10.0}))  # 6 GiB of the desktop and an agent's GPU test
    assert fits(job(2, vram=12), running, seen) and not fits(job(2, vram=12.5), running, seen)


def test_a_job_that_cannot_fit_runs_alone_once_only_what_never_leaves_remains():
    big = job(20)
    assert not fits(big, [job(1, unit="a")], readings())  # it waits for every admitted job
    assert not fits(big, [], readings(mem=(5.0, {})))  # and for jobs the ledger cannot see (an old snapshot's)
    assert fits(big, [], readings(mem=(0.1, {})))
    assert not fits(job(1), [job(20, unit="a")], readings())  # and nothing joins it
    display = readings(vram=(2.2, {}), fixed_vram=2.2)  # VRAM no job holds, which never leaves
    for vram in (29.0, 30.0, 40.0):  # under the budget but not beside the display, at it, and over it
        assert fits(job(1, vram=vram), [], display)
    assert not fits(job(1, vram=29), [], readings(vram=(6.0, {}), fixed_vram=2.2))  # an agent's GPU test holds 3.8
    assert not fits(job(15, vram=40), [], readings(mem=(4.0, {}), vram=(2.2, {}), fixed_vram=2.2))


def test_a_resource_declared_as_none_never_holds_a_job_back():
    assert fits(job(1, vram=0), [job(1, vram=29, unit="a")], readings(vram=(31.0, {"a": 28.8}), fixed_vram=2.2))


def test_the_card_reading_splits_what_never_leaves_from_other_jobs(monkeypatch):
    base = "/" + str(admission.USER_CGROUP.relative_to("/sys/fs/cgroup"))
    by = {f"{base}/app.slice/kitty.scope": 0.4, f"{base}/agents.slice/run-p1.scope": 3.0,
          f"{base}/mlq.slice/{gpuscope.SLICE}/casmi-gpu-7-1.scope": 6.0,
          f"{base}/mlq.slice/{gpuscope.SLICE}/casmi-gpu-8-1.scope": 5.0}
    monkeypatch.setattr(gpuscope.admission, "gpu_memory", lambda: (16.2, 31.8, by))
    used, mine, fixed = gpuscope.measure([job(4, vram=8, unit="casmi-gpu-7-1")])["vram"]
    assert (used, mine) == (16.2, {"casmi-gpu-7-1": 6.0})
    assert fixed == pytest.approx(16.2 - 14.4 + 0.4)  # what no process holds, and the desktop's


def test_unmeasured_resources_count_declarations_only():
    assert fits(job(8, vram=20), [job(10, vram=10, unit="a")], {"mem": None, "vram": None})
    assert not fits(job(9, vram=20), [job(10, vram=10, unit="a")], {"mem": None, "vram": None})
