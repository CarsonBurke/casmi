"""The admission shared by scripts/host/cpujob and scripts/host/gpuscope (`casmi_admission`), and gpuscope's rule.
A fault here raises no error: it oversubscribes host memory or VRAM (an OOM kill of another line's job), lets a
newer job overtake an older one for ever, or idles the card behind a share nobody holds."""
import importlib.machinery
import importlib.util
import os
import random
import signal
import subprocess
import sys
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


def test_a_head_that_could_never_start_holds_back_no_one():
    # A head too big for the host even with no casmi job running: reserving room for it would stop every job behind
    # it for as long as it waits, and that room never comes.
    state = queue({"name": "head", "since": NOW - 10 * admission.STARVE_S}, {"name": "small", "since": NOW},
                  {"name": "small", "since": NOW})
    place = lambda j: admission.NEVER if j["name"] == "head" else "main"  # noqa: E731
    assert admission.may_start(state, "000000000", place, NOW) is None
    assert admission.may_start(state, "000000001", place, NOW) == "main"
    assert admission.may_start(state, "000000002", place, NOW) is None  # the next head, which fits, goes first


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


def started(mem: float, threads: int = 2, age: float = 3600.0, peak: float = 0.0, unit: str | None = None,
            pool: str = "main") -> dict:
    """A running entry as this cpujob writes it, `age` seconds after it started."""
    return {"mem": mem, "threads": threads, "minutes": None, "pool": pool, "rule": cpujob.RULE, "peak": peak,
            "unit": unit or f"u{mem}-{age}-{threads}", "started": NOW - age, "since": NOW - age, "name": "r"}


def ledger(running: list[dict], *waiting: dict) -> dict:
    return {"running": {f"{i:09d}": j for i, j in enumerate(running)},
            "waiting": {f"{len(running) + i:09d}": j for i, j in enumerate(waiting)}}


def waiter(mem: float, threads: int = 1, waited: float = 0.0, rule: str | None = cpujob.RULE, **kw) -> dict:
    return {"mem": mem, "threads": threads, "minutes": None, "since": NOW - waited, "name": "w",
            **({"rule": rule} if rule else {}), **kw}


def assess(use: dict[str, float] | float = 0.1, free: float = 100.0, ceiling: float = 36.0):
    """cpujob's assess on the default budgets, with each scope reading `use` (by unit) and MemAvailable `free`."""
    read = (lambda j: use.get(j.get("unit"))) if isinstance(use, dict) else (lambda j: use if "unit" in j else None)
    return cpujob.judge(18.0, 24, 10.0, ceiling, read=read, available=lambda: free, clock=lambda: NOW)


def starts(state: dict, ticket: str, **kw) -> str | None:
    where, _ = assess(**kw)(state, ticket)
    return admission.may_start(state, ticket, where, NOW)


def test_a_warming_up_job_is_charged_its_declaration_and_a_settled_one_its_forecast():
    assert cpujob.forecast(started(10, age=cpujob.WARMUP_S - 1), 0.2, NOW) == 10
    assert cpujob.forecast(started(10), 0.2, NOW) == pytest.approx(10 * cpujob.FLOOR)
    assert cpujob.forecast(started(10), None, NOW) == 10  # a scope it can't read (gone, or never started)
    entry = started(10)
    del entry["started"]
    assert cpujob.forecast(entry, 0.2, NOW) == 10  # admitted but not yet stamped
    old = {"mem": 10.0, "threads": 2, "pid": 1, "since": NOW - 3600, "pool": "main"}  # an older cpujob's entry
    assert cpujob.forecast(old, 0.2, NOW) == 10
    # Just admitted, the job holds its whole declaration: nothing else fits beside it until its warm-up ends.
    state = ledger([started(14, age=10)], waiter(1))
    assert starts(state, "000000001") is None
    state = ledger([started(14, age=cpujob.WARMUP_S)], waiter(8))
    assert starts(state, "000000001") == "main"  # 0.4 x 14 + 8 <= 14


def test_a_late_peak_is_charged_as_it_grows_and_its_peak_is_kept_after_it_falls():
    entry = started(10, unit="late")
    state = ledger([entry])
    charges = []
    for use in (0.5, 2.0, 3.6, 6.0, 9.0, 1.0):
        running, _ = cpujob.charged(state, NOW, read=lambda j, u=use: u)
        charges.append(running[0]["charge"])
    assert charges == pytest.approx([4.0, 4.0, 4.5, 7.5, 10.0, 10.0])  # floor, then 1.25 x peak, capped at the mem
    assert entry["peak"] == 9.0  # recorded in the ledger entry, so the next reader keeps it


def test_the_declared_ceiling_holds_however_small_the_forecasts():
    four = [started(4, threads=1, unit=f"t{i}") for i in range(4)]  # 16 GB declared, charged 1.6 GB each
    assert starts(ledger(four, waiter(2)), "000000004", use=0.01, ceiling=36) == "main"
    assert starts(ledger(four, waiter(2)), "000000004", use=0.01, ceiling=20) is None  # 16 + 2 > 20 - 4
    assert starts(ledger(four, waiter(2)), "000000004", use=0.01, ceiling=22) == "main"  # 18, at the line
    five = [started(6, threads=1, unit=f"s{i}") for i in range(5)]  # 30 declared, 12 forecast: the forecast binds
    assert starts(ledger(five, waiter(1.5)), "000000005", use=0.01, ceiling=100) == "main"
    assert starts(ledger(five, waiter(2.5)), "000000005", use=0.01, ceiling=100) is None


def test_admissions_never_break_the_ceiling_or_the_budget_at_their_start():
    """Whatever the jobs use, each admission leaves the main pool's declarations under the ceiling and its forecast
    (the new job at its declaration) inside the budget, unless the job runs alone."""
    rng = random.Random(0)
    for trial in range(300):
        ceiling = (20, 36)[trial % 2]  # one where the ceiling binds before the forecast, and the default
        running = []
        for i in range(40):
            mem = rng.choice([0.5, 1, 2, 4, 6, 8, 10, 14])
            state = ledger(running, waiter(mem, threads=rng.choice([0, 1, 2])))
            use = {j["unit"]: rng.uniform(0, rng.choice([0.1, 1.0])) * j["mem"] for j in running}  # often over-declared
            ticket = f"{len(running):09d}"
            if (pool := starts(state, ticket, use=use, ceiling=ceiling)) is None:
                continue
            charged_now, _ = cpujob.charged(state, NOW, read=lambda j: use.get(j["unit"]))
            main = [j for j in charged_now if j["pool"] != admission.LANE]
            assert not main or (sum(j["mem"] for j in main) + mem <= ceiling - cpujob.LANE_MEM
                                and sum(j["charge"] for j in main) + mem <= 18 - cpujob.LANE_MEM)
            running.append(started(mem, threads=state["waiting"][ticket]["threads"], unit=f"j{i}",
                                   age=rng.choice([0, 60, 600]), pool=pool))


def test_the_starvation_bound_holds_under_forecasts():
    # The head needs its whole declaration, not its floor: 5.2 charged + 10 > 14, though 5.2 + 4 would fit.
    running = [started(13, unit="big")]
    fresh = ledger(running, waiter(10, threads=8, waited=60), waiter(1))
    assert starts(fresh, "000000001") is None
    assert starts(fresh, "000000002") == "main"  # backfill while the head can't start
    starved = ledger(running, waiter(10, threads=8, waited=admission.STARVE_S), waiter(1))
    assert starts(starved, "000000002") is None  # nothing overtakes a starved head, however small
    assert starts(ledger(running, waiter(8, waited=admission.STARVE_S)), "000000001") == "main"  # 5.2 + 8 fits
    assert starts(ledger([], waiter(10, waited=admission.STARVE_S), waiter(1)), "000000000") == "main"


def test_an_oversized_head_lets_small_waiters_run():
    # Ticket 421: a starved head that no drain of casmi's jobs could make room for blocked every waiter for hours.
    # MemAvailable 15 + the 1 GB the running job uses - the 10 GB reserve leaves 6 GB on an empty host, < 12.
    running = [started(4, unit="a")]
    oversized = ledger(running, waiter(12, waited=10 * admission.STARVE_S), waiter(1), waiter(2))
    assert starts(oversized, "000000001", use=1.0, free=15.0) is None
    assert starts(oversized, "000000002", use=1.0, free=15.0) == "main"
    assert starts(ledger(running, waiter(12, waited=admission.STARVE_S), waiter(1)), "000000002", use=1.0,
                  free=15.0) == "main"
    # One that would fit once casmi's jobs end keeps its reservation: 30 + 1 - 10 >= 13, though 1.6 + 13 > 14 now.
    draining = ledger(running, waiter(13, waited=admission.STARVE_S), waiter(1))
    assert starts(draining, "000000002", use=1.0, free=30.0) is None
    # A job whose scope can't be read counts its declaration as freed when it ends, so it keeps that reservation.
    old = [{**started(8), "rule": None}]
    del old[0]["unit"]
    assert starts(ledger(old, waiter(12, waited=admission.STARVE_S), waiter(1)), "000000002", use=1.0,
                  free=15.0) is None  # 15 + 8 - 10 >= 12
    # What a readable job uses comes back, not what it declared: 15 + 1 - 10 < 12, though 15 + 8 - 10 >= 12.
    assert starts(ledger([started(8, unit="a")], waiter(12, waited=admission.STARVE_S), waiter(1)), "000000002",
                  use=1.0, free=15.0) == "main"
    # A lane job's use comes back too: 12 + 2 + 2 - 10 >= 4.5, so the head (4.5 > 12 - 10 - 1 of growth) blocks.
    lane = [started(4, unit="l1", pool=admission.LANE), started(4, unit="l2", pool=admission.LANE)]
    assert starts(ledger(lane, waiter(4.5, waited=admission.STARVE_S), waiter(0.5)), "000000003", use=2.0,
                  free=12.0) is None
    # An empty host has no growth to come: 20 + 1 - 10 >= 5 though a warming job is still forecast 7 GB more.
    warming = [started(8, age=10, unit="w")]
    assert starts(ledger(warming, waiter(5, waited=admission.STARVE_S), waiter(1)), "000000002", use=1.0,
                  free=20.0) is None
    # An older cpujob's waiter is judged by the same bound.
    assert starts(ledger(running, waiter(12, waited=admission.STARVE_S, rule=None), waiter(1)), "000000002",
                  use=1.0, free=15.0) == "main"


def test_an_older_cpujobs_head_is_judged_by_declarations_as_it_judges_itself():
    running = [started(12, unit="a")]  # forecast 4.8, declared 12
    head = waiter(6, waited=60, rule=None)  # an older process: it waits until 12 + 6 <= 14, so younger jobs backfill
    assert starts(ledger(running, head, waiter(1)), "000000002") == "main"
    assert starts(ledger(running, waiter(6, waited=60), waiter(1)), "000000002") is None  # a new head would start


def test_the_desktop_reserve_counts_what_admitted_jobs_are_forecast_to_grow_by():
    warming = [started(8, age=10, unit="w")]  # charged 8, using 1: 7 GB still to come
    assert starts(ledger(warming, waiter(3)), "000000001", use=1.0, free=19.0) is None  # 19 - 10 - 7 < 3
    assert starts(ledger(warming, waiter(3)), "000000001", use=1.0, free=20.5) == "main"
    assert starts(ledger([], waiter(3)), "000000000", use=1.0, free=13.0) == "main"


def test_the_owner_records_its_peak_in_its_entry(tmp_path, monkeypatch):
    scope = tmp_path / "slice" / "cpujob-x-000000.scope"
    scope.mkdir(parents=True)
    monkeypatch.setattr(cpujob, "SLICE_DIR", tmp_path / "slice")

    def use(gib: float) -> None:
        b = int(gib * 2**30)
        (scope / "memory.current").write_text(f"{b}\n")
        (scope / "memory.peak").write_text(f"{b}\n")
        (scope / "memory.stat").write_text(f"anon {b}\nfile 0\nshmem 0\n")

    book = admission.Ledger(tmp_path / "ledger")
    with book as s:
        s["running"]["000000000"] = {"pid": os.getpid(), "mem": 4.0, "unit": "cpujob-x-000000"}
    use(1.5)
    stop, peak = threading.Event(), {"cache": 0.0, "anon": 0.0, "resident": 0.0}
    watcher = threading.Thread(target=cpujob.watch_peak,
                               args=("cpujob-x-000000", "000000000", tmp_path / "ledger", stop, peak, 0.02))
    watcher.start()
    time.sleep(0.3)
    use(0.5)
    time.sleep(0.3)
    stop.set()
    watcher.join(5)
    with book as s:
        assert s["running"]["000000000"]["peak"] == pytest.approx(1.5)
    assert peak == pytest.approx({"cache": 1.5, "anon": 1.5, "resident": 1.5})


def test_a_finished_job_releases_its_share_without_cleanup(tmp_path):
    gone = subprocess.Popen(["true"])
    gone.wait()
    book = admission.Ledger(tmp_path)
    with book as s:
        s["running"]["000000000"] = {"pid": gone.pid, "mem": 10.0}
        s["running"]["000000001"] = {"pid": os.getpid(), "mem": 2.0}
    with book as s:
        assert list(s["running"]) == ["000000001"]


GONE = {"LoadState": "not-found", "ActiveState": "inactive", "Result": "success", "MemoryPeak": "[not set]"}
OOM = {"LoadState": "loaded", "ActiveState": "failed", "Result": "oom-kill", "MemoryPeak": "209715200"}


class Scope:
    """A scope as `cpujob.settle` sees it: a cgroup directory holding `procs` processes, and systemctl, which
    answers `show` with `state` (or fails throughout, when `state` is None) and whose `stop` empties the cgroup
    unless it is `stuck`. Records the verbs asked."""

    def __init__(self, root: Path, procs: int = 0, state: dict | None = GONE, stuck: bool = False) -> None:
        self.dir, self.state, self.stuck, self.calls = root / "u.scope", state, stuck, []
        self.dir.mkdir(parents=True)
        self.fill(procs)

    def fill(self, procs: int) -> None:
        (self.dir / "cgroup.events").write_text(f"populated {int(procs > 0)}\nfrozen 0\n")
        (self.dir / "cgroup.procs").write_text("".join(f"{100 + i}\n" for i in range(procs)))

    def __call__(self, verb: str, unit: str, *_args: str, timeout: float = 15.0) -> str | None:
        self.calls.append(verb)
        if self.state is None:
            return None
        if verb == "stop" and not self.stuck:
            self.fill(0)
        return "".join(f"{k}={v}\n" for k, v in self.state.items()) if verb == "show" else ""

    def settle(self, **kw) -> tuple:
        return cpujob.settle("u", self, scope=self.dir, **{"grace": 0.05, "poll": 0.01, **kw})


def test_cpujob_settles_a_scope_by_its_cgroup_resetting_a_failed_one_and_stopping_leftovers(tmp_path):
    clean = Scope(tmp_path / "a")
    assert clean.settle() == (GONE, 0, True) and "stop" not in clean.calls
    killed = Scope(tmp_path / "b", state=OOM)
    assert killed.settle() == (OOM, 0, True) and killed.calls[-1] == "reset-failed"
    left = Scope(tmp_path / "c", procs=2)  # what the job left keeps the cgroup populated
    assert left.settle() == (GONE, 2, True) and left.calls.count("stop") == 1
    stuck = Scope(tmp_path / "d", procs=1, stuck=True)  # a stop that fails: the share must stay held
    assert stuck.settle()[1:] == (1, False)
    mute = Scope(tmp_path / "e", procs=1, state=None, stuck=True)  # no answer from systemd is not "gone"
    assert mute.settle() == ({}, 1, False) and "stop" in mute.calls
    late = Scope(tmp_path / "f", procs=1)  # OOMPolicy=stop at work: it empties within the grace, so no stop
    threading.Timer(0.05, late.fill, (0,)).start()
    assert late.settle(grace=5)[1:] == (0, True) and "stop" not in late.calls
    assert "OOM-killed at its 0.5 GB cap" in cpujob.outcome(-15, OOM, 0.5)  # SIGTERMed by OOMPolicy=stop
    assert cpujob.outcome(1, GONE, 0.5) == "exit 1"


def test_a_job_holds_its_place_while_its_cgroup_does_after_its_pid_is_gone(tmp_path):
    gone = subprocess.Popen(["true"])
    gone.wait()
    cgroup = tmp_path / "x.scope"
    cgroup.mkdir()
    (cgroup / "cgroup.events").write_text("populated 1\n")
    book = admission.Ledger(tmp_path)
    with book as s:
        s["running"] |= {"000000000": {"pid": gone.pid, "cgroup": str(cgroup)}, "000000001": {"pid": gone.pid}}
    with book as s:
        assert list(s["running"]) == ["000000000"]  # killed outright, its job runs on
    (cgroup / "cgroup.events").write_text("populated 0\n")
    with book as s:
        assert not s["running"]
    assert admission.held({"pid": gone.pid, "child": os.getpid()})  # the job before systemd moved it to its scope
    (cgroup / "cgroup.events").chmod(0)
    assert os.geteuid() == 0 or admission.populated(str(cgroup))  # unreadable is not gone


def test_cpujob_never_names_its_scope_as_one_already_loaded(monkeypatch):
    hexes = iter(["aaaaaaaa", "bbbbbbbb"])
    monkeypatch.setattr(cpujob.secrets, "token_hex", lambda _n: next(hexes))
    loaded = lambda verb, unit, *a, **k: f"LoadState={'loaded' if 'aaaa' in unit else 'not-found'}\n"  # noqa: E731
    unit = cpujob.free_unit("python", loaded)
    assert unit == f"cpujob-python-{os.getpid()}-bbbbbbbb"


def _user_systemd() -> bool:
    try:
        return subprocess.run(["systemctl", "--user", "show", "-p", "Version", cpujob.SLICE], capture_output=True,
                              timeout=10).returncode == 0 and cpujob.scope_dir("x").parent.is_dir()
    except (OSError, subprocess.SubprocessError):
        return False


USER_SYSTEMD = pytest.mark.skipif(not _user_systemd(), reason="no user systemd manager with agents-casmi.slice")


def run_cpujob(monkeypatch, capsys, tmp_path, name: str, *cmd: str) -> tuple[int, str]:
    """cpujob's main on its own ledger (an empty queue), a 64 MB cap and one thread."""
    monkeypatch.setenv("CASMI_CPU_LEDGER", str(tmp_path / "casmi-cpujob"))
    monkeypatch.setenv("CASMI_DESKTOP_RESERVE", "0")
    monkeypatch.setattr("sys.argv", ["cpujob", "--mem", "64M", "--threads", "1", "--name", name, "--", *cmd])
    rc = cpujob.main()
    return rc, capsys.readouterr().err


@pytest.mark.parametrize(("mem", "budget", "ceiling", "refused"), [
    ("15G", None, None, True),  # the default main pool: 18 - 4 GB
    ("14G", None, None, False),
    ("15G", "20", None, False),
    ("15G", None, "18", True),  # the ceiling on declarations binds first: 18 - 4
    ("1G --threads 23", None, None, True),  # wider than the main pool's 24 - 2 threads
    ("1G --threads 22", None, None, False),
])
def test_cpujob_refuses_a_job_bigger_than_its_largest_pool_at_submit(monkeypatch, capsys, tmp_path, mem, budget,
                                                                     ceiling, refused):
    for var, value in (("CASMI_CPU_MEM_BUDGET", budget), ("CASMI_CPU_DECLARED_CEILING", ceiling)):
        if value is None:
            monkeypatch.delenv(var, raising=False)
        else:
            monkeypatch.setenv(var, value)
    monkeypatch.setenv("CASMI_CPU_LEDGER", str(tmp_path / "casmi-cpujob"))
    monkeypatch.setattr(cpujob, "admit", lambda *a: pytest.fail("admitted"))
    monkeypatch.delenv("CASMI_CPU_THREAD_BUDGET", raising=False)
    monkeypatch.setattr("sys.argv", ["cpujob", "--mem", *mem.split(), "--name", "big", "--", "true"])
    if not refused:
        with pytest.raises(pytest.fail.Exception, match="admitted"):
            cpujob.main()
        return
    with pytest.raises(SystemExit) as stop:
        cpujob.main()
    assert stop.value.code == 2 and "main pool" in capsys.readouterr().err
    assert not (tmp_path / "casmi-cpujob").exists()  # it never entered the queue


def admitted(tmp_path, name: str, *cmd: str, ignore: tuple = ()) -> tuple[subprocess.Popen, dict]:
    """The cpujob script itself running `cmd` on its own ledger (with the signals `ignore` ignored, as nohup
    does), once its job runs: the process and the job's ledger entry."""
    env = {**os.environ, "CASMI_CPU_LEDGER": str(tmp_path / "casmi-cpujob"), "CASMI_DESKTOP_RESERVE": "0",
           cpujob.LOCAL: "1"}  # this tree's copy, not the main checkout's
    with (tmp_path / "err").open("w") as err:
        proc = subprocess.Popen(["python3", "-I", str(HOST / "cpujob"), "--mem", "64M", "--threads", "1", "--name",
                                 name, "--", *cmd], env=env, stderr=err, stdin=subprocess.DEVNULL,
                                start_new_session=True,  # no controlling terminal, as under a supervisor
                                preexec_fn=lambda: [signal.signal(s, signal.SIG_IGN) for s in ignore])
    for _ in range(1200):  # a minute: nice 19 on a busy host
        with admission.Ledger(tmp_path / "casmi-cpujob") as s:
            if (jobs := list(s["running"].values())) and admission.populated(jobs[0]["cgroup"]):
                return proc, jobs[0]
        time.sleep(0.05)
    proc.kill()
    raise AssertionError(f"cpujob did not start its job: {(tmp_path / 'err').read_text()}")


def lingering(name: str) -> str:
    return subprocess.run(["systemctl", "--user", "list-units", "--all", "--no-legend", f"cpujob-{name}-*"],
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def name(request):
    """A unit name for this test; whatever a failing cpujob leaves under it is stopped and reset after."""
    name = f"test-{request.node.name[-12:]}-{os.getpid()}"
    yield name
    for verb in ("stop", "reset-failed"):
        subprocess.run(["systemctl", "--user", verb, f"cpujob-{name}-*"], capture_output=True)


@USER_SYSTEMD
def test_cpujob_names_an_oom_kill_and_leaves_no_failed_scope(monkeypatch, capsys, tmp_path, name):
    rc, err = run_cpujob(monkeypatch, capsys, tmp_path, name, sys.executable, "-c", "b = bytearray(256 * 2**20)")
    assert rc == 128 + signal.SIGKILL and "OOM-killed at its 0.0625 GB cap" in err, err
    assert not lingering(name)


@USER_SYSTEMD
def test_cpujob_stops_what_a_job_leaves_running_before_releasing_its_share(monkeypatch, capsys, tmp_path, name):
    pid, empty_at_release = tmp_path / "pid", []
    release = cpujob.admission.release

    def watched(book, ticket):
        with book as s:
            empty_at_release.append(not cpujob.admission.populated(s["running"][ticket]["cgroup"]))
        release(book, ticket)

    monkeypatch.setattr(cpujob.admission, "release", watched)
    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    rc, err = run_cpujob(monkeypatch, capsys, tmp_path, name, "bash", "-c", f"sleep 300 & echo $! > {pid}")
    assert empty_at_release == [True]  # settled before the share went
    assert {s: signal.getsignal(s) for s in before} == before  # its handlers are gone with it
    assert rc == 0 and "left 1 process(es) running" in err, err
    assert not admission.alive(int(pid.read_text())) and not lingering(name)
    with admission.Ledger(tmp_path / "casmi-cpujob") as s:
        assert not s["running"]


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



@USER_SYSTEMD
def test_a_job_whose_leftovers_could_not_be_stopped_keeps_its_share(monkeypatch, capsys, tmp_path, name):
    settle = cpujob.settle
    monkeypatch.setattr(cpujob, "settle", lambda unit: (settle(unit)[0], 1, False))  # as when `stop` fails
    rc, err = run_cpujob(monkeypatch, capsys, tmp_path, name, "true")
    assert rc == 0 and "stopping them failed, so its share stays held" in err, err
    with admission.Ledger(tmp_path / "casmi-cpujob") as s:
        assert [j["name"] for j in s["running"].values()] == [name]  # this process is its pid: alive

@USER_SYSTEMD
def test_cpujob_terminated_passes_it_on_and_still_settles_and_releases(tmp_path, name):
    proc, job = admitted(tmp_path, name, "sleep", "60")
    proc.send_signal(signal.SIGTERM)
    err = (proc.wait(timeout=30), (tmp_path / "err").read_text())[1]
    assert proc.returncode == 128 + signal.SIGTERM and f"cpujob: {name} exit -15" in err, err
    assert not admission.populated(job["cgroup"]) and not lingering(name)
    with admission.Ledger(tmp_path / "casmi-cpujob") as s:
        assert not s["running"]


@USER_SYSTEMD
def test_a_job_whose_cpujob_is_killed_outright_keeps_its_share_until_it_ends(tmp_path, name):
    proc, job = admitted(tmp_path, name, "sleep", "60")
    proc.kill()
    proc.wait(timeout=30)
    with admission.Ledger(tmp_path / "casmi-cpujob") as s:
        assert list(s["running"].values()) == [job]  # pid gone, job running
    subprocess.run(["systemctl", "--user", "stop", f"{job['unit']}.scope"], check=True, timeout=60)
    with admission.Ledger(tmp_path / "casmi-cpujob") as s:
        assert not s["running"]


@USER_SYSTEMD
def test_where_systemd_cannot_stop_leftovers_the_kernel_does(monkeypatch, capsys, tmp_path, name):
    settle = cpujob.settle
    mute = lambda *a, **k: None  # noqa: E731 (a manager that never answers)
    monkeypatch.setattr(cpujob, "settle", lambda unit: settle(unit, mute))
    rc, err = run_cpujob(monkeypatch, capsys, tmp_path, name, "bash", "-c", "sleep 300 &")
    assert rc == 0 and "left 1 process(es)" in err and "they were stopped" in err, err
    with admission.Ledger(tmp_path / "casmi-cpujob") as s:
        assert not s["running"]


@USER_SYSTEMD
def test_a_signal_before_the_job_starts_reaches_it_once_it_has(monkeypatch, capsys, tmp_path, name):
    popen = cpujob.subprocess.Popen

    def late(cmd, *args, **kw):  # a supervisor's SIGTERM while systemd-run starts up
        if cmd[0] == "systemd-run":
            os.kill(os.getpid(), signal.SIGTERM)
        return popen(cmd, *args, **kw)

    monkeypatch.setattr(cpujob.subprocess, "Popen", late)
    t0 = time.monotonic()
    rc, err = run_cpujob(monkeypatch, capsys, tmp_path, name, "sleep", "60")
    assert rc == 128 + signal.SIGTERM and time.monotonic() - t0 < 30, err


@USER_SYSTEMD
def test_an_ignored_hangup_stays_ignored_by_the_job(tmp_path, name):
    proc, job = admitted(tmp_path, name, "sleep", "60", ignore=(signal.SIGHUP,))
    ignored = next(int(line.split()[1], 16) for line in Path(f"/proc/{job['child']}/status").read_text().splitlines()
                   if line.startswith("SigIgn:"))
    assert ignored >> (signal.SIGHUP - 1) & 1  # as under nohup
    proc.send_signal(signal.SIGHUP)
    time.sleep(0.3)
    assert proc.poll() is None and admission.populated(job["cgroup"])
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == 128 + signal.SIGTERM


@USER_SYSTEMD
def test_an_interrupt_sent_to_cpujob_alone_reaches_the_job(tmp_path, name):
    # Not in a terminal's foreground (its own session here), so no terminal's SIGINT reaches the job beside it.
    proc, job = admitted(tmp_path, name, "sleep", "60")
    proc.send_signal(signal.SIGINT)
    assert proc.wait(timeout=30) == 128 + signal.SIGINT and not admission.populated(job["cgroup"])


@pytest.fixture
def checkouts(tmp_path):
    """A main checkout whose cpujob reports how it ran, and a worktree holding this tree's cpujob."""
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a],  # noqa: E731
                                    check=True, capture_output=True)
    main, tree = tmp_path / "main", tmp_path / "tree"
    (main / "scripts/host").mkdir(parents=True)
    (main / "scripts/host/cpujob").write_text("import os, sys\nif __name__ == '__main__':\n"
                                              "    print('main', os.environ.get('CASMI_CPUJOB_LOCAL'), sys.argv[1:])\n")
    (main / "scripts/host/casmi_admission.py").write_text("")
    git("-C", str(main), "init", "-q")
    git("-C", str(main), "add", ".")
    git("-C", str(main), "commit", "-qm", "x")
    git("-C", str(main), "worktree", "add", "-q", str(tree))
    for f in ("cpujob", "casmi_admission.py"):
        (tree / "scripts/host" / f).write_text((HOST / f).read_text())
    return main / "scripts/host/cpujob", tree / "scripts/host/cpujob"


def run_copy(script: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(["python3", "-I", str(script), *args], capture_output=True, text=True, timeout=60,
                          env={k: v for k, v in {**os.environ, **env}.items() if k != "CASMI_CPUJOB_LOCAL" or v})


def test_a_worktrees_cpujob_hands_over_to_the_main_checkouts_once(checkouts):
    main, tree = checkouts
    out = run_copy(tree, "--mem", "1G", "--", "true", CASMI_CPUJOB_LOCAL="")
    assert out.stdout == "main 1 ['--mem', '1G', '--', 'true']\n", out  # marked, so main's copy runs itself
    assert cpujob.main_copy(main) is None  # main's own copy: no hand-over, so no loop
    assert "usage" in run_copy(tree, "--help", CASMI_CPUJOB_LOCAL="1").stdout  # local on request


def test_a_main_cpujob_edited_missing_or_broken_runs_the_worktrees_with_a_note(checkouts):
    main, tree = checkouts
    committed = main.read_text()
    for edit in (main, main.with_name("casmi_admission.py")):  # an edit in progress in main, either file
        edit.write_text("x = 1\n")
        out = run_copy(tree, "--help", CASMI_CPUJOB_LOCAL="")
        assert "usage" in out.stdout and "uncommitted edits" in out.stderr, out
        subprocess.run(["git", "-C", str(main.parents[2]), "checkout", "-q", "HEAD", "--", "."], check=True)
    assert main.read_text() == committed
    main.write_text("raise SystemExit(3)\n")
    subprocess.run(["git", "-C", str(main.parents[2]), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam",
                    "broken"], check=True)  # committed, yet it can't import
    out = run_copy(tree, "--help", CASMI_CPUJOB_LOCAL="")
    assert "usage" in out.stdout and "fails to import" in out.stderr, out
    main.unlink()
    out = run_copy(tree, "--help", CASMI_CPUJOB_LOCAL="")
    assert "usage" in out.stdout and "note: no" in out.stderr, out


@USER_SYSTEMD
def test_the_job_does_not_inherit_the_local_mark(monkeypatch, capsys, tmp_path, name):
    monkeypatch.setenv("CASMI_CPUJOB_LOCAL", "1")
    rc, err = run_cpujob(monkeypatch, capsys, tmp_path, name, "bash", "-c", 'test -z "$CASMI_CPUJOB_LOCAL"')
    assert rc == 0, err
