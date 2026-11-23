"""scripts/host/capwatch: only a casmi job whose anon fills its own memory.max under sustained full pressure is due.
A job held at mlqd's lowered memory.high, one churning page cache at its cap, a transient, or another project's job
must never be."""
import json
import sqlite3
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts/host/capwatch"
_spec = spec_from_loader("capwatch", SourceFileLoader("capwatch", str(_PATH)))
cw = module_from_spec(_spec)
_spec.loader.exec_module(cw)
G = 2 ** 30


def _scope(root: Path, slice_: str, name: str, *, current, cap, anon, file=0, full=0.0, high="max"):
    d = root / slice_ / name
    d.mkdir(parents=True)
    (d / "memory.current").write_text(f"{current}\n")
    (d / "memory.max").write_text(f"{cap}\n")
    (d / "memory.high").write_text(f"{high}\n")
    (d / "memory.stat").write_text(f"anon {anon}\nfile {file}\nshmem 0\n")
    (d / "memory.pressure").write_text(f"some avg10={full:.2f} avg60=0.00 avg300=0.00 total=1\n"
                                       f"full avg10={full:.2f} avg60=0.00 avg300=0.00 total=1\n")


def test_only_anon_at_its_own_cap_under_full_pressure_thrashes(tmp_path):
    _scope(tmp_path, "mlqueue.slice", "mlq-1-10-aa.scope", current=int(2.84 * G), cap=3 * G, anon=int(2.8 * G), full=65,
           high=int(2.85 * G))  # reclaim holds it just under the memory.high mlqd sets at 0.95 of its cap
    _scope(tmp_path, "mlqueue.slice", "mlq-2-11-bb.scope", current=int(1.24 * G), cap=3 * G, anon=int(1.2 * G),
           full=65, high=int(1.28 * G))  # throttled at mlqd's lowered memory.high: the queue's shortage
    _scope(tmp_path, "mlqueue.slice", "mlq-3-12-cc.scope", current=int(5.9 * G), cap=6 * G, anon=1 * G,
           file=int(4.9 * G), full=70)  # page-cache churn of an mmapped store
    _scope(tmp_path, "mlq.slice/mlq-jobs.slice", "casmi-gpu-4-13.scope", current=int(7.9 * G), cap=8 * G,
           anon=int(7.5 * G), full=20)  # at its cap but not stalled
    _scope(tmp_path, "mlqueue.slice", "mlq-5-14-dd.scope", current=G, cap="max", anon=G, full=90)  # no cap
    rs = {r.job: r for r in cw.readings(tmp_path)}
    assert set(rs) == {1, 2, 3, 4}
    assert [j for j, r in sorted(rs.items()) if r.thrashing()] == [1]


def test_due_only_after_a_sustained_unbroken_run():
    hot = cw.Reading(job=1, unit="u", current=3 * G, max=3 * G, anon=3 * G, full=90)
    cool = cw.Reading(job=1, unit="u", current=3 * G, max=3 * G, anon=3 * G, full=5)
    w = cw.Watch()
    assert w.due(0, [hot]) == [] and w.due(cw.SUSTAIN_S - 1, [hot]) == []
    assert w.due(cw.SUSTAIN_S, [cool]) == []  # a break restarts the clock
    assert w.due(cw.SUSTAIN_S + 1, [hot]) == []
    assert w.due(2 * cw.SUSTAIN_S + 1, [hot]) == [hot]
    w.done.add("u")
    assert w.due(3 * cw.SUSTAIN_S, [hot]) == []  # acted on once


def test_only_this_repositorys_jobs(tmp_path):
    db = tmp_path / "mlq.db"
    with sqlite3.connect(db) as c:
        c.execute("create table jobs (id integer primary key, context text, cwd text)")
        c.execute("insert into jobs values (1, ?, '/x')", (json.dumps({"repository": "/repo/casmi"}),))
        c.execute("insert into jobs values (2, ?, '/y')", (json.dumps({"repository": "/repo/other"}),))
        c.execute("insert into jobs values (3, NULL, '/repo/casmi')")
        c.execute("insert into jobs values (4, 'null', '/repo/casmi')")  # older jobs' context is the JSON text null
    assert cw.ours(1, db, "/repo/casmi")
    assert not cw.ours(2, db, "/repo/casmi") and not cw.ours(3, db, "/repo/casmi") and not cw.ours(9, db, "/repo/casmi")
    assert cw.ours(4, db, "/repo/casmi") is False
    assert cw.ours(1, tmp_path / "missing" / "mlq.db", "/repo/casmi") is None  # unreadable: ask again


def test_a_failed_cancel_is_retried_and_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(cw, "LOG", tmp_path / "capwatch.jsonl")
    r = cw.Reading(job=7, unit="u", current=3 * G, max=3 * G, anon=3 * G, full=90)

    def run(cmd, **kw):
        raise FileNotFoundError("mlq")

    monkeypatch.setattr(cw.subprocess, "run", run)
    assert cw.act(r, cancel=True) is False
    assert "FileNotFoundError" in json.loads((tmp_path / "capwatch.jsonl").read_text())["cancel_error"]
    assert cw.act(r, cancel=False) is True  # report only: done
