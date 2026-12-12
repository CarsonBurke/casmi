"""scripts/host/admission_replay: the replay of mlqd's admission must start jobs as mlqd would, attempt by attempt, so
its policy predictions rest on the record and not on the replay's own artefacts. A job run as one block from its first
attempt's start (the first version) started GPU jobs a median 4 min, and a quarter of them 29 min, off the record."""
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "scripts/host/admission_replay.py"
_spec = spec_from_loader("admission_replay", SourceFileLoader("admission_replay", str(_PATH)))
ar = module_from_spec(_spec)
_spec.loader.exec_module(ar)
G = ar.GIB


def _job(i, ready=0.0, mem=2, vram=0, durs=(100,), parents=(), **kw):
    j = ar.Job(id=i, name=f"job{i}", created=ready, ready=ready, seq=i, prio=[(0, 2)], parents=list(parents),
               mem=mem * G, vram=vram * G, decl_vram=vram * G, cpu=1000, **kw)
    j.durs, j.dur = list(durs), sum(durs)
    return j


def _rows(n, dt=10.0):
    return [{"t": k * dt, "dt": dt, "w": 50.0, "mem_gib": 1.0, "running": [], "headroom_gib": 0.0, "gate": None}
            for k in range(n)]


def _drive(jobs, rows, policy, base):
    sim = ar.Sim(jobs, rows, policy, 0.0, lambda i: 0.5)
    for r in rows:
        sim.step(r, base)
    return sim


def test_a_requeued_job_runs_each_attempt_and_its_dependent_waits_for_the_last():
    jobs = {1: _job(1, durs=(30, 40)), 2: _job(2, parents=[1])}
    sim = _drive(jobs, _rows(20), ar.Policy(unlimited=True), (40 * G, 20 * G))
    assert sim.first[1] == 0 and sim.k[1] == 2
    assert sim.start[1] == 30 and sim.end[1] == 70  # the second attempt, requeued when the first ended
    assert sim.first[2] == 70  # not at 30, when the first attempt ended


def test_a_protected_head_waits_for_room_and_only_what_it_leaves_is_backfilled():
    # 10 GiB: job 1 (6) runs. Job 2 (8) waits for it, protected: once job 1 ends it needs 8 of the 10, so 2 are
    # spare. Job 3 (3) fits in today's 4 but not in the 2, and no wall forecast ends it before job 1 does: it may
    # not pass the head. Job 4 (1.5) fits in what the head leaves and starts at once (EASY backfill).
    jobs = {1: _job(1, mem=6, durs=(50,)), 2: _job(2, ready=5, mem=8), 3: _job(3, ready=6, mem=3),
            4: _job(4, ready=7, mem=1.5)}
    sim = _drive(jobs, _rows(20), ar.Policy(), (10 * G, 20 * G))
    assert sim.first[1] == 0 and sim.first[2] == 50
    assert sim.first[4] == 10
    assert sim.first[3] >= sim.first[2]


def test_vram_room_holds_a_gpu_job_back_until_the_card_frees():
    jobs = {1: _job(1, vram=15, durs=(40,)), 2: _job(2, ready=5, vram=15)}
    sim = _drive(jobs, _rows(10), ar.Policy(), (40 * G, 25 * G))
    assert sim.first[2] == 40


def test_foreign_vram_is_exact_with_none_of_ours_on_the_card_and_carried_otherwise():
    jobs = {1: _job(1, vram=8)}
    rows = _rows(4)
    rows[0]["mem_gib"], rows[1]["mem_gib"], rows[1]["running"] = 4.0, 12.0, [1]
    rows[2]["mem_gib"], rows[3]["mem_gib"], rows[3]["running"] = 6.0, 14.0, [1]
    assert [f / G for f in ar.foreign_vram(jobs, rows, 2.2 * G)] == [4.0, 4.0, 6.0, 6.0]


def test_the_jobs_memory_gate_closes_at_the_policy_threshold_and_ramp_gates_are_the_replays():
    gate = "jobs memory full 24.76% >= 10.00%"
    assert ar.gate_closed(gate, ar.Policy())
    assert not ar.gate_closed(gate, ar.Policy(jobs_gate=30.0))
    assert ar.gate_closed("desktop io full 31.00% >= 20.00%", ar.Policy(jobs_gate=30.0))
    assert not ar.gate_closed("1 attempts ramping; window is 1", ar.Policy())


def test_memory_charge_is_the_forecast_in_the_ramp_then_the_margined_peak_at_most_the_forecast():
    j = _job(1, mem=8, res_peak=4 * G, anon_peak=3 * G)
    assert j.mem_charge(10, ar.Policy()) == 8 * G
    assert j.mem_charge(60, ar.Policy()) == 5 * G
    assert _job(2, mem=4, res_peak=4 * G).mem_charge(60, ar.Policy()) == 4 * G
    assert j.queued_mem(ar.Policy(measured=True)) == 3.75 * G  # measured: the anon peak with a quarter's margin


def test_a_job_cancelled_while_queued_runs_only_until_its_cancel_and_not_at_all_if_resubmitted():
    jobs = {1: _job(1, durs=(100,), gone=40.0), 2: _job(2, durs=(100,), gone=40.0, replaced=True)}
    sim = _drive(jobs, _rows(20), ar.Policy(unlimited=True), (40 * G, 20 * G))
    assert sim.first[1] == 0 and sim.end[1] == 40  # what the replay starts sooner is still cancelled when it was
    assert 2 not in sim.first


def test_a_child_is_ready_when_its_parent_finishes_in_the_replay_not_in_the_record():
    # The record readied the child at 300, when its parent really finished; here the parent ends at 50.
    jobs = {1: _job(1, durs=(50,)), 2: _job(2, parents=[1], real_ready=300.0)}
    sim = _drive(jobs, _rows(10), ar.Policy(), (40 * G, 20 * G))
    assert sim.first[2] == 50 and sim.ready_at[2] == 50


def test_samples_without_headroom_take_the_nearest_earlier_one():
    rows = _rows(4)
    for r, h in zip(rows, (None, 5.0, None, 7.0), strict=True):
        r["headroom_gib"] = h
    assert [b[0] / G for b in ar.all_bases({}, rows, "2.2")] == [5.0, 5.0, 5.0, 7.0]


def test_mlqds_own_tiny_and_late_peak_verdicts_win_over_the_replays():
    late = _job(1, mem=8, res_peak=2 * G, late_peak=True)
    assert late.mem_charge(600, ar.Policy()) == 8 * G  # grew late once: charged its forecast throughout
    assert _job(2, mem=0.5, tiny_fc=False).tiny is False and _job(3, mem=0.5).tiny is True
