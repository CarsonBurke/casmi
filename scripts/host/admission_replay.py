#!/usr/bin/env -S python3 -I
"""Replay mlqd's controlled admission over recorded history, to predict the card's idle-while-queued share under other
admission policies before anyone changes one.

    scripts/host/admission_replay.py [--since UNIX] [--until UNIX] [--split UNIX] [--foreign-vram 2.2,4,6,carry]
                                     [--json OUT]

Inputs (read-only): mlqd's database (every job on the host, any project: declarations, the forecast each attempt was
charged, its measured peaks and wall, holds, dependencies, priority changes) and gpulog's 10 s samples
(~/.local/state/casmi/gpu.jsonl: card power and VRAM use, the running set, the controller's gate and memory headroom;
the gate and headroom since 2026-11-23 13:27, what mlqd charged each running job since 18:40).

What is exogenous, taken from the record as it was: the host's memory beside our jobs (the recorded headroom plus
what the jobs really running were charged, so foreign use such as the desktop's is kept), the pressure gates (desktop
and jobs memory), job arrivals, holds, cancellations of queued jobs, and every attempt's run time once started (a
job that ran twice runs twice, requeued when its first attempt ends; its dependents wait for the last). What the
replay decides: when each queued job starts, by a re-implementation of mlqd's pass (mlqueue/src/scheduler.rs
plan_pass_with and controller.rs ResourceFit: priority/readiness FIFO, the EASY-backfill reservation with its bypass
frontier, memory/CPU/VRAM fit with the post-ramp measured memory charge, the AIMD ramp window).

A child is ready when its parents finish in the replay (its recorded job_ready is when they really did), keeping its
recorded ready sequence. A job cancelled while queued runs, if the replay starts it, only until its cancel; one
resubmitted under the same name (RESUBMIT_S) never runs, as the resubmit stands for it. mlqd's own `tiny` and
`latePeak` verdicts are read from each job's forecast. What the replay still does not model, with the direction it
errs: lease-count limits on lower-priority backfill (`leaves_count_room`; casmi passes no --max-parallel-runs) and
`urgent` children are not modelled (more and fewer starts, both rare); VRAM floors and retry delays are ignored
(slightly more starts); a job's peaks are the largest over its attempts (slightly fewer); a child keeps its recorded
ready sequence (an early child ranks later than mlqd would rank it).

Foreign VRAM (the desktop's: 4-13 GiB on 2026-11-23, a game and a video player among it) is not in the log, and our
jobs hold far less than their peaks most of the time, so it cannot be subtracted out. Each policy runs under several
assumptions (constants, and "carry": the last reading with no job of ours on the card) and reports the mean with the
range. The range is also the replay's own path dependence: one start that differs moves every later one, so a
difference between policies inside their ranges is not resolved.

The card: a sample is idle when its mean power is under 120 W (gpulog's rule; a desktop game's draw reads as busy).
Each GPU job j gets a busy probability b_j fitted to the record by maximum likelihood (a sample is idle with
probability prod over running GPU jobs of 1 - b_j); a job never seen running gets its name family's mean, else the
overall mean. A sample counts as "GPU work queued" when an eligible job declaring VRAM waits (gpulog's rule). That
share's denominator moves with the policy (a policy that starts GPU jobs sooner queues less), so card-busy hours and
GPU waits are printed beside it and read first.

Validation, printed first: the share measured from power, the share the power model gives on the real schedule, the
real card-busy hours and GPU wait; then the replay under mlqd's own policy, with the share of GPU jobs it starts
within 5 min of the record. Only then are the alternatives worth reading. Stdlib only.
"""
import argparse
import json
import math
import re
import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

GIB = 2**30
DB = Path.home() / ".local/state/mlqueue/mlqueue.db"
LOG = Path.home() / ".local/state/casmi/gpu.jsonl"
IDLE_W = 120.0
GAP_S = 60.0
# ~/.config/mlqueue/config.toml and mlqd's defaults
RESERVE = 7 * GIB
CPU_BUDGET = 22000
GRANT_CAP = 48000
VRAM_TOTAL = 31.84 * GIB  # the 5090 as nvidia-smi reports it
VRAM_RESERVE = 3 * GIB
VRAM_FOREIGN_MIN = 0.5 * GIB  # the display's at least
VRAM_FOREIGN = 2.2 * GIB  # foreign use before the log's first exact reading
MEM_TOTAL = 60.5 * GIB
RAMP_S = 30.0
GRACE_S = 35.0  # cancel grace plus slack: mlqd's bounded wall
MEASURED_MARGIN = 1.25
DEFAULT_MEM = 2 * GIB
TINY_MEM, TINY_CPU = GIB, 1000
MAX_WINDOW = 8
JOBS_GATE = 10.0
RESUBMIT_S = 1800.0


@dataclass
class Job:
    id: int
    name: str
    created: float
    ready: float
    seq: int
    prio: list  # [(t, priority)] ascending
    held: list = field(default_factory=list)
    parents: list = field(default_factory=list)
    gone: float | None = None  # left the queue unstarted (cancelled, skipped) at this time
    replaced: bool = False  # cancelled while queued and resubmitted: the resubmit is the job, this one never runs
    real_ready: float = 0.0  # when it really became ready (a child: when its parents really finished)
    tiny_fc: bool | None = None  # mlqd's own verdict (the forecast's `tiny`), where an attempt recorded one
    late_peak: bool = False  # a run of it grew well past its ramp: mlqd charges it its forecast throughout
    mem: float = DEFAULT_MEM  # charge while queued and in ramp: the forecast mlqd used
    vram: float = 0.0
    cpu: float = 4000
    floor: float = 0.0
    decl_vram: float = 0.0
    wall_fc: float | None = None  # forecast or time-limit-bounded wall, s
    bounded: bool = False
    start: float | None = None  # real
    end: float | None = None
    dur: float | None = None
    runs: list = field(default_factory=list)  # real attempts: [(running, finished or None)]
    durs: list = field(default_factory=list)  # each attempt's run time; the last one censored at --until
    res_peak: float = 0.0
    ramp_peak: float = 0.0
    anon_peak: float = 0.0
    vram_peak: float = 0.0
    cpu_rate: float = 0.0

    def priority(self, t: float) -> int:
        p = self.prio[0][1]
        for at, v in self.prio:
            if at <= t:
                p = v
        return p

    @property
    def gpu(self) -> bool:
        return self.decl_vram > 0 or self.vram > 0

    @property
    def tiny(self) -> bool:
        if self.tiny_fc is not None:
            return self.tiny_fc
        return self.mem <= TINY_MEM and self.vram == 0 and self.cpu <= TINY_CPU

    def mem_charge(self, since: float, policy) -> float:
        """mlqd's memory_charge: the forecast in the ramp, then the peak so far with a quarter's margin, at most the
        forecast. The peak so far is taken as the run's peak from the ramp's end: most jobs reach it early, and a later
        peak would make the drained host (headroom plus every charge) smaller than mlqd saw."""
        cap = self.queued_mem(policy)
        if since < RAMP_S or not self.res_peak or self.late_peak:
            return cap
        return min(cap, max(self.res_peak * MEASURED_MARGIN, self.floor))

    def queued_mem(self, policy) -> float:
        if policy.measured and self.anon_peak:
            return min(self.mem, max(self.anon_peak * MEASURED_MARGIN, 0.25 * GIB))
        return self.mem

    def vram_charge(self, policy) -> float:
        if policy.measured and self.vram_peak:
            return min(self.vram, self.vram_peak * MEASURED_MARGIN) if self.vram else self.vram_peak * MEASURED_MARGIN
        return self.vram  # mlqd charges the forecast (a holder above it is charged what it holds, which is rare)

    def cpu_charge(self, since: float) -> float:
        if since < RAMP_S or not self.cpu_rate:
            return self.cpu
        return min(self.cpu, max(250, math.ceil(self.cpu_rate * 1.25 / 250) * 250))


@dataclass(frozen=True)
class Policy:
    name: str = "mlqd"
    reservation: str = "mlqd"  # mlqd | off | bounded
    bound_s: float = 0.0  # bounded: a job is protected for at most this long in all
    gpu_first: bool = False  # CPU-only jobs rank below every GPU job (and so backfill only in what a GPU head leaves)
    jobs_gate: float = JOBS_GATE  # the jobs-memory-full gate's threshold, %
    measured: bool = False  # queued jobs charged their measured peak x 1.25 instead of the forecast (declaration)
    vram_reserve: float = VRAM_RESERVE  # mlqd's vram_reserve (config.toml)
    unlimited: bool = False  # the ceiling: every job starts when it is ready (no resources, gates or window)


def load(since: float, until: float):
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = [r for r in map(json.loads, LOG.open()) if since <= r["t"] <= until]
    ids = set()
    for r in rows:
        ids.update(r["running"])
    q = ("select id, name, created_at, finished_at, state, priority, ready_seq, memory_bytes, vram_bytes, cpu_millis, "
         "time_limit_ms from jobs where created_at < ? and (finished_at is null or finished_at > ?)")
    jobs = {}
    for (jid, name, created, finished, state, prio, seq, mem, vram, cpu, limit) in db.execute(
            q, (until * 1000, (since - 6 * 3600) * 1000)):
        jobs[jid] = Job(id=jid, name=name, created=created / 1000, ready=created / 1000, seq=seq or jid,
                        prio=[(0.0, prio)], mem=float(mem or DEFAULT_MEM), vram=float(vram or 0),
                        cpu=float(cpu or (2000 if vram else 4000)), decl_vram=float(vram or 0))
        j = jobs[jid]
        j._finished, j._state = (finished / 1000 if finished else None), state
        if limit:
            j.wall_fc, j.bounded = limit / 1000 + GRACE_S, True
    pick = lambda sql: db.execute(sql.format(",".join(map(str, jobs))))
    pr = defaultdict(list)
    for jid, ts, details in pick("select job_id, ts, details from events where type='priority_changed' and job_id in ({}) order by id"):
        d = json.loads(details or "{}")
        pr[jid].append((ts / 1000, d.get("from"), d.get("to")))
    for jid, ch in pr.items():
        j = jobs[jid]
        j.prio = [(0.0, ch[0][1])] + [(t, to) for t, _, to in ch]
    for jid, ts, details in pick("select job_id, ts, details from events where type='job_ready' and job_id in ({}) order by id"):
        j = jobs[jid]
        if j.ready == j.created:
            j.ready = ts / 1000
            j.seq = json.loads(details or "{}").get("readySequence", j.seq)
    open_hold = {}
    for jid, ts, kind in pick("select job_id, ts, type from events where type in ('job_held','job_released') and job_id in ({}) order by id"):
        if kind == "job_held":
            open_hold[jid] = ts / 1000
        elif jid in open_hold:
            jobs[jid].held.append((open_hold.pop(jid), ts / 1000))
    for jid, t0 in open_hold.items():
        jobs[jid].held.append((t0, math.inf))
    for parent, child in pick("select parent_id, child_id from dependencies where child_id in ({})"):
        jobs[child].parents.append(parent)
    for j in jobs.values():
        # A child's job_ready is when its parents really finished; in the replay its parents' replayed finish is the
        # gate, so a policy that finishes a parent sooner readies the child sooner. Holds still apply.
        j.real_ready = j.ready
        if j.parents:
            j.ready = j.created
    att = defaultdict(list)
    for (jid, num, running, finished, state, fc, usage, rpeak, vpeak, wall) in pick(
            "select a.job_id, a.number, a.running_at, a.finished_at, a.state, r.forecast, r.usage, r.resident_peak, "
            "r.vram_peak, r.wall_ms from attempts a left join attempt_resources r on r.attempt_id = a.id "
            "where a.job_id in ({}) order by a.job_id, a.number"):
        att[jid].append((running, finished, state, fc, usage, rpeak, vpeak, wall))
    for jid, j in jobs.items():
        runs = [a for a in att.get(jid, []) if a[0]]
        if att.get(jid) and att[jid][0][3]:
            fc = json.loads(att[jid][0][3])
            j.mem, j.vram, j.cpu = float(fc.get("memoryBytes", j.mem)), float(fc.get("vramBytes", 0)), float(fc.get("cpuMillis", j.cpu))
            j.floor = float(fc.get("memoryFloor", 0))
            j.tiny_fc, j.late_peak = bool(fc.get("tiny", False)), bool(fc.get("latePeak", False))
            if fc.get("wallMs"):
                j.wall_fc = min(j.wall_fc or math.inf, fc["wallMs"] / 1000)
        if runs:
            j.start = runs[0][0] / 1000
            j.runs = [(a[0] / 1000, a[1] / 1000 if a[1] else None) for a in runs]
            j.durs = [(f - r) if f else max(until - r, j.wall_fc or 0) for r, f in j.runs]
            j.dur = sum(j.durs)
            for (_, _, _, _, usage, rpeak, vpeak, wall) in runs:
                u = json.loads(usage) if usage else {}
                j.res_peak = max(j.res_peak, float(u.get("residentPeak", 0)))
                j.ramp_peak = max(j.ramp_peak, float(u.get("rampPeak", 0)))
                j.anon_peak = max(j.anon_peak, float(u.get("anonPeak", 0)))
                j.vram_peak = max(j.vram_peak, float(vpeak or 0))
                if u.get("wallMs"):
                    j.cpu_rate = max(j.cpu_rate, u.get("cpuUsageUsec", 0) / u["wallMs"])
        elif j._finished:
            j.gone = j._finished
        if j.dur is None:  # never started in the record: its bounded wall, else a typical half hour
            j.dur = min(j.wall_fc or 1800, 1800)
            j.durs = [j.dur]
    # A job cancelled while queued and then resubmitted (a later job of the same name created before the cancel
    # or within RESUBMIT_S of it) never runs: the resubmit stands for it, and running both is phantom load.
    by_name = defaultdict(list)
    for j in jobs.values():
        by_name[j.name].append(j)
    for j in jobs.values():
        if j.start is None and j.gone is not None and j._state == "cancelled":
            j.replaced = any(o.created > j.created and o.created <= j.gone + RESUBMIT_S for o in by_name[j.name])
    return jobs, rows


def fit_power(jobs: dict, rows: list) -> tuple[dict, float]:
    """b_j by maximum likelihood over the samples (idle iff W < IDLE_W), by coordinate ascent on a grid."""
    gpu = lambda i: i in jobs and jobs[i].gpu
    samples = [([i for i in r["running"] if gpu(i)], r["w"] < IDLE_W) for r in rows if r["dt"] <= GAP_S]
    samples = [(s, idle) for s, idle in samples if s]
    b = {i: 0.5 for s, _ in samples for i in s}
    by = defaultdict(list)
    for k, (s, _) in enumerate(samples):
        for i in s:
            by[i].append(k)
    grid = [x / 50 for x in range(1, 50)]
    for _ in range(12):
        for i in b:
            def ll(v):
                tot = 0.0
                for k in by[i]:
                    s, idle = samples[k]
                    p = (1 - v) * math.prod(1 - b[o] for o in s if o != i)
                    p = min(max(p, 1e-6), 1 - 1e-6)
                    tot += math.log(p if idle else 1 - p)
                return tot
            b[i] = max(grid, key=ll)
    mean = sum(b.values()) / len(b) if b else 0.3
    return b, mean


def families(jobs, b):
    key = lambda name: re.sub(r"[-_]?(run|s|v)?\d+[a-z]?$", "", name)
    fam = defaultdict(list)
    for i, v in b.items():
        fam[key(jobs[i].name)].append(v)
    means = {k: sum(v) / len(v) for k, v in fam.items()}
    return lambda name: {"mean": means[key(name)]} if key(name) in means else None


def gate_closed(gate: str | None, policy: Policy) -> bool:
    """A recorded pressure gate, under the policy's threshold for the jobs gate. Ramp-window gates are the replay's."""
    if not gate or "ramping" in gate:
        return False
    m = re.match(r"(.+?) ([\d.]+)% >=", gate)
    if not m:
        return True
    kind, value = m[1], float(m[2])
    return value >= policy.jobs_gate if kind == "jobs memory full" else True


class Sim:
    def __init__(self, jobs, rows, policy: Policy, t0: float, busy):
        self.jobs, self.rows, self.p, self.busy = jobs, rows, policy, busy
        # Per job: its current (or last) attempt's start and end, attempts begun, when it is eligible again after
        # one ended, and when its last attempt ends (its dependents' readiness).
        self.start, self.end, self.k, self.again, self.final, self.first = {}, {}, defaultdict(int), {}, {}, {}
        for j in jobs.values():  # what began before the window stays as it was
            for r, f in j.runs:
                if r >= t0:
                    break
                self.k[j.id] += 1
                self.first.setdefault(j.id, r)
                self.start[j.id], self.end[j.id] = r, (f if f else r + j.durs[self.k[j.id] - 1])
            if self.k[j.id]:
                if self.k[j.id] == len(j.durs):
                    self.final[j.id] = self.end[j.id]
                else:
                    self.again[j.id] = self.end[j.id]
        self.ready_at = {}  # when each job was first eligible
        self.res = None  # {job, cutoff, consumed, blockers, since}
        self.protected_for = defaultdict(float)
        self.window, self.episode, self.calm, self.ramp_hit = MAX_WINDOW, False, None, {}

    def running(self, t):
        return [i for i, s in self.start.items() if s <= t < self.end[i]]

    def begin(self, j, t):
        n = self.k[j.id]
        self.first.setdefault(j.id, t)
        end = t + j.durs[min(n, len(j.durs) - 1)]
        if j.start is None and j.gone is not None:  # never started in the record: its cancel ends it
            end = min(end, max(j.gone, t))
        self.start[j.id], self.end[j.id] = t, end
        self.k[j.id] = n + 1
        if self.k[j.id] >= len(j.durs):
            self.final[j.id] = self.end[j.id]
        else:
            self.again[j.id] = self.end[j.id]

    def eligible(self, t):
        out = []
        for j in self.jobs.values():
            if j.id in self.final or j.ready > t or self.again.get(j.id, -math.inf) > t:
                continue
            if j.id in self.start and self.start[j.id] <= t < self.end[j.id]:
                continue
            if j.replaced or (j.gone is not None and j.gone <= t):
                continue
            if any(a <= t < b for a, b in j.held):
                continue
            if any(p in self.jobs and (p not in self.final or self.final[p] > t) for p in j.parents):
                continue
            if j.parents and j.start is None and j.gone is not None:
                continue  # skipped in the record: a parent failed
            out.append(j)
            self.ready_at.setdefault(j.id, t)
        key = lambda j: (-(j.priority(t) + (0.5 if self.p.gpu_first and j.gpu else 0)), j.seq)
        return sorted(out, key=key)

    def charges(self, t, ids, policy):
        mem = cpu = grants = vram = 0.0
        for i in ids:
            j, since = self.jobs[i], t - self.start.get(i, self.jobs[i].start or t)
            mem += j.mem_charge(since, policy)
            cpu += j.cpu_charge(since)
            grants += j.cpu
            vram += j.vram_charge(policy) if j.gpu else 0
        return mem, cpu, grants, vram

    def step(self, r, base):
        base_mem, base_vram = base[0], base[1] + VRAM_RESERVE - self.p.vram_reserve
        t, p = r["t"], self.p
        run = self.running(t)
        ramping = [i for i in run if t - self.start[i] < RAMP_S and not self.jobs[i].tiny]
        backoff = gate_closed(r.get("gate"), p) and not p.unlimited
        self.observe_window(ramping, bool(run), backoff, t)
        elig = self.eligible(t)
        if backoff or not elig:
            return elig
        if p.unlimited:
            for j in elig:
                self.begin(j, t)
            return []
        mem_c, cpu_c, grants_c, vram_c = self.charges(t, run, p)
        fit = Fit(self, t, base_mem - mem_c, CPU_BUDGET - cpu_c, GRANT_CAP - grants_c,
                  base_vram - vram_c, base_mem, base_vram, run,
                  max(0, self.window - len(ramping)))
        started = self.plan(fit, elig, run, t)
        for j in started:
            self.begin(j, t)
        return [j for j in elig if j not in started]

    def observe_window(self, ramping, running, backoff, t):
        hit = backoff and running
        if hit:
            if not self.episode:
                self.window = max(1, self.window // 2)
            for k in self.ramp_hit:
                self.ramp_hit[k] = True
        if backoff:
            self.calm, self.episode = None, self.episode or running
        elif self.episode:
            self.calm = self.calm if self.calm is not None else t
            if t - self.calm >= 60:
                self.episode, self.calm = False, None
        cur = set(ramping)
        grew = sum(1 for k, h in self.ramp_hit.items() if k not in cur and not h)
        self.ramp_hit = {k: h for k, h in self.ramp_hit.items() if k in cur}
        for k in cur:
            self.ramp_hit.setdefault(k, hit)
        self.window = min(MAX_WINDOW, self.window + grew)

    def plan(self, fit, elig, run, t):
        p, starts, passed = self.p, [], set()
        res = self.res
        if res and p.reservation == "bounded":
            self.protected_for[res["job"]] += 10
            if self.protected_for[res["job"]] > p.bound_s:
                res = self.res = None
        if res and not any(c.id == res["job"] for c in elig):
            res = self.res = None
        if res:  # the window freezes once its initial blockers stop
            if res["cutoff"] is None and not any(b in run for b in res["blockers"]):
                res["cutoff"] = max(j.seq for j in self.jobs.values() if j.ready <= t)
            prot = next(c for c in elig if c.id == res["job"])
            for h in elig:
                if h.priority(t) <= prot.priority(t) and not (p.gpu_first and h.gpu and not prot.gpu):
                    break
                if fit.fits(h) or fit.protects(h):
                    res = self.res = None
                    break
                passed.add(h.id)
        rank = lambda c: c.priority(t) + (0.5 if p.gpu_first and c.gpu else 0)
        while not fit.exhausted():
            if res:
                prot = next(c for c in elig if c.id == res["job"])
                if fit.fits(prot):
                    fit.admit(prot)
                    starts.append(prot)
                    res = self.res = None
                    continue
                if not fit.protects(prot):
                    passed.add(prot.id)
                    res = self.res = None
                    continue
                fit.reserve(prot)
                back = None
                for c in elig:
                    if c.id == prot.id or c.id in passed or c in starts:
                        continue
                    lower = rank(c) < rank(prot)
                    ok = ((lower and len(run) + len(starts) >= 0) or
                          ((res["cutoff"] is None or c.seq <= res["cutoff"]) and rank(c) == rank(prot)
                           and c.id not in res["consumed"]))
                    if ok and fit.fits(c):
                        back = c
                        break
                if back is None:
                    break
                fit.admit(back)
                starts.append(back)
                res["consumed"].add(back.id)
            else:
                head = next((c for c in elig if c not in starts and c.id not in passed), None)
                if head is None:
                    break
                if fit.fits(head):
                    fit.admit(head)
                    starts.append(head)
                    continue
                if p.reservation == "off" or not fit.protects(head) or (
                        p.reservation == "bounded" and self.protected_for[head.id] > p.bound_s):
                    passed.add(head.id)
                    continue
                fit.reserve(head)
                res = self.res = {"job": head.id, "cutoff": None, "blockers": set(run) | {s.id for s in starts},
                                  "consumed": set(run) | {s.id for s in starts}, "since": t}
        return starts


class Fit:
    """controller.rs ResourceFit, for one pass."""

    def __init__(self, sim, t, mem, cpu, grants, vram, drained_mem, drained_vram, run, budget):
        self.sim, self.t, self.p = sim, t, sim.p
        self.mem, self.cpu, self.grants, self.vram = mem, cpu, grants, vram
        self.drained_mem, self.drained_vram = drained_mem, drained_vram
        self.budget, self.shadow = budget, None
        self.releases = sorted(
            ((sim.start[i] + min(sim.jobs[i].wall_fc or math.inf, math.inf),
              sim.jobs[i].mem_charge(t - sim.start[i], sim.p), sim.jobs[i].cpu_charge(t - sim.start[i]),
              sim.jobs[i].cpu, sim.jobs[i].vram_charge(sim.p) if sim.jobs[i].gpu else 0.0) for i in run),
            key=lambda x: x[0])
        self.ceiling = (MEM_TOTAL - RESERVE) * 0.75

    def demand(self, j):
        return j.queued_mem(self.p), j.cpu, (min(j.vram_charge(self.p), VRAM_TOTAL - 2 * self.p.vram_reserve)
                                             if j.gpu else 0.0)

    def fits(self, j) -> bool:
        m, c, v = self.demand(j)
        if m > self.mem or c > min(self.cpu, self.grants) or (v > 0 and v > self.vram):
            return False
        s = self.shadow
        if s and s["job"] != j.id and not self.ends_in_shadow(s, j):
            if m > s["mem"] or c > min(s["cpu"], s["grants"]) or (v > 0 and v > s["vram"]):
                return False
        return True

    def ends_in_shadow(self, s, j):
        if j.priority(self.t) < s["prio"] and not j.bounded:
            return False
        return s["start"] is not None and j.wall_fc is not None and self.t + j.wall_fc <= s["start"]

    def admit(self, j):
        m, c, v = self.demand(j)
        s = self.shadow
        if s and s["job"] != j.id and not self.ends_in_shadow(s, j):
            s["mem"] -= m
            s["cpu"] -= c
            s["grants"] -= c
            s["vram"] -= v
        self.mem -= m
        self.cpu -= c
        self.grants -= c
        self.vram -= v
        if not j.tiny:
            self.budget -= 1

    def exhausted(self):
        return self.budget <= 0

    def protects(self, j):
        m, _, v = self.demand(j)
        if m > self.drained_mem or (v > 0 and v > self.drained_vram):
            return False
        return m <= self.ceiling

    def reserve(self, j):
        if self.shadow and self.shadow["job"] == j.id:
            return
        m, c, v = self.demand(j)
        mem, cpu, grants, vram, start = self.mem, self.cpu, self.grants, self.vram, None
        ok = lambda: m <= mem and c <= min(cpu, grants) and (v == 0 or v <= vram)
        if not ok():
            known = [x for x in self.releases if x[0] != math.inf]
            unknown = [x for x in self.releases if x[0] == math.inf]
            for end, rm, rc, rg, rv in known:
                mem, cpu, grants, vram = mem + rm, cpu + rc, grants + rg, vram + rv
                if ok():
                    start = end
                    break
            else:
                cols = [sorted(x[k] for x in unknown) for k in (1, 2, 3, 4)]
                for k in range(len(unknown)):
                    mem, cpu, grants, vram = mem + cols[0][k], cpu + cols[1][k], grants + cols[2][k], vram + cols[3][k]
                    if ok():
                        break
        self.shadow = {"job": j.id, "prio": j.priority(self.t), "start": start, "mem": mem - m, "cpu": cpu - c,
                       "grants": grants - c, "vram": vram - v if v else vram}


def attempt_start(j, t):
    """When the real attempt of j running at t began."""
    return max((a for a, _ in j.runs if a <= t), default=j.start)


def base_memory(jobs, r, policy0, foreign):
    """What our jobs could have had at sample r with none of them running: memory is the recorded headroom plus what
    the jobs really running were charged (mlqd's own charge rule, under its real policy); VRAM is the card less the
    reserve and the foreign use given."""
    if r.get("headroom_gib") is None:
        return None
    mem = r["headroom_gib"] * GIB
    for i in r["running"]:
        if str(i) in r.get("charges", {}):  # what mlqd charged it (gpulog since 2026-11-23 18:40), not the model's
            mem += r["charges"][str(i)][0] * GIB
        elif i in jobs and jobs[i].start is not None:
            mem += jobs[i].mem_charge(r["t"] - attempt_start(jobs[i], r["t"]), policy0)
    return mem, VRAM_TOTAL - VRAM_RESERVE - foreign


def foreign_vram(jobs, rows, default):
    """Foreign VRAM use (the desktop's, and whatever of ours declares none) per sample. The log has no per-job VRAM
    and a job holds far less than its peak most of the time, so it is exact only where no job of ours that holds
    VRAM runs: there it is the card's use. Elsewhere it carries the last exact reading, `default` before the first."""
    out, last = [], default
    for r in rows:
        if not any(i in jobs and (jobs[i].vram or jobs[i].vram_peak) for i in r["running"]):
            last = max(VRAM_FOREIGN_MIN, r.get("mem_gib", 0) * GIB)
        out.append(last)
    return out


def all_bases(jobs, rows, foreign="carry"):
    """base_memory per sample; foreign VRAM a constant (GiB) or "carry" (foreign_vram)."""
    fv = foreign_vram(jobs, rows, VRAM_FOREIGN) if foreign == "carry" else [float(foreign) * GIB] * len(rows)
    bases = [base_memory(jobs, r, Policy(), f) for r, f in zip(rows, fv)]
    # a sample without the controller's headroom (none before 2026-11-23 13:27, or a missed snapshot) takes the
    # nearest earlier one, else the first: no pass is skipped for it
    known = next((b for b in bases if b is not None), None)
    for k, b in enumerate(bases):
        bases[k] = known = b if b is not None else known
    return bases


def run(jobs, rows, policy, t0, busy, bases):
    sim = Sim(jobs, rows, policy, t0, busy)
    out = []
    for r, base in zip(rows, bases):
        if r["dt"] > GAP_S or base is None:
            continue
        waiting = sim.step(r, base)
        run_gpu = [i for i in sim.running(r["t"]) if jobs[i].gpu]
        idle = math.prod(1 - busy(i) for i in run_gpu)
        out.append((r["t"], r["dt"], any(j.decl_vram > 0 for j in waiting), idle, len(waiting)))
    return sim, out


def share(out, lo, hi):
    q = sum(dt for t, dt, gq, _, _ in out if lo <= t < hi and gq)
    idle = sum(dt * p for t, dt, gq, p, _ in out if lo <= t < hi and gq)
    return (idle / q if q else float("nan")), q / 3600, idle / 3600


def real_eligible(j) -> float:
    """When j could first start in the record: ready (a child: its parents done), and past any hold then."""
    t = j.real_ready
    for a, b in sorted(j.held):
        if a <= t < b:
            t = b
    return t


def measured(rows, jobs, busy, lo, hi):
    """The share from power (gpulog's rule), and from the power model on the real running set."""
    q = idle_w = idle_m = 0.0
    for r in rows:
        # GPU work queued as the replay counts it: a queued job declaring VRAM that is ready (gpulog's queued_gpu
        # also counts children whose parents still run)
        if not (lo <= r["t"] < hi) or r["dt"] > GAP_S or not any(
                i not in jobs or jobs[i].real_ready <= r["t"] for i in r.get("queued_gpu") or []):
            continue
        q += r["dt"]
        idle_w += r["dt"] * (r["w"] < IDLE_W)
        idle_m += r["dt"] * math.prod(1 - busy(i) for i in r["running"] if i in jobs and jobs[i].gpu)
    return idle_w / max(q, 1), idle_m / max(q, 1), q / 3600


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--since", type=float, default=None, help="unix s (default: the first sample with a gate)")
    ap.add_argument("--until", type=float, default=time.time())
    ap.add_argument("--split", type=float, action="append", default=[], help="window boundaries to report apart")
    ap.add_argument("--foreign-vram", default="2.2,4,6,carry",
                    help='comma-separated assumptions: GiB of VRAM not ours, or "carry" (the last reading with none of '
                         'ours on the card)')
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    if a.since is None:
        a.since = next(r["t"] for r in map(json.loads, LOG.open()) if "gate" in r)
    jobs, rows = load(a.since, a.until)
    b, mean = fit_power(jobs, rows)
    fam = families(jobs, b)
    busy = lambda i: b.get(i, (fam(jobs[i].name) or {"mean": mean})["mean"])
    edges = [a.since, *sorted(a.split), a.until]
    windows = list(zip(edges, edges[1:]))
    fmt = lambda t: time.strftime("%m-%d %H:%M", time.localtime(t))
    print(f"jobs {len(jobs)}, samples {len(rows)}, GPU jobs with a fitted busy share {len(b)} (mean {mean:.2f})")
    report = {"windows": [], "policies": {}}
    for lo, hi in windows:
        w, m, q = measured(rows, jobs, busy, lo, hi)
        report["windows"].append({"from": lo, "to": hi, "measured_power": w, "model_real_schedule": m, "queued_h": q})
        print(f"window {fmt(lo)}-{fmt(hi)}: measured {w:.0%} (power), power model on the real schedule {m:.0%}, "
              f"GPU work queued {q:.2f} h")
    policies = [
        Policy(),
        Policy("ceiling: start every job when ready", unlimited=True),
        Policy("gpu-first", gpu_first=True),
        Policy("reservation off", reservation="off"),
        Policy("reservation <=10 min", reservation="bounded", bound_s=600),
        Policy("reservation <=30 min", reservation="bounded", bound_s=1800),
        Policy("jobs gate 20%", jobs_gate=20.0),
        Policy("jobs gate 30%", jobs_gate=30.0),
        Policy("jobs gate off", jobs_gate=1e9),
        Policy("measured x1.25", measured=True),
        Policy("vram reserve 1.5G", vram_reserve=1.5 * GIB),
        Policy("measured + vram reserve 1.5G", measured=True, vram_reserve=1.5 * GIB),
        Policy("gpu-first + measured", gpu_first=True, measured=True),
        Policy("gpu-first + measured + res<=10m", gpu_first=True, measured=True, reservation="bounded", bound_s=600),
        Policy("all: gpu-first, measured, res<=10m, gate 30%", gpu_first=True, measured=True, reservation="bounded",
               bound_s=600, jobs_gate=30.0),
    ]
    real_busy = sum(r["dt"] for r in rows if r["dt"] <= GAP_S and r["w"] >= IDLE_W) / 3600
    # GPU jobs that really started in the window, each wait from when it could first start (ready, parents done,
    # not held) in its own world: the record's, and the replay's (Sim.ready_at)
    real = [j for j in jobs.values() if j.gpu and j.start and a.since <= j.start < a.until]
    real_wait = [j.start - max(real_eligible(j), a.since) for j in real]
    med = lambda xs: sorted(xs)[len(xs) // 2] / 60 if xs else float("nan")
    print(f"real: card busy {real_busy:.2f} h, GPU jobs started {len(real)}, median wait {med(real_wait):.0f} min")
    # Foreign VRAM is not in the log; each policy runs under every assumption, which also shows how path-dependent
    # (chaotic) one run is: a difference smaller than a policy's own spread is not resolved.
    modes = a.foreign_vram.split(",")
    rng = lambda xs, f: f"{f(sum(xs) / len(xs))} [{f(min(xs))}-{f(max(xs))}]"
    for pol in policies:
        recs = []
        for mode in modes:
            sim, out = run(jobs, rows, pol, a.since, busy, all_bases(jobs, rows, mode))
            first = sim.first
            # waits over the jobs that really started, so they compare with the real waits (a job cancelled while
            # queued in the record has no real wait); one the replay never started waits to the window's end
            gpu_wait = [first.get(j.id, a.until) - max(sim.ready_at.get(j.id, a.until), a.since) for j in real]
            err = [first.get(j.id, math.inf) - j.start for j in real]
            recs.append({"foreign_vram": mode, "windows": [dict(zip(("share", "queued_h", "idle_h"), share(out, lo, hi)))
                                                           for lo, hi in windows],
                         "card_busy_h": sum(dt * (1 - p) for _, dt, _, p, _ in out) / 3600,
                         "gpu_wait_median_min": med(gpu_wait),
                         "start_within_5min": sum(abs(e) <= 300 for e in err) / max(len(err), 1)})
        report["policies"][pol.name] = recs
        cells = "  ".join(rng([r["windows"][k]["share"] for r in recs], lambda x: f"{x:.0%}") for k in range(len(windows)))
        print(f"{pol.name:46s} idle share {cells}  busy {rng([r['card_busy_h'] for r in recs], lambda x: f'{x:.2f}')} h, "
              f"GPU wait {rng([r['gpu_wait_median_min'] for r in recs], lambda x: f'{x:.0f}')} min"
              + (f", starts within 5 min of real {rng([r['start_within_5min'] for r in recs], lambda x: f'{x:.0%}')}"
                 if pol.name == "mlqd" else ""))
    if a.json:
        a.json.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
