"""How the fragment-kinetics loader reads its store (`casmi.e2s.kpack` packs, read by `casmi.e2s.ktrain`), and what
its read-ahead buys.

A trainer collates each step from memory-mapped columns (`kpack.RaggedCollator`). kgroups' pack is 38 GB, larger than
the page cache this machine leaves a run, and the full arm reads 99.9 % of its rows (the rank stream reads every
training list each epoch), so a step's rows are mostly page-cache misses, each a blocking page fault. Measured on
2026-11-15: a cold combined step read 38-55 MB from disk for the 13.5 MB it needs, since every fault reads ahead
around itself, while collating from the page cache takes 3.5-8.3 ms a step. So `ktrain.StepBatches` reads ahead by
default: it advises the maps random (a fault reads its page alone) and asks the kernel for exactly the byte ranges of
each worker's next step (`KCollator.read_ahead`, MADV_WILLNEED), so its reads are issued together, ahead of the
collation that needs them. Here its `read_ahead=False` is the baseline it is measured against (`ARMS`).

    python -m casmi.e2s.kio analyse          # read runs per step of ktrain's streams (`run_stats`; current layout
                                             # and `ktrain_layout`, the group order `access_order` builds)
    python -m casmi.e2s.kio verify           # the loader yields the baseline's steps, byte for byte (CPU)
    python -m casmi.e2s.kio bench            # loader throughput and bytes read per step, baseline and read-ahead:
                                             # cold, warm, after a read's loader work, cold under background load
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from casmi.e2s.kpack import CODE_GROUP, PackedStore, ranges
from casmi.e2s.ktrain import KCollator, StepBatches, nll_instances, rank_instances
from casmi.molstore import GROUPS


def column_groups() -> dict[str, list[str]]:
    """Offsets group -> its columns, the pair codes included; the per-row columns under None."""
    return {g: list(cols) for g, cols in GROUPS.items()} | {CODE_GROUP: ["code"]}


def access_order(n: int, *seqs: np.ndarray) -> np.ndarray:
    """Physical order of `n` rows: the rows of `seqs`, concatenated, each at its first occurrence; then the rows no
    sequence names, in id order. A permutation of range(n)."""
    cat = np.concatenate([np.asarray(s, np.int64) for s in seqs] + [np.arange(n, dtype=np.int64)])
    _, first = np.unique(cat, return_index=True)
    return cat[np.sort(first)]


def inverse(order: np.ndarray) -> np.ndarray:
    pos = np.empty_like(order)
    pos[order] = np.arange(len(order), dtype=order.dtype)
    return pos


def row_bytes(store: PackedStore) -> np.ndarray:
    """Bytes of each row's record (by id), all columns."""
    out = np.zeros(len(store), np.int64)
    for g, names in column_groups().items():
        lens = np.ones(len(store), np.int64) if g is None else np.diff(np.asarray(getattr(store, g), np.int64))
        for name in names:
            a = getattr(store, name)
            out += lens * (a.itemsize * int(np.prod(a.shape[1:])))
    return out


def run_stats(order: np.ndarray, step: np.ndarray, rows: np.ndarray, nbytes: np.ndarray) -> dict:
    """Read runs of steps under a layout (`order`: physical row -> id): step[i] reads row rows[i] (repeats allowed).
    A run is a maximal range of consecutive physical rows one step reads, its bytes its rows' (each column's run is
    that column's share). Per step: rows, runs, MB; per run: KB; and the share of bytes read in runs of at least
    128 KB (the default read-ahead window) and 1 MB."""
    key = np.unique((np.asarray(step, np.int64) << 32) | inverse(order)[rows])
    s, p = key >> 32, key & 0xFFFFFFFF
    new = np.r_[True, (s[1:] != s[:-1]) | (p[1:] != p[:-1] + 1)]
    rb = np.bincount(np.cumsum(new) - 1, weights=nbytes[order[p]])
    n_steps = len(np.unique(s))
    q = lambda x: {k: round(float(np.quantile(x, v)), 1) for k, v in (("p10", .1), ("p50", .5), ("p90", .9))}  # noqa: E731
    return {"steps": n_steps, "rows_per_step": round(len(p) / n_steps, 1), "runs_per_step": q(np.bincount(s[new])[np.unique(s)]),
            "mb_per_step": round(float(rb.sum() / n_steps / 1e6), 2), "run_kb": q(rb / 1e3),
            "share_runs_128kb": round(float(rb[rb >= 1 << 17].sum() / rb.sum()), 3),
            "share_runs_1mb": round(float(rb[rb >= 1 << 20].sum() / rb.sum()), 3)}


def ktrain_layout(g, reader, n: int) -> tuple[np.ndarray, dict]:
    """A physical order of the `n` rows of kgroups' store grouped by how ktrain reads them (`casmi.e2s.ktrain`: `Groups` g, `Reader` reader) and its regions:
      hot   what a likelihood-only (mle) run reads: per group in group order, its training members' database rows
            (the NLL stream), then the rows of its lists the reads score (S2, memorisation), in cell order;
      lists per training list group with a rank unit, in group order, its list in list order (the rank stream);
      rest  rows nothing reads.
    The NLL stream reads members in a random order each epoch, so within the hot region only the reads' lists
    gain from the order; the region is contiguous so that a page cache holding it holds every NLL row."""
    m = np.flatnonzero(g.trains)
    cells = []
    for members, terms in ((reader.s2_m, reader.s2_terms), (reader.memo_m, reader.memo_terms)):
        t = terms.unique("cell", keep="first").sort("cell")
        cells.append((g.group[members[t["m"].to_numpy()]], t["row"].to_numpy()))
    grp = np.r_[g.group[m], *(c[0] for c in cells)]
    sub = np.r_[np.zeros(len(m), np.int64), np.ones(sum(len(c[0]) for c in cells), np.int64)]
    rows = np.r_[g.row[m], *(c[1] for c in cells)]
    hot = rows[np.lexsort((np.arange(len(rows)), sub, grp))]  # stable within (group, kind)
    units = np.flatnonzero(g.is_r & g.trains & (g.truth_pos >= 0))
    lg = np.unique(g.group[units])
    idx, _ = ranges(g.g_off, lg)
    lists = g.l_row[idx]
    order = access_order(n, hot, lists)
    hot_n = len(np.unique(hot))
    info = {"rows": n, "hot_rows": hot_n, "list_rows": int(len(np.unique(np.r_[hot, lists])) - hot_n),
            "list_groups": len(lg), "list_entries": len(lists),
            "list_rows_shared": int(len(lists) - len(np.unique(lists)))}
    return order, info


def ktrain_reads(plan, g, reader) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """What each step reads from kgroups' store: name -> (step, row) per read (`run_stats`'s input). "nll": the NLL
    batch of each step; "rank": the rank batch of each phase-A step (each unit's list); "comb": both, a phase-A step
    of the full arm; "reads": each batch of the kgroups read set."""
    nll = plan.nll
    out = {"nll": (np.searchsorted(nll.ends, np.arange(len(nll.item)), "right"), nll.item)}
    if plan.rank is not None:
        r = plan.rank
        grp = g.group[r.item]
        idx, lens = ranges(g.g_off, grp)
        step = np.repeat(np.searchsorted(r.ends, np.arange(len(r.item)), "right"), lens)
        out["rank"] = (step, g.l_row[idx])
        a = out["nll"][0] < len(r.ends)
        out["comb"] = (np.r_[out["nll"][0][a], step], np.r_[nll.item[a], g.l_row[idx]])
    rs = reader.sets["kg"]
    out["reads"] = (np.searchsorted(rs.ends, np.arange(len(rs.i_mol)), "right"), rs.i_mol)
    return out


def _ktrain_inputs(groups: Path, arm: str = "full", plan: bool = True, reader: bool = True):
    """kgroups' Groups, store, spectra, cost tables, plan (default KConfig of `arm`; None without `plan`) and Reader
    (CPU, with counts)."""
    import torch

    from casmi.e2s.ktrain import CostTables, Groups, KConfig, PackedSpectra, Reader, build_plan, held_groups

    cfg = KConfig(arm=arm, groups=str(groups))
    g = Groups.load(held_groups(Path(cfg.sel), groups), groups)
    store, spectra = PackedStore(groups / "packed"), PackedSpectra.load(groups / "spectra")
    ct = CostTables(store, spectra, groups / "edges.npz")
    plan = build_plan(cfg, g, ct) if plan else None
    reader = Reader(cfg, g, hits=1, device=torch.device("cpu")) if reader else None
    return cfg, g, store, spectra, ct, plan, reader


def analyse(groups: Path) -> dict:
    _, g, store, _, _, plan, reader = _ktrain_inputs(groups)
    order, info = ktrain_layout(g, reader, len(store))
    nb = row_bytes(store)
    pos = inverse(order)
    hot = pos < info["hot_rows"]
    info |= {"store_gb": round(nb.sum() / 1e9, 3), "hot_gb": round(nb[hot].sum() / 1e9, 3),
             "list_gb": round(nb[(pos >= info["hot_rows"]) & (pos < info["hot_rows"] + info["list_rows"])].sum() / 1e9, 3)}
    reads = ktrain_reads(plan, g, reader)
    # Rows a rank list shares with another list or with the hot region: their bytes are what duplicating them
    # into every list would cost.
    units = np.flatnonzero(g.is_r & g.trains & (g.truth_pos >= 0))
    idx, _ = ranges(g.g_off, np.unique(g.group[units]))
    lr = g.l_row[idx]
    u, c = np.unique(lr, return_counts=True)
    in_hot = hot[u]
    info["dup_gb_shared_lists"] = round(float((nb[u] * (c - 1)).sum() / 1e9), 3)
    info["dup_gb_hot_in_lists"] = round(float((nb[u] * c * in_hot).sum() / 1e9), 3)
    ident = np.arange(len(order), dtype=np.int64)
    info["runs"] = {name: {"current": run_stats(ident, s, r, nb), "reordered": run_stats(order, s, r, nb)}
                    for name, (s, r) in reads.items()}
    return info


def _sample_steps(plan, n: int) -> dict[str, tuple[int, int, bool]]:
    """`n` consecutive steps of each kind from the middle of its phase: name -> (first, end, with rank). "comb": the
    full arm's phase A (an NLL and a rank batch a step); "nll": phase B (an NLL batch alone, as every mle step)."""
    boundary, steps = len(plan.comb_bucket), len(plan.nll.ends)
    mid = (boundary + steps) // 2 - n // 2
    return {"comb": (boundary // 2 - n // 2, boundary // 2 - n // 2 + n, True), "nll": (mid, mid + n, False)}


def _counters() -> dict[str, float]:
    """This process's children's CPU seconds (the loader's workers: forked and joined, so `os.times` sees them),
    and system-wide disk reads (MB), major faults and CPU seconds by kind."""
    t = os.times()
    vm = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    cpu = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    tick = os.sysconf("SC_CLK_TCK")
    user, nice, system, idle, iowait, irq, softirq = (int(x) / tick for x in cpu[:7])
    return {"workers_user_s": t.children_user, "workers_sys_s": t.children_system,
            "disk_read_mb": int(vm["pgpgin"]) / 1024, "major_faults": int(vm["pgmajfault"]),
            "all_user_s": user + nice, "all_sys_s": system + irq + softirq, "all_iowait_s": iowait}


def _meminfo() -> tuple[int, int]:
    """(MemAvailable bytes, pages swapped in so far)."""
    avail = int(next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable")).split()[1])
    swpin = int(next(x for x in Path("/proc/vmstat").read_text().splitlines() if x.startswith("pswpin ")).split()[1])
    return avail * 1024, swpin


class Load:
    """Background load for a benchmark: `cpu` busy processes and an anonymous-memory hog sized to leave about
    `leave_gb` GB available (never less than `floor_gb`: the machine is shared and systemd-oomd kills under
    pressure). A watcher reads MemAvailable and swap-ins every second and kills the hog at once if available
    memory falls under `release_gb` or more than `release_swapin_mb` MB a second are swapped in (`info` records
    when). Stopped and freed on exit."""

    def __init__(self, cpu: int = 0, leave_gb: float = 0.0, floor_gb: float = 20.0, release_gb: float = 12.0,
                 release_swapin_mb: float = 100.0):
        self.cpu, self.leave_gb, self.floor_gb = cpu, leave_gb, floor_gb
        self.release_gb, self.release_swapin_mb = release_gb, release_swapin_mb
        self.procs, self.hog, self.info = [], None, {}

    def _watch(self) -> None:
        _, last = _meminfo()
        t0 = time.monotonic()
        while not self._stop.wait(1.0):
            avail, swpin = _meminfo()
            rate = (swpin - last) * 4096 / 2**20
            last = swpin
            self.info["min_available_gb"] = min(self.info.get("min_available_gb", 1e9), round(avail / 2**30, 1))
            if self.hog is not None and (avail < self.release_gb * 2**30 or rate > self.release_swapin_mb):
                self.hog.kill()
                self.info["hog_released_s"] = round(time.monotonic() - t0, 1)
                self.info["release_reason"] = f"available {avail / 2**30:.1f} GB, swap-in {rate:.0f} MB/s"
                self.hog = None

    def __enter__(self) -> Load:
        import subprocess
        import sys
        import threading

        avail, _ = _meminfo()
        leave = max(self.leave_gb, self.floor_gb) if self.leave_gb else 0
        hog = max(0, avail - int(leave * 2**30)) if leave else 0
        self.info = {"cpu_procs": self.cpu, "mem_available_gb": round(avail / 2**30, 1), "leave_gb": leave,
                     "hog_gb": round(hog / 2**30, 1)}
        self._stop = threading.Event()
        try:
            for _ in range(self.cpu):
                self.procs.append(subprocess.Popen([sys.executable, "-c", "while True: pass"]))
            if hog:
                code = (f"import time\nb = bytearray({hog})\nfor i in range(0, len(b), 4096): b[i] = 1\n"
                        "print('ready', flush=True)\ntime.sleep(1e9)")
                self.hog = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
                self.procs.append(self.hog)
                self._watcher = threading.Thread(target=self._watch, daemon=True)
                self._watcher.start()
                if self.hog.stdout.readline().strip() != "ready":
                    self.info.setdefault("release_reason", "the hog exited while filling")
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        for p in self.procs:
            p.kill()
        for p in self.procs:
            p.wait()
        self.procs, self.hog = [], None


def drop_cached(path: Path) -> None:
    """Evicts a directory's files (recursively) from the page cache (POSIX_FADV_DONTNEED): a cold start, for a
    benchmark. Only for files no running job reads."""
    for p in Path(path).rglob("*"):
        if p.is_file() and not p.is_symlink():
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)


def mapped_by(path: Path) -> list[int]:
    """Processes (other than this one) that have files under `path` mapped."""
    root, me, out = str(Path(path).resolve()), os.getpid(), []
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit() and int(proc.name) != me:
            try:
                if root in (proc / "maps").read_text():
                    out.append(int(proc.name))
            except OSError:
                continue
    return out


def _read_pass(reader, workers: int) -> dict:
    """A full read's loader work (`ktrain.Reader.__call__(full=True)`: S1, kgroups' read set and S1's own, every
    batch collated as the read collates it), without the model: what a read evicts from the page cache."""
    from torch.utils.data import DataLoader

    from casmi.e2s.kpack import RaggedCollator
    from casmi.e2s.ktrain import ReadBatches

    t0, c0, n = time.monotonic(), _counters(), 0
    for rs in reader.sets.values():
        collates = [RaggedCollator(rs.store, rs.spectra, sh) for sh in reader.shapes]
        loader = DataLoader(ReadBatches(rs, collates, np.r_[0, rs.ends[:-1]], rs.ends, rs.buckets), batch_size=None,
                            num_workers=workers, prefetch_factor=4)
        n += sum(1 for _ in loader)
    c1 = _counters()
    return {"batches": n, "seconds": round(time.monotonic() - t0, 1), "disk_read_mb": round(c1["disk_read_mb"] - c0["disk_read_mb"])}


# ---------------------------------------------------------------------------------------------- loader passes


def step_rows(plan, g, s: int, with_rank: bool) -> np.ndarray:
    """Store rows step `s` of `plan` collates (`KCollator`'s instances): its NLL items, and with the rank stream its
    units' list rows."""
    rows = nll_instances(*plan.nll.batch(s))[0]
    return np.r_[rows, rank_instances(g, *plan.rank.batch(s))[0]] if with_rank else rows


def step_spectra(plan, s: int, with_rank: bool) -> np.ndarray:
    """Spectra step `s` of `plan` collates."""
    spec = plan.nll.batch(s)[2]
    return np.r_[spec, plan.rank.batch(s)[2]] if with_rank else spec


class _Measured(StepBatches):
    """`StepBatches` whose workers each write what they read (`_proc_io`) to `io_dir` when their steps are done."""

    io_dir: str = ""

    def __iter__(self):
        c0 = _proc_io()
        try:
            yield from super().__iter__()
        finally:
            if self.io_dir:
                c1 = _proc_io()
                (Path(self.io_dir) / f"{os.getpid()}.json").write_text(json.dumps({k: c1[k] - c0[k] for k in c0}))


ARMS = {"baseline": False, "read_ahead": True}  # arm -> `StepBatches`' read_ahead


def _proc_io() -> dict[str, float]:
    """This process's bytes fetched from storage (page faults and read-ahead included), major faults, CPU."""
    io = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    stat = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    t = os.times()
    return {"read_mb": int(io["read_bytes"]) / 2**20, "major_faults": int(stat[9]), "user_s": t.user, "sys_s": t.system}


def _collates(plan, store, spectra, g, with_rank: bool, zeroed: bool = False):
    shapes = plan.comb_shapes if with_rank else (plan.nll_shape,)
    cls = _ZeroedCollator if zeroed else KCollator
    return [cls(store, spectra, sh, g) for sh in shapes]


class _ZeroedCollator(KCollator):
    """Collates into a zeroed buffer: collation writes only up to its counts, so two collations of a batch compare
    byte for byte only so."""

    def __call__(self, nll, rank=None, out=None):
        return super().__call__(nll, rank, np.zeros(self.nbytes, np.uint8))


def _loader_pass(arm: str, plan, store, spectra, g, a: int, b: int, with_rank: bool, workers: int,
                 zeroed: bool = False, keep: bool = False):
    """Steps [a, b) through arm `arm`'s loader (`workers` processes, as the trainer's): steps/s, and per step what
    the workers read and spent (`_proc_io`, summed over workers) and the system's counters (`_counters`). With
    `keep`, also the batches (step, shape, buffer bytes)."""
    from torch.utils.data import DataLoader

    with tempfile.TemporaryDirectory(dir="/dev/shm") as io_dir:
        ds = _Measured(plan, _collates(plan, store, spectra, g, with_rank, zeroed), a, b, with_rank, read_ahead=ARMS[arm])
        ds.io_dir = io_dir
        c0 = _counters()
        t0 = time.monotonic()
        got, n = [], 0
        for s, k, batch in DataLoader(ds, batch_size=None, num_workers=workers, prefetch_factor=4):
            n += 1
            if keep:
                got.append((int(s), int(k), batch["buf"].numpy().tobytes()))
        dt = time.monotonic() - t0
        c1 = _counters()
        io = [json.loads(p.read_text()) for p in Path(io_dir).glob("*.json")]
    w = {k: sum(x[k] for x in io) / n for k in ("read_mb", "major_faults", "user_s", "sys_s")}
    res = {"arm": arm, "steps": n, "workers_reported": len(io), "steps_per_s": round(n / dt, 2), "ms_per_step": round(1e3 * dt / n, 1),
           "workers_read_mb_per_step": round(w["read_mb"], 2), "workers_major_faults_per_step": round(w["major_faults"], 1),
           "workers_user_ms_per_step": round(1e3 * w["user_s"], 2), "workers_sys_ms_per_step": round(1e3 * w["sys_s"], 2),
           "system_disk_mb_per_step": round((c1["disk_read_mb"] - c0["disk_read_mb"]) / n, 2)}
    return (res, got) if keep else res


def needed_mb(plan, g, store, spectra, a: int, b: int, with_rank: bool) -> float:
    """Mean bytes per step that steps [a, b) need from the store and spectra (records and peaks of their rows)."""
    nb = row_bytes(store)
    per_peak = spectra.mz.itemsize + spectra.w.itemsize + (spectra.feat[0].nbytes if spectra.feat is not None else 0)
    tot = 0
    for s in range(a, b):
        rows = np.unique(step_rows(plan, g, s, with_rank))
        specs = np.unique(step_spectra(plan, s, with_rank))
        tot += nb[rows].sum() + (spectra.off[specs + 1] - spectra.off[specs]).sum() * per_peak
    return round(float(tot / (b - a) / 2**20), 2)


def verify(groups: Path, n: int = 24, workers: int = 3) -> dict:
    """The loader (read-ahead on, its default) yields the baseline's steps in the same order, byte for byte (zeroed buffers), for `n`
    steps of each kind (`_sample_steps`), over `workers` workers."""
    _, g, store, spectra, _, plan, _ = _ktrain_inputs(groups, reader=False)
    out = {}
    for name, (a, _, with_rank) in _sample_steps(plan, n).items():
        b = a + n
        _, base = _loader_pass("baseline", plan, store, spectra, g, a, b, with_rank, workers, zeroed=True, keep=True)
        _, ra = _loader_pass("read_ahead", plan, store, spectra, g, a, b, with_rank, workers, zeroed=True, keep=True)
        assert [x[:2] for x in base] == [x[:2] for x in ra] == [(s, x[1]) for s, x in zip(range(a, b), base, strict=True)]
        assert all(x[2] == y[2] for x, y in zip(base, ra, strict=True)), f"{name}: a batch differs"
        out[name] = {"steps": [a, b], "identical": len(base)}
    return out


def bench(groups: Path, n: int = 150, workers: int = 4, repeats: int = 2, load_cpu: int = 0,
          leave_gb: float = 20.0) -> dict:
    """Loader throughput and bytes read per step, baseline and read-ahead (`ARMS`), on the same `n` steps of each
    kind (`_sample_steps`), on kgroups at `groups`, store and spectra memory-mapped as in a run. Per arm and kind:
    `repeats` cold passes (store and spectra evicted from the page cache before each, which this refuses while
    another process maps them; arms alternate), two warm passes (the second all cached: collation alone), a read's
    loader work (`_read_pass`) then a pass ("after_read"), and with `load_cpu` a cold pass under
    `Load(load_cpu, leave_gb)`."""
    import torch

    from casmi.e2s.ktrain import KConfig, Reader

    dirs = [groups / "packed", groups / "spectra"]
    for d in dirs:
        if mapped_by(d):
            raise RuntimeError(f"{d} is mapped by {mapped_by(d)}: evicting it would slow them")
    _, g, store, spectra, _, plan, _ = _ktrain_inputs(groups, reader=False)
    steps = _sample_steps(plan, n)
    out = {"steps": steps, "needed_mb_per_step": {k: needed_mb(plan, g, store, spectra, *v) for k, v in steps.items()},
           "runs": []}

    def run(arm, name, cond, rep, cold=True, extra=None):
        if cold:
            for d in dirs:
                drop_cached(d)
        r = {"kind": name, "cond": cond, "repeat": rep, **(extra or {}),
             **_loader_pass(arm, plan, store, spectra, g, *steps[name], workers)}
        print(json.dumps(r), flush=True)
        out["runs"].append(r)

    arms = list(ARMS)
    for rep in range(repeats):
        for arm in arms if rep % 2 == 0 else arms[::-1]:
            for name in steps:
                run(arm, name, "cold", rep)
    reader = Reader(KConfig(groups=str(groups)), g, hits=1, device=torch.device("cpu"))
    for arm in arms:
        for name in steps:
            run(arm, name, "warm", 0, cold=False)
            run(arm, name, "warm", 1, cold=False)
            run(arm, name, "after_read", 0, cold=False, extra={"read": _read_pass(reader, workers)})
    del reader
    if load_cpu:
        for arm in arms:
            for name in steps:
                with Load(load_cpu, leave_gb) as load:
                    run(arm, name, "cold_loaded", 0, extra=load.info)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("analyse", "verify", "bench"))
    ap.add_argument("--groups", type=Path, default=Path(__file__).resolve().parents[3] / "data/e2s/kgroups")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--load-cpu", type=int, default=0, help="bench: busy processes for the loaded passes")
    ap.add_argument("--leave-gb", type=float, default=20.0,
                    help="bench: memory left available under load (at least `Load`'s floor, 20 GB)")
    args = ap.parse_args()
    t0 = time.monotonic()
    if args.stage == "analyse":
        res = analyse(args.groups)
    elif args.stage == "verify":
        res = verify(args.groups, n=args.steps, workers=min(args.workers, 3))
    else:
        res = bench(args.groups, n=args.steps, workers=args.workers, repeats=args.repeats, load_cpu=args.load_cpu,
                    leave_gb=args.leave_gb)
    import resource

    res["seconds"] = round(time.monotonic() - t0, 1)
    res["max_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    print(json.dumps(res, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
