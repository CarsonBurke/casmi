from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from casmi.models.e2s.kpack import PackedStore, ranges
from casmi.models.e2s.ktrain import KCollator, StepBatches, nll_instances, rank_instances


def access_order(n: int, *seqs: np.ndarray) -> np.ndarray:
    cat = np.concatenate([np.asarray(s, np.int64) for s in seqs] + [np.arange(n, dtype=np.int64)])
    _, first = np.unique(cat, return_index=True)
    return cat[np.sort(first)]


def inverse(order: np.ndarray) -> np.ndarray:
    pos = np.empty_like(order)
    pos[order] = np.arange(len(order), dtype=order.dtype)
    return pos


def row_bytes(store: PackedStore) -> np.ndarray:
    return store.row_bytes()


def run_stats(order: np.ndarray, step: np.ndarray, rows: np.ndarray, nbytes: np.ndarray) -> dict:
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
    m = np.flatnonzero(g.trains)
    cells = []
    for members, terms in ((reader.s2_m, reader.s2_terms), (reader.memo_m, reader.memo_terms)):
        t = terms.unique("cell", keep="first").sort("cell")
        cells.append((g.group[members[t["m"].to_numpy()]], t["row"].to_numpy()))
    grp = np.r_[g.group[m], *(c[0] for c in cells)]
    sub = np.r_[np.zeros(len(m), np.int64), np.ones(sum(len(c[0]) for c in cells), np.int64)]
    rows = np.r_[g.row[m], *(c[1] for c in cells)]
    hot = rows[np.lexsort((np.arange(len(rows)), sub, grp))]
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
    import torch

    from casmi.models.e2s.ktrain import CostTables, Groups, KConfig, PackedSpectra, Reader, build_plan, held_groups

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
    boundary, steps = len(plan.comb_bucket), len(plan.nll.ends)
    mid = (boundary + steps) // 2 - n // 2
    return {"comb": (boundary // 2 - n // 2, boundary // 2 - n // 2 + n, True), "nll": (mid, mid + n, False)}


def _counters() -> dict[str, float]:
    t = os.times()
    vm = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    cpu = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    tick = os.sysconf("SC_CLK_TCK")
    user, nice, system, idle, iowait, irq, softirq = (int(x) / tick for x in cpu[:7])
    return {"workers_user_s": t.children_user, "workers_sys_s": t.children_system,
            "disk_read_mb": int(vm["pgpgin"]) / 1024, "major_faults": int(vm["pgmajfault"]),
            "all_user_s": user + nice, "all_sys_s": system + irq + softirq, "all_iowait_s": iowait}


def _meminfo() -> tuple[int, int]:
    avail = int(next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable")).split()[1])
    swpin = int(next(x for x in Path("/proc/vmstat").read_text().splitlines() if x.startswith("pswpin ")).split()[1])
    return avail * 1024, swpin


class Load:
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
    for p in Path(path).rglob("*"):
        if p.is_file() and not p.is_symlink():
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)


def mapped_by(path: Path) -> list[int]:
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
    from torch.utils.data import DataLoader

    from casmi.models.e2s.kpack import RaggedCollator
    from casmi.models.e2s.ktrain import ReadBatches

    t0, c0, n = time.monotonic(), _counters(), 0
    for rs in reader.sets.values():
        collates = [RaggedCollator(rs.store, rs.spectra, sh) for sh in reader.shapes]
        loader = DataLoader(ReadBatches(rs, collates, np.r_[0, rs.ends[:-1]], rs.ends, rs.buckets), batch_size=None,
                            num_workers=workers, prefetch_factor=4)
        n += sum(1 for _ in loader)
    c1 = _counters()
    return {"batches": n, "seconds": round(time.monotonic() - t0, 1), "disk_read_mb": round(c1["disk_read_mb"] - c0["disk_read_mb"])}


def step_rows(plan, g, s: int, with_rank: bool) -> np.ndarray:
    rows = nll_instances(*plan.nll.batch(s))[0]
    return np.r_[rows, rank_instances(g, *plan.rank.batch(s))[0]] if with_rank else rows


def step_spectra(plan, s: int, with_rank: bool) -> np.ndarray:
    spec = plan.nll.batch(s)[2]
    return np.r_[spec, plan.rank.batch(s)[2]] if with_rank else spec


class _Measured(StepBatches):
    io_dir: str = ""

    def __iter__(self):
        c0 = _proc_io()
        try:
            yield from super().__iter__()
        finally:
            if self.io_dir:
                c1 = _proc_io()
                (Path(self.io_dir) / f"{os.getpid()}.json").write_text(json.dumps({k: c1[k] - c0[k] for k in c0}))


ARMS = {"baseline": False, "read_ahead": True}


def _proc_io() -> dict[str, float]:
    io = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    stat = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    t = os.times()
    return {"read_mb": int(io["read_bytes"]) / 2**20, "major_faults": int(stat[9]), "user_s": t.user, "sys_s": t.system}


def _collates(plan, store, spectra, g, with_rank: bool, zeroed: bool = False):
    shapes = plan.comb_shapes if with_rank else (plan.nll_shape,)
    cls = _ZeroedCollator if zeroed else KCollator
    return [cls(store, spectra, sh, g) for sh in shapes]


class _ZeroedCollator(KCollator):
    def __call__(self, nll, rank=None, out=None):
        return super().__call__(nll, rank, np.zeros(self.nbytes, np.uint8))


def _loader_pass(arm: str, plan, store, spectra, g, a: int, b: int, with_rank: bool, workers: int,
                 zeroed: bool = False, keep: bool = False):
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
    nb = row_bytes(store)
    per_peak = spectra.mz.itemsize + spectra.w.itemsize + (spectra.feat[0].nbytes if spectra.feat is not None else 0)
    tot = 0
    for s in range(a, b):
        rows = np.unique(step_rows(plan, g, s, with_rank))
        specs = np.unique(step_spectra(plan, s, with_rank))
        tot += nb[rows].sum() + (spectra.off[specs + 1] - spectra.off[specs]).sum() * per_peak
    return round(float(tot / (b - a) / 2**20), 2)


def verify(groups: Path, n: int = 24, workers: int = 3) -> dict:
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
    import torch

    from casmi.models.e2s.ktrain import KConfig, Reader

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
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("analyse", "verify", "bench"))
    ap.add_argument("--groups", type=Path, default=Path(__file__).resolve().parents[4] / "data/e2s/kgroups")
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
