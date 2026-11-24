"""The inverse scorer's molecule records read per window into a table (`casmi.inverse.score.MoleculeTable`) against
its parts faulting them in from the memory-mapped caches (`JointBlocks.table = False`), in one process.

    sizes:  python scripts/bench/inverse_table_ab.py sizes --candidates ROWS... --out OUT.json
            each pool's windows (WINDOW_BLOCKS x BLOCK_CANDS candidates in cache order) and their table bytes, from
            the caches' offsets alone; with --fill-first Q, the table of ROWS[0]'s first Q queries filled cold (its
            records evicted from the page cache first) and then warm, timed.
    ab:     python scripts/bench/inverse_table_ab.py ab --ckpt CKPT --candidates ROWS --queries QUERIES
                --spectra STORE --first Q [--arms A:maps:16 B:table:16] --order A B B A [--temps cold warm] --out DIR
            `score_joint` on the first Q queries, each leg cold (the slice's records evicted first) and then warm,
            in the given arm order (A: the caches, B: the table), so a drift in the host's load cancels in each arm's
            mean. Each leg runs under torch.profiler (CUDA activity only) for its kernel seconds and the GPU's busy share
            (the union of its kernel and copy intervals over the leg's wall, and over its loop). Every leg's scores are written (DIR/<leg>.parquet) and compared bitwise with the first leg's.

"Cold" evicts only the slice's own record pages (`posix_fadvise(DONTNEED)` on their byte spans: the slice's
fingerprint and graph records and their offsets entries); pages another process maps stay, so each leg reports the
share of a sample of the slice's records resident before it.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import mmap
import os
import resource
import time
from pathlib import Path

import numpy as np
import polars as pl

LIBC = ctypes.CDLL("libc.so.6", use_errno=True)


def cache_rows(cache, smiles: pl.Series) -> np.ndarray:
    """Each entry's row in `cache` (an index lookup: nothing is computed or appended); -1 where it lacks one."""
    found = cache.found(smiles)
    return (smiles.to_frame("smiles").join(found, on="smiles", how="left", maintain_order="left")["row"]
            .fill_null(-1).to_numpy().astype(np.int64))


def record_columns(fps, graphs) -> list[tuple[np.memmap, np.memmap]]:
    """(entries, offsets) of every record column the scorer reads (`MoleculeTable.columns`)."""
    from casmi.inverse.score import MoleculeTable

    fp, graph = MoleculeTable.columns(fps, graphs)
    return [*fp.values(), *graph.values()]


def _spans(columns, rows_of) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(file, first byte, end byte) of every record and offsets entry of these rows (`rows_of[k]`: column k's), as
    merged page spans (`casmi.cache.page_spans`)."""
    from casmi.cache import page_spans

    out = []
    for (x, off), rows in zip(columns, rows_of, strict=True):
        a, b = np.asarray(off[rows], np.int64), np.asarray(off[rows + 1], np.int64)
        entry = x.strides[0]
        first = (x.offset + a * entry) // mmap.PAGESIZE * mmap.PAGESIZE
        out.append((x.filename, *map(np.asarray, page_spans(first, x.offset + b * entry))))
        first = (off.offset + rows * 8) // mmap.PAGESIZE * mmap.PAGESIZE
        out.append((off.filename, *map(np.asarray, page_spans(first, off.offset + (rows + 2) * 8))))
    return out


def evict(spans) -> int:
    """Drops these spans' pages from the page cache (those no process maps); returns the bytes asked."""
    total = 0
    for name, first, end in spans:
        fd = os.open(name, os.O_RDONLY)
        try:
            for a, e in zip(first.tolist(), end.tolist(), strict=True):
                os.posix_fadvise(fd, a, e - a, os.POSIX_FADV_DONTNEED)
                total += e - a
        finally:
            os.close(fd)
    return total


def resident(spans, sample: int = 4096, seed: int = 0) -> float:
    """The share of a sample of these spans' first pages in the page cache (`mincore` on a fresh map, which
    faults nothing in)."""
    rng = np.random.default_rng(seed)
    hit = n = 0
    vec = (ctypes.c_ubyte * 1)()
    for name, first, _ in spans:
        if not len(first):
            continue
        pick = first[rng.choice(len(first), min(sample, len(first)), replace=False)]
        with open(name, "rb") as f:
            m = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
            try:
                arr = np.frombuffer(m, np.uint8)
                base = arr.ctypes.data
                for a in pick.tolist():
                    if LIBC.mincore(ctypes.c_void_p(base + a), ctypes.c_size_t(mmap.PAGESIZE), vec) != 0:
                        raise OSError(ctypes.get_errno(), "mincore")
                    hit += vec[0] & 1
                    n += 1
                del arr
            finally:
                m.close()
    return hit / max(n, 1)


def slice_spans(cands: pl.DataFrame):
    """The page spans of these candidates' records in the scorer's caches."""
    from casmi.graph_records import graph_cache
    from casmi.inverse.data import FingerprintStore, fp_cache
    from casmi.molgraph import GraphStore

    fp_c, g_c = fp_cache(), graph_cache()
    smiles = cands["smiles"].unique()
    fp_rows, g_rows = np.unique(cache_rows(fp_c, smiles)), np.unique(cache_rows(g_c, smiles))
    assert (fp_rows >= 0).all() and (g_rows >= 0).all(), "the slice's molecules are all cached"
    fps, graphs = FingerprintStore.cached(fp_c), GraphStore.cached(g_c)
    columns = record_columns(fps, graphs)
    spans = _spans(columns, [fp_rows] * (len(columns) - 1) + [g_rows])
    del fps, graphs, columns  # unmapped, so that their pages can be evicted
    gc.collect()
    return spans, fp_rows, g_rows


def sizes(args) -> None:
    from casmi.graph_records import graph_cache
    from casmi.inverse import score
    from casmi.inverse.data import FingerprintStore, fp_cache
    from casmi.molgraph import GraphStore

    fp_c, g_c = fp_cache(), graph_cache()
    fps, graphs = FingerprintStore.cached(fp_c), GraphStore.cached(g_c)
    window = score.WINDOW_BLOCKS * score.BLOCK_CANDS
    out = {"window_candidates": window, "pools": {}}
    for path in args.candidates:
        cands = pl.read_parquet(path, columns=["qid", "smiles"])
        t = time.perf_counter()
        fp_row, g_row = cache_rows(fp_c, cands["smiles"]), cache_rows(g_c, cands["smiles"])
        keep = (fp_row >= 0) & (g_row >= 0)
        fp_row, g_row = fp_row[keep], g_row[keep]
        order = np.argsort(g_row, kind="stable")
        windows = []
        for a in range(0, len(order), window):
            c = order[a : a + window]
            nbytes = score.MoleculeTable.nbytes(fps, graphs, fp_row[c], g_row[c])
            mols = len(np.unique(g_row[c]))
            windows.append({"candidates": len(c), "molecules": mols, "bytes": nbytes, "bytes_per_molecule": nbytes / mols})
        out["pools"][str(path)] = {"candidates": cands.height, "uncached": int((~keep).sum()),
                                   "queries": cands["qid"].n_unique(), "lookup_seconds": time.perf_counter() - t,
                                   "windows": windows, "max_window_bytes": max(w["bytes"] for w in windows)}
        print(json.dumps(out["pools"][str(path)]), flush=True)
    del fps, graphs  # unmapped before the fill's eviction: a page this process maps is not evicted
    gc.collect()
    if args.fill_first:
        cands = pl.read_parquet(args.candidates[0], columns=["qid", "smiles"])
        qids = np.sort(cands["qid"].unique().to_numpy())[: args.fill_first]
        part = cands.filter(pl.col("qid").is_in(qids))
        spans, fp_rows, g_rows = slice_spans(part)
        fill = {"candidates": part.height, "queries": len(qids)}
        for leg in ("cold", "warm"):
            if leg == "cold":
                fill["evicted_bytes"] = evict(spans)
            fill[f"{leg}_resident_before"] = resident(spans)
            fps, graphs = FingerprintStore.cached(fp_c), GraphStore.cached(g_c)
            t, cpu = time.perf_counter(), time.process_time()
            table = score.MoleculeTable.read(fps, graphs, fp_rows, g_rows, threads=args.threads)
            fill[f"{leg}_seconds"], fill[f"{leg}_cpu_seconds"] = time.perf_counter() - t, time.process_time() - cpu
            fill["bytes"] = sum(int(a.nbytes) for s in (table.fps, table.graphs) for a in vars(s).values()
                                if a is not None)
            del table, fps, graphs
            gc.collect()
        fill["record_bytes_spanned"] = int(sum(int((e - a).sum()) for _, a, e in spans))
        out["fill"] = fill
        print(json.dumps(fill), flush=True)
    out["max_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


def ab(args) -> None:
    import torch
    from inverse_score_profile import device_times  # this directory's profile bench
    from torch.profiler import ProfilerActivity, profile

    from casmi.inverse import score
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    device = torch.device("cuda")
    model, cfg = score.load_inverse(args.ckpt, device)
    queries = read_queries(args.queries).sort("qid")
    cands = pl.read_parquet(args.candidates, columns=["qid", "ik14", "smiles", "formula"])
    spectra = SpectrumStore(args.spectra)
    qids = queries["qid"].to_list()
    workers = len(os.sched_getaffinity(0))

    phases: dict[str, float] = {}

    def timed(owner, name, key):
        fn = getattr(owner, name)

        def wrapper(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                phases[key] = phases.get(key, 0.0) + time.perf_counter() - t
        setattr(owner, name, wrapper)

    timed(score.JointBlocks, "__init__", "init")
    plan = score.JointBlocks.plan
    score.JointBlocks.plan = lambda self, window, *a, **k: (  # the first window's plan is on the critical path
        timed_plan(self, window, *a, **k) if window == 0 and window not in self.planned else plan(self, window, *a, **k))

    def timed_plan(self, window, *a, **k):
        t = time.perf_counter()
        try:
            return plan(self, window, *a, **k)
        finally:
            phases["plan"] = phases.get("plan", 0.0) + time.perf_counter() - t

    timed(score, "encode_query_spectra", "encode")
    made = []
    uploads = score.JointBlocks.uploads
    score.JointBlocks.uploads = lambda self, *a, **k: (made.append(self), uploads(self, *a, **k))[1]

    arms = {name: (table == "table", int(blocks)) for name, table, blocks in (a.split(":") for a in args.arms)}

    def call(q, arm: str):
        score.JointBlocks.table, score.WINDOW_BLOCKS = arms[arm]
        part = cands.filter(pl.col("qid").is_in(q))
        return part, score.score_joint(model, cfg, part, queries.filter(pl.col("qid").is_in(q)), spectra, device,
                                       workers)

    t = time.perf_counter()
    for arm in arms:  # compile, and each arm's first call, outside the legs
        call(qids[-args.warm:], arm)
    torch.cuda.synchronize()
    warm = time.perf_counter() - t
    made.clear()
    first = qids[: args.first]
    spans, _, _ = slice_spans(cands.filter(pl.col("qid").is_in(first)))
    args.out.mkdir(parents=True, exist_ok=True)
    legs, ref = [], None
    for k, arm in enumerate(args.order):
        for temp in args.temps:
            gc.collect()
            leg = {"leg": f"{arm}{k + 1}-{temp}", "arm": arm, "table": arms[arm][0],
                   "window_blocks": arms[arm][1], "temp": temp}
            if temp == "cold":
                leg["evicted_bytes"] = evict(spans)
            leg["resident_before"] = resident(spans)
            phases.clear()
            own0, kids0 = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:  # every leg alike: CUDA activity only
                t = time.perf_counter()
                part, out = call(first, arm)
                torch.cuda.synchronize()
                wall = time.perf_counter() - t
            gpu = device_times(prof)
            own1, kids1 = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
            (blocks,) = made
            made.clear()
            tl = blocks.timeline
            fill = tl["filled"] - tl["slot"]
            kinds = np.array([p.kind for p in blocks.parts])
            leg |= {"candidates": part.height, "wall": wall, **{k: v for k, v in phases.items()},
                    "loop": wall - sum(phases.values()), "after_init": wall - phases.get("init", 0.0),
                    "consumer_waited": blocks.waited,
                    "main_cpu": own1.ru_utime + own1.ru_stime - own0.ru_utime - own0.ru_stime,
                    "children_cpu": kids1.ru_utime + kids1.ru_stime - kids0.ru_utime - kids0.ru_stime,
                    "fill_cpu": float(tl["fill_cpu"].sum()), "fill_wall": float(fill.sum()),
                    "fill_wall_tower": float(fill[kinds == score.TOWER].sum()),
                    "fill_wall_pairs": float(fill[kinds == score.PAIRS].sum()),
                    "parts": len(blocks.parts), "tables": blocks.tables,
                    "kernel_seconds": gpu["kernel_seconds"], "gpu_busy_seconds": gpu["busy_seconds"],
                    "busy_share": gpu["busy_seconds"] / wall}
            leg["busy_share_loop"] = gpu["busy_seconds"] / max(leg["loop"], 1e-9)
            out.write_parquet(args.out / f"{leg['leg']}.parquet")
            if ref is None:
                ref = out
            leg["bitwise_equal_to_first"] = all(out[c].equals(ref[c]) for c in ref.columns)
            del blocks, tl
            legs.append(leg)
            print(json.dumps(leg), flush=True)
    rec = {"workers": workers, "cpus": len(os.sched_getaffinity(0)), "warm_seconds": warm, "legs": legs,
           "max_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
           "peak_vram_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    (args.out / "ab.json").write_text(json.dumps(rec, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("sizes")
    s.add_argument("--candidates", type=Path, nargs="+", required=True)
    s.add_argument("--fill-first", type=int, default=0)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("ab")
    a.add_argument("--ckpt", type=Path, required=True)
    a.add_argument("--candidates", type=Path, required=True)
    a.add_argument("--queries", type=Path, required=True)
    a.add_argument("--spectra", type=Path, required=True)
    a.add_argument("--first", type=int, default=100)
    a.add_argument("--warm", type=int, default=4)
    a.add_argument("--arms", nargs="+", default=["A:maps:16", "B:table:16"],
                   help="NAME:maps|table:WINDOW_BLOCKS of each arm")
    a.add_argument("--order", nargs="+", default=["A", "B", "B", "A"])
    a.add_argument("--temps", nargs="+", default=["cold", "warm"], choices=["cold", "warm"])
    a.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sizes(args) if args.mode == "sizes" else ab(args)


if __name__ == "__main__":
    main()
