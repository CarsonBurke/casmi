from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from casmi.models.e2s.kpack import (
    Costs,
    CountCollator,
    CountShape,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
    first_unique,
    pack_instances,
)
from casmi.models.omni.train import OConfig


def payload(col, i_mol: np.ndarray, i_spec: np.ndarray) -> int:
    mols, _ = first_unique(np.asarray(i_mol, np.int64))
    specs = np.unique(np.asarray(i_spec, np.int64))
    sp = col.spectra
    npk = int((sp.off[specs + 1] - sp.off[specs]).sum())
    if isinstance(col, CountCollator):
        nu = int((col._formula_off[mols + 1] - col._formula_off[mols]).sum())
        big = sum(nu * w * src.itemsize for _, src, w in col._columns) + npk * col._mz.itemsize
    else:
        big = sum(int((off[mols + 1] - off[mols]).sum()) * w * src.itemsize for _, src, off, w in col._columns)
        big += sum(npk * w * src.itemsize for _, src, w in col._peaks)
    per = {"m_": len(mols), "s_": len(specs), "i_": len(i_mol)}
    small = sum(per[k[:2]] * int(np.prod(s[1:])) * d.itemsize for k, (d, s, _) in col.layout.items() if k[:2] in per)
    return big + small


def _collate_all(col, i_mol, i_spec, starts, ends, q) -> None:
    r0, c0, t0 = resource.getrusage(resource.RUSAGE_SELF), time.process_time(), time.perf_counter()
    for a, e in zip(starts, ends, strict=True):
        col(i_mol[a:e], i_spec[a:e])
    wall, cpu, r1 = time.perf_counter() - t0, time.process_time() - c0, resource.getrusage(resource.RUSAGE_SELF)
    q.put({"cpu_s": cpu, "wall_s": wall, "minor_faults": r1.ru_minflt - r0.ru_minflt,
           "major_faults": r1.ru_majflt - r0.ru_majflt})


def host(collators: dict, i_mol, i_spec, starts, ends, turns: int = 2) -> dict:
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    out = {}
    for turn in range(turns):
        for name, col in collators.items():
            q = ctx.Queue()
            proc = ctx.Process(target=_collate_all, args=(col, i_mol, i_spec, starts, ends, q))
            proc.start()
            r = q.get()
            proc.join()
            if turn == turns - 1:
                n = int((ends - starts).sum())
                gathered = sum(payload(col, i_mol[a:e], i_spec[a:e]) for a, e in zip(starts, ends, strict=True))
                out[name] = r | {"batches": len(ends), "instances": n, "buffer_bytes": col.nbytes,
                                 "payload_bytes_per_batch": gathered / len(ends), "instances_per_cpu_s": n / r["cpu_s"]}
    a, b = out["ragged"], out["count"]
    out["ratio"] = {k: a[k] / max(b[k], 1e-9) for k in ("buffer_bytes", "payload_bytes_per_batch", "cpu_s", "wall_s",
                                                         "minor_faults")}
    return out


def passes(shapes: dict, collators: dict, i_mol, i_spec, ends, want, workers: int, log, turns: int = 2) -> dict:
    import torch
    from torch.utils.data import DataLoader

    from casmi.nn.cuda_graph import use_expandable_segments
    from casmi.models.e2s import ktrain
    from casmi.models.omni.train import isotope_counter

    use_expandable_segments()
    iso = isotope_counter(torch.device("cuda"))
    out = {}
    for turn in range(turns):
        for name, col in collators.items():
            loader = DataLoader(ktrain.CountBatches(i_mol, i_spec, ends, col), batch_size=None, num_workers=workers,
                                pin_memory=True, prefetch_factor=4 if workers else None)
            r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
            t = time.perf_counter()
            edges, widest = ktrain.count_pass(shapes[name], loader, len(i_mol), log, name, lambda v: iso)
            dt = time.perf_counter() - t
            r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
            r = {"turn": turn, "seconds": dt, "instances_per_s": len(i_mol) / dt, "widest": widest,
                 "mismatches": int((edges != want).sum()), "edges_total": int(edges.sum()),
                 "workers_cpu_s": (r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime)}
            log(json.dumps({name: r}))
            out.setdefault("turns", []).append({name: r})
            if turn == turns - 1:
                out[name] = r
    out["speedup"] = out["ragged"]["seconds"] / out["count"]["seconds"]
    out["mismatches_any_turn"] = sum(r[k]["mismatches"] for r in out["turns"] for k in r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stages", default="host,pass")
    ap.add_argument("--instances", type=int, default=400_000)
    ap.add_argument("--host-batches", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dir", type=Path, help="holds packed/ and spectra/ (default: kgroups)")
    ap.add_argument("--edges", type=Path, help="counted keys (default: rung 2's kgroups.npz)")
    args = ap.parse_args()
    cfg = OConfig()
    d = args.dir or Path(cfg.groups)
    store, spectra = PackedStore(d / "packed"), PackedSpectra.load(d / "spectra")
    ref_path = args.edges or Path(cfg.edges_dir) / "kgroups.npz"
    ref = np.load(ref_path)
    start = np.random.default_rng(0).integers(0, len(ref["keys"]) - args.instances)
    keys, want = ref["keys"][start:start + args.instances], ref["edges"][start:start + args.instances]
    i_mol, i_spec = keys >> 32, keys & 0xFFFFFFFF
    costs = Costs.of(store, spectra, i_mol, i_spec)
    ragged = RaggedShape.fit(costs, cfg.count_pairs, 1.0, cfg.row_len, cfg.chunk_len)
    hits = int(ref["hits"])
    ends = pack_instances(costs, ragged)
    starts = np.r_[0, ends[:-1]]
    shapes = {"ragged": ragged, "count": CountShape(ragged)}
    collators = {"ragged": RaggedCollator(store, spectra, ragged), "count": CountCollator(store, spectra, shapes["count"])}
    res = {"reference": str(ref_path), "hits": hits, "instances": len(keys), "first_key_index": int(start), "batches": len(ends),
           "count_pairs": cfg.count_pairs, "workers": args.workers}
    log = lambda m: print(m, flush=True)  # noqa: E731
    stages = args.stages.split(",")
    if "host" in stages:
        pick = np.linspace(0, len(ends) - 2, args.host_batches).round().astype(np.int64)
        res["host"] = host(collators, i_mol, i_spec, starts[pick], ends[pick])
        log(json.dumps(res["host"], default=float))
    if "pass" in stages:
        res["pass"] = passes(shapes, collators, i_mol, i_spec, ends, want, args.workers, log)
        res["pass"]["widest_within_hits"] = all(res["pass"][k]["widest"] <= hits for k in collators)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
