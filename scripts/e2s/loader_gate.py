"""Step-1 speed gate of `docs/history/fragment-kinetics-trainer-2026-11-12.md`: the ragged loader
(`casmi.e2s.kpack.RaggedCollator`) with device expansion and matching (`casmi.e2s.gpumatch.RaggedModel`) against
the old path, on fragcost's rows.

    python scripts/e2s/loader_gate.py --out data/tmp/e2s_20261109/fragcost

Steps:
  - pack: the vectorised `pack_store` of fragcost's store (µs/row; equal to the earlier per-row pack, array for
    array) and `PackedSpectra.build`.
  - Two instance sets (fwd-v2, runs/forward/v2/best.pt):
      fragcost  every row against every spectrum of its own query (`casmi.forward.score.score_items`' units);
      group     per query, its first `cands` rows against its own spectra and the next `donors` queries': the
                cost shape of a formula group (every candidate meets every spectrum of the group).
  - Per set:
      count     edges per instance and the widest match window, on the GPU (`count_edges`, one pass);
      shape     `RaggedShape.fit` with edges as a measured dimension, `hits` the widest window; once as one
                shape ("single") and once as capacity buckets routed by the row's spectrum count ("buckets":
                1-4, 5-16, 17+), each bucket its own compiled, captured step, the graphs sharing one pool;
      loader    one process: wall and CPU µs/row, bytes shipped per row (the static buffer) and used; then
                DataLoader at each worker count, wall µs/row;
      GPU       the compiled, CUDA-graphed step (expansion, matching and fwd-v2 inside), warm, timed by events;
                loader wait, wall, µs/row, fill of every capacity; overflow must be zero (asserted).
  - Equality (fragcost): spec_ll of the old Collator path vs the ragged path, fp32 and bf16; then fp16 and bf16
    vs fp32 on the ragged path.
The machine's load average and the process's CPU time are recorded beside every wall time. Writes
`loader_gate.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader_cost import rows_of  # noqa: E402

from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static  # noqa: E402
from casmi.e2s.gpumatch import RaggedModel, count_edges  # noqa: E402
from casmi.e2s.kpack import (  # noqa: E402
    COSTS,
    INST_COSTS,
    Costs,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
    pack_instances,
    pack_store,
)
from casmi.forward.data import MoleculeSource, item_costs, pack_greedy  # noqa: E402
from casmi.forward.score import load_model  # noqa: E402
from casmi.forward.train import collate_fitting, fit_batch_shape, make_collator  # noqa: E402
from casmi.molstore import MolStore  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402


def load() -> list[float]:
    return [round(x, 1) for x in os.getloadavg()]


class Batches(IterableDataset):
    """Ragged batches (instance ranges), collated by `collate`, round-robin over workers."""

    def __init__(self, i_mol, i_spec, ends, collate):
        self.i_mol, self.i_spec, self.ends, self.collate = i_mol, i_spec, ends, collate

    def __iter__(self):
        info = get_worker_info()
        for b, (a, e) in enumerate(zip(np.r_[0, self.ends[:-1]], self.ends, strict=True)):
            if info is None or b % info.num_workers == info.id:
                yield self.collate(self.i_mol[a:e], self.i_spec[a:e])


def count(store, ps, i_mol, i_spec, cfg, hits: int = 16) -> tuple[np.ndarray, int, dict]:
    """Every instance's edges and the widest window, on the GPU in one eager pass over probe batches."""
    probe = RaggedShape.fit(Costs.of(store, ps, i_mol, i_spec), cfg.pair_budget, cfg.shape_quantile, cfg.row_len, cfg.chunk_len)
    costs = Costs.of(store, ps, i_mol, i_spec)
    ends = pack_instances(costs, probe)
    collate = RaggedCollator(store, ps, probe)
    edges, widest = np.zeros(len(i_mol), np.int64), 0
    t, c = time.perf_counter(), time.process_time()
    with torch.no_grad():
        for a, e in zip(np.r_[0, ends[:-1]], ends, strict=True):
            buf = collate(i_mol[a:e], i_spec[a:e])["buf"].cuda()
            n, w, trimmed = count_edges(probe.views(buf), probe)
            assert int(trimmed) == 0
            edges[a:e] = n[: e - a].cpu().numpy()
            widest = max(widest, int(w))
    assert widest <= hits, f"a window of {widest} rows: count with more than {hits} hits"
    peaks = costs.inst[:, INST_COSTS.index("peaks")]
    return edges, widest, {"batches": len(ends), "wall_s": time.perf_counter() - t, "cpu_s": time.process_time() - c,
                           "widest_window": widest, "edges_per_instance": quantiles(edges),
                           "edges_per_peak": float(edges.sum() / max(peaks.sum(), 1))}


def quantiles(x) -> dict:
    x = np.asarray(x)
    return {"mean": float(x.mean()), **{f"p{q}": float(np.percentile(x, q)) for q in (50, 90, 99)}, "max": float(x.max())}


def loader_numbers(i_mol, i_spec, ends, collate, shape, rows: int, workers: list[int]) -> dict:
    out_buf = np.empty(collate.nbytes, np.uint8)
    used = 0
    t, c = time.perf_counter(), time.process_time()
    for a, e in zip(np.r_[0, ends[:-1]], ends, strict=True):
        collate(i_mol[a:e], i_spec[a:e], out=out_buf)
    wall, cpu = time.perf_counter() - t, time.process_time() - c
    # Bytes the batches use (real entries of every field), apart from the timing.
    lay = shape.layout()[0]
    for a, e in zip(np.r_[0, ends[:-1]], ends, strict=True):
        v = shape.views(collate(i_mol[a:e], i_spec[a:e])["buf"].numpy())
        nm, ni = (int(x) for x in v["n"])
        sizes = {"m_": nm, "i_": ni, "s_": int((v["s_peaks"] > 0).sum()), "p_": int(v["s_peaks"].sum()),
                 "atom_feat": int(v["m_atoms"].sum()), "bond": int(v["m_bonds"].sum()), "formula": int(v["m_formulas"].sum()),
                 "frag_": int(v["m_frags"].sum()), "code": int((v["m_atoms"].astype(np.int64) ** 2).sum())}
        for name, (dt, shp, _) in lay.items():
            n = next((k for p, k in sizes.items() if name.startswith(p)), shp[0] if shp else 1)
            used += n * int(np.prod(shp[1:], dtype=np.int64)) * dt.itemsize
    batches = len(ends)
    res = {"load_before": load(), "one_process_wall_us_per_row": 1e6 * wall / rows, "one_process_cpu_us_per_row": 1e6 * cpu / rows,
           "buffer_bytes": collate.nbytes, "shipped_bytes_per_row": collate.nbytes * batches / rows,
           "used_bytes_per_row": used / rows, "workers": {}}
    for w in workers:
        dl = DataLoader(Batches(i_mol, i_spec, ends, collate), batch_size=None, num_workers=w, prefetch_factor=4)
        t = time.perf_counter()
        for _ in dl:
            pass
        res["workers"][w] = {"wall_us_per_row": 1e6 * (time.perf_counter() - t) / rows, "load": load()}
    return res


def gpu_numbers(model, cfg, shape, hits, i_mol, i_spec, ends, collate, totals, rows: int, workers: int, dtype,
                pool=lambda: None) -> tuple[dict, GraphedForward]:
    """The class's batches through its own compiled, captured step (graphs of several classes share `pool`:
    they never run concurrently)."""
    wrapped = RaggedModel(model, shape, hits)
    fwd = GraphedForward(wrapped, compile_static(wrapped, cfg.compile_mode), StaticBatch(shape, torch.device("cuda")), dtype,
                         pool=pool)
    res = {}
    for rep in range(2):  # the first pass compiles and captures
        dl = DataLoader(Batches(i_mol, i_spec, ends, collate), batch_size=None, num_workers=workers, pin_memory=True,
                        prefetch_factor=4)
        gpu = wait = 0.0
        n = 0
        overflow = {"edge_overflow": 0, "hit_overflow": 0}
        torch.cuda.synchronize()
        t0, c0 = time.perf_counter(), time.process_time()
        it = iter(dl)
        while True:
            w = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                break
            wait += time.perf_counter() - w
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            out = fwd(batch["buf"])
            b.record()
            b.synchronize()
            gpu += a.elapsed_time(b) / 1000
            for k in overflow:
                overflow[k] += int(out[k])
            n += 1
        wall = time.perf_counter() - t0
        res = {"pass": rep, "batches": n, "wall_s": wall, "main_cpu_s": time.process_time() - c0, "gpu_s": gpu,
               "loader_wait_s": wait, "gpu_us_per_row": 1e6 * gpu / rows, "wall_us_per_row": 1e6 * wall / rows,
               "load": load(), **overflow}
        assert res["edge_overflow"] == 0 and res["hit_overflow"] == 0, res  # every pass: a dropped edge is corruption
    full = totals[:-1] if len(totals) > 1 else totals
    res["fill"] = {k: float(np.mean(full[:, i] / max(shape.limits()[i], 1))) for i, k in enumerate(COSTS)}
    return res, fwd


def spec_ll_new(model, shape, hits, i_mol, i_spec, ends, collate, dtype):
    wrapped = RaggedModel(model, shape, hits)
    out = []
    for a, e in zip(np.r_[0, ends[:-1]], ends, strict=True):
        v = shape.views(collate(i_mol[a:e], i_spec[a:e])["buf"].cuda())
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            o = wrapped(v)
        assert int(o["edge_overflow"]) == 0 and int(o["hit_overflow"]) == 0
        out.append(o["spec_ll"][: e - a].float().cpu())
    return torch.cat(out)


def spec_ll_old(model, cfg, store, spectra, units, dtype):
    n_peaks = np.diff(spectra.peak_off)
    costs = item_costs(store, n_peaks, units, cfg.max_peaks)
    shape = fit_batch_shape(costs, cfg, cfg.pair_budget)
    ends = pack_greedy(costs, shape.limits())
    collator = make_collator(spectra, shape, cfg)
    out = []
    for a, e in zip(np.r_[0, ends[:-1]], ends, strict=True):
        for _, batch in collate_fitting(collator, [(MoleculeSource(store, m), s) for m, s in units[a:e]]):
            v = shape.views(batch["buf"].cuda())
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                out.append(model(v)["spec_ll"][: batch["n_spectra"]].float().cpu())
    return torch.cat(out)


def equality(model, cfg, store, spectra, ps, shape, hits, i_mol, i_spec, edges, ends, collate) -> dict:
    """Old path vs ragged path on every 8th batch's instances (fwd-v2 weights), fp32 and bf16; then fp16 and
    bf16 vs fp32 on the ragged path."""
    pick = np.zeros(len(i_mol), bool)
    for a, e in list(zip(np.r_[0, ends[:-1]], ends, strict=True))[:: max(1, len(ends) // 8)]:
        pick[a:e] = True
    sm, ss = i_mol[pick], i_spec[pick]
    s_ends, _ = Costs.of(store, ps, sm, ss, edges[pick]).pack(shape.limits(), shape.rows, shape.row_len)
    R = cfg.spectra_per_mol
    units, run = [], 0
    while run < len(sm):  # `score_items`' units: a molecule's spectra in chunks of R
        stop = run
        while stop < len(sm) and sm[stop] == sm[run] and stop - run < R:
            stop += 1
        units.append((int(sm[run]), ss[run:stop].tolist()))
        run = stop
    res = {}
    for dt, label in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
        a = spec_ll_old(model, cfg, store, spectra, units, dt)
        b = spec_ll_new(model, shape, hits, sm, ss, s_ends, collate, dt)
        res[f"old_vs_new_{label}"] = {"spectra": len(a), "max_abs": float((a - b).abs().max())}
    f = spec_ll_new(model, shape, hits, sm, ss, s_ends, collate, torch.float32)
    h = spec_ll_new(model, shape, hits, sm, ss, s_ends, collate, torch.float16)
    bf = spec_ll_new(model, shape, hits, sm, ss, s_ends, collate, torch.bfloat16)
    res["fp16_vs_fp32"] = {"max_abs": float((h - f).abs().max()), "finite": bool(torch.isfinite(h).all())}
    res["bf16_vs_fp32"] = {"max_abs": float((bf - f).abs().max())}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", type=Path, default=Path("data/tmp/e2s_20261109/s0/gap/val_table.parquet"))
    ap.add_argument("--queries", type=Path, default=Path("data/tmp/e2s_20261109/s0/gap/val_queries.parquet"))
    ap.add_argument("--ckpt", type=Path, default=Path("runs/forward/v2/best.pt"))
    ap.add_argument("--cands", type=int, default=48)
    ap.add_argument("--donors", type=int, default=3)
    ap.add_argument("--workers", default="1,2,4")
    ap.add_argument("--gpu-workers", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    workers = [int(w) for w in args.workers.split(",")]
    result: dict = {"load_start": load(), "cpus": os.cpu_count()}
    rows, by_q = rows_of(args.table, args.queries, 40, 256, 0)
    src = MolStore(args.out / "store")
    assert len(src) == rows.height, "not fragcost's store"
    spectra = SpectrumStore()
    model, cfg = load_model(args.ckpt, torch.device("cuda"))
    model.eval()
    qid = rows["qid"].to_list()
    ok = src.status != 2

    pdir = args.out / "packed_v2"
    t, c = time.perf_counter(), time.process_time()
    pack_store([(src, i) for i in range(len(src))], pdir)
    t_pack, c_pack = time.perf_counter() - t, time.process_time() - c
    store = PackedStore(pdir)
    if (args.out / "packed" / "packed.json").exists():  # the per-row pack of the first gate: the same arrays
        old = PackedStore(args.out / "packed")
        for name in ("status", "atom_feat", "bonds", "bond_feat", "formulas", "formula_mass", "frag_lo", "frag_hi", "frag_cuts",
                     "frag_cut_bonds", "frag_formula", "code", "atom_off", "frag_off", "formula_off", "code_off"):
            assert np.array_equal(getattr(old, name), getattr(store, name)), name
        result["pack_equals_per_row_pack"] = True
    used = np.unique(np.concatenate([np.asarray(s, np.int64) for s in by_q.values()]))
    t = time.perf_counter()
    ps = PackedSpectra.build(spectra, used, max_peaks=cfg.max_peaks, power=cfg.intensity_power)
    t_spec = time.perf_counter() - t
    result["pack"] = {"store_wall_us_per_row": 1e6 * t_pack / len(src), "store_cpu_us_per_row": 1e6 * c_pack / len(src),
                      "spectra_us_per_spectrum": 1e6 * t_spec / len(used), "load": load()}
    print(json.dumps(result), flush=True)

    queries = sorted(set(qid))
    sets = {}
    # fragcost: every row against every spectrum of its query.
    sets["fragcost"] = [(i, [int(s) for s in by_q[q]]) for i, q in enumerate(qid) if ok[i]]
    # group: per query, its first `cands` rows against its own and the next `donors` queries' spectra.
    group = []
    for k, q in enumerate(queries):
        specs = [int(s) for d in range(args.donors + 1) for s in by_q[queries[(k + d) % len(queries)]]]
        group += [(i, specs) for i, qq in enumerate(qid) if qq == q and ok[i]][: args.cands]
    sets["group"] = group
    routes = {"single": [(1, 10**9)], "buckets": [(1, 4), (5, 16), (17, 10**9)]}
    for name, items in sets.items():
        i_mol = np.fromiter((m for m, s in items for _ in s), np.int64)
        i_spec = np.fromiter((x for _, s in items for x in s), np.int64)
        row_spec = np.fromiter((len(s) for _, s in items), np.int64)
        n_spec = np.repeat(row_spec, row_spec)  # per instance, its row's spectrum count
        edges, widest, counted = count(store, ps, i_mol, i_spec, cfg)
        hits = max(widest, 1)
        res = {"rows": len(items), "instances": len(i_mol), "hits": hits, "count": counted}
        print(json.dumps({name: {"count": counted}}), flush=True)
        check = None
        for route, classes in routes.items():
            per, gpu_s, wall_s, wait_s, graphs = [], 0.0, 0.0, 0.0, []
            for lo, hi in classes:
                sel = (n_spec >= lo) & (n_spec <= hi)
                if not sel.any():
                    continue
                cm, cs = i_mol[sel], i_spec[sel]
                n_rows = int(((row_spec >= lo) & (row_spec <= hi)).sum())
                costs = Costs.of(store, ps, cm, cs, edges[sel])
                shape = RaggedShape.fit(costs, cfg.pair_budget, cfg.shape_quantile, cfg.row_len, cfg.chunk_len)
                ends, totals = costs.pack(shape.limits(), shape.rows, shape.row_len)
                assert (totals <= shape.limits()).all()
                collate = RaggedCollator(store, ps, shape)
                c = {"spectra_per_row": [lo, hi], "rows": n_rows, "instances": int(sel.sum()), "batches": len(ends),
                     "shape": vars(shape), "totals": dict(zip(COSTS, totals.sum(0).tolist(), strict=True))}
                c["loader"] = loader_numbers(cm, cs, ends, collate, shape, n_rows, workers)
                pool = (lambda g=graphs: g[0].graph_pool()) if graphs else (lambda: None)
                c["gpu"], fwd = gpu_numbers(model, cfg, shape, hits, cm, cs, ends, collate, totals, n_rows, args.gpu_workers,
                                            torch.bfloat16, pool)
                graphs.append(fwd)
                gpu_s += c["gpu"]["gpu_s"]
                wall_s += c["gpu"]["wall_s"]
                wait_s += c["gpu"]["loader_wait_s"]
                per.append(c)
                print(json.dumps({name: {route: c}}), flush=True)
                if name == "fragcost" and route == "single":  # after the graphs are freed: eager needs the memory
                    check = (shape, hits, cm, cs, edges[sel], ends, collate)
                del fwd
            n_rows = len(items)
            res[route] = {"classes": per, "gpu_us_per_row": 1e6 * gpu_s / n_rows, "wall_us_per_row": 1e6 * wall_s / n_rows,
                          "loader_wait_s": wait_s,
                          "loader_cpu_us_per_row": sum(c["loader"]["one_process_cpu_us_per_row"] * c["rows"] for c in per) / n_rows,
                          "shipped_bytes_per_row": sum(c["loader"]["shipped_bytes_per_row"] * c["rows"] for c in per) / n_rows,
                          "used_bytes_per_row": sum(c["loader"]["used_bytes_per_row"] * c["rows"] for c in per) / n_rows}
            del graphs
            torch.cuda.empty_cache()
            if check is not None:
                res |= equality(model, cfg, store, spectra, ps, *check)
                print(json.dumps({name: {k: res[k] for k in res if k.startswith("eq") or "fp" in k or "bf" in k}}), flush=True)
                check = None
        result[name] = res
        print(json.dumps({name: {k: v for k, v in res.items() if k not in routes}}), flush=True)
    result["load_end"] = load()
    (args.out / "loader_gate.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
