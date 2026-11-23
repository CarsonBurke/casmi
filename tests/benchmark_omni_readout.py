"""R's step cost against the emission's on one real unit batch; run through mlq only (GPU). Disposable random weights
(fwd-v2's configuration, not its checkpoint): no quality evidence.

The batch is real: the first units of the formula-group unit stream (`casmi.omni.data.unit_epoch`, the trainer's
UnitConfig defaults: K = 6, C = 64, 4 spectra a member) up to --pairs (instance x fragment) pairs, the rank stream's
budget, collated by `OmniCollator` with Q's slots and raw peak counts, its edge capacity counted over the isotope
rows (`count_edges`). It reads the units' rows of the kgroups pack only (a few MB). Reported, bf16 autocast, median ms
over --reps after warm-up, compiled (and the isolated parts also replayed from one CUDA graph):
  full_r_on / full_r_off   `OmniLoss` forward + backward (nll + ce + qce), R on against R off (Q's q_p head and the
                           emission's table export go with R)
  emission / emission_no_table   the kinetics emission alone, forward + backward into its row terms, Q's outputs and
                           its parameters, with and without the edge-table export
  readout                  R alone, forward + backward into q_p, the gate, log_share and its parameters
and the batch's counts (edges, instance peaks, distinct peaks, cells, table rows).

  python tests/benchmark_omni_readout.py --out data/tmp/omni_readout_20261115/bench.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from casmi.cuda_graph import compile_static  # noqa: E402
from casmi.e2s.gpumatch import count_edges, expand  # noqa: E402
from casmi.e2s.kpack import INST_COSTS, Costs, PackedSpectra, PackedStore, RaggedShape  # noqa: E402
from casmi.e2s.ktrain import FWD_V2, GROUPS, CostTables, Groups, held_groups  # noqa: E402
from casmi.forward.model import INDEX_FIELDS  # noqa: E402
from casmi.forward.score import load_model  # noqa: E402
from casmi.omni import data as odata  # noqa: E402
from casmi.omni.contracts import SPECTRUM_INDEX, OmniShape, structure_index, units  # noqa: E402
from casmi.omni.model import OmniLoss, OmniModel  # noqa: E402
from casmi.omni.train import LADDER, OConfig, kinetics_adducts  # noqa: E402


def unit_batch(pairs: int, seed_units: int):
    g = Groups.load(held_groups(), GROUPS)
    key, _ = odata.list_keys(GROUPS, g)
    lists = odata.Lists.of_groups(g, key)
    store, ps = PackedStore(GROUPS / "packed"), PackedSpectra.load(GROUPS / "spectra")
    ct = CostTables(store, ps, None)
    ucfg = odata.UnitConfig(rank_pairs=pairs)
    us, _ = odata.unit_epoch(g, lists, ct, ucfg, 0)
    us = us.slice(seed_units, len(us))
    # Units in stream order until the pair budget.
    total, e = 0, 0
    while e < len(us):
        i_mol, _, *_ = odata.unit_instances(us.slice(e, e + 1), lists)
        cost = int(ct.frags[i_mol].sum())
        if total + cost > pairs:
            break
        total, e = total + cost, e + 1
    us = us.slice(0, e)
    nll = (np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(0, np.int64))
    r_mol, r_spec, *_ = odata.unit_instances(us, lists)
    costs = Costs.of(store, ps, r_mol, r_spec)
    rs = RaggedShape.fit(costs, int(costs.inst[:, INST_COSTS.index("pairs")].sum()), 1.0)  # the trainer's row_len
    slack = 8  # token rows beyond the fit's one: first-fit placement of large molecules
    rs = dataclasses.replace(rs, rows=rs.rows + slack, atoms=(rs.rows + slack) * rs.row_len, chunks=rs.chunks + slack)
    raw = odata.store_peak_counts(ps)
    up = lambda x: -(-int(max(x, 1)) // 64) * 64  # noqa: E731
    base = dataclasses.asdict(rs) | {"units": len(us), "members": ucfg.members, "cands": ucfg.cands,
                                      "queries": up(len(us.member)), "raw_peaks": True}
    return store, ps, g, lists, us, nll, raw, base, total


def collate(store, ps, g, lists, us, nll, raw, shape):
    v = shape.views(odata.OmniCollator(store, ps, shape, g, lists, raw_peaks=raw)(nll, us)["buf"])
    pad = v["s_peaks"] == 0  # `write_slots` leaves padding slots' condition ids unwritten (reported)
    for k in ("s_adduct", "s_lib", "s_domain", "s_charge"):
        v[k][pad] = 0
    return v


def timed(fn, reps: int) -> float:
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


def bench(step, reps: int, graph: bool) -> dict:
    t = time.time()
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    out = {"warmup_s": round(time.time() - t, 1), "ms": timed(step, reps)}
    if graph:
        try:
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    step()
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(g):
                step()
            out["graph_ms"] = timed(g.replay, reps)
        except Exception as e:  # noqa: BLE001  (recorded: the compiled number stands)
            out["graph_ms"] = repr(e)[:300]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pairs", type=int, default=600_000)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    store, ps, g, lists, us, nll, raw, base, pairs = unit_batch(args.pairs, 0)
    model_cfg = load_model(FWD_V2, torch.device("cpu"))[1].model
    oc = OConfig(**LADDER["omni"])  # the whole model
    adducts = kinetics_adducts(oc, model_cfg)
    cfg_on = oc.omni(model_cfg, adducts)
    cfg_off = dataclasses.replace(cfg_on, readout=False)
    torch.manual_seed(0)
    nets = {"on": OmniModel(cfg_on).to(dev), "off": OmniModel(cfg_off).to(dev)}
    for net in nets.values():  # off the zero initialisations, so every branch computes
        with torch.no_grad():
            for p in net.parameters():
                p.add_(0.02 * torch.randn_like(p))
    big = OmniShape(**base | {"edges": 64})
    v = {k: t.to(dev) for k, t in collate(store, ps, g, lists, us, nll, raw, big).items()}
    n, widest, _ = count_edges(v, big, rows=nets["on"].emission.observe.rows)
    hits = int(widest)
    shape = OmniShape(**base | {"edges": -(-int(n.sum()) // 64) * 64 + 64})
    v = {k: t.to(dev) for k, t in collate(store, ps, g, lists, us, nll, raw, shape).items()}
    info = {"units": len(us), "members": int(us.k.sum()), "pairs": pairs, "edges": int(n.sum()), "hits": hits,
            "instance_peaks_cap": shape.peaks, "instances": int(v["n"][1]), "upeaks_cap": shape.upeaks,
            "uspectra_cap": shape.uspectra, "cells": shape.cells, "load_s": round(time.time() - t0, 1),
            "config": {k: getattr(cfg_on, k) for k in ("d_row", "d_q", "readout_dim", "readout_heads", "query_dim")}}
    print(json.dumps(info), flush=True)
    res = {"info": info}
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731

    # Whole step, R on against R off.
    for name, net in nets.items():
        fwd = compile_static(OmniLoss(net, shape, hits), "default")

        def step(fwd=fwd):
            with amp():
                o = fwd(v)
            (o["nll"] + o["ce"] + o["qce"]).backward()

        torch.cuda.reset_peak_memory_stats()
        res[f"full_r_{name}"] = bench(step, args.reps, graph=False) | {
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        with torch.no_grad(), amp():
            o = fwd(v)
        res[f"full_r_{name}"]["overflow"] = [int(o["edge_overflow"]), int(o["hit_overflow"])]
        print(name, json.dumps(res[f"full_r_{name}"]), flush=True)

    # The parts alone, on the R-on network's own inputs (detached leaves).
    net = nets["on"]
    b, x = expand(v, shape)
    batch = {k: t.long() if k in INDEX_FIELDS else t for k, t in (b | x).items()}
    s_index = structure_index(x)
    with torch.no_grad(), amp():
        s = net.structure(batch, v, shape, s_index)
        q = net.query(v, shape, {k: x[k] for k in SPECTRUM_INDEX})
    leaf = lambda t, grad=True: t.detach().clone().requires_grad_(grad)  # noqa: E731
    s = s._replace(row_terms=leaf(s.row_terms), row_state=leaf(s.row_state, False))
    q = q._replace(**{f: leaf(getattr(q, f)) for f in ("du1", "du2", "dr", "floor_shift", "gate", "state")})
    em = net.emission
    for name, table in (("emission", True), ("emission_no_table", False)):
        em.with_table = table
        torch._dynamo.reset()
        emit = torch.compile(lambda: em(s, q, batch, v, shape, s_index, shape.edges, hits), dynamic=False)

        def e_step(emit=emit):
            with amp():
                e = emit()
            loss = e.spec_ll.sum()
            if e.table is not None:
                loss = loss + e.table.log_share.sum()
            loss.backward()

        res[name] = bench(e_step, args.reps, graph=True)
        print(name, json.dumps(res[name]), flush=True)
    em.with_table = True
    with torch.no_grad(), amp():
        e = em(s, q, batch, v, shape, s_index, shape.edges, hits)
    e = e._replace(table=e.table._replace(log_share=leaf(e.table.log_share)))
    u = units(v, shape)
    r = net.readout
    with torch.no_grad():
        r.out.weight.normal_(0, 0.02)
    read = torch.compile(lambda: r(s, q, e, batch, v, shape, u), dynamic=False, fullgraph=True)

    def r_step():
        with amp():
            out = read()
        out.sum().backward()

    res["readout"] = bench(r_step, args.reps, graph=True)
    with torch.no_grad(), amp():
        out = read()
    res["readout"]["finite"] = bool(torch.isfinite(out).all())
    res["readout"]["nonzero_cells"] = int((out != 0).sum())
    res["readout"]["live_cells"] = int(u.live.sum())
    print("readout", json.dumps(res["readout"]), flush=True)
    for k in ("ms", "graph_ms"):
        if isinstance(res["readout"].get(k), float) and isinstance(res["emission"].get(k), float):
            res[f"readout_over_emission_{k}"] = res["readout"][k] / res["emission"][k]
    res["full_r_increment_ms"] = res["full_r_on"]["ms"] - res["full_r_off"]["ms"]
    res["full_r_increment_share"] = res["full_r_increment_ms"] / res["full_r_on"]["ms"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}), flush=True)


if __name__ == "__main__":
    main()
