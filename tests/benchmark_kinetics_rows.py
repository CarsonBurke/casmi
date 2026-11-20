"""The kinetics emission's row path (`casmi.forward.kinetics.Emission.row_logits`: logits, energy normaliser, energy
mixture, isotope shares, detection, the sorted sub-row permutation) on a real training batch; run through mlq only
(GPU). Disposable random row terms: no quality evidence.

  capture  one step's batch of a ladder's plan (its first combined step, as the trainer collates it) into a file:
           the static buffer and its `OmniShape`
  time     per path (the dense reference, the fused kernels), fwd + bwd compiled (fullgraph, static shapes) and captured in a CUDA graph: median ms over
           --reps replays, peak memory, and the logits and their gradients' max |difference| against the first path

  tune     per kernel of the fused path (`casmi.kernels.kinetic_rows.TILES`), rows per program x warps: median ms
           over --reps launches, registers and spills (the fused path's inputs on the batch, eager)

  python tests/benchmark_kinetics_rows.py capture --ladder omni-full --rank-pairs 3000000 --out BATCH.pt
  python tests/benchmark_kinetics_rows.py time --batch BATCH.pt --out RESULT.json
  python tests/benchmark_kinetics_rows.py tune --batch BATCH.pt --out RESULT.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

from casmi.cuda_graph import use_expandable_segments
from casmi.e2s.gpumatch import expand
from casmi.forward.kinetics import ROW_TERMS
from casmi.forward.model import INDEX_FIELDS
from casmi.omni.contracts import OmniShape


def capture(args) -> None:
    from casmi.omni import data as odata
    from casmi.omni.train import Run, inputs, parse

    _, cfg, _ = parse(["bench", "--ladder", args.ladder, "--rank-pairs", str(args.rank_pairs)])
    dev = torch.device("cuda")
    inp = inputs(cfg)
    run = Run(cfg, inp, dev)
    phase, a, _, with_rank = run.phases()[0]
    shapes = inp.plan.comb_shapes if with_rank else (inp.plan.nll_shape,)
    _, b, batch = next(iter(odata.OmniStepBatches(inp.plan, run.collates(shapes), a, a + 1, with_rank)))
    torch.save({"buf": batch["buf"].cpu(), "shape": dataclasses.asdict(shapes[b]), "adducts": run.net.cfg.adducts,
                "ladder": args.ladder, "phase": phase}, args.out)
    print(json.dumps({"out": args.out, "shape": dataclasses.asdict(shapes[b])}), flush=True)


def load(path: str, dev: torch.device):
    from casmi.cuda_graph import StaticBatch
    from casmi.omni.emission import Emission

    rec = torch.load(path, weights_only=False)
    shape = OmniShape(**rec["shape"])
    sb = StaticBatch(shape, dev)
    sb.load(rec["buf"].to(dev))
    torch.cuda.synchronize()
    v = sb.views
    b, x = expand(v, shape)
    batch = {k: t.long() if k in INDEX_FIELDS else t for k, t in (b | x).items()}
    em = Emission(tuple(rec["adducts"]), lattice=False, table=False).to(dev)
    torch.manual_seed(0)
    for p in em.parameters():
        p.data.add_(0.05 * torch.randn_like(p))
    with torch.no_grad():
        spec = em.spectrum_terms(batch, v, None)
    return shape, v, batch, em, spec


def time_paths(args) -> None:
    dev = torch.device("cuda")
    shape, v, batch, em, spec = load(args.batch, dev)
    g = torch.Generator(device=dev).manual_seed(1)
    terms = (0.3 * torch.randn(shape.formulas, ROW_TERMS, device=dev, generator=g)).requires_grad_()
    spec = type(spec)(*(t.detach().clone().requires_grad_() for t in spec))
    paths = {"reference": False, "fused": True}  # `Emission.fused`: the dense path, the fused kernels
    R3 = 3 * batch["row_spec"].shape[0]
    up = torch.randn(R3, 42, device=dev, generator=g)
    leaves = [terms, *spec]
    out, first = {}, None
    for name, fused in paths.items():
        em.observe.fused = fused

        def fwd():
            logits = em.observe.row_logits(terms, spec, batch)[1]
            return (logits * up).sum(), logits

        compiled = torch.compile(fwd, fullgraph=True, dynamic=False)

        def step(compiled=compiled):
            for x in leaves:
                x.grad = None
            loss, logits = compiled()
            loss.backward()
            return logits

        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        for x in leaves:
            x.grad = None
        with torch.cuda.graph(graph):
            loss, logits = compiled()
            loss.backward()
        res = (logits, *(x.grad for x in leaves))
        ms = []
        for _ in range(args.reps):
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            graph.replay()
            t1.record()
            torch.cuda.synchronize()
            ms.append(t0.elapsed_time(t1))
        rec = {"ms_median": float(np.median(ms)), "ms_min": float(np.min(ms)),
               "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
        got = [None if r is None else r.detach().clone() for r in res]
        torch.cuda.synchronize()  # the copies read the graph's pool, which the empty_cache below may unmap
        if first is None:
            first = got
        else:
            rec["max_abs_diff"] = {k: (float((a - b).abs().max()) if a is not None and b is not None else None)
                                   for k, a, b in zip(["logits", "terms", *spec._fields], got, first, strict=True)}
        out[name] = rec
        print(name, json.dumps(rec), flush=True)
        del graph, res, logits, loss
        for x in leaves:
            x.grad = None
        torch.cuda.empty_cache()
    out["rows"] = int(batch["row_spec"].shape[0])
    out["instances"] = int(shape.spectra)
    Path(args.out).write_text(json.dumps(out, indent=1))


def tune(args) -> None:
    import casmi.forward.kinetics as kin
    from casmi.kernels import kinetic_rows as kr
    from casmi.kernels.gather import segment_sum

    dev = torch.device("cuda")
    shape, v, batch, em, spec = load(args.batch, dev)
    g = torch.Generator(device=dev).manual_seed(1)
    terms = 0.3 * torch.randn(shape.formulas, ROW_TERMS, device=dev, generator=g)
    seen = {}
    real = kin.kinetic_row_logits
    kin.kinetic_row_logits = lambda *a: seen.setdefault("args", a) and real(*a)
    try:
        with torch.no_grad():
            em.observe.row_logits(terms, spec, batch)
    finally:
        kin.kinetic_row_logits = real
    (terms, per_u, rs, inst, fidx, cls, vbits, pbits, mass, chg, car, pmz, iso, sform, s_h, s_o, inv, key,
     pos) = seen["args"]
    instances = inst.shape[0]
    geo = (rs, inst, fidx, cls, vbits, pbits, mass, chg, car, pmz)
    R = rs.shape[0]
    tot, _ = kr.row_totals(terms, per_u, *geo)
    total = segment_sum(tot, rs, instances)
    z = torch.log(total.clamp(min=kr.FLOOR))
    dout = torch.randn(3 * R, kr.ITEMS, device=dev, generator=g)
    gp, p1 = kr.row_grads(dout, terms, per_u, *geo, z, iso, sform, s_h, s_o, inv)
    zg = segment_sum(p1[:, : kr.K_E].contiguous(), rs, instances)
    calls = {"totals": (kr._totals_kernel, lambda: kr.row_totals(terms, per_u, *geo)),
             "logits": (kr._logits_kernel, lambda: kr.row_logits(terms, per_u, *geo, z, iso, sform, s_h, s_o, inv)),
             "grad_rows": (kr._grad_rows_kernel,
                           lambda: kr.row_grads(dout, terms, per_u, *geo, z, iso, sform, s_h, s_o, inv)),
             "grad_terms": (kr._grad_terms_kernel, lambda: kr.term_grads(terms, per_u, *geo, z, zg, gp, p1, pos))}
    out = {"rows": R}
    default = dict(kr.TILES)
    for name, (kern, call) in calls.items():
        res = []
        for br in (4, 8, 16, 32):
            for warps in (1, 2, 4, 8):
                kr.TILES[name] = (br, warps)
                call()
                torch.cuda.synchronize()
                compiled = [k for c in kern.device_caches.values() for k in c[0].values()][-1]
                ms = []
                for _ in range(args.reps):
                    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    t0.record()
                    call()
                    t1.record()
                    torch.cuda.synchronize()
                    ms.append(t0.elapsed_time(t1))
                rec = {"br": br, "warps": warps, "ms": float(np.median(ms)), "regs": int(compiled.n_regs),
                       "spills": int(compiled.n_spills)}
                res.append(rec)
                print(name, json.dumps(rec), flush=True)
        kr.TILES[name] = default[name]
        best = min(res, key=lambda r: r["ms"])
        print(name, "best", json.dumps(best), flush=True)
        out[name] = res
    Path(args.out).write_text(json.dumps(out, indent=1))


def main() -> None:
    use_expandable_segments()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--ladder", default="omni-full")
    c.add_argument("--rank-pairs", type=int, default=3_000_000)
    c.add_argument("--out", required=True)
    t = sub.add_parser("time")
    t.add_argument("--batch", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--reps", type=int, default=20)
    u = sub.add_parser("tune")
    u.add_argument("--batch", required=True)
    u.add_argument("--out", required=True)
    u.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    {"capture": capture, "time": time_paths, "tune": tune}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
