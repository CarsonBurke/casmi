"""Q's step cost on a realistic batch; run through mlq only (GPU). Disposable random weights: no quality evidence.

The batch is real: kgroups members' queries (each member's spectra from the corpus spectrum store, every peak the store
keeps, capped at --max-peaks with the strongest kept, as `PackedSpectra.build` cuts), members drawn at random until
--slots spectrum slots, the size of ktrain's combined step (1,216 slots). Reports per configuration (bf16 autocast /
fp32; train fwd+bwd compiled / inference forward compiled and captured): median ms over --reps after warm-up, peak
memory; and the position jitter of each output: the same queries packed in another order, max |difference|.

  python tests/benchmark_omni_query.py --out data/tmp/omni_query_20261115/bench.json [--max-peaks 128]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_omni_query import pack  # noqa: E402

from casmi.omni.contracts import spectrum_index  # noqa: E402
from casmi.omni.query import Query  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def real_queries(slots: int, max_peaks: int, seed: int) -> tuple[list[list[dict]], int]:
    store = SpectrumStore(ROOT / "data/corpus/spectra_store")
    members = pl.read_parquet(ROOT / "data/e2s/kgroups/members.parquet", columns=["spectra"])["spectra"].to_list()
    rng = np.random.default_rng(seed)
    charge = np.asarray(store.adducts.charge)
    out, n = [], 0
    for i in rng.permutation(len(members)):
        specs = []
        for s in members[i]:
            mz, it = store.peaks(int(s))
            raw = len(mz)
            if raw == 0:
                continue
            if raw > max_peaks:
                k = np.sort(np.argpartition(-it, max_peaks)[:max_peaks])
                mz, it = mz[k], it[k]
            a = int(store.adduct_id[s])
            specs.append({"mz": np.asarray(mz, np.float64), "it": np.asarray(it, np.float64),
                          "pmz": float(store.precursor_mz[s]), "charge": int(charge[a]), "ce": store.ce[s].astype(np.float32),
                          "adduct": a, "lib": int(store.lib_id[s]), "domain": int(store.domain_id[s]), "raw": raw,
                          "drop": 0})
        if not specs or n + len(specs) > slots:
            if n >= slots - 8:
                break
            continue
        out.append(specs)
        n += len(specs)
    return out, len(store.adducts.names)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--slots", type=int, default=1216)
    ap.add_argument("--max-peaks", type=int, default=512)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--reps", type=int, default=30)
    args = ap.parse_args()
    t0 = time.time()
    queries, n_adducts = real_queries(args.slots, args.max_peaks, 0)
    v, shape = pack(queries, slack_slots=args.slots - sum(map(len, queries)), slack_peaks=64, slack_queries=0)
    order = np.random.default_rng(1).permutation(len(queries))
    w, shape_w = pack([queries[i] for i in order], slack_slots=args.slots - sum(map(len, queries)), slack_peaks=64,
                      slack_queries=0)
    dev = torch.device("cuda")
    v, w = {k: t.to(dev) for k, t in v.items()}, {k: t.to(dev) for k, t in w.items()}
    n_spec = sum(map(len, queries))
    n_peaks = int(v["s_peaks"].sum())
    info = {"queries": len(queries), "slots": n_spec, "slot_cap": shape.uspectra, "peaks": n_peaks,
            "peak_cap": shape.upeaks, "max_peaks": args.max_peaks, "spectra_per_query_max": max(map(len, queries)),
            "load_s": time.time() - t0, "d": args.d, "layers": args.layers, "heads": args.heads}
    torch.manual_seed(0)
    net = Query(args.d, args.layers, 16, 64, n_adducts, args.heads).to(dev)
    info["params"] = sum(p.numel() for p in net.parameters())
    with torch.no_grad():  # off the zero initialisation, so every branch computes
        for p in net.parameters():
            p.add_(0.02 * torch.randn_like(p))
    iv, iw = spectrum_index(v, shape), spectrum_index(w, shape_w)
    comp = torch.compile(net, fullgraph=True, dynamic=False)
    results = {}
    for name, dtype in (("bf16", torch.bfloat16), ("fp32", None)):
        def fwd(vv=v, ii=iv, dtype=dtype, sh=shape):
            with torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None):
                return comp(vv, sh, ii)

        def step():
            o = fwd()
            (o.z.sum() + o.du1.sum() + o.log_rho.sum() + o.gate.sum() + o.state.sum() + o.dr.sum()).backward()

        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        compile_s = time.time() - t
        train_ms = timed(step, args.reps)
        train_mem = torch.cuda.max_memory_allocated() / 2**30
        # The step as the trainer runs it: forward and backward replayed from one CUDA graph (launch overhead gone).
        try:
            gt = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    step()
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(gt):
                step()
            train_graph_ms = timed(gt.replay, args.reps)
        except Exception as e:  # noqa: BLE001  (recorded: the eager-launch number stands)
            train_graph_ms = repr(e)[:300]
        prof = None
        if dtype is not None:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
                for _ in range(5):
                    step()
                torch.cuda.synchronize()
            prof = [(e.key[:90], round(e.device_time_total / 5 / 1e3, 3)) for e in
                    sorted(p.key_averages(), key=lambda e: -e.device_time_total)[:15]]
        net.zero_grad(set_to_none=True)
        with torch.no_grad():
            for _ in range(3):
                fwd()
            infer_ms = timed(fwd, args.reps)
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                fwd()
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(g):
                static = fwd()
            graph_ms = timed(g.replay, args.reps)
            a = fwd()
            b = fwd(w, iw, sh=shape_w)
        # Jitter: every slot's and peak's outputs in the two packings, matched through the query order.
        slot_a, peak_a, slot_b, peak_b = [], [], [], []
        s0, p0 = np.cumsum([0] + [len(q) for q in queries]), np.cumsum([0] + [sum(len(x["mz"]) for x in q) for q in queries])
        ob = [queries[i] for i in order]
        s1, p1 = np.cumsum([0] + [len(q) for q in ob]), np.cumsum([0] + [sum(len(x["mz"]) for x in q) for q in ob])
        for new, old in enumerate(order):
            slot_a.append(np.arange(s0[old], s0[old + 1])), slot_b.append(np.arange(s1[new], s1[new + 1]))
            peak_a.append(np.arange(p0[old], p0[old + 1])), peak_b.append(np.arange(p1[new], p1[new + 1]))
        sa, sb, pa, pb = (torch.as_tensor(np.concatenate(x), device=dev) for x in (slot_a, slot_b, peak_a, peak_b))
        jitter = {f: float((getattr(a, f)[sa] - getattr(b, f)[sb]).abs().max()) for f in ("du1", "log_rho", "floor_shift")}
        jitter |= {f: float((getattr(a, f)[pa] - getattr(b, f)[pb]).abs().max()) for f in ("gate", "state")}
        jitter["z"] = float((a.z[torch.as_tensor(order, device=dev)] - b.z[: len(order)]).abs().max())
        results[name] = {"train_fwd_bwd_ms": train_ms, "train_graph_ms": train_graph_ms, "top_kernels_ms": prof, "infer_fwd_ms": infer_ms, "infer_graph_ms": graph_ms,
                         "train_peak_gib": train_mem, "compile_s": compile_s, "position_jitter_max_abs": jitter,
                         "graph_matches": bool(torch.allclose(static.gate, a.gate, atol=1e-3))}
        print(name, json.dumps(results[name]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"batch": info, "results": results}, indent=1) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
