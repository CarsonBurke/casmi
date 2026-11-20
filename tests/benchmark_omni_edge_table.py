"""The kinetics emission's edge-table export cost, part by part, on `benchmark_omni_readout`'s real unit batch; run
through mlq only (GPU). Disposable random weights: no quality evidence. bf16 autocast, median ms over --reps after
warm-up, compiled and replayed from one CUDA graph:
  no_table          forward + backward of spec_ll, no table
  table_detached    the same with the table exported, log_share detached inside the compiled region
                    (`OmniConfig.readout_grad` off: R reads it detached)
  table_grad        the same with log_share's gradient (readout_grad on: here d sum(log_share))
  fwd_no_table / fwd_table   forward alone under no_grad (a read)
and, per variant, the CUDA kernel time by kernel (torch.profiler, one replay), the table's top 12.

  python tests/benchmark_omni_edge_table.py --out data/tmp/omni_readout_20261115/edge_table.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from benchmark_omni_readout import bench, collate, unit_batch
from torch.profiler import ProfilerActivity, profile

from casmi.e2s.gpumatch import count_edges, expand
from casmi.e2s.ktrain import FWD_V2
from casmi.forward.model import INDEX_FIELDS
from casmi.forward.score import load_model
from casmi.omni.contracts import SPECTRUM_INDEX, OmniShape, structure_index
from casmi.omni.model import OmniModel
from casmi.omni.train import OConfig, kinetics_adducts


def kernels(fn, top: int = 12) -> dict[str, float]:
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    rows = sorted((e for e in prof.key_averages() if e.device_time_total > 0), key=lambda e: -e.device_time_total)
    out = {e.key[:90]: round(e.device_time_total / 1e3, 3) for e in rows[:top]}
    out["total_ms"] = round(sum(e.device_time_total for e in rows) / 1e3, 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pairs", type=int, default=600_000)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    dev = torch.device("cuda")
    store, ps, g, lists, us, nll, raw, base, pairs = unit_batch(args.pairs, 0)
    model_cfg = load_model(FWD_V2, torch.device("cpu"))[1].model
    oc = OConfig(emission="kinetics", query=True, readout=True, matching="donor", units="group")
    torch.manual_seed(0)
    net = OmniModel(oc.omni(model_cfg, kinetics_adducts(oc, model_cfg))).to(dev)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.02 * torch.randn_like(p))
    big = OmniShape(**base | {"edges": 64})
    v = {k: t.to(dev) for k, t in collate(store, ps, g, lists, us, nll, raw, big).items()}
    n, widest, _ = count_edges(v, big, rows=net.emission.observe.rows)
    hits = int(widest)
    shape = OmniShape(**base | {"edges": -(-int(n.sum()) // 64) * 64 + 64})
    v = {k: t.to(dev) for k, t in collate(store, ps, g, lists, us, nll, raw, shape).items()}
    b, x = expand(v, shape)
    batch = {k: t.long() if k in INDEX_FIELDS else t for k, t in (b | x).items()}
    s_index = structure_index(x)
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
    with torch.no_grad(), amp():
        s = net.structure(batch, v, shape, s_index)
        q = net.query(v, shape, {k: x[k] for k in SPECTRUM_INDEX})
    leaf = lambda t, grad=True: t.detach().clone().requires_grad_(grad)  # noqa: E731
    s = s._replace(row_terms=leaf(s.row_terms), row_state=leaf(s.row_state, False))
    q = q._replace(**{f: leaf(getattr(q, f)) for f in ("du1", "du2", "dr", "floor_shift", "gate", "state")})
    em = net.emission
    res = {"info": {"edges": int(n.sum()), "edge_cap": shape.edges, "hits": hits, "pairs": pairs,
                    "instances": int(v["n"][1]), "item_rows": int(batch["row_mass"].shape[0])}}
    print(json.dumps(res["info"]), flush=True)
    for name, table, grad in (("no_table", False, None), ("table_detached", True, False), ("table_grad", True, True),
                              ("fwd_no_table", False, "fwd"), ("fwd_table", True, "fwd")):
        em.with_table = table
        torch._dynamo.reset()
        if grad is False:  # readout_grad off: the table leaves the compiled region detached, as `OmniModel` does
            def emit_fn():
                e = em(s, q, batch, v, shape, s_index, shape.edges, hits)
                return e._replace(table=e.table._replace(log_share=e.table.log_share.detach()))
        else:
            def emit_fn():
                return em(s, q, batch, v, shape, s_index, shape.edges, hits)
        emit = torch.compile(emit_fn, dynamic=False)

        def step(emit=emit, grad=grad):
            if grad == "fwd":
                with torch.no_grad(), amp():
                    emit()
                return
            with amp():
                e = emit()
            loss = e.spec_ll.sum()
            if grad:
                loss = loss + e.table.log_share.sum()
            loss.backward()

        res[name] = bench(step, args.reps, graph=True)
        res[name]["kernels"] = kernels(step)
        print(name, json.dumps(res[name]), flush=True)
    for k in ("ms", "graph_ms"):
        res[f"detached_over_no_table_{k}"] = res["table_detached"][k] - res["no_table"][k]
        res[f"grad_over_detached_{k}"] = res["table_grad"][k] - res["table_detached"][k]
        res[f"fwd_table_over_fwd_{k}"] = res["fwd_table"][k] - res["fwd_no_table"][k]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}), flush=True)


if __name__ == "__main__":
    main()
