"""Where fwd-v2's bf16 error arises on the ragged path, before choosing a fix.

    python scripts/e2s/precision_probe.py --out data/tmp/e2s_20261109/fragcost

The loader gate (job 19848) found bf16 vs fp32 max |d spec_ll| .38 nats per spectrum and fp16 .073. This probe takes
every 8th batch of both gate sets (fragcost; the synthetic group shape) and runs variants against fp32:
  parts in fp32 (`PARTS`, autocast off, inputs upcast), the rest at bf16: `MoleculeEncoder` (mol), the rest of
  `fragment_states` (frag), the condition encoder (cond), `frag_proj` (proj), FiLM (film), `item_hidden` (hidden),
  the noise head (noise); singly, the item head together, and all (a harness check: must be ~0);
  and combinations: the per-spectrum parts (condition and FiLM: one row per spectrum) in fp32 with one pair-side
  part more, or with linears that keep bf16 inputs but write fp32 outputs (`torch.mm(out_dtype=float32)`);
  fp16 throughout.
Per variant: |d spec_ll| against fp32 (max, p50, p99; spec_ll is a weighted mean over peaks, the weights summing
to 1), and relative RMS error at each stage boundary (molecule states, fragment states, condition, the item head's
hidden state, raw logits), so the error is placed where it enters. Writes `precision_probe.json`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader_cost import rows_of  # noqa: E402
from loader_gate import count, gpu_numbers  # noqa: E402

from casmi.e2s.gpumatch import RaggedModel  # noqa: E402
from casmi.e2s.kpack import Costs, PackedSpectra, PackedStore, RaggedCollator, RaggedShape  # noqa: E402
from casmi.forward.score import load_model  # noqa: E402
from casmi.molstore import MolStore  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402

# Parts run in fp32 (autocast off, inputs upcast); the rest at the autocast precision.
PARTS = ("mol", "frag", "cond", "proj", "film", "hidden", "noise")
SPEC = ("cond", "film")  # per spectrum: one row per spectrum, nothing per pair
# name: (parts in fp32, parts whose linears keep bf16 inputs but write fp32 outputs; "all": every other linear).
# `ForwardModel` now runs SPEC in fp32 itself; "old" puts them back at the autocast precision, as before that fix.
VARIANTS = {
    "old": ((), ()),
    "bf16": ((), ()),
    "film": (("film",), ()),
    "spec": (SPEC, ()),
    "spec_mol": ((*SPEC, "mol"), ()),
    "spec_frag": ((*SPEC, "frag"), ()),
    "spec_proj": ((*SPEC, "proj"), ()),
    "spec_hidden": ((*SPEC, "hidden"), ()),
    "spec_proj_hidden": ((*SPEC, "proj", "hidden"), ()),
    "spec_f32out_head": (SPEC, ("proj", "hidden")),
    "spec_f32out_all": (SPEC, "all"),
    "head": (("cond", "proj", "film", "hidden", "noise"), ()),
    "all32": (PARTS, ()),
}


def _floats(xs):
    return [x.float() if torch.is_tensor(x) and x.is_floating_point() else x for x in xs]


def _fp32(fn):
    def wrapped(*args, **kwargs):
        with torch.autocast("cuda", enabled=False):
            return fn(*_floats(args), **dict(zip(kwargs, _floats(kwargs.values()), strict=True)))
    return wrapped


def _autocast(fn, dtype):
    def wrapped(*args, **kwargs):
        with torch.autocast("cuda", dtype=dtype):
            return fn(*args, **kwargs)
    return wrapped


def _f32out(lin: torch.nn.Linear, dtype):
    def wrapped(x):
        with torch.autocast("cuda", enabled=False):
            y = torch.mm(x.reshape(-1, x.shape[-1]).to(dtype), lin.weight.to(dtype).T, out_dtype=torch.float32)
            return (y if lin.bias is None else y + lin.bias.float()).view(*x.shape[:-1], -1)
    return wrapped


def _parts(model) -> dict[str, list[tuple[object, str]]]:
    noise = [m for m in (getattr(model, "noise_head", None), getattr(model, "peak_noise", None)) if m is not None]
    return {"mol": [(model.mol, "forward")], "frag": [(model, "fragment_states")], "cond": [(model.cond, "forward")],
            "proj": [(model.frag_proj, "forward"), *[(m, "forward") for m in model.frag_set]],
            "film": [(model.film, "forward")], "hidden": [(model.item_hidden, "forward")],
            "noise": [(m, "forward") for m in noise]}


@contextlib.contextmanager
def patched(model, name: str, dtype):
    """`name`'s variant (`VARIANTS`) patched in for the duration."""
    parts = _parts(model)
    fp32, f32out = VARIANTS[name]
    todo = [(obj, attr, _fp32(getattr(obj, attr))) for part in fp32 for obj, attr in parts[part]]
    if name == "old":
        todo = [(obj, attr, _autocast(getattr(obj, attr), dtype)) for part in SPEC for obj, attr in parts[part]]
    inside = {id(m) for part in fp32 for obj, _ in parts[part] if isinstance(obj, torch.nn.Module) and obj is not model
              for m in obj.modules()}
    if f32out == "all":
        lins = [m for m in model.modules() if isinstance(m, torch.nn.Linear) and m is not model.item_out]
    else:
        lins = [m for part in f32out for obj, _ in parts[part] for m in obj.modules() if isinstance(m, torch.nn.Linear)]
    todo += [(m, "forward", _f32out(m, dtype)) for m in lins if id(m) not in inside]
    saved = [(obj, attr, obj.__dict__.get(attr)) for obj, attr, _ in todo]
    for obj, attr, fn in todo:
        setattr(obj, attr, fn)
    try:
        yield
    finally:
        for obj, attr, old in reversed(saved):
            if old is None:
                delattr(obj, attr)
            else:
                setattr(obj, attr, old)


class Taps:
    """Stage-boundary values: molecule token states, fragment states (`frag_proj`'s input), the condition, the
    item head's hidden state and raw logits."""

    def __init__(self, model):
        self.out: dict[str, torch.Tensor] = {}
        self.handles = [model.mol.register_forward_hook(lambda m, a, o: self._put("mol", o[0])),
                        model.frag_proj.register_forward_pre_hook(lambda m, a: self._put("frag", a[0])),
                        model.cond.register_forward_hook(lambda m, a, o: self._put("cond", o)),
                        model.item_hidden.register_forward_hook(lambda m, a, o: self._put("hidden", o)),
                        model.item_out.register_forward_hook(lambda m, a, o: self._put("logits", o))]

    def _put(self, k, t):
        self.out[k] = t.detach().float()

    def close(self):
        for h in self.handles:
            h.remove()


def batches(store, ps, i_mol, i_spec, cfg, every: int):
    edges, widest, _ = count(store, ps, i_mol, i_spec, cfg)
    costs = Costs.of(store, ps, i_mol, i_spec, edges)
    shape = RaggedShape.fit(costs, cfg.pair_budget, cfg.shape_quantile, cfg.row_len, cfg.chunk_len)
    ends, totals = costs.pack(shape.limits(), shape.rows, shape.row_len)
    collate = RaggedCollator(store, ps, shape)
    spans = list(zip(np.r_[0, ends[:-1]], ends, strict=True))[::every]
    return shape, max(widest, 1), collate, spans, ends, totals


def probe(model, shape, hits, collate, spans, i_mol, i_spec, ps) -> dict:
    wrapped = RaggedModel(model, shape, hits)
    taps = Taps(model)
    names = (*VARIANTS, "fp16")
    d_ll = {v: [] for v in names}
    rel = {v: {k: [0.0, 0.0] for k in ("mol", "frag", "cond", "hidden", "logits")} for v in names}
    ref_ll, peaks = [], []
    for a, e in spans:
        v = shape.views(collate(i_mol[a:e], i_spec[a:e])["buf"].cuda())
        n = e - a
        with torch.no_grad():
            ref = wrapped(v)
            ref_out = dict(taps.out)
            ref_ll.append(ref["spec_ll"][:n].cpu())
            for name in names:
                dtype = torch.float16 if name == "fp16" else torch.bfloat16
                with torch.autocast("cuda", dtype=dtype), patched(model, "bf16" if name == "fp16" else name, dtype):
                    out = wrapped(v)
                assert int(out["edge_overflow"]) == 0 and int(out["hit_overflow"]) == 0
                d_ll[name].append((out["spec_ll"][:n].float() - ref["spec_ll"][:n]).cpu())
                for k, r in ref_out.items():
                    x = taps.out[k]
                    rel[name][k][0] += float(((x - r) ** 2).sum())
                    rel[name][k][1] += float((r**2).sum())
        peaks.append(torch.from_numpy(np.diff(ps.off)[i_spec[a:e]].astype(np.float64)))
    taps.close()
    ref_ll = torch.cat(ref_ll).double()
    n_peaks = torch.cat(peaks)
    res = {"spectra": len(ref_ll), "spec_ll_fp32": {"p50_abs": float(ref_ll.abs().median()),
                                                     "p99_abs": float(ref_ll.abs().quantile(.99))},
           "peaks_per_spectrum_p50": float(n_peaks.median())}
    for name in d_ll:
        d = torch.cat(d_ll[name]).double().abs()
        res[name] = {"max_abs": float(d.max()), "p50_abs": float(d.median()), "p99_abs": float(d.quantile(.99)),
                     "rel_rms": {k: (s / max(t, 1e-30)) ** .5 for k, (s, t) in rel[name].items()}}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", type=Path, default=Path("data/tmp/e2s_20261109/s0/gap/val_table.parquet"))
    ap.add_argument("--queries", type=Path, default=Path("data/tmp/e2s_20261109/s0/gap/val_queries.parquet"))
    ap.add_argument("--ckpt", type=Path, default=Path("runs/forward/v2/best.pt"))
    ap.add_argument("--cands", type=int, default=48)
    ap.add_argument("--donors", type=int, default=3)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--time", default="", help="comma-separated VARIANTS: time each on the group set instead (compiled, "
                    "CUDA-graphed, every batch); writes precision_cost.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows, by_q = rows_of(args.table, args.queries, 40, 256, 0)
    src = MolStore(args.out / "store")
    assert len(src) == rows.height, "not fragcost's store"
    model, cfg = load_model(args.ckpt, torch.device("cuda"))
    model.eval()
    store = PackedStore(args.out / "packed_v2")
    used = np.unique(np.concatenate([np.asarray(s, np.int64) for s in by_q.values()]))
    ps = PackedSpectra.build(SpectrumStore(), used, max_peaks=cfg.max_peaks, power=cfg.intensity_power)
    qid, ok = rows["qid"].to_list(), src.status != 2
    queries = sorted(set(qid))
    sets = {"fragcost": [(i, [int(s) for s in by_q[q]]) for i, q in enumerate(qid) if ok[i]]}
    group = []
    for k, q in enumerate(queries):
        specs = [int(s) for d in range(args.donors + 1) for s in by_q[queries[(k + d) % len(queries)]]]
        group += [(i, specs) for i, qq in enumerate(qid) if qq == q and ok[i]][: args.cands]
    sets["group"] = group
    result = {"config": {k: str(v) for k, v in vars(args).items()}, "noise_gate": model.cfg.noise_gate}
    for name, items in sets.items():
        i_mol = np.fromiter((m for m, s in items for _ in s), np.int64)
        i_spec = np.fromiter((x for _, s in items for x in s), np.int64)
        shape, hits, collate, spans, ends, totals = batches(store, ps, i_mol, i_spec, cfg, args.every)
        if args.time:
            if name != "group":
                continue
            result[name] = {}
            for v in args.time.split(","):  # every batch, the compiled and captured step, warm (second pass)
                with patched(model, v, torch.bfloat16):
                    res, fwd = gpu_numbers(model, cfg, shape, hits, i_mol, i_spec, ends, collate, totals, len(items), 2,
                                           torch.bfloat16)
                del fwd
                torch.cuda.empty_cache()
                result[name][v] = {k: res[k] for k in ("gpu_us_per_row", "wall_us_per_row", "loader_wait_s", "load")}
                print(json.dumps({name: {v: result[name][v]}}), flush=True)
            continue
        result[name] = probe(model, shape, hits, collate, spans, i_mol, i_spec, ps)
        print(json.dumps({name: result[name]}), flush=True)
        torch.cuda.empty_cache()
    out = args.out / ("precision_cost.json" if args.time else "precision_probe.json")
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
