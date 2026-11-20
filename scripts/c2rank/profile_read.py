"""Where the GPU time of the two frozen readers goes, on a representative sample of W1's truth-formula groups.

    PYTHONPATH=src python scripts/c2rank/profile_read.py OUT [QUERIES]

Sample: QUERIES (default 60) random listed queries, every row of the truth-formula group, against the query's own
spectra (the serving read). fwd-v2 (`forward.score` path, per-spectrum units): per batch the loader wait, the graphed
forward (CUDA events), and the shape's use (real spectra, pairs, peaks, edges, tokens over capacity); then an eager
split of a few batches into trunk (`fragment_states`) and head. Writer (c2, `aligned.score` path): GPU seconds and
batches with and without the formula-only pass, and per bucket the rows used and tokens used over capacity."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
HEAD = ROOT / "data/tmp/c2rank_20261119/headroom"
FWD = ROOT / "runs/forward/v2/best.pt"
C2 = ROOT / "runs/aligned/c2"
CANDS = ROOT / "data/aligned/cands_w1_all"


def sample(n: int) -> pl.DataFrame:
    s = pl.read_parquet(HEAD / "serving.parquet", columns=["qid", "ik14", "smiles", "group", "tf"]).filter("group")
    q = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid").select("qid", "spectra")
    qs = s.select("qid").unique().sort("qid").sample(n, seed=0)
    return s.join(qs, on="qid").join(q, on="qid").sort("qid")


def forward_profile(t: pl.DataFrame) -> dict:
    import torch
    from torch.utils.data import DataLoader

    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static
    from casmi.device import amp_dtype
    from casmi.forward.data import item_costs
    from casmi.forward.model import INDEX_FIELDS
    from casmi.forward.score import PackedItems, candidate_store, load_model
    from casmi.forward.train import fit_batch_shape, make_collator
    from casmi.spectra import SpectrumStore

    st = SpectrumStore()
    model, cfg = load_model(FWD, torch.device("cuda"))
    store, rows = candidate_store(t["smiles"].to_list(), 8)
    ok = store.status[rows] != 2
    items = [(int(m), list(sp)) for m, sp, k in zip(rows, t["spectra"].to_list(), ok, strict=True) if k]
    R = cfg.spectra_per_mol
    first = np.cumsum([0, *(len(sp) for _, sp in items)])
    units = [(first[i] + np.arange(j, min(j + R, len(sp))), m, sp[j:j + R]) for i, (m, sp) in enumerate(items) for j in range(0, len(sp), R)]
    costs = item_costs(store, np.diff(st.peak_off), [(m, sp) for _, m, sp in units], cfg.max_peaks)
    shape = fit_batch_shape(costs, cfg, cfg.pair_budget)
    ds = PackedItems(store, make_collator(st, shape, cfg), units, costs)
    loader = DataLoader(ds, batch_size=None, num_workers=8, pin_memory=True, prefetch_factor=4)
    precision = amp_dtype()
    fwd = GraphedForward(model, compile_static(model, cfg.compile_mode), StaticBatch(shape, torch.device("cuda")), precision)
    use = {k: [] for k in ("spectra", "pairs", "peaks", "edges", "tokens")}
    wait, gpu, kept = [], [], []
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    tic = time.perf_counter()
    it = iter(loader)
    n = 0
    while True:
        w = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            break
        wait.append(time.perf_counter() - w)
        v = shape.views(batch["buf"])
        S, Rr, Q = shape.spectra - 1, shape.item_rows - 1, shape.peaks - 1
        use["spectra"].append(batch["n_spectra"] / shape.spectra)
        use["pairs"].append(float((v["pair_row"].numpy() != Rr).mean()))
        use["peaks"].append(float((v["peak_spec"].numpy() != S).mean()))
        use["edges"].append(float((v["e_peak"].numpy() != Q).mean()))
        use["tokens"].append(float((v["tok_kind"].numpy() > 0).mean()))

        e0.record()
        fwd(batch["buf"])
        e1.record()
        torch.cuda.synchronize()
        gpu.append(e0.elapsed_time(e1) / 1e3)
        n += 1
        if n <= 6:
            kept.append(batch["buf"])
    wall = time.perf_counter() - tic
    # eager split of a few batches: trunk (molecule encoder + fragment states) vs the whole forward
    sb = StaticBatch(shape, torch.device("cuda"))
    split = []
    with torch.no_grad(), torch.autocast("cuda", dtype=precision, cache_enabled=False):
        for buf in kept[1:]:
            sb.buf.copy_(buf.cuda())
            b = {k: x.long() if k in INDEX_FIELDS else x for k, x in sb.views.items()}
            for _ in range(2):
                torch.cuda.synchronize(); a = time.perf_counter()
                model.fragment_states(b)
                torch.cuda.synchronize(); m = time.perf_counter()
                model._forward_tensor(b)
                torch.cuda.synchronize(); z = time.perf_counter()
            split.append((m - a, z - m))
    reads = int(first[-1])
    trunk = float(np.mean([a for a, _ in split]))
    whole = float(np.mean([z for _, z in split]))
    return {"items": len(items), "reads": reads, "units": len(units), "batches": n, "wall_s": wall, "loader_wait_s": float(np.sum(wait)),
            # the first call compiles and captures the graph: report it apart from the steady batches
            "first_call_s": float(gpu[0]), "gpu_s": float(np.sum(gpu[1:])) * n / max(n - 1, 1),
            "gpu_us_per_read": float(np.sum(gpu[1:])) * n / max(n - 1, 1) / reads * 1e6,
            "loader_wait_steady_s": float(np.sum(wait[1:])), "wall_us_per_read": wall / reads * 1e6,
            "use_mean": {k: float(np.nanmean(x)) for k, x in use.items()},
            "eager_trunk_share": trunk / whole, "eager_s_per_batch": whole, "graphed_s_per_batch": float(np.median(gpu)),
            "shape": {k: getattr(shape, k) for k in ("rows", "row_len", "mols", "slots", "formulas", "spectra", "item_rows", "pairs", "peaks", "edges")}}


def writer_profile(t: pl.DataFrame) -> dict:
    import torch

    from casmi.aligned.pack import Acquired
    from casmi.aligned.score import BUCKETS, Candidates, ListReader, ScoreShape, _cuda, plan
    from casmi.denovo.tokens import Vocab
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore

    st = SpectrumStore()
    model, state, device = _cuda(C2)
    vocab = Vocab(tuple(state["vocab"]))
    q = t.select("qid", "spectra").unique("qid", maintain_order=True)
    sp = q["spectra"].to_list()
    flat = np.concatenate([np.asarray(x, np.int64) for x in sp])
    edges = np.cumsum([0, *(len(x) for x in sp)])
    acq = Acquired.of(st, flat, vocab)
    own = {int(a): np.arange(b, c) for a, b, c in zip(q["qid"], edges[:-1], edges[1:], strict=True)}
    store = Candidates(CANDS)
    c = store.rows(t["ik14"])
    ok = store.canonical[c]
    formula = formula_counts(t["tf"].to_list())
    qid = t["qid"].to_numpy()[ok]
    bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
    out = {"pairs": int(ok.sum())}
    for prior in (False, True):
        reader = ListReader(model, device, prior=prior)
        p = plan(acq, model.config, store, c[ok], bounds, [own[int(x)] for x in qid[bounds[:-1]]], formula[ok], random=False)
        batches = list(p.batches)
        rows_used = {b: [] for b in range(len(BUCKETS))}
        tok_used = {b: [] for b in range(len(BUCKETS))}
        for b, buf, rec in batches:
            rows_used[b].append(len(rec) / BUCKETS[b].rows)
            v = ScoreShape(BUCKETS[b], model.config).views(np.asarray(buf))
            tok_used[b].append(float((np.asarray(v["tokens"]) != vocab.pad).mean()))
        p.batches = batches
        with torch.inference_mode():
            reader.read(p)  # warm: compile and capture
        p2 = plan(acq, model.config, store, c[ok], bounds, [own[int(x)] for x in qid[bounds[:-1]]], formula[ok], random=False)
        reader.gpu_s, reader.batches = 0.0, 0
        with torch.inference_mode():
            reader.read(p2)
        out[f"prior_{prior}"] = {"gpu_s": reader.gpu_s, "batches": reader.batches, "us_per_pair": reader.gpu_s / out["pairs"] * 1e6,
                                 "rows_used": {BUCKETS[b].length: float(np.mean(x)) for b, x in rows_used.items() if x},
                                 "tokens_used": {BUCKETS[b].length: float(np.mean(x)) for b, x in tok_used.items() if x},
                                 "batches_per_bucket": {BUCKETS[b].length: len(x) for b, x in rows_used.items()}}
        del reader
    return out


def main() -> None:
    from casmi import usage

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    t = sample(n)
    rep = {"queries": n, "rows": t.height}
    with usage.Scope() as scope:
        rep["writer"] = writer_profile(t)
        rep["forward"] = forward_profile(t)
    rep["scope"] = scope.report()
    (out / "profile_read.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
