"""Phase-2 obs: forward v2 collision-energy value arms and condition-space geometry (GPU, BF16).

Part 1 (ranking; same frozen same-formula W1 dev lists, compiled encode/head and BF16 as
`forward_domain_probe.py`): CE edits that are deterministic functions of the CE values, so every candidate of a
query sees the same edited condition:
  ce_plus20     every CE value + 20 eV
  ce_reflect    c -> max(0, 80 - c)  (20 <-> 60 eV for the Enveda grid; a wrong but in-range CE)
  ce_none       no CE (repeats the phase-1 arm as a reference)
Part 2 (condition geometry, no ranking): the normalised condition `model.cond(...)` of training-eligible
spectra (a sample of the corpus store) and of npx spectra; its variance decomposed by factor (library, domain,
adduct, mode, CE bin), and its cosine to the same spectrum conditioned with another library row.

    uv run python -m scripts.weight_space.p2_obs_fwd
"""

from __future__ import annotations

import json
import time

import numpy as np
import polars as pl
import torch

from casmi.cuda_graph import use_expandable_segments
from casmi.forward.data import BatchShape
from casmi.forward.model import INDEX_FIELDS
from casmi.forward.ranking import CELLS, query_ranks, ranking_metrics
from casmi.forward.score import load_model
from scripts.weight_space.forward_analyze import boot
from scripts.weight_space.forward_probe import PREP, ROOT, encode, head

OUT = ROOT / "data/tmp/weight_space_20261108/phase2/obs"


def edit_ce(ce: torch.Tensor, arm: str) -> torch.Tensor:
    if arm == "ce_plus20":
        return ce + 20
    if arm == "ce_reflect":
        return torch.clamp(80 - ce, min=0)  # NaN stays NaN
    if arm == "ce_none":
        return torch.full_like(ce, float("nan"))
    return ce


def ranking(model, dev) -> dict:
    prep = json.loads(PREP.read_text())
    shape = BatchShape(**prep["shape"])
    arms = ["base", "ce_plus20", "ce_reflect", "ce_none"]
    ll = {a: torch.zeros(prep["n_items"], dtype=torch.float64, device=dev) for a in arms}
    enc_c = torch.compile(lambda b: encode(model, b), dynamic=False)
    head_c = torch.compile(lambda *a: head(model, *a), dynamic=False)
    W, bo = model.item_out.weight.detach().float(), model.item_out.bias.detach().float()
    meas = (model.offset_ppm.detach(), model.log_sigma_ppm.detach(), model.log_sigma_abs.detach())
    t0 = time.time()
    for bi, rec in enumerate(prep["batches"]):
        buf = torch.from_numpy(np.load(ROOT / rec["buffer"]).copy()).to(dev, non_blocking=True)
        owner = torch.from_numpy(np.load(ROOT / rec["owner"])).to(dev)
        b = {k: v.long() if k in INDEX_FIELDS else v for k, v in shape.views(buf).items()}
        n_s = rec["n_spectra"]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            enc = enc_c(b)
            zero_corr = torch.zeros(b["row_spec"].shape[0], device=dev)
            for arm in arms:
                cond = model.cond(b["adduct_id"], b["lib_id"], b["domain_id"], b["mode"], edit_ce(b["ce"], arm),
                                  b["precursor_mz"])
                out = head_c(b, enc["blocks"], enc["cuts_term"], enc["glob"], cond, W, bo, zero_corr, *meas)
                ll[arm].index_add_(0, owner, out[0][:n_s].double())
        if bi % 200 == 0:
            print(f"batch {bi}/{len(prep['batches'])} {time.time() - t0:.0f}s", flush=True)
    idx = np.asarray(prep["candidate_indices"], dtype=int)
    queries = pl.read_parquet(ROOT / "data/tmp/fcp/dev_queries.parquet")
    cands = pl.read_parquet(ROOT / "data/tmp/fcp/dev_candidates.parquet")

    def scores(a):
        s = np.full(cands.height, np.nan)
        s[idx] = ll[a].cpu().numpy()
        return s

    base = query_ranks(queries, cands, scores("base"))
    base_rr, cell = base["rr25"].to_numpy(), base["cell"].to_numpy()
    R = {"seconds": time.time() - t0, "arms": {}}
    for a in arms:
        s = scores(a)
        m = ranking_metrics(queries, cands, s)
        rr = query_ranks(queries, cands, s)["rr25"].to_numpy()
        d = {c: rr[cell == c] - base_rr[cell == c] for c in CELLS}
        R["arms"][a] = {"macro_mrr25": m["ranking_macro_mrr25"], "cells": {c: m[f"ranking/{c}/mrr25"] for c in CELLS},
                        "vs_base": boot(d), "np": boot({c: d[c] for c in CELLS if c.startswith("np")}),
                        "pub": boot({c: d[c] for c in CELLS if c.startswith("pub")})}
        print(a, json.dumps({k: R["arms"][a][k] for k in ("macro_mrr25", "np", "pub")}), flush=True)
    return R


@torch.no_grad()
def geometry(model, dev) -> dict:
    from casmi.spectra import LIB_INDEX, SpectrumStore
    store = SpectrumStore()
    m = store.meta
    excl = np.load(ROOT / "data/splits/train_excluded_mols.npy")
    elig = m.select(((pl.col("adduct_id") >= 0) & (pl.col("n_peaks") >= 2) & (pl.col("ppm").abs() <= 20)
                     & pl.col("high_res")).fill_null(False)).to_series().to_numpy()
    rng = np.random.default_rng(0)
    train = np.flatnonzero(elig & ~np.isin(store.mol_id, excl))
    train = np.sort(rng.choice(train, 30000, replace=False))
    npx = np.flatnonzero(elig & np.isin(store.mol_id, excl) & (np.asarray(store.lib_id) == LIB_INDEX["enveda-np-examples"]))
    charge = store.adducts.charge

    def cond_of(rows, lib=None, domain=None):
        a = torch.as_tensor(store.adduct_id[rows].astype(np.int64), device=dev)
        lb = torch.as_tensor(store.lib_id[rows].astype(np.int64), device=dev) if lib is None else torch.full_like(a, lib)
        dm = torch.as_tensor(store.domain_id[rows].astype(np.int64), device=dev)
        md = torch.as_tensor((charge[store.adduct_id[rows]] > 0).astype(np.int64), device=dev)
        ce = torch.as_tensor(store.ce[rows], device=dev)
        pm = torch.as_tensor(store.precursor_mz[rows], device=dev, dtype=torch.float32)
        extra = None
        if domain == "zero":
            extra = -model.cond.domain.weight[dm]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model.cond(a, lb, dm, md, ce, pm, extra=extra).float()

    res = {}
    base = cond_of(train)
    X = base - base.mean(0)
    tot = float((X ** 2).sum())
    ce = store.ce[train]
    ce_mean = np.where(np.isfinite(ce).any(1), np.nanmean(np.where(np.isfinite(ce), ce, np.nan), 1), -1)
    ce_bin = np.digitize(ce_mean, [0, 15, 25, 35, 45, 55, 70])
    factors = {"lib": store.lib_id[train], "domain": store.domain_id[train], "adduct": store.adduct_id[train],
               "ce_bin": ce_bin, "lib_domain": store.lib_id[train].astype(np.int64) * 16 + store.domain_id[train]}
    for name, f in factors.items():
        f = torch.as_tensor(np.asarray(f, np.int64), device=dev)
        u, inv = torch.unique(f, return_inverse=True)
        means = torch.zeros(len(u), X.shape[1], device=dev).index_add_(0, inv, X)
        cnt = torch.bincount(inv, minlength=len(u)).float()[:, None]
        res[f"r2_{name}"] = float(((means / cnt)[inv] ** 2).sum() / tot)
    for name, lib in (("as_e180", LIB_INDEX["enveda-180"]), ("as_npex_row1", LIB_INDEX["enveda-np-examples"]),
                      ("as_unknown", LIB_INDEX["unknown"])):
        c = cond_of(train, lib=lib)
        res[f"train_cos_{name}"] = float(torch.nn.functional.cosine_similarity(base, c).mean())
    c0 = cond_of(train, domain="zero")
    res["train_cos_domain_zero"] = float(torch.nn.functional.cosine_similarity(base, c0).mean())
    nb = cond_of(npx)  # as served: library row 1 (untrained)
    for name, lib in (("as_e180", LIB_INDEX["enveda-180"]), ("as_unknown", LIB_INDEX["unknown"])):
        res[f"npx_cos_{name}"] = float(torch.nn.functional.cosine_similarity(nb, cond_of(npx, lib=lib)).mean())
    # nearest training condition (cosine) of each npx condition, vs of training e180 conditions to other training ones
    Bn = torch.nn.functional.normalize(base, dim=1)
    Nn = torch.nn.functional.normalize(nb, dim=1)
    res["npx_nn_cos_to_train_median"] = float((Nn @ Bn.T).amax(1).median())
    e180 = np.asarray(store.lib_id[train]) == LIB_INDEX["enveda-180"]
    E = torch.nn.functional.normalize(cond_of(train[e180], lib=LIB_INDEX["enveda-np-examples"]), dim=1)
    res["e180_as_row1_nn_cos_to_train_median"] = float((E @ Bn.T).amax(1).median())
    res["n_train"], res["n_npx"] = int(len(train)), int(len(npx))
    print(json.dumps(res, indent=1), flush=True)
    return res


def main() -> None:
    use_expandable_segments()
    dev = torch.device("cuda")
    model, _ = load_model(ROOT / "runs/forward/v2/best.pt", dev)
    model.eval()
    OUT.mkdir(parents=True, exist_ok=True)
    geo = geometry(model, dev)
    (OUT / "fwd_cond_geometry.json").write_text(json.dumps(geo, indent=1))
    R = ranking(model, dev)
    (OUT / "fwd_ce_arms.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
