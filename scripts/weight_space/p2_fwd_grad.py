"""Phase-2 fwd GPU probe 2: decomposition of the training gradient into its isomer-shared and isomer-specific parts.

For spectra s with true molecule M_s and same-formula isomers M_sk (the units of p2_fwd_iso; up to --K isomers
kept), and peak categories c (precursor / reached-high / reached-low / unreached-by-truth; a partition):
    G_t^c = sum_s grad_theta sum_{p in c} w_p log p(peak p | M_s)                (the training gradient, per category)
    G_i^c = sum_s mean_k grad_theta sum_{p in c} w_p log p(peak p | M_sk)       (what the same step does to isomers)
accumulated separately on two halves of the truth molecules (A, B), so cross-half inner products estimate
products of expected gradients without the batch-noise bias. Also, per Muon-trained matrix, the orthogonalised
update direction msign(G_t^A) (as NorMuon would apply) against half-B gradients.

    mlq submit --memory SIZE ... -- uv run python -m scripts.weight_space.p2_fwd_grad

Writes data/tmp/weight_space_20261108/phase2/fwd/grad/grad.json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from casmi.cuda_graph import use_expandable_segments
from casmi.forward.data import item_costs
from casmi.forward.model import INDEX_FIELDS
from casmi.forward.score import PackedItems, load_model
from casmi.forward.train import fit_batch_shape, hidden_matrices, make_collator
from casmi.molstore import MolStore
from casmi.spectra import SpectrumStore
from scripts.weight_space.forward_probe import encode
from scripts.weight_space.p2_fwd_common import CKPT, OUT, ROOT, head_full, peak_table

CATS = ("prec", "reach_high", "reach_low", "unreached")
KINDS = ("t", "i")
GROUPS = {"encoder": ("mol.",), "frag_features": ("pool_", "bond_feat_emb", "cut_mlp", "formula_lin", "cuts_emb", "frag_mlp",
                                                  "frag_proj"),
          "condition_film": ("cond.", "film"), "item_head": ("item_hidden", "item_out"), "noise_head": ("noise_head",),
          "measurement": ("offset_ppm", "log_sigma")}


def group_of(name: str) -> str:
    for g, pre in GROUPS.items():
        if name.startswith(pre):
            return g
    raise KeyError(name)


def msign(G: torch.Tensor) -> torch.Tensor:
    """Polar factor U V^T (exact SVD, float64 on the CPU; zero for a zero matrix)."""
    X = G.detach().double().cpu()
    if not torch.isfinite(X).all() or X.norm() == 0:
        return torch.zeros_like(G)
    U, _, Vh = torch.linalg.svd(X, full_matrices=False, driver=None)
    return (U @ Vh).to(G.device, torch.float32)


def svdvals(G: torch.Tensor) -> torch.Tensor:
    return torch.linalg.svdvals(G.detach().double().cpu())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--pops", default="train,val,npx")
    ap.add_argument("--max-queries", type=int, default=1500, help="per population")
    ap.add_argument("--pair-budget", type=int, default=400_000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    use_expandable_segments()
    t0 = time.time()
    out = OUT / "grad"
    out.mkdir(parents=True, exist_ok=True)
    units = pl.read_parquet(OUT / "iso/units.parquet")
    pk = np.load(OUT / "iso/peaks.npz")
    # Truth reach per (query, j) from probe 1 (finite gate-free density = some item matched).
    pkt = pl.DataFrame({"unit": pk["unit"], "j": pk["j"], "dens": pk["dens"]}).join(
        units.select(pl.col("unit").cast(pl.Int32), "query", "truth"), on="unit").filter(pl.col("truth"))
    sp = SpectrumStore()
    rng = np.random.default_rng(1)
    keep_q = []
    for pop in args.pops.split(","):
        qs = units.filter((pl.col("pop") == pop) & pl.col("truth"))["query"].to_numpy()
        keep_q.append(np.sort(rng.choice(qs, min(args.max_queries, len(qs)), replace=False)))
    keep_q = np.concatenate(keep_q)
    # Up to K isomers per query (the first K of probe 1's random set).
    u = (units.filter(pl.col("query").is_in(keep_q))
         .with_columns(r=pl.col("unit").rank("ordinal").over("query", "truth"))
         .filter(pl.col("truth") | (pl.col("r") <= args.K)).drop("r"))
    u = u.with_columns(n_used=(pl.len().over("query") - 1))
    pt = peak_table(u, sp).join(pkt.select(pl.col("query").cast(pl.Int32), pl.col("j").cast(pl.Int16),
                                           pl.col("dens").is_finite().alias("reached")),
                                on=["query", "j"], how="left")
    assert pt["reached"].null_count() == 0
    cat = (pl.when(pl.col("prec")).then(0).when(pl.col("reached") & (pl.col("relm") > .5)).then(1)
           .when(pl.col("reached")).then(2).otherwise(3))
    pt = pt.with_columns(cat=cat)
    n_q = int(units["query"].max()) + 1
    max_j = int(pt["j"].max()) + 1
    CAT = np.full((n_q, max_j), -1, np.int8)
    CAT[pt["query"].to_numpy(), pt["j"].to_numpy()] = pt["cat"].to_numpy()
    mols = u.filter(pl.col("truth")).select("query", "mol")
    tm = np.unique(mols["mol"].to_numpy())
    half_of_mol = dict(zip(tm.tolist(), rng.permutation(len(tm)) % 2, strict=True))
    HALF = np.zeros(n_q, np.int8)
    HALF[mols["query"].to_numpy()] = [half_of_mol[m] for m in mols["mol"].to_list()]
    unit_q = np.zeros(int(units["unit"].max()) + 1, np.int64)
    unit_q[u["unit"].to_numpy()] = u["query"].to_numpy()
    unit_w = np.zeros(len(unit_q))
    unit_w[u["unit"].to_numpy()] = np.where(u["truth"].to_numpy(), 1.0, 1.0 / u["n_used"].to_numpy())
    unit_truth = np.zeros(len(unit_q), bool)
    unit_truth[u["unit"].to_numpy()] = u["truth"].to_numpy()
    print("units", u.height, "queries", len(keep_q), f"{time.time() - t0:.0f}s", flush=True)

    dev = torch.device("cuda")
    model, cfg = load_model(CKPT, dev)
    model.eval()  # no dropout in this recipe; eval only fixes nothing else
    store = MolStore(ROOT / cfg.molstore)
    n_peaks = np.diff(sp.peak_off)
    UU = [(int(a), int(m), [int(s)]) for a, m, s in u.select("unit", "mol", "spec").iter_rows()]
    costs = item_costs(store, n_peaks, [(m, s) for _, m, s in UU], cfg.max_peaks)
    shape = fit_batch_shape(costs, cfg, args.pair_budget)
    ds = PackedItems(store, make_collator(sp, shape, cfg), UU, costs)
    loader = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=2)
    names = [n for n, _ in model.named_parameters()]
    params = [p for _, p in model.named_parameters()]
    sizes = [p.numel() for p in params]
    offs = np.r_[0, np.cumsum(sizes)]
    NP = int(offs[-1])
    acc = torch.zeros(2, len(CATS), len(KINDS), NP, device=dev)
    fn = torch.compile(lambda b: (lambda E: head_full(model, b, E, model.cond(
        b["adduct_id"], b["lib_id"], b["domain_id"], b["mode"], b["ce"], b["precursor_mz"])))(encode(model, b)),
        dynamic=False)
    nspec = np.zeros((2, 2))
    ll_check = []
    for bi, batch in enumerate(loader):
        owner = batch["owner"].numpy()
        n_s = int(batch["n_spectra"])
        buf = batch["buf"].to(dev, non_blocking=True)
        b = {k: v.long() if k in INDEX_FIELDS else v for k, v in shape.views(buf).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            o = fn(b)
        peak_ll = o["peak_ll"]
        ps = b["peak_spec"]
        nq = int((ps < n_s).sum())
        ps_np = ps[:nq].cpu().numpy()
        first = np.searchsorted(ps_np, np.arange(n_s))
        j = np.arange(nq) - first[ps_np]
        q_of = unit_q[owner[ps_np]]
        c_of = CAT[q_of, j]
        assert (c_of >= 0).all()
        h_of = HALF[q_of]
        t_of = unit_truth[owner[ps_np]]
        wu = unit_w[owner[ps_np]]
        base = (b["peak_w"][:nq] * peak_ll[:nq])
        for h in range(2):
            for ci in range(len(CATS)):
                for ki, kind in enumerate(KINDS):
                    m = (h_of == h) & (c_of == ci) & (t_of == (kind == "t"))
                    if not m.any():
                        continue
                    coef = torch.as_tensor(np.where(m, wu, 0.0), device=dev, dtype=torch.float32)
                    L = (base * coef).sum()
                    gs = torch.autograd.grad(L, params, retain_graph=True, allow_unused=True)
                    acc[h, ci, ki] += torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1).float()
                                                 for g, p in zip(gs, params, strict=True)])
        for h in range(2):
            nspec[h, 0] += float(((HALF[unit_q[owner]] == h) & unit_truth[owner]).sum())
            nspec[h, 1] += float(((HALF[unit_q[owner]] == h) & ~unit_truth[owner]).sum())
        ll_c = o["spec_ll"][:n_s].detach().float().clone()
        o = peak_ll = base = gs = L = None  # drop the retained graph
        if bi < 1:  # parity vs the eager model forward, after the retained graph is freed
            torch.cuda.empty_cache()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                ref = model._forward_tensor(shape.views(buf))
            dd = (ref["spec_ll"][:n_s].float() - ll_c).abs()
            ll_check.append([float(dd.max()), float(dd.median()), float(dd.quantile(.99))])
            del ref
        if bi % 10 == 0:
            print(f"batch {bi}/{len(ds)} {time.time() - t0:.0f}s check={ll_check}", flush=True)
    # Cross-half and within-half inner-product matrices per parameter group (8 x 8: category x kind).
    V = acc.view(2, len(CATS) * len(KINDS), NP)
    res = {"cats": CATS, "kinds": KINDS, "n_spectra_half_truth_iso": nspec.tolist(), "groups": {}, "check": ll_check,
           "queries": int(len(keep_q)), "units": int(u.height), "K": args.K}
    gidx = {}
    for n, a, z in zip(names, offs[:-1], offs[1:], strict=True):
        gidx.setdefault(group_of(n), []).append(torch.arange(int(a), int(z), device=dev))
    gidx = {g: torch.cat(v) for g, v in gidx.items()}
    gidx["all"] = torch.arange(NP, device=dev)
    for g, ix in gidx.items():
        A, B = V[0][:, ix].double(), V[1][:, ix].double()
        res["groups"][g] = {"cross": (0.5 * (A @ B.T + B @ A.T)).cpu().numpy().tolist(),
                            "within_A": (A @ A.T).cpu().numpy().tolist(), "within_B": (B @ B.T).cpu().numpy().tolist(),
                            "n_params": int(len(ix))}
    # Per Muon matrix: orthogonalised half-A truth direction against half-B gradients (and A<->B swapped).
    hidden = {id(p) for p in hidden_matrices(model)}
    mres = {}
    for n, p, a, z in zip(names, params, offs[:-1], offs[1:], strict=True):
        if id(p) not in hidden or p.dim() != 2:
            continue
        sl = slice(int(a), int(z))
        GA = acc[0, :, :, sl].reshape(len(CATS), len(KINDS), *p.shape)
        GB = acc[1, :, :, sl].reshape(len(CATS), len(KINDS), *p.shape)
        row = {}
        for name, X, Y in (("A->B", GA, GB), ("B->A", GB, GA)):
            O = msign(X[:, 0].sum(0))
            row[name] = [[float((O * Y[ci, ki]).sum()) for ki in range(len(KINDS))] for ci in range(len(CATS))]
            Gt, Gi = X[:, 0].sum(0), X[:, 1].sum(0)
            sv_t = svdvals(Gt)
            sv_c = svdvals(Gt - Gi)
            pr = lambda s: float(s.square().sum().square() / s.square().square().sum()) if s.abs().sum() > 0 else None  # noqa: E731
            row[f"{name}_participation_truth_grad"] = pr(sv_t)
            row[f"{name}_participation_contrast_grad"] = pr(sv_c)
        D = (GA[:, 0].sum(0) - GB[:, 0].sum(0)).double()
        sd = svdvals(D)
        row["participation_half_difference(noise)"] = float(sd.square().sum().square() / sd.square().square().sum()) if sd.sum() > 0 else None
        row["group"] = group_of(n)
        mres[n] = row
    res["muon_matrices"] = mres
    res["seconds"] = time.time() - t0
    (out / "grad.json").write_text(json.dumps(res))
    print("done", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
