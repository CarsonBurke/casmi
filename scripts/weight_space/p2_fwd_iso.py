"""Phase-2 fwd GPU probe 1: score every population spectrum against its true molecule and its same-formula corpus
isomers with frozen forward v2 (BF16 autocast, compiled encode/head), exporting per-peak likelihood terms for every
unit and fragment-level prior/posterior masses with fragment descriptors for the true molecules.

    mlq submit --memory SIZE ... -- uv run python -m scripts.weight_space.p2_fwd_iso [--K 16]

Outputs data/tmp/weight_space_20261108/phase2/fwd/iso/: units.parquet, unit_out.npz, peaks.npz, pairs.npz,
spec_items.npz, cond.npz, summary.json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from casmi.cuda_graph import use_expandable_segments
from casmi.forward.data import ITEMS, item_costs
from casmi.forward.model import INDEX_FIELDS
from casmi.forward.score import PackedItems, load_model
from casmi.forward.train import fit_batch_shape, make_collator
from casmi.molstore import MolStore
from casmi.spectra import SpectrumStore
from scripts.weight_space.forward_probe import encode
from scripts.weight_space.p2_fwd_common import CKPT, OUT, ROOT, head_full, populations


def _stats(a: torch.Tensor, b: torch.Tensor) -> list[float]:
    d = (a.float() - b.float()).abs()
    return [float(d.max()), float(d.median()), float(d.quantile(.99))]


def parity(model, store, sp, cfg, U, dev) -> dict:
    """On one small batch (the full batch's eager forward does not fit beside nothing else): the eager
    re-expression (encode + head_full) against the model's own forward, and the compiled path against eager."""
    n_peaks = np.diff(sp.peak_off)
    costs = item_costs(store, n_peaks, [(m, s) for _, m, s in U], cfg.max_peaks)
    shape = fit_batch_shape(costs, cfg, 300_000)
    batch = next(iter(PackedItems(store, make_collator(sp, shape, cfg), U, costs)))
    n_s = int(batch["n_spectra"])
    views = shape.views(batch["buf"].to(dev))
    b = {k: v.long() if k in INDEX_FIELDS else v for k, v in views.items()}
    enc_c = torch.compile(lambda b: encode(model, b), dynamic=False)
    head_c = torch.compile(lambda b, E, c: head_full(model, b, E, c), dynamic=False)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        ref = model._forward_tensor(views)["spec_ll"][:n_s]
        cond = model.cond(b["adduct_id"], b["lib_id"], b["domain_id"], b["mode"], b["ce"], b["precursor_mz"])
        eager = head_full(model, b, encode(model, b), cond)["spec_ll"][:n_s]
        comp = head_c(b, enc_c(b), cond)["spec_ll"][:n_s]
    torch.cuda.empty_cache()
    return {"n_spectra": n_s, "eager_vs_model": _stats(eager, ref), "compiled_vs_eager": _stats(comp, eager),
            "compiled_vs_model": _stats(comp, ref), "mean_abs_spec_ll": float(ref.abs().mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--pair-budget", type=int, default=1_500_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N queries only")
    args = ap.parse_args()
    use_expandable_segments()
    out = OUT / "iso"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    units = populations(args.K)
    if args.limit:
        units = units.filter(units["query"] < args.limit)
    units.write_parquet(out / "units.parquet")
    print("units", units.height, units.group_by("pop", "truth").len().sort("pop", "truth").rows(), f"{time.time() - t0:.0f}s",
          flush=True)
    dev = torch.device("cuda")
    model, cfg = load_model(CKPT, dev)
    model.eval()
    sp = SpectrumStore()
    store = MolStore(ROOT / cfg.molstore)
    n_peaks = np.diff(sp.peak_off)
    U = [(int(u), int(m), [int(s)]) for u, m, s in units.select("unit", "mol", "spec").iter_rows()]
    costs = item_costs(store, n_peaks, [(m, s) for _, m, s in U], cfg.max_peaks)
    shape = fit_batch_shape(costs, cfg, args.pair_budget)
    collator = make_collator(sp, shape, cfg)
    ds = PackedItems(store, collator, U, costs)
    loader = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=2)
    print("batches", len(ds), shape, flush=True)
    truth_of_unit = units["truth"].to_numpy()
    n_units = units.height

    check = parity(model, store, sp, cfg, U[:400], dev)
    print("parity [max, median, q99] |spec_ll diff| (eager re-expression vs model, compiled vs eager):", check, flush=True)
    enc_c = torch.compile(lambda b: encode(model, b), dynamic=False)
    head_c = torch.compile(lambda b, E, c: head_full(model, b, E, c), dynamic=False)

    U_ll = np.full(n_units, np.nan)
    U_t = np.full(n_units, np.nan)
    U_expl = np.full(n_units, np.nan)
    U_nslot = np.zeros(n_units, np.int32)
    U_nrow = np.zeros(n_units, np.int32)
    PK = {k: [] for k in ("unit", "j", "peak_ll", "dens", "pi", "w")}
    PR = {k: [] for k in ("unit", "prior", "obs", "logp", "cuts", "n_in", "mol_atoms", "ring_cut", "arom_cut", "double_cut",
                          "conj_cut", "het_in", "het_out", "mult", "fC", "fH", "fN", "fO", "fP", "fS", "fX")}
    SI = {"unit": [], "prior": [], "obs": []}
    CO = {"unit": [], "cond": [], "gamma_abs": []}
    for bi, batch in enumerate(loader):
        owner = batch["owner"].numpy()
        n_s = int(batch["n_spectra"])
        buf = batch["buf"].to(dev, non_blocking=True)
        views = shape.views(buf)
        b = {k: v.long() if k in INDEX_FIELDS else v for k, v in views.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            E = enc_c(b)
            cond = model.cond(b["adduct_id"], b["lib_id"], b["domain_id"], b["mode"], b["ce"], b["precursor_mz"])
            o = head_c(b, E, cond)
            # per unit
            U_ll[owner] = o["spec_ll"][:n_s].double().cpu().numpy()
            U_t[owner] = o["t"][:n_s].double().cpu().numpy()
            ps = b["peak_spec"]
            real_peak = ps < n_s
            nq = int(real_peak.sum())
            ps_r = ps[:nq]
            pn = torch.sigmoid(o["peak_items"][:nq] - (torch.nn.functional.logsigmoid(o["t"])[ps_r] - b["log_range"][ps_r]))
            expl = torch.zeros(n_s, device=dev, dtype=torch.float64).index_add_(0, ps_r, (b["peak_w"][:nq] * pn).double())
            U_expl[owner] = expl.cpu().numpy()
            row_spec = b["row_spec"]
            pair_row = b["pair_row"]
            pair_spec = row_spec[pair_row]
            real_pair = pair_spec < n_s
            U_nslot[owner] = torch.bincount(pair_spec[real_pair], minlength=n_s)[:n_s].cpu().numpy()
            U_nrow[owner] = torch.bincount(row_spec[row_spec < n_s], minlength=n_s)[:n_s].cpu().numpy()
            # per peak
            ps_np = ps_r.cpu().numpy()
            first = np.searchsorted(ps_np, np.arange(n_s))
            PK["unit"].append(owner[ps_np].astype(np.int32))
            PK["j"].append((np.arange(nq) - first[ps_np]).astype(np.int16))
            PK["peak_ll"].append(o["peak_ll"][:nq].float().cpu().numpy())
            PK["dens"].append(o["dens"][:nq].float().cpu().numpy())
            PK["pi"].append(o["pi_peak"][:nq].float().cpu().numpy())
            PK["w"].append(b["peak_w"][:nq].float().cpu().numpy())
            # truth-only fragment-level exports
            tspec = torch.zeros(b["spec_mol"].shape[0], dtype=torch.bool, device=dev)
            tspec[:n_s] = torch.as_tensor(truth_of_unit[owner], device=dev)
            sel = real_pair & tspec[pair_spec.clamp(max=tspec.shape[0] - 1)]
            idx = torch.nonzero(sel).squeeze(1)
            fs = b["pair_frag"][idx]
            prior = o["prior_pj"][idx]
            obs = o["obs_pj"][idx]
            cuts = b["frag_cuts"][fs]
            cb = b["frag_cut_bonds"][fs]
            valid = cb >= 0
            bf = b["bond_feat"][cb.clamp(min=0)]
            a_in = E["a_in"][fs]
            bt = b["bond_tok"][cb.clamp(min=0)]
            a_out = bt.sum(-1) - a_in
            el = b["tok_feat"][:, 0]
            het = lambda a: ((el[a] > 1) & valid).sum(1)  # noqa: E731  (element 0 C, 1 H)
            fv = b["formula_vec"][b["frag_formula"][fs]].long()
            cnt = torch.zeros(row_spec.shape[0], device=dev).index_add_(0, pair_row, torch.ones_like(pair_row, dtype=torch.float32))
            spec_of = pair_spec[idx]
            PR["unit"].append(owner[spec_of.cpu().numpy()].astype(np.int32))
            P_ = prior.sum(1)
            PR["prior"].append(P_.float().cpu().numpy())
            PR["obs"].append(obs.sum(1).float().cpu().numpy())
            PR["logp"].append(torch.log(P_.double()).float().cpu().numpy())
            PR["cuts"].append(cuts.to(torch.int8).cpu().numpy())
            PR["n_in"].append(E["n_in"][fs, 0].to(torch.int16).cpu().numpy())
            PR["mol_atoms"].append(b["mol_atoms"][b["frag_mol"][fs]].to(torch.int16).cpu().numpy())
            for name, m in (("ring_cut", bf[..., 2] == 1), ("arom_cut", bf[..., 0] == 4), ("double_cut", bf[..., 0] == 2),
                            ("conj_cut", bf[..., 1] == 1)):
                PR[name].append((m & valid).sum(1).to(torch.int8).cpu().numpy())
            PR["het_in"].append(het(a_in).to(torch.int8).cpu().numpy())
            PR["het_out"].append(het(a_out).to(torch.int8).cpu().numpy())
            PR["mult"].append(cnt[pair_row[idx]].to(torch.int16).cpu().numpy())
            for k, col in (("fC", 0), ("fH", 1), ("fN", 2), ("fO", 3), ("fP", 4), ("fS", 5)):
                PR[k].append(fv[:, col].to(torch.int16).cpu().numpy())
            PR["fX"].append(fv[:, 6:10].sum(1).to(torch.int16).cpu().numpy())
            # per truth spectrum (n_cuts x item) prior / observed masses
            key = spec_of * 4 + cuts.long()
            Sb = b["spec_mol"].shape[0]
            ap_ = torch.zeros(Sb * 4, ITEMS, device=dev).index_add_(0, key, prior.float())
            ao_ = torch.zeros(Sb * 4, ITEMS, device=dev).index_add_(0, key, obs.float())
            ts = torch.nonzero(tspec[:n_s]).squeeze(1)
            SI["unit"].append(owner[ts.cpu().numpy()].astype(np.int32))
            SI["prior"].append(ap_.view(Sb, 4, ITEMS)[ts].cpu().numpy().astype(np.float32))
            SI["obs"].append(ao_.view(Sb, 4, ITEMS)[ts].cpu().numpy().astype(np.float32))
            CO["unit"].append(owner[ts.cpu().numpy()].astype(np.int32))
            CO["cond"].append(o["cond"][ts].float().cpu().numpy().astype(np.float16))
            CO["gamma_abs"].append(torch.tanh(o["gamma"][ts].float()).abs().mean(1).cpu().numpy())
        if bi % 5 == 0:
            print(f"batch {bi}/{len(ds)} {time.time() - t0:.0f}s check={check}", flush=True)
    np.savez(out / "unit_out.npz", spec_ll=U_ll, t=U_t, explained=U_expl, n_slot=U_nslot, n_row=U_nrow)
    np.savez(out / "peaks.npz", **{k: np.concatenate(v) for k, v in PK.items()})
    np.savez(out / "pairs.npz", **{k: np.concatenate(v) for k, v in PR.items()})
    np.savez(out / "spec_items.npz", **{k: np.concatenate(v) for k, v in SI.items()})
    np.savez(out / "cond.npz", **{k: np.concatenate(v) for k, v in CO.items()})
    summ = {"parity_abs_spec_ll": check, "seconds": time.time() - t0, "batches": len(ds),
            "shape": vars(shape), "units": units.height, "nan_units": int(np.isnan(U_ll).sum())}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
