"""The token's shift in embedding space: is the served inverse's qtof - timstof change common to every spectrum (a
query-independent structure preference: it adds <z_mol(c), u> to every query alike), or does it depend on the
spectrum (calibration)? ABLATIONS 2026-11-22, the structure-or-calibration entry, revised after its red team.

The inverse's score is scale * <z_mol(c), e(s)> with e(s) the unit spectrum embedding, so a query's qtof - timstof
score change is scale * <z_mol(c), d_q>, d_q = mean over its spectra of e_qtof(s) - e_timstof(s). This embeds every
query spectrum of the 2,749 (W1's v3_frag, CPU, as `score_joint` encodes them: `encode_query_spectra`) under
timstof, qtof, orbitrap and unknown and reads:
  A. the common part: cosines between the pools' mean shifts u_P; the share of np's sum ||d_q||^2 that the other
     pools' mean shift u_other explains (1 - sum ||d_q - u_other||^2 / sum ||d_q||^2), and along its direction;
  B. the spectrum part: per spectrum, ||d_s|| and cos(d_s, u_other) against clipped peak count, intensity entropy,
     precursor m/z and adduct (R^2 within each pool); a linear map from those statistics to d_s fit on e180 and pub
     spectra and applied to np's (does it explain np's shift beyond the constant u_other?); and u_e180 reweighted to
     np's clipped-peak and entropy histogram;
  C. the shift vectors for `token_counterfactual.py` (GPU), which rescores np's shortlist under timstof plus each:
     u_other, u_np, and the statistics map's per-spectrum prediction.
usage: token_shift.py OUT_DIR"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.inverse.data import spectrum_peaks
from casmi.inverse.score import encode_query_spectra, load_inverse
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

D = Path("/home/marvin/Documents/repositories/casmi/data")
CKPT = D.parent / "runs/inverse/v3_frag/best.pt"
ROSTER = D / "tmp/inverse2_20261121/shortlist/roster.parquet"
QUERIES = D / "tmp/ranker_20261121/queries.parquet"
DOMAINS = ("timstof", "qtof", "orbitrap", "unknown")
RIDGE = 1.0


def stats(spectra: SpectrumStore, ids: np.ndarray, max_peaks: int) -> np.ndarray:
    """(clipped peak count, intensity entropy of the read peaks, precursor m/z) per spectrum."""
    out = np.zeros((len(ids), 3))
    for k, s in enumerate(ids):
        _, inten = spectrum_peaks(spectra, int(s), max_peaks)
        p = inten / inten.sum()
        out[k] = len(inten), float(-(p * np.log(p)).sum()), float(spectra.precursor_mz[s])
    return out


def design(st: np.ndarray, adduct: np.ndarray, top: np.ndarray) -> np.ndarray:
    cols = [np.log(st[:, 0]), st[:, 1], np.log(st[:, 2])]
    cols += [(adduct == a).astype(float) for a in top]
    return np.column_stack([np.ones(len(st)), *cols])


def r2_rows(y: np.ndarray, p: np.ndarray) -> float:
    """1 - SSE / SS about zero (the shift's whole energy), over vectors or scalars."""
    return round(float(1 - ((y - p) ** 2).sum() / (y ** 2).sum()), 4)


def r2_scalar(y: np.ndarray, X: np.ndarray) -> float:
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return round(float(1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 4)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    roster_q = pl.read_parquet(ROSTER, columns=["qid"])["qid"].unique()
    queries = (read_queries(D / "splits/queries.parquet").filter(pl.col("qid").is_in(roster_q.implode()))
               .select(pl.col("qid").cast(pl.UInt32), "spectra")
               .join(pl.read_parquet(QUERIES, columns=["qid", "pool", "family"]).with_columns(pl.col("qid").cast(pl.UInt32)),
                     on="qid"))
    rows = queries.explode("spectra").with_row_index("row")
    ids = rows["spectra"].to_numpy().astype(np.int64)
    store = SpectrumStore()
    model, cfg = load_inverse(CKPT, torch.device("cpu"), "unknown")
    emb = {}
    with torch.no_grad():
        for d in DOMAINS:
            model.spec.condition_domain_as(d)
            emb[d] = encode_query_spectra(model, store, ids, cfg["max_peaks"], torch.device("cpu"))[0].numpy()
            print(d, emb[d].shape, flush=True)
    st = stats(store, ids, cfg["max_peaks"])
    adduct = store.adduct_id[ids].astype(np.int64)
    pool = rows["pool"].to_numpy()
    qrow = rows["qid"].to_numpy()
    np.savez(out / "embeddings.npz", spec_ids=ids, qid=qrow, **emb, stats=st, adduct=adduct)
    ds = emb["qtof"] - emb["timstof"]  # per spectrum
    # per query: the mean over its spectra (what inv_mean reads)
    uq, inv = np.unique(qrow, return_inverse=True)
    counts = np.bincount(inv)
    dq = np.stack([np.bincount(inv, ds[:, j]) for j in range(ds.shape[1])], 1) / counts[:, None]
    qpool = pl.DataFrame({"qid": uq}).join(queries.select("qid", "pool"), on="qid", how="left")["pool"].to_numpy()
    u = {p: dq[qpool == p].mean(0) for p in ("np", "e180", "pub")}
    u["other"] = dq[qpool != "np"].mean(0)
    report = {"spectra": len(ids), "queries": len(uq),
              "pool_shift_norm": {p: round(float(np.linalg.norm(v)), 4) for p, v in u.items()},
              "pool_mean_shift_energy": {p: round(float((dq[qpool == p] ** 2).sum(1).mean()), 4)
                                         for p in ("np", "e180", "pub")}}
    # A. the common part
    report["A_cos"] = {"np_e180": cos(u["np"], u["e180"]), "np_pub": cos(u["np"], u["pub"]),
                       "e180_pub": cos(u["e180"], u["pub"]), "np_other": cos(u["np"], u["other"])}
    report["A_common_share_within_pool"] = {
        p: round(float((u[p] ** 2).sum() / (dq[qpool == p] ** 2).sum(1).mean()), 4) for p in ("np", "e180", "pub")}
    dnp = dq[qpool == "np"]
    unit = u["other"] / np.linalg.norm(u["other"])
    report["A_np_explained_by_u_other"] = {
        "as_vector": r2_rows(dnp, np.broadcast_to(u["other"], dnp.shape)),
        "best_scaled_along_direction": round(float(((dnp @ unit) ** 2).sum() / (dnp ** 2).sum()), 4),
        "by_u_e180": r2_rows(dnp, np.broadcast_to(u["e180"], dnp.shape)),
        "by_u_pub": r2_rows(dnp, np.broadcast_to(u["pub"], dnp.shape)),
        "mean_cos_dq_u_other": round(float(np.mean(dnp @ unit / np.linalg.norm(dnp, axis=1))), 4)}
    # B. the spectrum part
    top = np.array([a for a, _ in sorted(zip(*np.unique(adduct, return_counts=True)), key=lambda x: -x[1])[:4]])
    X = design(st, adduct, top)
    norm_s = np.linalg.norm(ds, axis=1)
    cos_s = ds @ unit / np.maximum(norm_s, 1e-12)
    report["B_stats_by_pool"] = {}
    for p in ("np", "e180", "pub"):
        m = pool == p
        report["B_stats_by_pool"][p] = {
            "r2_norm": r2_scalar(norm_s[m], X[m]), "r2_cos_u_other": r2_scalar(cos_s[m], X[m]),
            "clipped_peaks_median": float(np.median(st[m, 0])), "entropy_median": round(float(np.median(st[m, 1])), 4),
            "norm_median": round(float(np.median(norm_s[m])), 4),
            "spearman_norm_peaks": round(float(pl.DataFrame({"a": norm_s[m], "b": st[m, 0]})
                                                .select(pl.corr("a", "b", method="spearman")).item()), 4)}
    # a ridge map from statistics to the shift, fit on e180 and pub spectra, applied to np's
    fit = pool != "np"
    Xf = X[fit]
    W = np.linalg.solve(Xf.T @ Xf + RIDGE * np.eye(X.shape[1]), Xf.T @ ds[fit])
    pred = X @ W
    m = pool == "np"
    report["B_np_spectrum_shift"] = {
        "r2_constant_u_other_spectra": r2_rows(ds[m], np.broadcast_to(ds[fit].mean(0), ds[m].shape)),
        "r2_stats_map_from_other_pools": r2_rows(ds[m], pred[m]),
        "r2_stats_map_in_pool_fit": r2_rows(ds[fit], pred[fit])}
    # u_e180 at np's statistics: reweight e180 spectra to np's (clipped peaks x entropy) histogram
    pb = np.quantile(st[m, 0], np.linspace(0, 1, 9)[1:-1])
    eb = np.quantile(st[m, 1], [1 / 3, 2 / 3])
    cell = np.digitize(st[:, 0], pb) * 3 + np.digitize(st[:, 1], eb)
    e = pool == "e180"
    target = np.bincount(cell[m], minlength=27) / m.sum()
    have = np.bincount(cell[e], minlength=27)
    w = np.where(have[cell[e]] > 0, target[cell[e]] / np.maximum(have[cell[e]], 1), 0.0)
    u_matched = (ds[e] * w[:, None]).sum(0) / w.sum()
    u_np_spec = ds[m].mean(0)
    report["B_e180_matched_to_np_stats"] = {
        "cos_np": cos(u_np_spec, u_matched), "cos_np_unmatched": cos(u_np_spec, ds[e].mean(0)),
        "norm_matched": round(float(np.linalg.norm(u_matched)), 4), "norm_np": round(float(np.linalg.norm(u_np_spec)), 4),
        "np_mass_in_cells_e180_covers": round(float(target[have > 0].sum()), 4),
        "r2_np_by_u_matched": r2_rows(ds[m], np.broadcast_to(u_matched, ds[m].shape))}
    # C. shifts for the GPU counterfactual: per np spectrum
    np_ids = ids[m]
    np.savez(out / "shifts.npz", spec_ids=np_ids, u_other=np.broadcast_to(u["other"], (m.sum(), ds.shape[1])),
             u_np=np.broadcast_to(u["np"], (m.sum(), ds.shape[1])), u_e180_matched=np.broadcast_to(u_matched, (m.sum(), ds.shape[1])),
             stats_map=pred[m], full=ds[m])
    (out / "shift.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    print(usage.process(), flush=True)
