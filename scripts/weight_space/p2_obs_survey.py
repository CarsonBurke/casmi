"""Phase-2 obs: what spectrum preprocessing keeps, drops and distorts, by population (CPU only).

Populations (spectrum store rows): training-eligible spectra by (library, domain) stratum (sampled), the
validation split, the eval pools' query spectra (np / e180 / pub, `data/splits/queries.parquet`), the
enveda-np-examples held-out proxy (npx) and the visible test placeholder (`data/test`, verbatim enveda-180).

Per spectrum: raw peak count (competition file, before cleaning), cleaned count (<= 512), what the model's
top-128 cap drops (linear and sqrt intensity mass, peaks annotatable by the true formula), base-peak and
precursor-peak statistics, intensity profile, m/z precision, CE; per peak: best subformula mass error
(signed ppm) against the true formula and against a background (another spectrum's peaks).

    CUDA_VISIBLE_DEVICES= uv run python -m scripts.weight_space.p2_obs_survey
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.inverse.annotate import A_ERR, A_MATCHED, A_MATCHES, N_ANN, annotate, formula_counts, ion_deltas
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/weight_space_20261108/phase2/obs"
CAP = 128
PER_STRATUM = 2500
SEED = 20261108


def populations(store: SpectrumStore) -> dict[str, np.ndarray]:
    m = store.meta
    excl_mol = np.load(ROOT / "data/splits/train_excluded_mols.npy")
    excl_spec = np.load(ROOT / "data/splits/train_excluded_spectra.npy")
    val = np.load(ROOT / "data/splits/val_spectra.npy")
    elig = m.select(((pl.col("adduct_id") >= 0) & (pl.col("n_peaks") >= 2) & (pl.col("ppm").abs() <= 20)
                     & pl.col("high_res")).fill_null(False)).to_series().to_numpy()
    train = elig & ~np.isin(store.mol_id, excl_mol)
    train[excl_spec] = False
    train[val] = False
    rng = np.random.default_rng(SEED)
    pops: dict[str, np.ndarray] = {}
    lib, dom = m["lib"].to_numpy(), m["domain"].to_numpy()
    keys = pl.DataFrame({"lib": lib[train], "domain": dom[train]}).group_by("lib", "domain").len()
    for lb, dm, n in keys.iter_rows():
        if n < 500:
            continue
        idx = np.flatnonzero(train & (lib == lb) & (dom == dm))
        pops[f"train|{lb}|{dm}"] = np.sort(rng.choice(idx, min(PER_STRATUM, len(idx)), replace=False))
    v = val[elig[val]]
    pops["val"] = np.sort(rng.choice(v, min(4000, len(v)), replace=False))
    q = pl.read_parquet(ROOT / "data/splits/queries.parquet")
    for pool in ("np", "e180", "pub"):
        s = np.unique(np.concatenate(q.filter(pl.col("pool") == pool)["spectra"].to_list()))
        pops[f"pool|{pool}"] = s
    npx = elig & np.isin(store.mol_id, excl_mol) & (lib == "enveda-np-examples")
    pops["npx"] = np.flatnonzero(npx)
    return pops


def raw_counts(rows: np.ndarray) -> dict[int, tuple[int, int, float, float]]:
    """Raw competition rows -> (raw peaks, peaks <= precursor + 2 Da with positive intensity, raw sum of
    intensity of the valid peaks, of the strongest 512 of them)."""
    want = np.zeros(2_600_000, bool)
    want[rows] = True
    pf = pq.ParquetFile(ROOT / "data/raw/competition/train.parquet")
    out, base = {}, 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"])
        n = t.num_rows
        sel = np.flatnonzero(want[base:base + n])
        if len(sel):
            mzl = t.column("ms2_mzs").combine_chunks()
            inl = t.column("ms2_normalized_intensities").combine_chunks()
            off = mzl.offsets.to_numpy()
            mzv = mzl.values.to_numpy(zero_copy_only=False)
            inv = inl.values.to_numpy(zero_copy_only=False)
            prec = t.column("precursor_mz").to_numpy()
            for j in sel:
                a, b = off[j], off[j + 1]
                mz, it = mzv[a:b], inv[a:b]
                ok = (it > 0) & np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (mz <= prec[j] + 2.0)
                iv = np.sort(it[ok])[::-1]
                out[base + j] = (int(b - a), int(ok.sum()), float(iv.sum()), float(iv[:512].sum()))
        base += n
    return out


def spectrum_stats(store: SpectrumStore, s: int, formula: np.ndarray | None, bg_formula: np.ndarray | None) -> dict:
    mz, it = store.peaks(s)
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    n = len(mz)
    prec = float(store.precursor_mz[s])
    order = np.argsort(-it, kind="stable")
    kept = np.zeros(n, bool)
    kept[order[:CAP]] = True
    sq = np.sqrt(it / it.max()) if n else it
    tol = max(20e-6 * prec, 0.002)
    near_prec = np.abs(mz - prec) <= tol
    ce = store.ce[s]
    ce_known = ce[np.isfinite(ce)]
    d = {"n": n, "lin_drop": float(it[~kept].sum() / it.sum()) if n else 0.0,
         "sqrt_drop": float(sq[~kept].sum() / sq.sum()) if n else 0.0,
         "base_is_prec": bool(n and near_prec[np.argmax(it)]),
         "prec_int": float(it[near_prec].max()) if near_prec.any() else 0.0,
         "above_prec": int((mz > prec + tol).sum()),
         "frac_lt1pct": float((it < 0.01).mean()) if n else 0.0,
         "min_int": float(it.min()) if n else np.nan,
         "entropy": float(-(p := it / it.sum()) @ np.log(p)) if n else 0.0,
         "dec4": float(np.mean(np.abs(mz * 1e4 - np.round(mz * 1e4)) < 1e-3)) if n else np.nan,
         "dec3": float(np.mean(np.abs(mz * 1e3 - np.round(mz * 1e3)) < 1e-3)) if n else np.nan,
         "n_ce": int(len(ce_known)), "ce_mean": float(ce_known.mean()) if len(ce_known) else np.nan,
         "prec": prec}
    if formula is not None and n:
        a = int(store.adduct_id[s])
        deltas = ion_deltas(int(store.adducts.charge[a]), float(store.adducts.carrier_mass[a]))
        frag = ~near_prec & (mz < prec - tol)
        for tag, tp in (("", 20.0), ("_5ppm", 5.0)):
            ann = np.zeros((n, N_ANN), np.int16)
            annotate(formula, mz, deltas, ann, tp, 0.002 if tp == 20.0 else 0.0005)
            matched = ann[:, A_MATCHED] == 1
            d |= {f"ann_kept{tag}": float(matched[kept & frag].mean()) if (kept & frag).any() else np.nan,
                  f"ann_drop{tag}": float(matched[~kept & frag].mean()) if (~kept & frag).any() else np.nan,
                  f"ann_int_kept{tag}": float(it[matched & kept & frag].sum()),
                  f"ann_int_drop{tag}": float(it[matched & ~kept & frag].sum())}
            if bg_formula is not None:
                bann = np.zeros((n, N_ANN), np.int16)
                annotate(bg_formula, mz, deltas, bann, tp, 0.002 if tp == 20.0 else 0.0005)
                bm = bann[:, A_MATCHED] == 1
                d |= {f"bg_kept{tag}": float(bm[kept & frag].mean()) if (kept & frag).any() else np.nan,
                      f"bg_drop{tag}": float(bm[~kept & frag].mean()) if (~kept & frag).any() else np.nan}
            if tag == "":
                uniq = matched & frag & (ann[:, A_MATCHES] == 1)
                d["_err"] = (ann[uniq, A_ERR] / 10.0).astype(np.float32)
                d["_err_mz"] = mz[uniq].astype(np.float32)
                d["_err_kept"] = kept[uniq]
                if bg_formula is not None:
                    d["_bg_err"] = (bann[bm & frag & (bann[:, A_MATCHES] == 1), A_ERR] / 10.0).astype(np.float32)
        d |= {"n_frag_kept": int((kept & frag).sum()), "n_frag_drop": int((~kept & frag).sum())}
    return d


def mixture_sigma(err: np.ndarray, half: float = 20.0, iters: int = 200) -> dict:
    """EM for err ~ pi N(mu, s^2) + (1 - pi) U(-half, half): the signal share, offset and width."""
    err = err[np.abs(err) <= half]
    if len(err) < 50:
        return {"n": int(len(err))}
    pi, mu, s = 0.7, float(np.median(err)), float(np.median(np.abs(err - np.median(err))) * 1.4826 + 0.1)
    for _ in range(iters):
        g = pi * np.exp(-0.5 * ((err - mu) / s) ** 2) / (s * np.sqrt(2 * np.pi))
        u = (1 - pi) / (2 * half)
        r = g / (g + u)
        pi = r.mean()
        mu = float((r * err).sum() / r.sum())
        s = float(np.sqrt((r * (err - mu) ** 2).sum() / r.sum()))
    return {"n": int(len(err)), "signal_share": float(pi), "offset_ppm": mu, "sigma_ppm": s}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    store = SpectrumStore()
    test = SpectrumStore(ROOT / "data/test/spectra_store")
    pops = populations(store)
    print({k: len(v) for k, v in pops.items()}, flush=True)
    structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "formula", "mass"])
    formula_of = np.zeros((int(structures["mol_id"].max()) + 1, formula_counts(["C"]).shape[1]), np.int16)
    formula_of[structures["mol_id"].to_numpy()] = formula_counts(structures["formula"].to_list())
    # Background formula of each structure: a random other formula within 2% of its mass (a null for annotation).
    by_mass = structures.sort("mass")
    bm_ids, bm_mass, bm_f = by_mass["mol_id"].to_numpy(), by_mass["mass"].to_numpy(), by_mass["formula"].to_numpy()
    bg_of = np.full(len(formula_of), -1, np.int64)
    rng0 = np.random.default_rng(SEED + 2)
    for k in range(len(bm_ids)):
        lo, hi = np.searchsorted(bm_mass, [bm_mass[k] * 0.98, bm_mass[k] * 1.02])
        for _ in range(8):
            j = int(rng0.integers(lo, hi))
            if bm_f[j] != bm_f[k]:
                bg_of[bm_ids[k]] = bm_ids[j]
                break
    spec_id = store.meta["spec_id"].to_numpy().astype(np.int64)  # store row -> competition-file row
    all_rows = np.unique(spec_id[np.concatenate(list(pops.values()))])
    raw = raw_counts(all_rows)
    print(f"raw counts {len(raw)} ({time.time() - t0:.0f}s)", flush=True)
    per_spec, errs, summary = [], {}, {}
    for name, rows in list(pops.items()) + [("test_placeholder", None)]:
        st = test if rows is None else store
        rows = np.arange(len(test)) if rows is None else rows
        e, ek, emz, be = [], [], [], []
        for s in rows.tolist():
            f = bf = None
            if st is store and int(st.adduct_id[s]) >= 0:
                f = formula_of[store.mol_id[s]]
                b = bg_of[store.mol_id[s]]
                bf = formula_of[b] if b >= 0 else None
            d = spectrum_stats(st, s, f, bf)
            if "_err" in d:
                e.append(d.pop("_err"))
                emz.append(d.pop("_err_mz"))
                ek.append(d.pop("_err_kept"))
            if "_bg_err" in d:
                be.append(d.pop("_bg_err"))
            if st is store and int(spec_id[s]) in raw:
                d["raw_n"], d["raw_valid"], tot, top = raw[int(spec_id[s])]
                d["cap512_lin_drop"] = 1 - top / tot if tot > 0 else 0.0
            d |= {"pop": name, "row": s, "lib": st.meta["lib"][s], "domain": st.meta["domain"][s],
                  "adduct": st.meta["adduct"][s], "mode": st.meta["mode"][s], "ppm_prec": st.meta["ppm"][s]}
            per_spec.append(d)
        if e:
            e, emz, ek = np.concatenate(e), np.concatenate(emz), np.concatenate(ek)
            errs[name] = {"err": e, "mz": emz, "kept": ek, "bg": np.concatenate(be) if be else np.zeros(0)}
            summary[name] = {"mix_all": mixture_sigma(e), "mix_kept": mixture_sigma(e[ek]),
                             "mix_drop": mixture_sigma(e[~ek]),
                             "mix_bg": mixture_sigma(errs[name]["bg"]) if len(errs[name]["bg"]) else {},
                             "abs_err_median": float(np.median(np.abs(e))),
                             "bg_abs_err_median": float(np.median(np.abs(errs[name]["bg"]))) if be else None}
        print(name, len(rows), f"{time.time() - t0:.0f}s", flush=True)
    df = pl.DataFrame(per_spec, infer_schema_length=None)
    df.write_parquet(OUT / "survey_spectra.parquet")
    np.savez_compressed(OUT / "survey_errors.npz", **{f"{k}|{f}": v[f] for k, v in errs.items() for f in v})
    (OUT / "survey_errors.json").write_text(json.dumps(summary, indent=1))
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
