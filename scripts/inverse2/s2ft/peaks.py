"""Per-library peak counts, sqrt-intensity share past the top-K cut, token cost at K, and explained_share, over
f844f216's training spectra (not held, high-res). CPU, seconds."""
import numpy as np, polars as pl
from casmi.spectra import SpectrumStore, LIBS
s = SpectrumStore()
held = np.load("/home/marvin/Documents/repositories/casmi/data/tmp/bench_20261120/refit/whole-source-v2/inverse-prepared/splits/train_excluded_spectra.npy")
n = len(s.lib_id); train = np.ones(n, bool); train[held] = False; train &= s.high_res.astype(bool)
cnt = np.diff(s.peak_off)
ex = pl.read_parquet("/home/marvin/Documents/repositories/casmi/data/corpus/explained_share.parquet")
e = np.full(n, np.nan); e[ex["row"].to_numpy()] = ex["explained"].to_numpy()
rows = []
for lib in np.unique(s.lib_id):
    for scope, m in (("train", train & (s.lib_id == lib)), ("held", ~train & (s.lib_id == lib) & s.high_res.astype(bool))):
        idx = np.flatnonzero(m)
        if len(idx) < 50: continue
        c = cnt[idx]
        # share of sqrt intensity beyond top-128 / top-256, on a sample of dense spectra
        dense = idx[c > 128]; samp = dense[np.random.default_rng(0).permutation(len(dense))[:3000]]
        lost = {128: [], 256: []}
        for i in samp:
            w = np.sqrt(np.sort(np.asarray(s.intensity[s.peak_off[i]:s.peak_off[i+1]], np.float64))[::-1]); t = w.sum()
            for k in lost: lost[k].append(w[k:].sum() / t if t > 0 else 0)
        ee = e[idx]
        rows.append(dict(lib=LIBS[lib], scope=scope, spectra=len(idx), med_peaks=float(np.median(c)), p90=float(np.percentile(c, 90)),
                         over128=float((c > 128).mean()), tok128=int(np.minimum(c, 128).sum() + len(c)), tok256=int(np.minimum(c, 256).sum() + len(c)),
                         tok512=int(np.minimum(c, 512).sum() + len(c)), tokall=int(c.sum() + len(c)),
                         lost128_dense=float(np.mean(lost[128])) if lost[128] else 0.0, lost256_dense=float(np.mean(lost[256])) if lost[256] else 0.0,
                         E_med=float(np.nanmedian(ee)) if np.isfinite(ee).any() else np.nan, E_lt6=float(np.nanmean(ee < .6)) if np.isfinite(ee).any() else np.nan,
                         E_lt8=float(np.nanmean(ee < .8)) if np.isfinite(ee).any() else np.nan))
d = pl.DataFrame(rows).sort("spectra", descending=True)
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(250)
print(d)
t = d.filter(pl.col("scope") == "train")
print("train tokens K128/256/512/all:", [int(t[c].sum()) for c in ("tok128", "tok256", "tok512", "tokall")])
d.write_parquet("/home/marvin/Documents/repositories/casmi/data/tmp/inverse2_20261121/s2design/peaks.parquet")
