"""Fingerprint-bit training frequency against fingerprint-table row updates (CPU, chunked bincounts).

Frequency: entries per bit over training owner structures (corpus rows not held out) and the whole
same-formula decoy table (the decoys trained against; a slight overcount: held-out owners' decoys).

    uv run python scripts/weight_space/inverse_fpfreq.py
"""
import json
import numpy as np
from inverse_common import OUT, ROOT

def counts(path, rows=None):
    idx = np.load(path / "idx.npy", mmap_mode="r"); off = np.load(path / "off.npy")
    out = np.zeros(7168, np.int64)
    if rows is None:
        for a in range(0, len(idx), 50_000_000):
            out += np.bincount(np.asarray(idx[a:a + 50_000_000]).astype(np.int64), minlength=7168)
        return out, len(off) - 1
    keep = np.zeros(len(off) - 1, bool); keep[rows] = True
    ent = np.repeat(keep, np.diff(off))
    out += np.bincount(np.asarray(idx)[ent].astype(np.int64), minlength=7168)
    return out, int(keep.sum())

held = np.load(ROOT / "data/splits/train_excluded_mols.npy")
n_corpus = len(np.load(ROOT / "data/corpus/fp/off.npy")) - 1
train_rows = np.setdiff1d(np.arange(n_corpus), held)
own, n_own = counts(ROOT / "data/corpus/fp", train_rows)
dec, n_dec = counts(ROOT / "data/decoys/fp")
res = {"n_owner_structures": n_own, "n_decoy_rows": n_dec}
blocks = {"morgan": (0, 4096), "pair": (4096, 6144), "torsion": (6144, 7168)}
for name in ("mined8x", "frag"):
    dw = np.load(OUT / f"fp_row_dw_{name}.npy")
    r = {}
    for b, (a, z) in blocks.items():
        fo, fd, d = own[a:z] / n_own, dec[a:z] / n_dec, dw[a:z]
        lf = np.log10(fo + 1e-9)
        order = np.argsort(fo)
        q = np.array_split(order, 10)
        r[b] = {"spearman_dw_vs_owner_freq": float(np.corrcoef(np.argsort(np.argsort(fo)), np.argsort(np.argsort(d)))[0, 1]),
                "owner_freq_decile_median": [float(np.median(fo[i])) for i in q],
                "dw_by_owner_freq_decile": [float(np.median(d[i])) for i in q],
                "bits_owner_freq_lt_1e-4": int((fo < 1e-4).sum()), "bits_owner_freq_lt_1e-5": int((fo < 1e-5).sum()),
                "bits_zero_owner": int((own[a:z] == 0).sum()), "bits_zero_both": int(((own[a:z] == 0) & (dec[a:z] == 0)).sum())}
    res[name] = r
np.save(OUT / "fp_bit_owner_freq.npy", own / n_own)
(OUT / "fpfreq.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
