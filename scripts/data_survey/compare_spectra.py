"""Measure how much of each parsed public spectral library is new relative to competition train.

    uv run python -I scripts/data_survey/compare_spectra.py --spectra <dir of parse_spectra outputs> \
        --train data/raw/competition/train.parquet --structures data/db/structures.parquet --out <json>

Per library: identity novelty (InChIKey first block absent from train), exact spectrum duplicates (hash of
peaks at 0.01 Da with relative intensity >= 1 %), and near duplicates (same identity and ion mode,
|precursor delta| <= 0.02 Da, cosine >= 0.9 on sqrt intensities in 0.01 Da bins with +-1 bin tolerance via
0.02 Da bins).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

BIN = 0.02
COS = 0.9
DPREC = 0.02


def peak_hash(mzs, its) -> str | None:
    if mzs is None or len(mzs) == 0:
        return None
    a = np.asarray(mzs, dtype=np.float64)
    b = np.asarray(its, dtype=np.float64)
    top = b.max() if b.size else 0.0
    if top <= 0:
        return None
    keep = np.sort(np.round(a[b / top >= 0.01], 2))
    return hashlib.blake2b(keep.tobytes(), digest_size=10).hexdigest()


def spec_matrix(mzs: list, its: list) -> sparse.csr_matrix:
    rows, cols, vals = [], [], []
    for i, (m, v) in enumerate(zip(mzs, its)):
        if m is None or len(m) == 0:
            continue
        m = np.asarray(m)
        v = np.sqrt(np.clip(np.asarray(v, dtype=np.float64), 0, None))
        b = np.floor(m / BIN).astype(np.int64)
        rows.append(np.full(b.size, i))
        cols.append(b)
        vals.append(v)
    if not rows:
        return sparse.csr_matrix((len(mzs), 1))
    r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    mat = sparse.csr_matrix((v, (r, c)), shape=(len(mzs), int(c.max()) + 1))
    mat.sum_duplicates()
    norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    norms[norms == 0] = 1
    return sparse.diags(1 / norms) @ mat


def mode_of(x: str | None) -> str | None:
    if not x:
        return None
    x = x.lower()
    return "positive" if x.startswith("p") or x.endswith("+") else "negative" if x.startswith("n") or x.endswith("-") else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spectra", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--structures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--libs", nargs="*")
    args = ap.parse_args()

    libs = args.libs or sorted(p.stem for p in args.spectra.glob("*.parquet"))
    ext = {lib: pl.read_parquet(args.spectra / f"{lib}.parquet") for lib in libs}
    ext_keys = pl.concat([d.select("ik14") for d in ext.values()]).drop_nulls().unique()["ik14"]

    train_ik = pl.scan_parquet(args.train).select("inchikey14").unique().collect()["inchikey14"]
    tr = (pl.scan_parquet(args.train)
          .filter(pl.col("inchikey14").is_in(ext_keys.implode()))
          .select("inchikey14", "ingest_lib", "ionization_mode", "precursor_mz", "ms2_mzs",
                  "ms2_normalized_intensities")
          .collect())
    print("train rows sharing an external identity", tr.height, flush=True)
    tr = tr.with_columns(mode=pl.col("ionization_mode").str.to_lowercase(),
                         h=pl.struct("ms2_mzs", "ms2_normalized_intensities").map_elements(
                             lambda s: peak_hash(s["ms2_mzs"], s["ms2_normalized_intensities"]), return_dtype=pl.String))
    train_hashes = set(tr["h"].drop_nulls().to_list())
    # Exact duplicates are looked up among train spectra of identities the libraries share.
    all_hash = train_hashes

    struct = (pl.scan_parquet(args.structures).filter(pl.col("ik14").is_in(ext_keys.implode()))
              .select("ik14", "in_pubchem", "in_coconut", "in_lotus").collect())
    tr_groups = {k: g for (k,), g in tr.group_by("inchikey14")}

    report = {}
    union_novel: set[str] = set()
    union_novel_np: set[str] = set()
    for lib, d in ext.items():
        d = d.with_columns(mode=pl.col("ion_mode").map_elements(mode_of, return_dtype=pl.String))
        d = d.with_columns(mode=pl.when(pl.col("mode").is_null())
                           .then(pl.col("adduct").map_elements(mode_of, return_dtype=pl.String)).otherwise("mode"))
        d = d.with_columns(h=pl.struct("mzs", "intensities").map_elements(
            lambda s: peak_hash(s["mzs"], s["intensities"]), return_dtype=pl.String))
        d = d.with_row_index("row")
        near = np.zeros(d.height, dtype=bool)
        near_lib: dict[str, int] = {}
        for (k,), g in d.filter(pl.col("ik14").is_in(train_ik.implode())).group_by("ik14"):
            t = tr_groups.get(k)
            if t is None:
                continue
            for mode in g["mode"].unique().to_list():
                ge = g.filter(pl.col("mode") == mode) if mode else g
                te = t.filter(pl.col("mode") == mode) if mode else t
                if te.height == 0:
                    continue
                me = spec_matrix(ge["mzs"].to_list(), ge["intensities"].to_list())
                mt = spec_matrix(te["ms2_mzs"].to_list(), te["ms2_normalized_intensities"].to_list())
                w = max(me.shape[1], mt.shape[1])
                me.resize((me.shape[0], w))
                mt.resize((mt.shape[0], w))
                cos = (me @ mt.T).toarray()
                pe = ge["precursor_mz"].to_numpy()
                pt = te["precursor_mz"].to_numpy()
                ok = np.abs(pe[:, None] - pt[None, :]) <= DPREC
                hit = (cos >= COS) & ok
                rows = ge["row"].to_numpy()
                any_hit = hit.any(axis=1)
                near[rows[any_hit]] = True
                libs_t = te["ingest_lib"].to_numpy()
                for i in np.flatnonzero(any_hit):
                    j = int(np.argmax(np.where(hit[i], cos[i], -1)))
                    near_lib[libs_t[j]] = near_lib.get(libs_t[j], 0) + 1
        d = d.with_columns(near_dup=pl.Series(near), exact_dup=pl.col("h").is_in(list(all_hash)),
                           novel_id=~pl.col("ik14").is_in(train_ik.implode()) & pl.col("ik14").is_not_null())
        ids = d.filter(pl.col("ik14").is_not_null())
        novel = ids.filter("novel_id")
        nk = set(novel["ik14"].unique().to_list())
        union_novel |= nk
        s = struct.filter(pl.col("ik14").is_in(list(nk)))
        npk = set(s.filter(pl.col("in_coconut") | pl.col("in_lotus"))["ik14"].to_list())
        union_novel_np |= npk
        pos = d.filter(pl.col("mode") == "positive")
        report[lib] = {
            "spectra": d.height,
            "spectra_with_identity": ids.height,
            "unique_ik14": ids["ik14"].n_unique(),
            "ik14_in_train": ids.filter(~pl.col("novel_id"))["ik14"].n_unique(),
            "novel_ik14": len(nk),
            "novel_ik14_in_coconut_or_lotus": len(npk),
            "novel_ik14_in_structure_db": s.height,
            "spectra_with_novel_ik14": novel.height,
            "exact_hash_dup_of_train": int(d["exact_dup"].sum()),
            "near_dup_of_train": int(d["near_dup"].sum()),
            "near_dup_by_train_lib": dict(sorted(near_lib.items(), key=lambda x: -x[1])),
            "known_id_not_near_dup": int(ids.filter(~pl.col("novel_id") & ~pl.col("near_dup")).height),
            "positive_spectra": pos.height,
            "positive_novel_id_spectra": int(pos["novel_id"].sum()),
            "ms2_like": int(d.filter(pl.col("ms_level").cast(pl.String).str.contains("2")).height),
            "sublib_top": d["sublib"].value_counts(sort=True).head(25).rows() if "sublib" in d.columns else None,
        }
        print(lib, json.dumps({k: v for k, v in report[lib].items() if k != "sublib_top"}), flush=True)
        d.select("row", "spec_id", "ik14", "mode", "near_dup", "exact_dup", "novel_id").write_parquet(
            args.out.parent / f"dedupe_{lib}.parquet")
    report["_union"] = {"novel_ik14": len(union_novel), "novel_ik14_np": len(union_novel_np)}
    args.out.write_text(json.dumps(report, indent=1, default=str))
    print(report["_union"])


if __name__ == "__main__":
    main()
