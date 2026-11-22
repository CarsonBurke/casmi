"""A guarded cross-collection near-isomer panel: does a spectrum match its own molecule measured in another collection
better than a near-isomer measured elsewhere? (dataidea IDEAS.md #2, step i.)

Unit: a query (key A, collection X, adduct a; one representative spectrum, the most peaks), a truth reference set
(A's spectra with adduct a in collections other than X) and one rival key B (same formula, Morgan r2 2,048-bit
Tanimoto >= .7 to A) with spectra of adduct a in collections other than X. Every spectrum in the mirror group of
the query (a copy under any name) is dropped from both sides, so no reference is a re-deposit of the query.

Guard: A and B are both series-guard keys (`casmi.data.held_panels`): no model trains on their structures or
scaffolds (c2's fit excludes them; the libmatch lists exclude them), so the panel is out of sample for c2 and for an
encoder trained under the same exclusion. Only [M+H]+ and [M-H]- (the bulk of cross-collection groups).

Baseline (`--baseline`): pairwise error of the best fine-tolerance entropy similarity, truth references vs rival
references (ties count half), per (query, rival) pair and per query (averaged over its rivals).

    python -m casmi.libmatch.xpanel [--baseline]      # writes data/libmatch/xpanel/v1/
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from casmi.spectra import ROOT

OUT = ROOT / "data/libmatch/xpanel/v1"
ADDUCTS = ("[M+H]+", "[M-H]-")
TANIMOTO = 0.7


def _tanimoto_pairs(st: pl.DataFrame) -> pl.DataFrame:
    """Same-formula key pairs (a, b), a != b, with Tanimoto >= TANIMOTO."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = {}
    for key, smi in zip(st["key"], st["smiles"]):
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            fps[key] = gen.GetFingerprint(m)
    out = []
    for (_,), g in st.filter(pl.col("key").is_in(list(fps))).group_by(["formula"]):
        keys = g["key"].to_list()
        for i, a in enumerate(keys):
            sims = DataStructs.BulkTanimotoSimilarity(fps[a], [fps[b] for b in keys])
            out += [(a, keys[j], float(s)) for j, s in enumerate(sims) if j != i and s >= TANIMOTO]
    return pl.DataFrame(out, schema=["a", "b", "tanimoto"], orient="row")


def build() -> tuple[pl.DataFrame, pl.DataFrame]:
    """(queries, refs): queries (qid, key, lib, adduct, row, n_truth_refs, n_rivals); refs (qid, side, key, row)."""
    from casmi.data.held_panels import exclusion
    from casmi.data.mirrors import Mirrors
    from casmi.spectra import LIBRARY

    guard = set(exclusion().keys.to_list())
    st = pl.read_parquet(LIBRARY / "structures.parquet", columns=["mol_id", "key", "smiles", "formula"])
    meta = pl.read_parquet(LIBRARY / "spectra_store/meta.parquet", columns=["mol_id", "lib", "adduct", "n_peaks"]).with_row_index("row")
    group = Mirrors.open().group
    spec = meta.filter(pl.col("adduct").is_in(ADDUCTS)).join(st.select("mol_id", "key"), on="mol_id").filter(
        pl.col("key").is_in(list(guard)))
    spec = spec.with_columns(g=pl.Series(group[spec["row"].to_numpy()]))
    # keys with an adduct measured in >= 2 collections
    multi = spec.group_by("key", "adduct").agg(pl.col("lib").n_unique().alias("n_lib")).filter(pl.col("n_lib") >= 2)
    keys = st.filter(pl.col("key").is_in(spec["key"].unique().implode())).unique("key")
    pairs = _tanimoto_pairs(keys.select("key", "smiles", "formula"))
    # one query per (key, collection, adduct) of the multi-collection keys: its spectrum with the most peaks
    q = spec.join(multi.select("key", "adduct"), on=["key", "adduct"]).sort("n_peaks", descending=True).group_by(
        "key", "lib", "adduct").first().sort("key", "lib", "adduct")
    q = q.with_row_index("qid").select("qid", "key", "lib", "adduct", "row", "g")
    # truth references: same key and adduct, other collections, not a mirror of the query
    tr = q.join(spec.select("key", "adduct", pl.col("lib").alias("rlib"), pl.col("row").alias("rrow"), pl.col("g").alias("rg")),
                on=["key", "adduct"]).filter((pl.col("rlib") != pl.col("lib")) & (pl.col("rg") != pl.col("g")))
    # rival references: near-isomer keys, same adduct, other collections than the query's, not a mirror of the query
    rv = q.join(pairs.rename({"a": "key", "b": "rival"}), on="key").join(
        spec.select(pl.col("key").alias("rival"), "adduct", pl.col("lib").alias("rlib"), pl.col("row").alias("rrow"), pl.col("g").alias("rg")),
        on=["rival", "adduct"]).filter((pl.col("rlib") != pl.col("lib")) & (pl.col("rg") != pl.col("g")))
    keep = tr.select("qid").unique().join(rv.select("qid").unique(), on="qid")
    refs = pl.concat([
        tr.join(keep, on="qid").select("qid", pl.lit("truth").alias("side"), "key", pl.col("rlib").alias("lib"), "rrow"),
        rv.join(keep, on="qid").select("qid", pl.lit("rival").alias("side"), pl.col("rival").alias("key"), pl.col("rlib").alias("lib"), "rrow"),
    ]).rename({"rrow": "row"})
    counts = refs.group_by("qid").agg((pl.col("side") == "truth").sum().alias("n_truth_refs"),
                                      pl.col("key").filter(pl.col("side") == "rival").n_unique().alias("n_rivals"))
    queries = q.join(counts, on="qid").drop("g")
    return queries, refs.join(pairs.rename({"a": "qkey", "b": "key"}).join(queries.select("qid", pl.col("key").alias("qkey")), on="qkey")
                              .select("qid", "key", "tanimoto"), on=["qid", "key"], how="left")


def baseline(queries: pl.DataFrame, refs: pl.DataFrame) -> dict:
    """Pairwise error of best entropy similarity (fine tolerance; coarse when either spectrum lacks accurate mass)."""
    from casmi.data.library import reference_store
    from casmi.libmatch import store
    from casmi.spectral import entropy_similarity

    st = reference_store()
    acc = store.arrays()["accurate"]
    qrow = dict(zip(queries["qid"].to_list(), queries["row"].to_list()))
    sims = []
    for qid, row in zip(refs["qid"].to_list(), refs["row"].to_list()):
        a = qrow[qid]
        ma, ia = st.mz[st.peak_off[a]:st.peak_off[a + 1]], st.intensity[st.peak_off[a]:st.peak_off[a + 1]]
        mb, ib = st.mz[st.peak_off[row]:st.peak_off[row + 1]], st.intensity[st.peak_off[row]:st.peak_off[row + 1]]
        fine = acc[a] and acc[row]
        sims.append(entropy_similarity(ma, ia, mb, ib, 0.01 if fine else 0.3, 10.0 if fine else 0.0, 1e9))
    r = refs.with_columns(sim=pl.Series(sims))
    t = r.filter(pl.col("side") == "truth").group_by("qid").agg(t=pl.col("sim").max())
    v = r.filter(pl.col("side") == "rival").group_by("qid", "key").agg(v=pl.col("sim").max())
    p = v.join(t, on="qid").with_columns(err=pl.when(pl.col("v") > pl.col("t")).then(1.0).when(pl.col("v") == pl.col("t")).then(0.5).otherwise(0.0))
    per_q = p.group_by("qid").agg(pl.col("err").mean())
    return {"pairs": p.height, "queries": per_q.height, "pair_error": round(float(p["err"].mean()), 4),
            "query_error": round(float(per_q["err"].mean()), 4), "truth_sim_median": round(float(t["t"].median()), 4),
            "rival_sim_median": round(float(v["v"].median()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    queries, refs = build()
    queries.write_parquet(OUT / "queries.parquet")
    refs.write_parquet(OUT / "refs.parquet")
    report = {"queries": queries.height, "query_keys": queries["key"].n_unique(), "rival_pairs": int(queries["n_rivals"].sum()),
              "by_adduct": queries.group_by("adduct").len().to_dicts(),
              "collections": queries.group_by("lib").len().sort("len", descending=True).to_dicts()}
    if a.baseline:
        report["baseline"] = baseline(queries, refs)
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
