"""np-ex: DB same-formula rival sets, their relation/Tanimoto to the truth, spectra coverage, and the predicted
observability ceiling from measured rates (e180 timsTOF regime primary)."""

import numpy as np
import polars as pl

from casmi.studies import observe as ob

D = "data/tmp/toys_20261119/observe/"
pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_width_chars(250)
pl.Config.set_fmt_str_lengths(36)
S = "pairwise"
BANDS = [0.3, 0.5, 0.7, 0.85]
LAB = ["<.3", ".3-.5", ".5-.7", ".7-.85", ">=.85"]


def rates():
    m = pl.read_parquet(D + "measured.parquet")
    far = m.filter(pl.col("tan") < 0.3).group_by("q").agg(nfar=pl.len(), lfar=pl.col("L_" + S).sum())
    m = m.join(far, on="q", how="left").with_columns(pl.col("nfar").fill_null(0), pl.col("lfar").fill_null(0))
    m = m.with_columns(
        cls=pl.when(pl.col("nfar") < 5)
        .then(pl.lit("unclassified"))
        .when(pl.col("lfar") > 0)
        .then(pl.lit("bad"))
        .otherwise(pl.lit("good"))
    )
    pi = (
        m.filter(pl.col("cls") != "unclassified")
        .group_by("lg")
        .agg(pi=(pl.col("q").filter(pl.col("cls") == "bad").n_unique() / pl.col("q").n_unique()))
    )
    print("== share of queries that confuse with far rivals (>=5 far rivals measured)")
    print(pi)
    t = m.group_by("lg", "cls", "relation", "band").agg(p=pl.col("L_" + S).mean(), n=pl.len())
    tb = m.group_by("lg", "cls", "band").agg(pb=pl.col("L_" + S).mean(), nb=pl.len())
    print("== near-rival rates good vs unclassified vs bad (all relations)")
    print(tb.pivot(on="cls", index=["lg", "band"], values="pb").sort("lg", "band"))
    return t, tb, pi


def pb_rr(ps, kmax=200):
    ps = np.asarray(ps, np.float64)
    dist = np.zeros(kmax)
    dist[0] = 1.0
    for x in ps[ps > 0]:
        dist[1:] = dist[1:] * (1 - x) + dist[:-1] * x
        dist[0] *= 1 - x
    k = np.arange(kmax)
    return float((dist / (1 + k)).sum()), float(dist[0]), float(dist[:24].sum())


if __name__ == "__main__":
    t, tb, pi = rates()
    w = pl.read_parquet(D + "npex_windows.parquet")
    truth = (
        w.filter("is_true")
        .sort("row", descending=True)
        .group_by("qid")
        .agg(
            pl.col("smiles").drop_nulls().first().alias("t_smiles"),
            pl.col("formula").drop_nulls().first().alias("t_formula"),
            pl.col("row").max().alias("t_row"),
            pl.col("np_superclass", "np_pathway").drop_nulls().first(),
            pl.col("ik14").alias("true_ik14s"),
        )
    )
    riv = (
        w.filter(~pl.col("is_true") & (pl.col("row") >= 0))
        .join(truth.select("qid", "t_formula", "t_row"), on="qid")
        .filter(pl.col("formula") == pl.col("t_formula"))
    )
    # spectra coverage: rival key in the corpus (with spectra)
    C = pl.read_parquet("data/corpus/structures.parquet", columns=["key", "train_ik14s", "libs"])
    cik = pl.concat(
        [C.select(pl.col("key").alias("ik14")), C.select(pl.col("train_ik14s").alias("ik14")).explode("ik14")]
    ).unique()
    riv = riv.join(cik.with_columns(has_spec=pl.lit(True)), on="ik14", how="left").with_columns(
        pl.col("has_spec").fill_null(False)
    )
    # tanimoto via isomers fp rows
    fp = np.load("data/e2s/isomers/fp.npy", mmap_mode="r")
    tr = riv["t_row"].to_numpy()
    rr_ = riv["row"].to_numpy()
    ok = tr >= 0
    tan = np.full(len(riv), np.nan)
    o = np.argsort(rr_)
    A = np.asarray(fp[np.sort(rr_)])
    A = A[np.argsort(o)]
    Tu, inv = np.unique(tr[ok], return_inverse=True)
    B = np.asarray(fp[Tu])[inv]
    tan[ok] = np.bitwise_count(A[ok] & B).sum(1) / np.maximum(np.bitwise_count(A[ok] | B).sum(1), 1)
    riv = riv.with_columns(tan=pl.Series(tan))
    # relation
    ann = ob.annotate(
        pl.concat([riv["smiles"], truth["t_smiles"].drop_nulls()]).unique().to_list(), workers=4
    )
    F = list(ob.ANNOTATION_SCHEMA)
    rec = {r["smiles"]: r for r in ann.iter_rows(named=True)}
    tsm = dict(zip(truth["qid"].to_list(), truth["t_smiles"].to_list(), strict=True))
    rel = []
    for q, s in zip(riv["qid"].to_list(), riv["smiles"].to_list(), strict=True):
        a, b = rec.get(tsm[q]), rec.get(s)
        rel.append(ob.relation(a, b) if a and b and a["family"] and b["family"] else None)
    riv = riv.with_columns(
        relation=pl.Series(rel, dtype=pl.String), band=pl.col("tan").cut(BANDS, labels=LAB).cast(pl.String)
    )
    truth = truth.with_columns(
        family=pl.Series(
            [rec.get(s, {}).get("family") if s else None for s in truth["t_smiles"].to_list()],
            dtype=pl.String,
        )
    )
    riv.select(
        "qid", "ik14", "row", "has_spec", "tan", "relation", "band", "pc_literature", "in_coconut", "in_lotus"
    ).write_parquet(D + "npex_rivals.parquet")
    truth.drop("true_ik14s").write_parquet(D + "npex_truths.parquet")
    print("== np-ex DB same-formula rivals per truth")
    g = riv.group_by("qid").agg(
        n=pl.len(),
        spec=pl.col("has_spec").sum(),
        near=(pl.col("tan") >= 0.5).sum(),
        near_spec=((pl.col("tan") >= 0.5) & pl.col("has_spec")).sum(),
    )
    print(
        g.select(
            pl.col("n", "spec", "near", "near_spec").median().name.suffix("_med"),
            pl.col("n", "spec", "near", "near_spec").mean().name.suffix("_mean"),
            (pl.col("spec").sum() / pl.col("n").sum()).alias("spec_share"),
        )
    )
    print(
        riv.group_by("relation", "band")
        .agg(pl.len())
        .pivot(on="band", index="relation", values="len")
        .sort("relation")
    )
