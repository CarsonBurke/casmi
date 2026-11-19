"""Predicted spectrum-only observability ceiling for np-ex truths over their DB same-formula rivals.

Per query class: 'bad' (loses to a rival at Tanimoto < .3: an uninformative spectrum) with probability pi, else not bad.
Not-bad queries: per-rival confusion from an empirical (relation x Tanimoto band) table of within-run libraries
(e180 timsTOF, pluskal Orbitrap), shrunk to the band rate and rescaled per band to the target library; far rivals
(< .3) 0. Queries whose truth template is a near-copy of the query (cosine > NEAR_COPY: same-run duplicates) are
dropped from every table. Rivals of one query share a gamma frailty Z (mean 1, variance 1/k fitted by moments on
measured not-bad queries); `independent` is Z = 1. A multi-CE factor per band applies to np-ex molecules measured
under at least two (adduct, CE) conditions."""

import os

import numpy as np
import polars as pl
from npex import LAB, S, pb_rr
from scipy.stats import gamma

from casmi.metric import expected_rr
from casmi.studies import observe as ob

D = "data/tmp/toys_20261119/observe/"
pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_width_chars(250)
pl.Config.set_fmt_str_lengths(36)
WITHIN = ["e180 timsTOF", "pluskal Orbitrap"]
ALPHA = 50.0
NEAR_COPY = 0.995
ZQ = np.linspace(0.5 / 64, 1 - 0.5 / 64, 64)


def near_copy_queries():
    """Measured queries whose closest truth template (not an exact copy) has cosine > NEAR_COPY; read from
    near_copy.parquet once derived from fit.py's tasks and features."""
    path = D + "near_copy.parquet"
    if not os.path.exists(path):
        p = pl.read_parquet(D + "tasks.parquet", columns=["q", "qkey", "tkey"])
        f = np.load(D + "feats.npy", mmap_mode="r")
        p = p.with_columns(cos=pl.Series(np.asarray(f[:, ob.FEATURES.index("cosine")])))
        p = p.filter((pl.col("qkey") == pl.col("tkey")) & (pl.col("cos") <= ob.IDENTICAL))
        p.group_by("q").agg(maxcos=pl.col("cos").max()).filter(pl.col("maxcos") > NEAR_COPY).write_parquet(
            path
        )
    return pl.read_parquet(path).select("q")


def classify(m, drop_copies=True):
    if drop_copies:
        m = m.join(near_copy_queries(), on="q", how="anti")
    far = m.filter(pl.col("tan") < 0.3).group_by("q").agg(nfar=pl.len(), lfar=pl.col("L_" + S).sum())
    m = m.join(far, on="q", how="left").with_columns(pl.col("nfar").fill_null(0), pl.col("lfar").fill_null(0))
    return m.with_columns(bad=pl.col("lfar") > 0, band=pl.col("band").cast(pl.String))


def table(m, target, multi=None):
    nb = m.filter(~pl.col("bad") & pl.col("lg").is_in(WITHIN) & pl.col("relation").is_not_null())
    pool_b = nb.group_by("band").agg(pb=pl.col("L_" + S).mean())
    cell = nb.group_by("relation", "band").agg(k=pl.col("L_" + S).sum(), n=pl.len()).join(pool_b, on="band")
    cell = cell.with_columns(p_pool=(pl.col("k") + ALPHA * pl.col("pb")) / (pl.col("n") + ALPHA))
    tgt = (
        nb.filter(pl.col("lg") == target)
        .group_by("band")
        .agg(pt=pl.col("L_" + S).mean(), nt=pl.len())
        .join(pool_b, on="band")
    )
    r = {
        b: (pt / pb if nt >= 100 and pb > 0 else None)
        for b, pt, nt, pb in tgt.select("band", "pt", "nt", "pb").iter_rows()
    }
    r[">=.85"] = r.get(">=.85") or r.get(".7-.85")
    cell = cell.with_columns(ratio=pl.col("band").replace_strict(r, default=1.0, return_dtype=pl.Float64))
    cell = cell.with_columns(p=(pl.col("p_pool") * pl.col("ratio")).clip(0, 0.5))
    if multi is not None:
        cell = cell.join(multi, on="band", how="left").with_columns(
            p=(pl.col("p") * pl.col("mratio").fill_null(1.0)).clip(0, 0.5)
        )
    return cell.select("relation", "band", "n", "p")


def multi_ratio(m):
    m = m.with_columns(parts=pl.col("cond").str.split("|")).with_columns(
        adduct=pl.col("parts").list.get(2), ce=pl.col("parts").list.get(3)
    )
    nb = m.filter(~pl.col("bad") & pl.col("lg").is_in(WITHIN))
    pc = nb.group_by("qkey", "tkey", "lib", "adduct", "ce", "band").agg(
        pl.col(S).mean(), pl.col("L_" + S).mean()
    )
    mc = pc.group_by("qkey", "tkey", "lib", "adduct", "band").agg(
        pl.len().alias("nce"), pl.col(S).sum().alias("sum"), pl.col("L_" + S).mean().alias("Ls")
    )
    mc = mc.filter(pl.col("nce") >= 2).with_columns(
        Lm=(pl.col("sum") < 0).cast(pl.Float64) + 0.5 * (pl.col("sum") == 0)
    )
    return mc.group_by("band").agg(mratio=pl.col("Lm").sum() / pl.col("Ls").sum(), n=pl.len())


def apply(df, cell):
    return df.join(cell.select("relation", "band", "p"), on=["relation", "band"], how="left").with_columns(
        p=pl.when(pl.col("band") == "<.3").then(0.0).otherwise(pl.col("p").fill_null(0.0))
    )


def frailty_var(m, cell, lg):
    d = apply(
        m.filter(~pl.col("bad") & (pl.col("lg") == lg) & pl.col("relation").is_not_null()).drop(
            "p", strict=False
        ),
        cell,
    )
    q = (
        d.group_by("q")
        .agg(K=pl.col("L_" + S).sum(), mu=pl.col("p").sum(), v=(pl.col("p") * (1 - pl.col("p"))).sum())
        .filter(pl.col("mu") > 0)
    )
    K, mu, v = (q[c].to_numpy() for c in ("K", "mu", "v"))
    return float(((K - mu) ** 2 - v).sum() / (mu**2).sum())


def rr_frailty(ps, ik):
    if ik <= 0:
        return pb_rr(ps)[0]
    Z = gamma.ppf(ZQ, a=1 / ik, scale=ik)
    return float(np.mean([pb_rr(np.clip(np.asarray(ps) * z, 0, 1))[0] for z in Z]))


def calibration(m, cell, lg, ik):
    d = apply(
        m.filter(~pl.col("bad") & (pl.col("lg") == lg) & pl.col("relation").is_not_null()).drop(
            "p", strict=False
        ),
        cell,
    )
    q = d.group_by("q").agg(
        pl.col("p"), better=(pl.col(S) < 0).sum(), tied=(pl.col(S) == 0).sum(), mu=pl.col("p").sum()
    )
    q = q.with_columns(rr=pl.Series(expected_rr(q["better"].to_numpy(), q["tied"].to_numpy())))
    q = q.with_columns(
        mub=pl.col("mu").cut([0.05, 0.2, 0.5, 1, 2], labels=["<.05", ".05-.2", ".2-.5", ".5-1", "1-2", ">=2"])
    )
    rows = []
    for (b,), g in q.group_by(["mub"]):
        sub = g.sample(min(g.height, 3000), seed=0) if g.height > 3000 else g
        ps = sub["p"].to_list()
        rows.append(
            (
                b,
                g.height,
                round(g["mu"].mean(), 3),
                round(g["rr"].mean(), 4),
                round(np.mean([pb_rr(x)[0] for x in ps]), 4),
                round(np.mean([rr_frailty(x, ik) for x in ps]), 4),
            )
        )
    print(
        f"== calibration on measured {lg} not-bad queries (own-level table): expected confusions bin, n, mean, observed RR, independent, frailty"
    )
    for r in sorted(rows, key=lambda r: r[2]):
        print("  ", r)


def npex_conditions():
    """Distinct (adduct, CE) conditions among each np-ex query's spectra (`spec_id` = SpectrumStore row)."""
    from casmi.spectra import SpectrumStore

    st = SpectrumStore()
    q = pl.read_parquet(D + "npex_queries.parquet").select("qid", "spec_id").explode("spec_id")
    rows = q["spec_id"].to_numpy()
    q = q.with_columns(
        adduct=st.meta["adduct"].gather(rows),
        ce=pl.Series([",".join(f"{v:g}" for v in x[~np.isnan(x)]) for x in st.ce[rows]]),
    )
    return q.group_by("qid").agg(ncond=pl.struct("adduct", "ce").n_unique(), nspec=pl.len())


if __name__ == "__main__":
    m = classify(pl.read_parquet(D + "measured.parquet"))
    pi = (
        m.filter(pl.col("nfar") >= 5)
        .group_by("lg")
        .agg(
            pi=pl.col("q").filter(pl.col("bad")).n_unique() / pl.col("q").n_unique(),
            nq=pl.col("q").n_unique(),
        )
    )
    print(pi.sort("lg"))
    PI = dict(pi.select("lg", "pi").iter_rows())
    mr = multi_ratio(m)
    print("== multi-CE / single-CE ratio")
    print(mr.sort("band"))
    mr = mr.select("band", "mratio")
    own = {lg: table(m, lg) for lg in WITHIN}
    IK = {lg: frailty_var(m, own[lg], lg) for lg in WITHIN}
    print("frailty variance 1/k:", IK)
    for lg in WITHIN:
        calibration(m, own[lg], lg, IK[lg])
    single, multi = table(m, "e180 timsTOF"), table(m, "e180 timsTOF", mr)
    print("== per-pair confusion, e180 single-spectrum level, not-bad queries, near copies dropped")
    print(
        single.pivot(on="band", index="relation", values="p")
        .select("relation", *[b for b in LAB if b != "<.3"])
        .sort("relation")
    )
    print(single.pivot(on="band", index="relation", values="n").select("relation", *LAB).sort("relation"))
    riv = (
        pl.read_parquet(D + "npex_rivals.parquet")
        .filter(pl.col("band").is_not_null())
        .with_columns(relation=pl.col("relation").fill_null("skeletal"))
    )
    nc = npex_conditions()
    T = pl.read_parquet(D + "npex_truths.parquet").join(nc, on="qid")
    print("np-ex molecules with >= 2 (adduct, CE) conditions:", (T["ncond"] >= 2).sum(), "of", T.height)
    rs = apply(riv, single).select(
        "qid", "ik14", "has_spec", "tan", "relation", "band", pl.col("p").alias("p1")
    )
    rm = apply(riv, multi).select("qid", "ik14", pl.col("p").alias("pm"))
    r = (
        rs.join(rm, on=["qid", "ik14"])
        .join(T.select("qid", "ncond"), on="qid")
        .with_columns(p=pl.when(pl.col("ncond") >= 2).then(pl.col("pm")).otherwise(pl.col("p1")))
    )
    r.write_parquet(D + "npex_rival_p.parquet")
    q = r.group_by("qid").agg(
        pl.col("p"),
        pl.col("p1"),
        ps=pl.col("p").filter(pl.col("has_spec")),
        e_spec=pl.col("p").filter(pl.col("has_spec")).sum(),
        e_nospec=pl.col("p").filter(~pl.col("has_spec")).sum(),
        e_near=pl.col("p").filter(pl.col("tan") >= 0.5).sum(),
    )
    ik = IK["e180 timsTOF"]
    q = q.with_columns(
        rr_single_ind=pl.Series([pb_rr(x)[0] for x in q["p1"].to_list()]),
        rr_ind=pl.Series([pb_rr(x)[0] for x in q["p"].to_list()]),
        rr_frail=pl.Series([rr_frailty(x, ik) for x in q["p"].to_list()]),
        top1_ind=pl.Series([pb_rr(x)[1] for x in q["p"].to_list()]),
        rr_spec_ind=pl.Series([pb_rr(x)[0] for x in q["ps"].to_list()]),
        rr_spec_frail=pl.Series([rr_frailty(x, ik) for x in q["ps"].to_list()]),
    ).drop("p", "p1", "ps")
    pi_e = PI["e180 timsTOF"]
    # bad queries: ~0 RR against hundreds of rivals; mixture weight pi (e180)
    for c in ["rr_single_ind", "rr_ind", "rr_frail", "top1_ind", "rr_spec_ind", "rr_spec_frail"]:
        q = q.with_columns(((1 - pi_e) * pl.col(c)).alias(c))
    q = q.join(T.select("qid", "family", "np_superclass", "np_pathway", "ncond"), on="qid")
    q.write_parquet(D + "npex_ceiling.parquet")
    print("== np-ex spectrum-only ceiling over DB same-formula windows (x (1 - pi_e180) for bad spectra)")
    print(
        q.select(
            pl.len(),
            pl.col("rr_single_ind", "rr_ind", "rr_frail", "top1_ind", "rr_spec_ind", "rr_spec_frail")
            .mean()
            .round(4),
            pl.col("e_spec", "e_nospec", "e_near").mean().round(3),
            (pl.col("e_spec").sum() / (pl.col("e_spec") + pl.col("e_nospec")).sum())
            .round(3)
            .alias("conf_share_spec"),
        )
    )
    for c in ["family", "np_superclass", "np_pathway"]:
        print(
            q.group_by(c)
            .agg(
                pl.len(),
                pl.col("rr_single_ind", "rr_ind", "rr_frail").mean().round(3),
                pl.col("e_near").mean().round(2),
            )
            .filter(pl.col("len") >= 4)
            .sort("len", descending=True)
        )
    print("== expected confusions per truth by relation (np-ex, served p)")
    print(
        r.group_by("relation")
        .agg(
            pl.len(),
            (pl.col("p").sum() / 250).round(3).alias("conf_per_truth"),
            (pl.col("p").filter(pl.col("tan") >= 0.5).sum() / 250).round(3).alias("near"),
            (pl.col("has_spec").mean()).round(4).alias("spec_share"),
        )
        .sort("conf_per_truth", descending=True)
    )
