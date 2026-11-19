"""c2 and F on np-ex DB same-formula windows against the predicted observability ceiling (same rivals, per query).

Loss split per scorer: 'observability' = expected loss a ceiling-fidelity spectrum term would still take against the
rivals this scorer places above the truth (their ceiling confusion probabilities); 'separable' = the rest of its loss.
The second is loss to rivals a spectrum could separate, not headroom for a better spectral term (c2 also uses priors)."""

import polars as pl
from ceiling import classify, frailty_var, rr_frailty, table
from npex import pb_rr

from casmi.metric import expected_rr

D = "data/tmp/toys_20261119/observe/"
B = "data/tmp/basin_20261119/"
pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_width_chars(250)
m = classify(pl.read_parquet(D + "measured.parquet"))
IK = frailty_var(m, table(m, "e180 timsTOF"), "e180 timsTOF")
riv = pl.read_parquet(D + "npex_rival_p.parquet")
w = pl.read_parquet(D + "npex_windows.parquet", columns=["qid", "ik14", "is_true"])
c2 = pl.read_parquet(
    "/home/marvin/Documents/repositories/casmi/runs/aligned/c2/bucket/scores/writer_canon.parquet"
).rename({"score": "c2"})
F = pl.read_parquet(B + "f_ll_npex.parquet").rename({"score": "F"})
w = w.join(c2, on=["qid", "ik14"], how="left").join(F, on=["qid", "ik14"], how="left")
C = pl.read_parquet(D + "npex_ceiling.parquet").select(
    "qid", pl.col("rr_ind").alias("ceil"), pl.col("rr_frail").alias("ceil_frail"), "np_superclass"
)
X = pl.read_parquet(D + "npex_cross.parquet").filter(pl.col("band").is_not_null())


def above(s, riv):
    t = w.filter("is_true").group_by("qid").agg(ts=pl.col(s).max())
    r = riv.join(w.select("qid", "ik14", s), on=["qid", "ik14"], how="left").join(t, on="qid")
    return r.with_columns(
        above=(pl.col(s) > pl.col("ts")) & pl.col(s).is_not_null() & pl.col("ts").is_not_null(),
        tied=(pl.col(s) == pl.col("ts")) | pl.col(s).is_null() | pl.col("ts").is_null(),
    )


rows = []
for s in ["c2", "F"]:
    r = above(s, riv)
    g = r.group_by("qid").agg(
        better=pl.col("above").sum(),
        tied=pl.col("tied").sum(),
        pa=pl.col("p").filter(pl.col("above")),
        above_near=(pl.col("above") & (pl.col("tan") >= 0.5)).sum(),
        above_far=(pl.col("above") & (pl.col("tan") < 0.3)).sum(),
    )
    g = (
        g.with_columns(
            rr=pl.Series(expected_rr(g["better"].to_numpy(), g["tied"].to_numpy())),
            scorer=pl.lit(s),
            rr_obs=pl.Series([pb_rr(x)[0] for x in g["pa"].to_list()]),
            rr_obs_frail=pl.Series([rr_frailty(x, IK) for x in g["pa"].to_list()]),
            p_above=pl.col("pa").list.sum(),
        )
        .drop("pa")
        .join(C, on="qid")
    )
    rows.append(g)
    b = g.filter((pl.col("better") >= 1) & (pl.col("better") <= 24))
    print(
        f"== {s}: RR {g['rr'].mean():.4f}; ceiling {g['ceil'].mean():.4f} (independent) / {g['ceil_frail'].mean():.4f} (frailty); rivals above truth mean {g['better'].mean():.2f} "
        f"(near {g['above_near'].mean():.2f}, far {g['above_far'].mean():.2f})"
    )
    print(
        f"   truth at rank 2-25: n={b.height}; rivals above {b['better'].mean():.2f}; ceiling-confusable among them {b['p_above'].mean():.3f} (share {b['p_above'].sum() / b['better'].sum():.3f})"
    )
    print(
        f"   loss split: total {1 - g['rr'].mean():.4f} = observability {1 - g['rr_obs'].mean():.4f} (frailty {1 - g['rr_obs_frail'].mean():.4f}) + separable {g['rr_obs'].mean() - g['rr'].mean():.4f}"
    )
    print(
        g.group_by(pl.col("better").clip(0, 25).cut([0.5, 24.5], labels=["1", "2-25", ">25"]).alias("rank"))
        .agg(pl.len(), pl.col("rr", "ceil", "ceil_frail").mean().round(3), pl.col("p_above").mean().round(3))
        .sort("rank")
    )
G = pl.concat(rows)
G.write_parquet(D + "npex_vs_models.parquet")
print(
    G.group_by("scorer", "np_superclass")
    .agg(pl.len(), pl.col("rr", "ceil", "ceil_frail").mean().round(3))
    .filter(pl.col("len") >= 8)
    .sort("scorer", "len", descending=[False, True])
)

# cross-acquisition regime: np-ex spectra against other-library references (npex_cross), band rates; then rates
# conditioned on the scorer placing the rival above the truth (measured rivals are more confusable when the scorer errs)
xb = X.group_by("band").agg(px=pl.col("L_me").mean())
for s in ["c2", "F"]:
    xs = above(s, X.rename({"tkey": "ik14"}).select("qid", "ik14", "band", "L_me"))
    sel = xs.group_by("band", "above").agg(pl.col("L_me").mean().alias("p"), pl.len()).sort("band", "above")
    print(
        f"== {s}: cross-acquisition confusion of measured rivals by band, split by whether {s} places them above the truth"
    )
    print(sel)
    psel = dict(sel.filter("above").select("band", "p").iter_rows())
    r = above(s, riv.drop("p").join(xb, on="band", how="left").rename({"px": "p"}))
    q = r.group_by("qid").agg(
        pa=pl.col("p").filter(pl.col("above")),
        pall=pl.col("p"),
        pa_sel=pl.col("band")
        .filter(pl.col("above"))
        .replace_strict(psel, default=None, return_dtype=pl.Float64),
    )
    q = q.with_columns(
        rr_ceil=pl.Series([pb_rr(x)[0] for x in q["pall"].to_list()]),
        rr_obs=pl.Series([pb_rr(x)[0] for x in q["pa"].to_list()]),
        rr_obs_sel=pl.Series([pb_rr([v for v in x if v is not None])[0] for x in q["pa_sel"].to_list()]),
    )
    print(
        f"   {s}: cross spectral-only ceiling {q['rr_ceil'].mean():.4f}; observability share of its loss: band rates {1 - q['rr_obs'].mean():.4f}, selection-conditioned {1 - q['rr_obs_sel'].mean():.4f}"
    )
