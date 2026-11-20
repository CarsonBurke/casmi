"""Cross-acquisition read on the hidden proxy: np-ex timsTOF query spectra against reference spectra of the truth
and of its measured same-formula rivals in another library, under one shared reference condition."""

import numpy as np
import polars as pl

from casmi.metric import expected_rr
from casmi.spectra import SpectrumStore
from casmi.studies import observe as ob

D = "data/tmp/toys_20261119/observe/"
pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_width_chars(250)
if __name__ == "__main__":
    st = SpectrumStore()
    S = pl.read_parquet("data/corpus/structures.parquet", columns=["mol_id", "key", "formula"])
    spec = ob.conditions(st, S)
    q = spec.filter(pl.col("lib") == "enveda-np-examples").select(
        pl.col("row").alias("q"), pl.col("key").alias("qkey"), "formula", "adduct"
    )
    ref = spec.filter(pl.col("lib") != "enveda-np-examples").with_columns(
        rc=pl.concat_str("lib", "domain", "adduct", "ce", separator="|")
    )
    ref = ref.join(q.select("formula").unique(), on="formula")
    g = (
        ref.sort("row")
        .group_by("rc", "formula", "adduct", "lib", "key", maintain_order=True)
        .agg(pl.col("row").head(ob.MAX_TEMPLATES).alias("t"))
    )
    p = q.join(g, on=["formula", "adduct"])
    # keep reference conditions holding the truth and at least one rival
    has_t = p.filter(pl.col("key") == pl.col("qkey")).select("q", "rc").unique()
    p = p.join(has_t, on=["q", "rc"]).explode("t").rename({"key": "tkey"})
    print("pairs", p.height, "queries", p["q"].n_unique(), "truths", p["qkey"].n_unique())
    f = ob.pair_features(
        p["q"].to_numpy().astype(np.int64),
        p["t"].to_numpy().astype(np.int64),
        st.mz,
        st.intensity,
        st.peak_off,
        st.precursor_mz,
    )
    ci, ei = ob.FEATURES.index("cosine"), ob.FEATURES.index("entropy")
    p = p.with_columns(cos=pl.Series(f[:, ci]), ent=pl.Series(f[:, ei]))
    mean = p.group_by("q", "qkey", "rc", "lib", "tkey").agg(pl.col("cos", "ent").mean())
    T = mean.filter(pl.col("qkey") == pl.col("tkey")).select(
        "q", "rc", pl.col("cos").alias("Tc"), pl.col("ent").alias("Te")
    )
    R = mean.filter(pl.col("qkey") != pl.col("tkey")).join(T, on=["q", "rc"])
    # per (q, rival): mean margin over shared reference conditions
    R = R.group_by("q", "qkey", "tkey").agg(
        mc=(pl.col("Tc") - pl.col("cos")).mean(), me=(pl.col("Te") - pl.col("ent")).mean(), nrc=pl.len()
    )
    ps = pl.read_parquet(D + "npex_rivals.parquet").select("qid", "ik14", "tan", "relation", "band")
    # rival keys -> relation via the np-ex rival table (by ik14 = key); qkey -> qid
    qq = pl.read_parquet(D + "npex_queries.parquet").select("qid", "eq")
    C = pl.read_parquet("data/corpus/structures.parquet", columns=["mol_id", "key"])
    qmap = qq.join(C, left_on="eq", right_on="mol_id").select("qid", pl.col("key").alias("qkey"))
    R = R.join(qmap, on="qkey").join(ps.rename({"ik14": "tkey"}), on=["qid", "tkey"], how="left")
    for s in ["mc", "me"]:
        R = R.with_columns(((pl.col(s) < 0).cast(pl.Float64) + 0.5 * (pl.col(s) == 0)).alias("L_" + s))
    R.write_parquet(D + "npex_cross.parquet")
    print(
        R.group_by(pl.col("band"))
        .agg(
            pl.len(),
            pl.col("qkey").n_unique(),
            pl.col("L_mc").mean().round(4),
            pl.col("L_me").mean().round(4),
        )
        .sort("band")
    )
    print(R.group_by("relation").agg(pl.len(), pl.col("L_me").mean().round(4)).sort("relation"))
    g = R.group_by("q", "qkey").agg(
        better=(pl.col("me") < 0).sum(), tied=(pl.col("me") == 0).sum(), n=pl.len()
    )
    g = g.with_columns(rr=pl.Series(expected_rr(g["better"].to_numpy(), g["tied"].to_numpy())))
    print(
        "per np-ex spectrum multiway over measured rivals (entropy):",
        g.select(pl.len(), pl.col("n").mean(), pl.col("rr").mean(), (pl.col("better") == 0).mean()).rows(),
    )
    # whole-query (all np-ex spectra of the molecule): sum margins over its spectra
    a = R.group_by("qkey", "tkey").agg(pl.col("me").sum())
    a = a.group_by("qkey").agg(better=(pl.col("me") < 0).sum(), tied=(pl.col("me") == 0).sum(), n=pl.len())
    a = a.with_columns(rr=pl.Series(expected_rr(a["better"].to_numpy(), a["tied"].to_numpy())))
    print(
        "per np-ex molecule, margins summed over its spectra:",
        a.select(pl.len(), pl.col("n").mean(), pl.col("rr").mean(), (pl.col("better") == 0).mean()).rows(),
    )
