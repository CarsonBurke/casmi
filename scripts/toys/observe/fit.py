"""Measured replicate-template contests: tasks, pair features, truth-vs-rival margins, cross-fitted learned scorers."""

import time

import numpy as np
import polars as pl

from casmi.metric import expected_rr
from casmi.spectra import SpectrumStore
from casmi.studies import observe as ob
from casmi.usage import Scope

if __name__ == "__main__":
    with Scope() as scope:
        d = "data/tmp/toys_20261119/observe/"
        t0 = time.time()
        st = SpectrumStore()
        S = pl.read_parquet("data/corpus/structures.parquet", columns=["mol_id", "key", "formula"])
        spec = ob.conditions(st, S)
        p = ob.tasks(spec)
        q = p["q"].to_numpy().astype(np.int64)
        t = p["t"].to_numpy().astype(np.int64)
        f = ob.pair_features(q, t, st.mz, st.intensity, st.peak_off, st.precursor_mz)
        p.write_parquet(d + "tasks.parquet")
        np.save(d + "feats.npy", f)
        cos = f[:, -2]
        pp = p.with_columns(cos=pl.Series(cos))
        print(
            "identical rival records:",
            pp.filter((pl.col("qkey") != pl.col("tkey")) & (pl.col("cos") > ob.IDENTICAL)).height,
            "truth copies:",
            pp.filter((pl.col("qkey") == pl.col("tkey")) & (pl.col("cos") > ob.IDENTICAL)).height,
        )
        m = ob.margins(p, f)
        m = m.join(spec.select(pl.col("row").alias("q"), "lib", "domain", "formula"), on="q").with_columns(
            fold=ob.fold_of(pl.col("formula"))
        )
        m = (
            m.with_columns(
                dom=pl.when(pl.col("domain").is_in(["orbitrap", "timstof", "qtof"]))
                .then(pl.col("domain"))
                .otherwise(pl.lit("other"))
            )
            .drop("domain")
            .rename({"dom": "domain"})
        )
        print("margin rows", m.height, time.time() - t0)
        ci = ob.FEATURES.index("cosine")
        ei = ob.FEATURES.index("entropy")
        res = {
            "cosine": (m[f"Tf{ci}"] - m[f"Rf{ci}"]).to_numpy(),
            "entropy": (m[f"Tf{ei}"] - m[f"Rf{ei}"]).to_numpy(),
        }
        for fam in ["linear", "pairwise"]:
            t1 = time.time()
            res[fam] = ob.cross_fit(m, fam)
            print(fam, time.time() - t1)
        out = m.select(
            "q", "qkey", "tkey", "cond", "lib", "domain", "formula", "fold", "Tnt", "Rnt"
        ).with_columns(**{k: pl.Series(v) for k, v in res.items()})
        out.write_parquet(d + "margins.parquet")
        for k in res:
            g = out.with_columns(w=(pl.col(k) > 0).cast(pl.Float64) + 0.5 * (pl.col(k) == 0))
            pq = g.group_by("q", "lib").agg(
                better=(pl.col(k) < 0).sum(), tied=(pl.col(k) == 0).sum(), w=pl.col("w").mean()
            )
            pq = pq.with_columns(rr=pl.Series(expected_rr(pq["better"].to_numpy(), pq["tied"].to_numpy())))
            print(
                k,
                "pair win",
                round(g["w"].mean(), 4),
                pq.group_by("lib")
                .agg(
                    pl.len(),
                    pl.col("rr").mean().round(4),
                    (pl.col("better") == 0).mean().round(4).alias("top1"),
                )
                .sort("lib")
                .rows(),
            )
    print("usage", scope.report())
