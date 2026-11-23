"""Reach tables of a ceiling directory (`ceiling.py` or `npseries.py` output): per stratum and selector, the share
of truths with a seed within n_diff <= T (same formula, shifted, either), with query-bootstrap 90% intervals, and
the one-edit grammar reach.

    summarise.py DIR STRATUM_COLUMN
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

TS = (4, 8, 12, 16, 24)
BOOT = 2000


def ci(hit: np.ndarray, rng: np.random.Generator) -> str:
    if len(hit) == 0:
        return "-"
    idx = rng.integers(0, len(hit), (BOOT, len(hit)))
    lo, hi = np.percentile(hit[idx].mean(1), [5, 95])
    return f"{hit.mean():.3f} [{lo:.2f},{hi:.2f}]"


def main(d: Path, stratum: str) -> None:
    rng = np.random.default_rng(0)
    t = pl.read_parquet(d / "truths.parquet")
    seeds = pl.read_parquet(d / "seeds.parquet")
    c = pl.read_parquet(d / "coupled.parquet").select("qid", "seed", "n_diff")
    s = seeds.join(c, on=["qid", "seed"], how="left")
    if s["n_diff"].null_count():
        raise ValueError("uncoupled seeds")
    s = s.with_columns(base=pl.col("selector").str.replace("_sh$", ""))
    best = s.group_by("qid", "base", sh=pl.col("shift") != "").agg(pl.col("n_diff").min())
    print(f"{d}: {t.height} truths; median best n_diff by selector (same formula):")
    print(best.filter(~pl.col("sh")).join(t.select("qid", stratum), on="qid").group_by(stratum, "base")
          .agg(pl.col("n_diff").median().alias("median"), pl.len()).sort(stratum, "base"))
    for (st,), ts in t.group_by(stratum, maintain_order=True):
        q = ts["qid"].to_numpy()
        print(f"\n{stratum}={st} (n={len(q)})")
        for base in sorted(best["base"].unique()):
            b = best.filter(pl.col("base") == base)
            same = dict(b.filter(~pl.col("sh")).select("qid", "n_diff").iter_rows())
            shf = dict(b.filter(pl.col("sh")).select("qid", "n_diff").iter_rows())
            far = 10**6
            v_same = np.array([same.get(x, far) for x in q])
            v_shift = np.array([shf.get(x, far) for x in q])
            for name, v in (("same", v_same), ("shift", v_shift), ("either", np.minimum(v_same, v_shift))):
                if name != "same" and not shf:
                    continue
                print(f"  {base:8s} {name:6s} " + "  ".join(f"<={T}: {ci(v <= T, rng)}" for T in TS))
        g = d / "grammar.parquet"
        if g.exists():
            gr = pl.read_parquet(g)
            hit_any = np.isin(q, gr["qid"].to_numpy())
            hit_np = np.isin(q, gr.filter(pl.col("np_seed"))["qid"].to_numpy())
            print(f"  grammar one-edit: any seed {ci(hit_any, rng)}  NP seed (served edits) {ci(hit_np, rng)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
