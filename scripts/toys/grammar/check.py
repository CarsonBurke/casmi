"""Independent recount of closure.py's per-target numbers with polars joins (string formula keys, no numba), for the
targets of a closure output with the fewest pairs.

    python check.py G1_DIR CLOSURE_OUT_DIR [N]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from index import ELEMENTS, parse  # noqa: E402

g1, res = Path(sys.argv[1]), Path(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
form = pl.read_parquet(g1 / "formulas.parquet")
key = pl.concat_str([pl.col(e).cast(pl.Utf8) for e in ELEMENTS], separator=",")
form = form.with_columns(key=key)
subs = pl.read_parquet(g1 / "subs.parquet").filter("vocab").join(form, on="fid")
cores = pl.read_parquet(g1 / "cores.parquet", columns=["cid", "fid", "m"])
cs = pl.read_parquet(g1 / "cs.parquet", columns=["cid", "sid"])
t = pl.read_parquet(res / "targets.parquet").filter("reached").sort("pairs").head(n)
heavy = [e for e in ELEMENTS if e != "H"]
for row in t.iter_rows(named=True):
    p = parse(row["formula"])
    need = subs.select("sid", "cores", *[(pl.lit(p.get(e, 0)) - pl.col(e)).alias(e) for e in ELEMENTS],
                       hb=pl.sum_horizontal(heavy))
    need = need.filter(pl.min_horizontal(ELEMENTS) >= 0).with_columns(hc=pl.sum_horizontal(heavy))
    need = need.filter((pl.col("hc") >= pl.col("hb")) & (pl.col("hc") > 0)).with_columns(key=key)
    pairs = need.join(form.select("fid", "key"), on="key").join(cores, on="fid")
    listed = pairs.join(cs, on=["cid", "sid"], how="semi")
    pairs = pairs.join(cs, on=["cid", "sid"], how="anti")
    s1 = np.log(pairs["m"].to_numpy()) + np.log(pairs["cores"].to_numpy())
    g = int((s1 > row["s0"] + 1e-9).sum())
    e = int(((s1 <= row["s0"] + 1e-9) & (s1 > row["s0"] - 1e-9)).sum())
    print(row["formula"], "pairs", pairs.height, row["pairs"], "listed", listed.height, row["listed"],
          "p1>", g, row["greater_p1"], "p1=", e, row["ties_p1"])
    assert (pairs.height, listed.height, g, e) == (row["pairs"], row["listed"], row["greater_p1"], row["ties_p1"])
print("ok")
