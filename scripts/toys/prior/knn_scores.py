"""D5 scores from knn_<ref>.npz: per candidate (truth or confusable rival) its catalogue-NP neighbourhood.

Variants:
- `s` the truth plays unlisted, its series present (a listed series, unlisted member): the truth is removed from the
  reference for every candidate. The job-2 view (an unlisted truth against non-catalogue rivals).
- `l` the truth listed: each candidate drops only itself, so rivals count the truth as a neighbour. The job-1 view
  (catalogue NP against catalogue NP). Derived exactly from `s` plus the truth-rival Tanimoto, for truths that are
  catalogue NP representatives (X, L, M); identical to `s` on N.
- `x` the truth's series removed from the reference (a novel series). By construction the truth's top is < .7.
Scores: top = nearest catalogue NP similarity, with log1p(count >= .6) / 1e3 breaking exact ties; n6 =
log1p(count >= .6) with top / 1e3 breaking ties. Output score_knn_<variant>_<score>.parquet (q, row; -1 = the truth).
"""

import numpy as np
import polars as pl

OUT = "data/tmp/toys_20261119/prior/"


def write(z, tag, top, count6):
    n6 = np.log1p(count6.astype(np.float64))
    top = top.astype(np.float64)
    for name, sc in (("top", top + n6 / 1e3), ("n6", n6 + top / 1e3)):
        pl.DataFrame({"q": z["q"], "row": z["row"], "score": sc}).write_parquet(
            OUT + f"score_knn_{tag}_{name}.parquet"
        )


if __name__ == "__main__":
    z = np.load(OUT + "knn_np.npz")
    edges = np.asarray(z["edges"])
    e6 = int(np.flatnonzero(np.isclose(edges, 0.6))[0])
    write(z, "s", z["top"][:, 0], z["counts"][:, 0, e6])
    write(z, "x", z["top"][:, 1], z["counts"][:, 1, e6])
    # listed: add the truth back as a reference for its rivals when it is a catalogue NP representative
    Q = pl.read_parquet(OUT + "queries.parquet", columns=["q", "t_row", "t_np"])
    listed = (Q["t_row"].to_numpy() >= 0) & Q["t_np"].fill_null(False).to_numpy().astype(bool)
    R = pl.read_parquet(OUT + "rivals.parquet", columns=["q", "row", "tan"]).filter(pl.col("tan") > 0.3)
    tan = (
        pl.DataFrame({"q": z["q"].astype(np.int32), "row": z["row"]})
        .join(R.with_columns(pl.col("q").cast(pl.Int32)), on=["q", "row"], how="left", maintain_order="left")[
            "tan"
        ]
        .fill_null(0.0)
        .to_numpy()
    )
    add = (z["row"] >= 0) & listed[z["q"]] & (tan >= edges[0])
    top = np.where(add, np.maximum(z["top"][:, 0], tan), z["top"][:, 0])
    count6 = z["counts"][:, 0, e6] + (add & (tan >= edges[e6]))
    write(z, "l", top, count6)
    print(
        f"candidates {len(z['q']):,}; rivals gaining the truth as a neighbour {int(add.sum()):,}; "
        f"as their nearest {int((add & (tan > z['top'][:, 0])).sum()):,}"
    )
