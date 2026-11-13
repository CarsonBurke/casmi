"""90% (pool, cls)-stratified bootstrap intervals for the loss decomposition (reads OUT/queries.parquet; seconds)."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from scripts.weight_space.p2_ranker_common import OUT


def main() -> None:
    q = pl.read_parquet(OUT / "queries.parquet").filter(pl.col("pool") != "e180")
    r = q["s2_rank"].fill_null(1e9).to_numpy()
    ins, inp = q["in_short"].to_numpy(), q["in_pool"].to_numpy()
    rr = q["rr"].to_numpy()
    b = {"absent": ~inp, "out_of_shortlist": inp & ~ins, "rank1": ins & (r < 2), "rank2_25": ins & (r >= 2) & (r <= 25),
         "rank_gt25": ins & (r > 25)}
    cells = (q["pool"] + "/" + q["cls"]).to_numpy()
    rng = np.random.default_rng(0)
    res = {}
    for wc in ("wh", "lbw"):
        w = q[wc].to_numpy()
        loss = w * (1 - rr)
        stats = {k: [] for k in [*b, "mrr", "ceiling_s2"]}
        for _ in range(4000):
            tot = {k: 0.0 for k in stats}
            for c in np.unique(cells):
                i = np.flatnonzero(cells == c)
                d = i[rng.integers(0, len(i), len(i))]
                scale = w[i].sum() / w[d].sum()
                for k, m in b.items():
                    tot[k] += scale * loss[d][m[d]].sum()
                tot["mrr"] += scale * (w[d] * rr[d]).sum()
                tot["ceiling_s2"] += scale * (w[d] * ins[d]).sum()
            for k in stats:
                stats[k].append(tot[k])
        point = {k: float(loss[m].sum()) for k, m in b.items()} | {"mrr": float(w @ rr), "ceiling_s2": float(w @ ins)}
        res[wc] = {k: {"point": point[k], "ci90": [float(x) for x in np.quantile(v, [0.05, 0.95])]} for k, v in stats.items()}
    (OUT / "decomp_ci.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
