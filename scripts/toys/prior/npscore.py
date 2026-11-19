"""D2: RDKit NP-likeness of every panel truth and confusable rival (keyed cache `np_score_rdkit`).
Output score_npl.parquet: (kind, id, score) with kind "t" (id = q) or "r" (id = store row)."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.e2s.isomers import IsomerStore
from casmi.studies import prior as pr
from casmi.usage import Scope, process

OUT = "data/tmp/toys_20261119/prior/"

if __name__ == "__main__":
    with Scope() as scope:
        s = IsomerStore(unmasked=True)
        Q = pl.read_parquet(OUT + "queries.parquet", columns=["q", "t_smiles"])
        rows = pl.read_parquet(OUT + "rivals.parquet", columns=["row", "tan"]).filter(pl.col("tan") > 0.3)[
            "row"
        ]
        rows = np.unique(rows.to_numpy())
        smi = s.smiles(rows)
        v = pr.np_scores(sorted(set(smi) | set(Q["t_smiles"].to_list())), workers=8)
        d = dict(zip(v["smiles"].to_list(), v["np_score"].to_list(), strict=True))
        out = pl.concat(
            [
                pl.DataFrame(
                    {"kind": "t", "id": Q["q"].cast(pl.Int64), "score": [d[x] for x in Q["t_smiles"]]}
                ),
                pl.DataFrame({"kind": "r", "id": rows, "score": [d[x] for x in smi]}),
            ]
        )
        out.write_parquet(OUT + "score_npl.parquet")
    rep = {"scope": scope.report(), "main": process()}
    Path(OUT + "npscore_usage.json").write_text(json.dumps(rep, indent=1))
    print(out.group_by("kind").agg(pl.len(), pl.col("score").is_nan().sum()), json.dumps(rep))
