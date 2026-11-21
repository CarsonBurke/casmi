"""Which of a prepared sample's edit products come from the truth's own seed (CPU), for `edits_sample.py`.

Per (bag, product InChIKey14) over the bags' served one-edit routes (`Roster.edit_routes_many`, roster v2 as served):
`truth_seed`, some route's seed is the truth itself (seed InChIKey14 = the bag's truth key: a one-edit neighbour of
the truth); `sibling`, some route's seed also yields the truth (the truth is an edit product of that seed, and this
product is another). `Roster.edit_routes_many` lives on the roster branch:

    PYTHONPATH=.worktrees/roster/src edits_routes.py SAMPLE_DIR

writes SAMPLE_DIR/routes.parquet.
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

from casmi.roster import Roster

ROSTER = Path("data/roster/v2")


def main(d: Path) -> None:
    bags = pl.read_parquet(d / "bags.parquet", columns=["qid", "key"]).with_columns(pl.col("qid").cast(pl.UInt32))
    routes = Roster.open(ROSTER).edit_routes_many(bags["qid"].to_numpy(), smiles=False).select(
        "qid", "seed", "seed_ik14", "ik14", "is_truth").join(bags, on="qid")
    yields_truth = routes.filter("is_truth").select("qid", "seed").unique()
    out = routes.join(yields_truth.with_columns(sibling=pl.lit(True)), on=["qid", "seed"], how="left").group_by(
        "qid", "ik14").agg(truth_seed=(pl.col("seed_ik14") == pl.col("key")).any(),
                           sibling=pl.col("sibling").fill_null(False).any(), routes=pl.len())
    out.write_parquet(d / "routes.parquet")
    per = out.group_by("qid").agg(products=pl.len(), truth_seed=pl.col("truth_seed").sum(),
                                  sibling=pl.col("sibling").sum()).join(
        bags.select("qid"), on="qid", how="right").fill_null(0)
    print(f"{routes.height} routes over {bags.height} bags; {yields_truth['qid'].n_unique()} bags whose truth is an "
          f"edit product")
    print(per.describe())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
