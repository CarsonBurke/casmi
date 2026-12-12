"""Project the original archive's alias-aware truth labels after blind pricing."""

import polars as pl

from casmi import usage

from .v13_domain_data import BASE, FAMILY, LEDGER, PINS, ROOT, check, publish, query, sha

GROWN = BASE.parent / "eval_v2g/pool.parquet"
AXIS = ROOT.parent / "inverse2_20261121/token_sides/axis/axis.parquet"


def rows():
    ids = query().select("qid", "pool", "cls", "masked_c3")
    ledger = pl.read_parquet(check(LEDGER, PINS[LEDGER]), columns=["qid", "merged_family", "truth_key"])
    family = pl.read_parquet(check(FAMILY, PINS[FAMILY]), columns=["qid", "truth_formula", "truth_key"])
    roster = ids.join(ledger, on="qid", validate="1:1").join(family, on=["qid", "truth_key"], validate="1:1")
    assert len(roster) == 337
    cuts = pl.col("qid").is_in(roster["qid"].implode())
    for kind, source in [("first", BASE / "pool.parquet"), ("grown", GROWN)]:
        matches = (
            pl.scan_parquet(source)
            .filter(cuts & pl.col("is_true"))
            .select("qid", "ik14", "in_pubchem", "in_lotus", "in_coconut", "in_library")
            .collect()
        )
        hits = matches.group_by("qid").agg(
            pl.col("ik14").alias(kind),
            pl.any_horizontal(pl.exclude("qid", "ik14")).any().alias(kind + "_listed"),
        )
        roster = roster.join(hits, on="qid", how="left", validate="1:1")
    assert roster.filter(pl.col("masked_c3") & pl.col("first_listed")).is_empty()
    print(
        roster.group_by("pool", "cls").agg(
            pl.len(),
            pl.col("first").count(),
            pl.col("grown").count(),
            pl.col("first_listed").sum(),
            pl.col("grown_listed").sum(),
        ),
        flush=True,
    )
    roster.sort("qid").write_parquet(ROOT / "truth.parquet")
    pl.scan_parquet(AXIS).filter(cuts).select("qid", "ik14", "a_u_other").sink_parquet(ROOT / "prior.parquet")


if __name__ == "__main__":
    with usage.Scope() as scope:
        rows()
    publish(
        ROOT / "support.json",
        scope,
        code=sha(__file__),
        inputs={str(p): sha(p) for p in (BASE / "pool.parquet", GROWN, AXIS)},
        truth=sha(ROOT / "truth.parquet"),
        prior=sha(ROOT / "prior.parquet"),
    )
