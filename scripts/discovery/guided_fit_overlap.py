"""Measure structural resemblance to the first live listed candidate in exposed W1."""

import numpy as np
import polars as pl
from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import retrieval_v13 as w
from scripts.discovery.guided_fit_census import ROOT, io, archive
from scripts.discovery.refit_model_data import require, digest

PACK = "ace69f8325d6d0025a529e6c731e2b63ce90f63701b2c559b65c821ff4227157"


def run(scope):
    _, slots, _, loc, bits = w.load(PACK)
    x = (
        pl.scan_parquet(checked(archive.ROOT / "v13_slates.parquet", archive.SLATES))
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(slots["qid"].unique().implode()))
        .select("qid", "ik14", "score", "written", "member", "guided", "formula")
        .collect()
    )
    require(x.select("qid", "ik14").equals(slots.select("qid", "ik14")), "slots drift")
    x = x.with_row_index("slot").sort(["qid", "score", "ik14"], descending=[False, True, False])
    listed = pl.col("member") & ~pl.col("written")
    first = (
        x.filter(listed)
        .group_by("qid")
        .agg(pl.col("slot").first().alias("base"), pl.col("formula").first().alias("composition"))
    )
    y = (
        x.group_by("qid", maintain_order=True)
        .head(15)
        .join(first, on="qid", how="inner", maintain_order="left")
        .filter(pl.col("slot") != pl.col("base"))
    )
    a, b = (bits[loc[y[k].to_numpy()], :256] for k in ["base", "slot"])
    sim = np.bitwise_count(a & b).sum(1) / np.bitwise_count(a | b).sum(1)
    result = {}
    for name, mask in {
        "written": pl.col("written"),
        "listed": listed,
        "guided": ~listed & pl.col("guided"),
        "rest": ~listed & ~pl.col("written") & ~pl.col("guided"),
    }.items():
        v = y.select(mask.fill_null(False)).to_series().to_numpy()
        s = v & (y["formula"] == y["composition"]).to_numpy()
        result[name] = dict(
            count=int(v.sum()),
            same=int(s.sum()),
            quantile=np.quantile(sim[s], [0.1, 0.25, 0.5, 0.75, 0.9]).tolist(),
        )
    print(result, flush=True)
    io.publish(ROOT / "overlap.json", scope, program=digest(__file__), pack=PACK, summary=result)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
