"""Aggregate exposed candidate origins. No row or panel feature may reach FIT."""

from pathlib import Path

import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import incumbent_transfer as archive
from scripts.discovery import writer_balanced as io
from scripts.discovery.historical_exposure_stats import ROOT as PANEL, SHA
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_guided_fit_20261212")


def census(scope):
    p = checked(archive.ROOT / "v13_slates.parquet", archive.SLATES)
    allowed = pl.read_parquet(checked(PANEL / "ledger.parquet", SHA), columns=["qid"])["qid"]
    x = (
        pl.scan_parquet(p)
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(allowed.implode()))
        .select(
            "qid", "ik14", "written", "generated", "member", "guided", "guided_kind", "edit_kind", "score"
        )
        .collect()
    )
    require(len(x) == 421417 and len(allowed) == 845, "foreign archive")
    y = (
        x.sort(["qid", "score", "ik14"], descending=[False, True, False])
        .group_by("qid", maintain_order=True)
        .head(15)
    )
    z = y.filter(~pl.col("member") | pl.col("written"))
    cases = (
        z.group_by("written", "generated", "guided", "guided_kind", "edit_kind")
        .len()
        .sort("len", descending=True)
    )
    print(cases.head(30).to_dicts(), flush=True)
    ROOT.mkdir(exist_ok=True)
    io.publish(
        ROOT / "scope.json",
        scope,
        program=digest(__file__),
        rows=len(y),
        active=x["qid"].n_unique(),
        generated=len(z),
        archive=archive.SLATES,
        summary=cases.to_dicts(),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        census(scope)
