"""Describe reporting-regime changes at fixed prior count and formula."""

import json

import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import isolation_incidence_grade as run
from scripts.discovery.refit_model_data import digest, require

C, data = run.C, run.data


def winners(events, shelf, start, end):
    reports = (
        events.filter(C("year").is_between(start, end))
        .group_by("key", "formula")
        .agg(dated_outcome=C("refyear").is_not_null().any())
    )
    slate = shelf.with_columns(associated=C("plant") > C("count"))
    matches = slate.filter(C("associated").n_unique().over("count", "formula") > 1).join(
        reports, on=["key", "formula"], validate="1:1"
    )
    return {
        label: dict(n=len(cell), green=int(cell["associated"].sum()))
        for label, cell in dict(
            all=matches, known=matches.filter(C("dated_outcome")), proxy=matches.filter(~C("dated_outcome"))
        ).items()
    }


def audit():
    doc = json.loads(checked(run.ROOT / "issue.json", run.PIN).read_bytes())
    require(doc["program"] == digest(data.__file__) and not doc["transfer"], "different logs")
    past = pl.read_parquet(checked(run.ROOT / "past.parquet", doc["past"]))
    events, block = data.earlier.issue.read()
    require(block == doc["block"], "changed veto")
    records = events.filter(C("lotus"))
    result = {}
    for cut, start, end in data.DATES.PERIODS[1:]:
        part = doc["reports"][str(cut)]
        x = pl.read_parquet(checked(run.ROOT / f"{cut}.parquet", part["table"]))
        masks = data.io.load(run.ROOT / f"{cut}.npz", part["mask"]).allowed
        a = [winners(records, past.filter(mask), 2006, 2009) for mask in masks]
        b = winners(records, x, start, end)
        result[cut] = dict(train=a, receivers=b)
        print(cut, [v["all"] for v in a], b, flush=True)
    return dict(issue=run.PIN, program=digest(__file__), transfer=False, results=result)


if __name__ == "__main__":
    with usage.Scope() as scope:
        data.io.publish(run.ROOT / "shift.json", scope, **audit())
