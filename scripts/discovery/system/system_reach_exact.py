"""Resolve only the originally unkeyed tail spellings on the 61 signed Direct misses."""

import hashlib
import json
from collections import Counter

import polars as pl

from casmi.usage import Scope, process
from scripts.discovery.system_reach import references, require


def unknown(rows, store, *, limit=2682):
    """Constrain the only cache-writing call to missing literals in the funded population."""
    names = rows["smiles"].unique().sort()
    found = store.held(names)
    missing = names.filter(~names.is_in(found["smiles"].implode()))
    require(len(missing) <= limit, "unapproved spelling count")
    affected = rows.filter(pl.col("smiles").is_in(missing.implode()))
    require(affected.is_empty() or affected["rank"].min() > 25, "unresolved published slot")
    return missing, len(affected)


def lookup(rows):
    from casmi.chem import MetricKeys
    from casmi.compile_cache import grant

    store = MetricKeys()
    before = len(store)
    missing, n = unknown(rows, store)
    require(n <= 2683, "more unknown positions than registered")
    print(
        "before",
        before,
        "drawings",
        len(missing),
        "positions",
        n,
        "digest",
        hashlib.sha256("\n".join(missing).encode()).hexdigest(),
        flush=True,
    )
    counts = {}
    if len(missing):
        store.keys(missing.to_list(), workers=grant(), chunk=4, counts=counts)
    known = store.held(rows["smiles"].unique()).with_columns(mk=pl.col("key").cast(pl.String))
    result = rows.join(
        known.select("smiles", "mk"), on="smiles", how="left", maintain_order="left", validate="m:1"
    )
    require(
        not result["mk"].null_count() and result["mk"].str.contains("^([A-Z]{14})?$").all(),
        "incomplete or malformed metric index",
    )
    print("after", len(store), counts, flush=True)
    return result


def histogram(targets, rows):
    require(rows["molecule_id"].is_in(targets["molecule_id"].implode()).all(), "extra owner")
    by_owner = (
        rows.join(targets.select("molecule_id", "truth_key"), on="molecule_id", validate="m:1")
        .group_by("molecule_id")
        .agg(
            pl.len().alias("slots"),
            (pl.col("mk") == "").sum().alias("invalid"),
            pl.col("rank").filter(pl.col("mk") == pl.col("truth_key")).min().alias("first"),
            (pl.col("mk") == pl.col("truth_key")).sum().alias("matched"),
        )
    )
    ledger = targets.join(by_owner, on="molecule_id", how="left", validate="1:1")
    prior = pl.col("retained")
    proposed = pl.col("offered")
    result = {}
    for name, selector in (
        ("direct_miss", pl.lit(True)),
        ("retained", prior),
        ("outside_retained", ~prior),
        ("pruned", proposed & ~prior),
        ("unproposed", ~proposed),
    ):
        group = ledger.filter(selector)
        hits = group.drop_nulls("first")
        result[name] = dict(
            n=len(group),
            empty=group["slots"].null_count(),
            slots=group["slots"].sum(),
            invalid=group["invalid"].sum(),
            matching_slots=group["matched"].sum(),
            hits=len(hits),
            ranks=dict(sorted(Counter(hits["first"]).items())),
            absent=len(group) - len(hits),
            credit=hits["masked_c3"].sum() * 0.15 / 238 + (len(hits) - hits["masked_c3"].sum()) * 0.85 / 607,
        )
    return result


def run():
    target, ranked, top = references()
    missed = target.filter(~pl.col("direct"))
    require(
        (len(missed), missed["retained"].sum(), missed["offered"].sum()) == (61, 8, 32), "unapproved cohort"
    )
    rows = ranked.filter(pl.col("molecule_id").is_in(missed["molecule_id"].implode()))
    bound = rows.filter(pl.col("rank") <= 25)
    require(bound["smiles"].is_in(top["smiles"].drop_nulls().implode()).all(), "unbound prefix")
    resolved = lookup(rows)
    expected = top.drop_nulls("smiles").unique()
    visible = resolved.filter(pl.col("rank") <= 25)
    require(visible.join(expected, on=["smiles", "mk"], how="anti").is_empty(), "changed paid key")
    result = histogram(missed, resolved)
    require(all(k > 25 for k in result["direct_miss"]["ranks"]), "changed paid grade")
    return result


if __name__ == "__main__":
    with Scope() as scope:
        result = run()
    print(json.dumps(result), process(), scope.report())
