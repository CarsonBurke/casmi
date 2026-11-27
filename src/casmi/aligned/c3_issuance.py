"""Validate acquisition identity and apply C3 in the final answer ordering."""

from __future__ import annotations

import numpy as np
import polars as pl

from casmi.aligned.c3_placement import SLOTS, Placement
from casmi.chem import metric_keys
from casmi.metric import MAX_RANK

VALIDATED_DOMAINS = ("qtof", "timstof")


def acquire(route: pl.DataFrame, queries: pl.DataFrame, domains: np.ndarray, ce: np.ndarray) -> pl.DataFrame:
    """Check live route identities and evaluate the measured-domain fallback."""
    reference = queries.select("qid", pl.col("spectra").alias("measured"))
    selected = route.select("qid", "spectra", "p_absent").join(
        reference, on="qid", how="left", validate="1:1", maintain_order="left",
    )
    if selected["measured"].null_count() or not selected["spectra"].equals(selected["measured"], check_names=False):
        raise ValueError("C3 route does not bind the live scan lists")
    probability = selected["p_absent"].to_numpy()
    if not (np.isfinite(probability) & (probability >= 0.) & (probability <= 1.)).all():
        raise ValueError("invalid live absence probability")
    measured = []
    for rows in selected["spectra"]:
        scan = np.asarray(rows, dtype=np.int64)
        if (scan < 0).any() or (scan >= len(domains)).any():
            raise ValueError("C3 route references a scan outside the live store")
        measured.append(bool(len(scan) and (np.isfinite(ce[scan]).any()
                                            or np.isin(domains[scan], VALIDATED_DOMAINS).all())))
    return selected.drop("measured").with_columns(pl.Series("admit", measured, dtype=pl.Boolean))


def head(ranked: pl.DataFrame, requests: pl.DataFrame, workers: int) -> pl.DataFrame:
    """Read the same measured-key head as the frozen top_answers seam."""
    shelf = (ranked.join(requests.filter("admit").select("qid"), on="qid", how="semi")
             .filter(pl.col("score").is_finite())
             .sort(["qid", "score", "ik14"], descending=[False, True, False])
             .group_by("qid", maintain_order=True).head(4 * MAX_RANK))
    if shelf.is_empty():
        return shelf.with_columns(pl.Series("key", [], dtype=pl.String), pl.Series("level", [], dtype=pl.Int32))
    m = metric_keys(shelf["smiles"].to_list(), workers)
    return (shelf.with_columns(pl.Series("key", m.astype(str)))
            .filter(pl.col("key").str.len_chars() == 14)
            .unique(["qid", "key"], maintain_order=True)
            .with_columns(pl.col("score").rank("min", descending=True).over("qid").cast(pl.Int32).alias("level")))


def gaps(incumbent: pl.DataFrame, requests: pl.DataFrame) -> pl.DataFrame:
    minima = incumbent.group_by("qid").agg(
        pl.len().cast(pl.Int32).alias("length"),
        *(pl.col("level").filter(pl.col("level") >= s).min().alias(f"gap_{s}") for s in SLOTS),
    )
    return (requests.join(minima, on="qid", how="left", validate="1:1")
            .with_columns(pl.col("length").fill_null(0))
            .with_columns(*(pl.col(f"gap_{s}").fill_null(pl.col("length") + 1) for s in SLOTS)))


def issue(plain: pl.DataFrame, ranked: pl.DataFrame, candidates: pl.DataFrame, route: pl.DataFrame,
          placement: Placement, workers: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Replace only admitted answer lists, preserving their incumbent order and tie blocks.

    `plain` comes directly from the incumbent answer function. The generated table
    has already been checked for exact-key novelty on the full parent slate.
    """
    if plain["qid"].is_duplicated().any():
        raise ValueError("the incumbent answer table repeats a query")
    incumbent = head(ranked, route, workers)
    query = gaps(incumbent, route)
    available = candidates.join(query.filter("admit").select("qid"), on="qid", how="semi")
    if not available.join(incumbent.select("qid", "key"), on=["qid", "key"], how="semi").is_empty():
        raise ValueError("generated candidates repeat an incumbent metric key")
    plan = placement.plan(available, query)
    chosen = (plan.filter(pl.col("keys").list.len() > 0)
              .explode("keys", "slots", empty_as_null=False).rename({"keys": "key", "slots": "slot"})
              .join(available.select("qid", "key", "smiles"), on=["qid", "key"], validate="1:1", maintain_order="left"))
    if chosen.is_empty():
        return plain, plan
    choosers = chosen.select("qid").unique()
    replaced = []
    base_answers = dict(plain.select("qid", "smiles").iter_rows())
    per_query = incumbent.partition_by("qid", as_dict=True)
    slot_info = {r["qid"]: r for r in query.iter_rows(named=True)}
    for (qid,), group in chosen.partition_by("qid", as_dict=True).items():
        before = per_query.get((qid,))
        incumbents = [] if before is None else before["smiles"].to_list()
        if incumbents[:MAX_RANK] != base_answers.get(qid, []):
            raise ValueError("C3 head differs from the incumbent's output order")
        inserts = group.select("slot", "smiles").iter_rows()
        at = 0
        merged = []
        for slot, smiles in inserts:
            boundary = slot_info[qid][f"gap_{slot}"] - 1
            merged.extend(incumbents[at:boundary])
            merged.append(smiles)
            at = boundary
        merged.extend(incumbents[at:])
        replaced.append((qid, merged[:MAX_RANK]))
    new = pl.DataFrame(replaced, schema=plain.schema, orient="row")
    return pl.concat([plain.join(choosers, on="qid", how="anti"), new]).sort("qid"), plan
