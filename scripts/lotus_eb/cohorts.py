"""Create matched synthetic single-family and mixed acquisition batches."""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
import polars as pl

MIN_FAMILY_KEYS = 8
LAND_PHYLA = ("tracheophyta", "magnoliophyta", "spermatophyta", "bryophyta", "marchantiophyta",
              "anthocerotophyta", "polypodiophyta", "lycopodiophyta", "pinophyta")
LAND_CLASSES = ("magnoliopsida", "liliopsida", "pinopsida", "gnetopsida", "cycadopsida", "ginkgoopsida",
                "polypodiopsida", "lycopodiopsida", "equisetopsida", "psilotopsida", "marattiopsida",
                "marchantiopsida", "jungermanniopsida", "haplomitriopsida", "bryopsida",
                "sphagnopsida", "andreaeopsida", "polytrichopsida", "tetraphidopsida", "takakiopsida",
                "anthocerotopsida", "leiosporocerotopsida")
QUERY_ID = ("panel", "qid")


def _order(*values: object) -> str:
    token = "\0".join(map(str, values)).encode()
    return hashlib.blake2b(token, digest_size=8).hexdigest()


def _mix(part: pl.DataFrame, sizes: np.ndarray) -> np.ndarray:
    """Spread each source family across equally sized slots within one panel."""
    families = part["_single"].to_numpy()
    buckets = [list(np.flatnonzero(families == group)) for group in range(len(sizes))]
    query_ids = part.select(QUERY_ID).rows()
    for bucket in buckets:
        bucket.sort(key=lambda row: _order("mix", *query_ids[row]))
    weights = np.asarray([len(bucket) for bucket in buckets], dtype=np.int64)
    remaining = weights.copy()
    credits = np.zeros_like(weights)
    out = np.empty(len(part), dtype=np.int32)
    for batch, size in enumerate(sizes):
        for _ in range(size):
            credits += weights
            chosen = int(np.argmax(np.where(remaining > 0, credits, np.iinfo(np.int64).min)))
            out[buckets[chosen].pop()] = batch
            credits[chosen] -= len(part)
            remaining[chosen] -= 1
    return out


def _empty(queries: pl.DataFrame) -> pl.DataFrame:
    return queries.select(QUERY_ID).head(0).with_columns(
        *(pl.lit(None, pl.UInt32).alias(name) for name in ("single_batch", "mix_batch"))
    )


def group_cohorts(queries: pl.DataFrame, taxonomy: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Isolate retrospective family labels from the batch inputs used at inference."""
    key = "truth_key"
    lookup = "truth_ik14" if "truth_ik14" in queries else key
    accepted = queries.select(*QUERY_ID, key, pl.coalesce(lookup, key).alias("ik14"))
    if accepted.select(QUERY_ID).is_duplicated().any() or any(
        accepted[column].null_count() for column in (*QUERY_ID, key)
    ):
        raise ValueError("cohort query identity is incomplete or repeated")
    unique = accepted.sort(QUERY_ID).unique(subset=key, keep="first", maintain_order=True)
    plant_only = {"phylum", "class"} <= set(taxonomy.columns)
    taxon = taxonomy.select("ik14", "family", *(("phylum", "class") if plant_only else ()))
    linked = unique.join(taxon, on="ik14", how="left", validate="m:1")
    n_family = pl.col("family").list.len().fill_null(0)
    exact = linked.filter(n_family == 1)
    if plant_only:
        phylum = pl.col("phylum").list.first()
        exact = exact.filter(
            (pl.col("phylum").list.len() == 1) &
            (phylum.is_in(LAND_PHYLA) | ((phylum == "streptophyta") &
                (pl.col("class").list.len() == 1) & pl.col("class").list.first().is_in(LAND_CLASSES)))
        )
    exact = exact.select(*QUERY_ID, _taxon=pl.col("family").list.first())
    families = exact.group_by("_taxon").len().filter(pl.col("len") >= MIN_FAMILY_KEYS).sort("_taxon")
    census = {
        "provenance": "synthetic_single_lotus_plant_family" if plant_only else "synthetic_single_lotus_family",
        "annotation_key": lookup,
        "metric_deduplication": "first panel and query ID",
        "min_independent_keys": MIN_FAMILY_KEYS,
        "input_queries": accepted.height,
        "duplicate_metric_queries": accepted.height - unique.height,
        "without_exact_family": linked.filter(n_family == 0).height,
        "multiple_exact_families": linked.filter(n_family > 1).height,
        "outside_unambiguous_land_plant_lineage": linked.filter(n_family == 1).height - exact.height,
        "below_min_family_keys": exact.height - int(families["len"].sum()),
        "eligible_families": dict(families.iter_rows()),
        "queries": 0,
        "control_valid": False,
        "batches": [],
    }
    if len(families) < 2:
        census["control_invalid_reason"] = "fewer than two independently supported families"
        return _empty(queries), census
    cap = int(families["len"].min())
    supported = exact.join(families.with_row_index("_single").select("_taxon", "_single"),
                           on="_taxon", how="inner", validate="m:1")
    order = pl.Series("_order", [_order("cap", *pair) for pair in supported.select(QUERY_ID).iter_rows()])
    cohort = (supported.with_columns(order).sort("_order", *QUERY_ID)
              .group_by("_single").head(cap).sort(QUERY_ID))
    census["queries"] = cohort.height
    census["queries_per_family"] = cap
    census["excluded_to_equalize"] = supported.height - cohort.height
    pieces = []
    for part in cohort.partition_by("panel", maintain_order=True):
        sizes = np.bincount(part["_single"].to_numpy(), minlength=len(families))
        pieces.append(part.with_columns(pl.Series("_mix", _mix(part, sizes))))
    combined = pl.concat(pieces)
    mixed = combined.partition_by("_mix", as_dict=True)
    for index, taxon_name in enumerate(families["_taxon"]):
        part = mixed[(index,)]
        counts = Counter(part["_taxon"])
        census["batches"].append({
            "batch": index, "single_family": taxon_name, "queries": cap,
            "mix_families": len(counts), "mix_max_share": max(counts.values()) / cap,
            "mix_family_hhi": sum((count / cap) ** 2 for count in counts.values()),
            "panel_counts": dict(part.group_by("panel").len().iter_rows()),
        })
    census["control_valid"] = all(batch["mix_families"] >= 2 for batch in census["batches"])
    if not census["control_valid"]:
        census["control_invalid_reason"] = "panel-matched allocation leaves some control batches single-family"
    assignment = combined.select(*QUERY_ID, single_batch=pl.col("_single"), mix_batch=pl.col("_mix").cast(pl.UInt32))
    return assignment, census
