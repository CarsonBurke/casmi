"""Exact roster and exposure bindings for out-of-sample SetRank channels.

A reader producer audits the complete checkpoint lineage and publishes a
normalized held table plus its source receipts. The consumer supplies the
receipts it has qualified. This module checks the bindings and coverage of
those audited claims. The source audits establish the actual exclusions.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from casmi.receipt import differences, file_digest

EXPOSURE_ROLES = ("fit", "init", "selection", "teacher", "copies")
_QUERY = ("qid", "metric_key", "family", "scans")
_IDENTITY = ("qid", "metric_key", "family")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _identity(frame: pl.DataFrame, keys: Sequence[str], name: str) -> None:
    """Require unique, nonempty scalar keys before using a join as a validation."""
    for key in keys:
        column = frame[key]
        if not (column.dtype.is_integer() or column.dtype == pl.String):
            raise ValueError(f"{name}.{key} must be integer or string")
        if column.null_count() or (column.dtype == pl.String and (column.str.len_chars() == 0).any()):
            raise ValueError(f"{name}.{key} has missing identities")
    if frame.select(keys).is_duplicated().any():
        raise ValueError(f"{name} has duplicate identities for {tuple(keys)}")


def _subset(left: pl.DataFrame, right: pl.DataFrame, keys: Sequence[str], message: str) -> None:
    if any(left.schema[k] != right.schema[k] for k in keys) or left.join(right.select(keys), on=keys, how="anti").height:
        raise ValueError(message)


@dataclass(frozen=True)
class ScoreRoster:
    """Order-preserving candidate keys and a digest of the exact roster files.

    Query rows require `qid`, `metric_key`, `family` and `scans`. Use stable
    acquisition IDs, including their store namespace when IDs are local.
    The candidate key consists of `qid` and an exact drawing or site ID.
    Use a site ID if the same physical drawing appears twice in a query.
    Fold partitions reuse the same frozen query and candidate roster files.
    """

    queries: pl.DataFrame
    candidates: pl.DataFrame
    drawing: str
    queries_digest: dict
    candidates_digest: dict

    @property
    def site(self) -> tuple[str, str]:
        return ("qid", self.drawing)

    @classmethod
    def open(cls, queries: Path, candidates: Path, *, drawing: str = "smiles") -> ScoreRoster:
        if drawing in {*_QUERY, "checkpoint", "role"}:
            raise ValueError("drawing must name a distinct physical drawing or site column")
        query = pl.read_parquet(queries, columns=_QUERY)
        roster = pl.read_parquet(candidates, columns=["qid", drawing])
        _identity(query, ["qid"], "queries")
        if (query.schema["metric_key"] != pl.String
                or not query["metric_key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()):
            raise ValueError("queries must carry exact CASMI metric keys")
        family = query["family"]
        if not (family.dtype.is_integer() or family.dtype == pl.String) or family.null_count():
            raise ValueError("queries must carry closed family identifiers")
        if family.dtype == pl.String and (family.str.len_chars() == 0).any():
            raise ValueError("queries have empty family identifiers")
        scans = query["scans"]
        if not isinstance(scans.dtype, pl.List) or scans.null_count():
            raise ValueError("queries must bind exact acquisition IDs")
        scan_type = scans.dtype.inner
        if not (scan_type.is_integer() or scan_type == pl.String):
            raise ValueError("acquisition IDs must be integer or string")
        missing = pl.element().is_null()
        if scan_type == pl.String:
            missing |= pl.element().str.len_chars() == 0
        if scans.list.eval(missing).list.any().any():
            raise ValueError("queries have missing acquisition IDs")
        _identity(roster, ["qid", drawing], "candidates")
        _subset(roster, query, ["qid"], "candidate queries are outside the roster")
        return cls(query, roster, drawing, file_digest(queries), file_digest(candidates))


def score_manifest(roster: ScoreRoster, scores: Path, held: Path,
                   lineage: Mapping[str, Mapping[str, Path]]) -> dict:
    """Bind a cache to source receipts already qualified by the consumer."""
    for checkpoint, sources in lineage.items():
        if not _SHA256.fullmatch(checkpoint) or set(sources) != set(EXPOSURE_ROLES):
            raise ValueError("each checkpoint hash needs all five exposure source receipts")
    source_paths = {path for sources in lineage.values() for path in sources.values()}
    sources_by_path = {path: file_digest(path) for path in source_paths}
    return {
        "format": 1,
        "site": list(roster.site),
        "queries": roster.queries_digest,
        "candidates": roster.candidates_digest,
        "scores": file_digest(scores),
        "held": file_digest(held),
        "lineage": {
            checkpoint: {role: sources_by_path[path] for role, path in sources.items()}
            for checkpoint, sources in lineage.items()
        },
    }


def load_scores(roster: ScoreRoster, scores: Path, held: Path, manifest: Path, *, channels: Sequence[str],
                lineage: Mapping[str, Mapping[str, Path]]) -> pl.DataFrame:
    """Read allowlisted floating point channels in roster order.

    Score rows carry `checkpoint` (SHA-256). The normalized held table
    carries `checkpoint, qid, metric_key, family, role`, one row for each
    query and role certified as excluded. The fit audit includes trained
    negatives and auxiliary heads. The copy audit includes processed
    copies. For a role with no dependency, its source receipt documents
    that fact and certifies the same scoped queries.

    Sparse exports preserve unscored candidates as null. A channel with no
    finite support is refused. The output exposes only site IDs and the
    requested channels, leaving certificate metadata outside model inputs.
    """
    channels = tuple(channels)
    if not channels or len(set(channels)) != len(channels) or (
        set(channels) & {*roster.site, *_QUERY, "checkpoint", "role"}
    ):
        raise ValueError("supply distinct feature channel names")
    expected = score_manifest(roster, scores, held, lineage)
    if changed := differences(json.loads(manifest.read_text()), expected):
        raise ValueError(f"reader cache binding changed: {', '.join(changed)}")

    cache = pl.read_parquet(scores, columns=[*roster.site, "checkpoint", *channels])
    _identity(cache, roster.site, "scores")
    _subset(cache, roster.candidates, roster.site, "reader score sites are outside the roster")
    if cache.schema["checkpoint"] != pl.String or cache["checkpoint"].null_count() or (
        set(cache["checkpoint"].unique()) - set(lineage)
    ):
        raise ValueError("reader scores use a checkpoint outside the qualified lineage")
    reads = cache.select("qid", "checkpoint").unique()
    _identity(reads, ["qid"], "checkpoint assignments")
    finite_qids = cache.filter(pl.any_horizontal(pl.col(channel).is_finite() for channel in channels)).select("qid")
    acquired = roster.queries.filter(pl.col("scans").list.len() > 0)
    _subset(finite_qids, acquired, ["qid"], "reader scored a query without bound acquisitions")
    for channel in channels:
        values = cache[channel]
        if not values.dtype.is_float() or values.is_infinite().any():
            raise ValueError(f"channel {channel} must contain finite scores, NaN or null")
        if not values.is_finite().any():
            raise ValueError(f"channel {channel} has no finite coverage")

    witness = pl.read_parquet(held, columns=["checkpoint", *_IDENTITY, "role"])
    _identity(witness, ["checkpoint", "qid", "role"], "held")
    if set(witness["checkpoint"].unique()) - set(lineage) or set(witness["role"].unique()) - set(EXPOSURE_ROLES):
        raise ValueError("held certificate contains an unknown checkpoint or role")
    _subset(witness, roster.queries, _IDENTITY, "held query metric key or family disagrees with the roster")
    required = reads.join(pl.DataFrame({"role": EXPOSURE_ROLES}), how="cross")
    _subset(required, witness, ["checkpoint", "qid", "role"], "scored query is missing a held exposure witness")
    return roster.candidates.join(
        cache.select(*roster.site, *(pl.col(channel).fill_nan(None) for channel in channels)),
        on=roster.site, how="left", maintain_order="left", validate="1:1",
    )


@dataclass(frozen=True)
class GroupFold:
    """One outer test fold, one separate calibration fold, and three fit folds."""

    queries: pl.DataFrame
    blocked_fit_keys: pl.Series

    def fit_candidates(self, candidates: pl.DataFrame) -> pl.DataFrame:
        """Fit slates with embargoed truth identities removed even as rivals."""
        keys = candidates["metric_key"]
        if keys.dtype != pl.String or not keys.str.contains(r"^[A-Z]{14}$").fill_null(False).all():
            raise ValueError("fit candidates need exact metric keys")
        fit = self.queries.filter(pl.col("role") == "fit").select("qid")
        return candidates.join(fit, on="qid", how="semi", maintain_order="left").filter(
            ~pl.col("metric_key").is_in(self.blocked_fit_keys.implode()),
        )


def group_fold(roster: ScoreRoster, assignments: pl.DataFrame, outer: int, *,
               external: pl.DataFrame | None = None) -> GroupFold:
    """Apply a frozen 5-fold map of `qid, fold` with separate calibration.

    Optional external embargo rows carry exact `metric_key` and closed
    `family` values from the same namespace as the W1 roster. The embargo
    removes those whole groups from all internal roles before candidate
    filtering. The outer and calibration rosters remain untouched by
    fit-only negative exclusions.
    """
    if outer not in range(5) or not assignments.schema["fold"].is_integer():
        raise ValueError("use integer folds 0 through 4")
    folds = assignments.select("qid", "fold")
    _identity(folds, ["qid"], "folds")
    _subset(roster.queries, folds, ["qid"], "a roster query has no fold")
    _subset(folds, roster.queries, ["qid"], "fold assignments contain foreign queries")
    if folds["fold"].null_count() or set(folds["fold"].unique()) != set(range(5)):
        raise ValueError("the roster must represent all five folds")
    q = roster.queries.join(folds, on="qid", validate="1:1", maintain_order="left")
    for column in ("metric_key", "family"):
        if q.group_by(column).agg(pl.col("fold").n_unique().alias("folds")).filter(pl.col("folds") > 1).height:
            raise ValueError(f"{column} crosses the frozen folds")
    if q.group_by("metric_key").agg(pl.col("family").n_unique().alias("n")).filter(pl.col("n") > 1).height:
        raise ValueError("the same metric key has multiple family labels")
    reserve = q.head(0).select("metric_key")
    if external is not None:
        for column in ("metric_key", "family"):
            if external.schema[column] != q.schema[column] or external[column].null_count():
                raise ValueError(f"external embargo has invalid {column}")
        if not external["metric_key"].str.contains(r"^[A-Z]{14}$").all():
            raise ValueError("external embargo needs exact metric keys")
        touched = q.filter(pl.col("metric_key").is_in(external["metric_key"].implode()))["family"]
        families = pl.concat([external["family"], touched]).unique()
        related = q.filter(pl.col("family").is_in(families.implode()))
        q = q.join(related.select("qid"), on="qid", how="anti", maintain_order="left")
        reserve = pl.concat([external.select("metric_key"), related.select("metric_key")])
    q = q.with_columns(role=pl.when(pl.col("fold") == outer).then(pl.lit("test"))
                       .when(pl.col("fold") == (outer + 1) % 5).then(pl.lit("calibration")).otherwise(pl.lit("fit")))
    if q["role"].n_unique() != 3:
        raise ValueError("external embargo removed an entire CV role")
    blocked = pl.concat([reserve, q.filter(pl.col("role") != "fit").select("metric_key")])
    return GroupFold(q, blocked["metric_key"].unique())
