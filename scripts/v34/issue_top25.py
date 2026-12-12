"""Issue one physical arm from RawReader.score and its original canonical roster.

Use the serving metadata's issued_keys (mk), never its source metric_keys.
Pass the complete roster through the reader before collapsing drawing aliases.
"""

from __future__ import annotations

import polars as pl

from casmi.metric import MAX_RANK
from scripts.v34.raw_reader import SCORES, require


def issue_top25(roster: pl.DataFrame, scored: pl.DataFrame, *, arm: str) -> pl.DataFrame:
    """Return parallel mk, smiles and score lists per molecule_id, without CSV padding.

    A physical arm supplies both scores in the v33 serving order, so exact
    ties use ascending canonical key. Within a tied key choose the lexical
    drawing to avoid dependence on proposal order. Keep full precision here.
    Expected RR with tolerance ties requires the original untruncated scores.
    """
    require(arm in SCORES, "unknown physical arm")
    identity = ["molecule_id", "smiles"]
    rows = roster.select(*identity, "mk")
    tape = scored.select("slot", *identity, "n_scans", arm).sort("slot")
    require(
        tape["slot"].dtype.is_integer()
        and tape.select("slot", *identity).equals(rows.select(identity).with_row_index("slot")),
        "score slots do not match roster",
    )
    require(
        rows.height > 0
        and all(rows[c].null_count() == 0 and (rows[c].cast(pl.String) != "").all() for c in identity)
        and rows["mk"].str.contains(r"^[A-Z]{14}$").fill_null(False).all(),
        "invalid canonical roster",
    )
    scans = tape["n_scans"]
    score = tape[arm].fill_nan(None).alias("score")
    require(
        scans.dtype.is_integer()
        and scans.null_count() == 0
        and (scans >= 0).all()
        and ((scans == 0) == score.is_null()).all()
        and score.drop_nulls().is_finite().all(),
        "invalid physical score support",
    )
    return (
        rows.with_columns(score)
        .sort(
            ["molecule_id", "score", "mk", "smiles"], descending=[False, True, False, False], nulls_last=True
        )
        .unique(["molecule_id", "mk"], keep="first", maintain_order=True)
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("mk", "smiles", "score").filter(pl.col("score").is_not_null()).head(MAX_RANK))
    )
