"""Stage 2 binding of packed CountFP rows and per-query engine logits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from casmi.isoformer.fp_sidecar import FpSidecar
from casmi.stage2_v5.consensus import consensus_names, panel_consensus
from casmi.stage2_v5.features import GRAPH_PREFIX, MASK_PREFIX, _col_f64, _standardize

ENGINES = ("e2e", "forward", "treecross", "writer")
GRAPH_COLUMNS = tuple(GRAPH_PREFIX + name.removeprefix("cons_") for name in consensus_names(ENGINES))


@dataclass(frozen=True)
class ConsensusInputs:
    logits: np.ndarray
    fp_idx: np.ndarray
    fp_off: np.ndarray
    group_offsets: np.ndarray
    positions: np.ndarray
    formula_ids: np.ndarray


def consensus_inputs(
    rows: pl.DataFrame, sidecar: FpSidecar, *, swap_clean: bool = True,
) -> ConsensusInputs:
    """Read the native candidates in canonical order and gather their shared fingerprints."""
    indexed = rows.with_row_index("__graph_row")
    if "in_k128" in rows.columns:
        indexed = indexed.filter(pl.col("in_k128") > 0)
    ordered = indexed.sort("qid", "ik14")
    qids = ordered["qid"].to_numpy()
    starts = np.r_[0, np.flatnonzero(qids[1:] != qids[:-1]) + 1, len(ordered)]
    q_idx = np.repeat(np.arange(len(starts) - 1), np.diff(starts))

    def primary(rag: str, norag: str) -> np.ndarray:
        score = _col_f64(ordered, rag)
        return np.where(np.isfinite(score), score, _col_f64(ordered, norag))

    scores = (
        primary("e2e_rag", "e2e_norag"),
        _col_f64(ordered, "fwd_ll"),
        primary("tc_rag", "tc_norag"),
        _col_f64(ordered, "writer_pmi" if swap_clean else "writer"),
    )
    logits = np.column_stack([_standardize(s, q_idx, len(starts) - 1, 0.) for s in scores])
    fp_idx, _, fp_off = sidecar.gather(ordered["row"].cast(pl.Int64).fill_null(-1).to_numpy())
    formula_ids = (
        ordered["formula"].rank("dense").cast(pl.Int64).fill_null(-1).to_numpy()
        if "formula" in ordered.columns else np.full(len(ordered), -1, dtype=np.int64)
    )
    return ConsensusInputs(logits, fp_idx, fp_off, starts, ordered["__graph_row"].to_numpy(), formula_ids)


def attach_consensus(
    rows: pl.DataFrame,
    *,
    sidecar: FpSidecar,
    formula_only: bool = False,
    swap_clean: bool = True,
    mask_writer: bool = False,
    include_writer_mask: bool = False,
) -> pl.DataFrame:
    """Attach row-order-preserving graph features, with nulls outside the native bag."""
    inputs = consensus_inputs(rows, sidecar, swap_clean=swap_clean)

    def columns(masked: bool, prefix: str = "") -> list[pl.Series]:
        logits = inputs.logits
        if masked:
            logits = logits.copy()
            logits[:, -1] = np.nan
        raw = panel_consensus(
            logits, inputs.fp_idx, inputs.fp_off, inputs.group_offsets,
            formula_ids=inputs.formula_ids if formula_only else None,
        )
        output = np.full((len(GRAPH_COLUMNS), len(rows)), np.nan, dtype=np.float32)
        output[:, inputs.positions] = raw.T
        return [pl.Series(prefix + name, output[i]) for i, name in enumerate(GRAPH_COLUMNS)]

    features = columns(mask_writer)
    if include_writer_mask:
        features.extend(columns(True, MASK_PREFIX))
    return rows.with_columns(features)
