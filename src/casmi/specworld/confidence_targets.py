"""Slot-aligned dense confidence labels from existing exact-drawing Morgan bits."""

from collections.abc import Callable

import numpy as np
import polars as pl
from numba import njit

from casmi import compile_cache
from casmi.chem import MORGAN_BITS, morgan_cache, pack_morgan
from casmi.fingerprint_bits import _popcount

SLOT_ID = ("qid", "slot", "ik14", "key")
_VALUES = ("tanimoto", "morgan_centrality", "morgan_centrality_deleted")
TARGET_COLUMNS = (*SLOT_ID, "is_true", "from_db", *_VALUES)
_BLOCK_ROWS = 4096


def _candidate_pairs(candidates: pl.DataFrame, truths: pl.DataFrame) -> pl.DataFrame:
    pairs = candidates.select(*SLOT_ID, "smiles", "is_true", "from_db")
    truth = truths.select("qid", "truth_key", "truth_smiles")
    for frame, fields in (
        (pairs, ("ik14", "key", "smiles")),
        (truth, ("truth_key", "truth_smiles")),
    ):
        if any(frame.null_count().row(0)) or any(
            frame[name].dtype != pl.String or frame[name].eq("").any() for name in fields
        ):
            raise ValueError("confidence labels require complete drawing and metric-key identities")
    if pairs.schema["from_db"] != pl.Boolean:
        raise ValueError("confidence labels require Boolean DB source roles")
    if not pairs.schema["slot"].is_integer() or pairs["slot"].lt(0).any():
        raise ValueError("confidence labels require nonnegative integer slots")
    if pairs.select("qid", "slot").is_duplicated().any() or truth["qid"].n_unique() != len(truth):
        raise ValueError("confidence labels require unique candidate slots and one truth drawing per query")

    bound = pairs.join(truth, on="qid", how="left", validate="m:1", maintain_order="left")
    if bound["truth_key"].null_count():
        raise ValueError("candidate slot lacks its signed truth drawing")
    if pairs.schema["is_true"] != pl.Boolean or not bound["is_true"].equals(bound["key"] == bound["truth_key"]):
        raise ValueError("candidate exactness differs from the signed truth metric key")
    return bound


@njit(inline="always")
def _tanimoto(packed, counts, a, b):
    if a == b:
        return 1.
    intersection = 0
    for j in range(packed.shape[1]):
        intersection += int(_popcount(packed[a, j] & packed[b, j]))
    return intersection / (counts[a] + counts[b] - intersection)


@njit(cache=True, nogil=True)
def _score_block(packed, counts, pairs, removed, ends):
    out = np.zeros((len(pairs), 3), dtype=np.float64)
    start = 0
    for stop in ends:
        n_retained = stop - start - removed[start:stop].sum()
        for i in range(start, stop):
            out[i, 0] = _tanimoto(packed, counts, pairs[i, 0], pairs[i, 1])
            # Reuse each edge in both candidate means, with no self edge.
            for j in range(i + 1, stop):
                sim = _tanimoto(packed, counts, pairs[i, 0], pairs[j, 0])
                out[i, 1] += sim
                out[j, 1] += sim
                if not removed[i] and not removed[j]:
                    out[i, 2] += sim
                    out[j, 2] += sim
        if stop - start > 1:
            out[start:stop, 1] /= stop - start - 1
        if n_retained > 1:
            out[start:stop, 2] /= n_retained - 1
        start = stop
    return out


def _build(
    pairs: pl.DataFrame,
    drawing_rows: pl.DataFrame,
    n_fingerprints: int,
    gather: Callable[[np.ndarray], np.ndarray],
) -> pl.DataFrame:
    rows = drawing_rows.select("smiles", "row")
    if rows.schema["smiles"] != pl.String or rows["smiles"].null_count() or rows["smiles"].eq("").any():
        raise ValueError("Morgan rows must bind nonempty exact SMILES")
    if rows["smiles"].n_unique() != len(rows) or not rows.schema["row"].is_integer():
        raise ValueError("each drawing must have one integer Morgan row")
    if rows["row"].null_count() or rows["row"].lt(0).any() or rows["row"].ge(n_fingerprints).any():
        raise ValueError("drawing-to-Morgan row binding is out of bounds")
    bound = pairs.join(
        rows.rename({"row": "_candidate_fp"}), on="smiles", how="left", validate="m:1", maintain_order="left",
    ).join(
        rows.rename({"smiles": "truth_smiles", "row": "_target_fp"}), on="truth_smiles",
        how="left", validate="m:1", maintain_order="left",
    )
    if bound["_candidate_fp"].null_count() or bound["_target_fp"].null_count():
        raise ValueError("a signed drawing is missing its cached Morgan fingerprint")

    qid = bound["qid"].to_numpy()
    order = np.argsort(qid, kind="stable")
    qid = qid[order]
    ends = np.r_[np.flatnonzero(qid[1:] != qid[:-1]) + 1, len(bound)]
    index = bound.select("_candidate_fp", "_target_fp").to_numpy()[order]
    removed = (bound["from_db"] & bound["is_true"]).to_numpy()[order]
    scores = np.empty((len(bound), 3), dtype=np.float32)

    start = first_group = 0
    while start < len(bound):
        # Gather a bounded block of complete bags to pack repeated draws once.
        final_group = max(first_group + 1, int(np.searchsorted(ends, start + _BLOCK_ROWS, side="right")))
        stop = int(ends[final_group - 1])
        block = index[start:stop]
        unique, inverse = np.unique(block.ravel(), return_inverse=True)
        packed = gather(unique.astype(np.int64, copy=False))
        counts = np.bitwise_count(packed).sum(axis=1, dtype=np.int32)
        if not counts.all():
            raise ValueError("an empty fingerprint cannot supervise a signed drawing")
        scores[order[start:stop]] = _score_block(
            packed, counts, inverse.reshape(block.shape), removed[start:stop], ends[first_group:final_group] - start,
        )
        start, first_group = stop, final_group
    return bound.select(*SLOT_ID, "is_true", "from_db").with_columns(
        pl.Series(name, values) for name, values in zip(_VALUES, scores.T, strict=True)
    )


def build_confidence_targets(
    candidates: pl.DataFrame,
    truths: pl.DataFrame,
    drawing_rows: pl.DataFrame,
    fingerprints: np.ndarray,
) -> pl.DataFrame:
    """Build confidence targets from verified candidate and truth ledgers.

    Candidates carry qid, slot, ik14, key, smiles, is_true, from_db. Truths carry
    qid, truth_key, truth_smiles. The caller checks the receipts for both
    ledgers and the accompanying exact (smiles, row) mapping. Fingerprints
    use the registered Morgan radius-2, 2048-bit packing. Output preserves
    candidate order and exact metric-key correctness independently of Morgan
    overlap. Morgan centrality is the mean similarity to other bag candidates.
    Deleted centrality removes all exact DB roles. Removed rows and roles
    with no peers receive zero in the corresponding view. A missing or empty
    fingerprint is a binding error.
    """
    if (fingerprints.ndim != 2 or fingerprints.shape[1] != MORGAN_BITS // 64
            or fingerprints.dtype != np.uint64):
        raise ValueError("expected packed Morgan radius-2 2048-bit uint64 rows")
    pairs = _candidate_pairs(candidates, truths)
    return _build(pairs, drawing_rows, len(fingerprints), fingerprints.__getitem__)


def cached_confidence_targets(
    candidates: pl.DataFrame, truths: pl.DataFrame, *, prepare_missing: bool = False,
) -> pl.DataFrame:
    """Read the shared Morgan cache, optionally preparing unseen drawings before fit.

    Providers can prepare fresh rollouts outside the training loop. The
    default performs a read-only lookup and reports missing fingerprints.
    """
    pairs = _candidate_pairs(candidates, truths)
    drawings = pl.concat((pairs["smiles"], pairs["truth_smiles"])).unique()
    cache = morgan_cache()
    if prepare_missing:
        rows = cache.rows(drawings, workers=min(compile_cache.grant(), 4))
        mapping = pl.DataFrame({"smiles": drawings, "row": rows})
    else:
        mapping = cache.found(drawings)
    idx, val, offsets = cache.arrays()
    if val is not None:
        raise ValueError("confidence targets require the Morgan bit cache")
    return _build(pairs, mapping, len(offsets) - 1, lambda rows: pack_morgan(idx, offsets, rows))
