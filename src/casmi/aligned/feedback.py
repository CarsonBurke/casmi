"""Choose generated scaffold context and keep it distinct from measured analog evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl

from casmi.denovo.tokens import Vocab
from casmi.inverse.annotate import formula_counts

BAG = ("panel", "qid")
IDENTITY = (*BAG, "mkey")
SCORE = ("spectral", "explained")


def parents(
    queries: pl.DataFrame, proposals: pl.DataFrame, blocked: pl.Series
) -> pl.DataFrame:
    """Return one verifier and one writer parent per eligible bag.

    Proposals must be independently key-certified, valid, formula-exact round-one
    samples. The writer control is chosen from the same joint score support.
    """
    rows = proposals.select(*IDENTITY, "formula", "smiles", "writer", *SCORE)
    targets = queries.select(*BAG, target="formula")
    rows = rows.join(targets, on=BAG, how="left", validate="m:1")
    bad_key = ~pl.col("mkey").str.contains(r"^[A-Z]{14}$").fill_null(False)
    if rows.select(*IDENTITY, "smiles").is_duplicated().any() or rows.filter(
        bad_key | pl.col("target").is_null() | (pl.col("target") != pl.col("formula")).fill_null(True)
        | (pl.col("smiles").str.len_chars() == 0).fill_null(True)
    ).height:
        raise ValueError("Round-one proposals must bind the declared bags, formulas and metric keys")
    rows = rows.filter(
        ~pl.col("mkey").is_in(blocked.implode()) &
        pl.all_horizontal(pl.col("writer", *SCORE).is_finite()) &
        pl.col("explained").is_between(0.0, 1.0)
    )
    # The verifier and writer control rank the same exact drawings.
    support = [pl.col(name).rank(method="average").over(BAG) / pl.len().over(BAG) for name in SCORE]
    rows = rows.with_columns(verifier=0.75 * support[0] + 0.25 * support[1])
    selected = []
    for lane, score in (("writer", "writer"), ("verifier", "verifier")):
        order = [*BAG, score, "mkey", "smiles"]
        selected.append(rows.sort(order, descending=[False, False, True, False, False])
                        .unique(BAG, keep="first", maintain_order=True)
                        .with_columns(lane=pl.lit(lane)))
    return pl.concat(selected).drop("target")


def scaffold_slot(
    context: Mapping[str, np.ndarray], scaffolds: Sequence[str | None], formulas: Sequence[str],
    vocab: Vocab,
) -> np.ndarray:
    """Add graph-only parent tokens to the last slot, preserving earlier measured slots.

    A missing or unspellable scaffold leaves the original analog context untouched.
    For a matched control, leave the last measured slot empty before calling this
    function in any arm. Formula counts must come from the certified query formula.
    """
    tokens = context["c_tok"]
    if tokens.shape[1] == 0 or len(scaffolds) != len(tokens) or len(formulas) != len(tokens):
        raise ValueError("Scaffold rows must align with an analog-enabled context")
    applied = np.zeros(len(tokens), dtype=bool)
    counts = formula_counts(list(formulas))
    for i, (smiles, formula) in enumerate(zip(scaffolds, counts, strict=True)):
        ids = vocab.encode(smiles) if smiles is not None else None
        if ids is None or len(ids) > tokens.shape[2]:
            continue
        last = tokens.shape[1] - 1
        tokens[i, last].fill(vocab.pad)
        tokens[i, last, :len(ids)] = ids
        context["c_formula"][i, last] = formula
        context["c_feat"][i, last] = 0
        context["p_analog"][i, :, last] = 0
        applied[i] = True
    return applied


def project_peaks(
    scan_ids: np.ndarray,
    mz: np.ndarray,
    native_scan_ids: np.ndarray,
    native_mz: np.ndarray,
    native_features: np.ndarray,
) -> np.ndarray:
    """Project signed Iso-RAG alignments by scan and exact writer-precision m/z.

    The output stores direct strength/residual and the stronger of the neutral
    mass or measured-loss matches. An ambiguous native m/z is left empty.
    """
    from casmi.isoformer.library import PEAK_FIELDS

    out = np.zeros((len(mz), native_features.shape[1], 4), np.float32)
    direct, shift, loss = (PEAK_FIELDS.index(name) for name in
                           ("direct_sqrt_i", "shifted_sqrt_i", "neutral_loss_sqrt_i"))
    for scan in np.unique(scan_ids[scan_ids >= 0]):
        query = np.flatnonzero(scan_ids == scan)
        origin = np.flatnonzero(native_scan_ids == scan)
        if not len(origin):
            continue
        masses = native_mz[origin].astype(mz.dtype, copy=False)
        lo = np.searchsorted(masses, mz[query], side="left")
        hi = np.searchsorted(masses, mz[query], side="right")
        unique = hi == lo + 1
        source = native_features[origin[lo[unique]]]
        rows = query[unique]
        out[rows, :, :2] = source[..., direct:direct + 2]
        out[rows, :, 2:] = np.where(
            (source[..., shift] >= source[..., loss])[..., None],
            source[..., shift:shift + 2], source[..., loss:loss + 2],
        )
    return out
