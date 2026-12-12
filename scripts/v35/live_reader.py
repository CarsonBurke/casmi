"""Score supplied slates with V34 and V35 from one Forward grid per block.

The staged caller supplies an authenticated RawReader, the separately bound
V35 weights and a roster of store rows. No fitted assets, historical slates,
Direct scores or key mappings are discovered from the working directory.
"""

from __future__ import annotations

from collections.abc import Mapping, Set
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from casmi.v34 import serving
from casmi.v35 import grid, ranking
from casmi.v35.choice import ARMS
from scripts.v35 import live_model


class Result(NamedTuple):
    """Scores use input slot order. Ranking.order addresses those same slots."""

    scores: dict[str, np.ndarray]
    ranking: ranking.Ranking | None


def _owner_ids(values, side):
    """Use V34's Polars spelling on both axes, without merging distinct literals."""
    import polars as pl

    invalid = f"Invalid {side} owner vector"
    if isinstance(values, (str, bytes, bytearray, memoryview, Mapping, Set, pl.DataFrame)):
        raise ValueError(invalid)
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(invalid)
        if values.dtype.kind == "O":
            values = values.tolist()
    try:
        series = values if isinstance(values, pl.Series) else pl.Series(values=values, strict=True)
        if series.dtype.is_nested() or series.dtype == pl.Object:
            raise ValueError(invalid)
        if (
            not len(series)
            or series.null_count()
            or (series.dtype.is_float() and not series.is_finite().all())
        ):
            raise ValueError(f"Missing {side} owner")
        names = series.cast(pl.String).str.strip_chars()
    except (TypeError, OverflowError, pl.exceptions.PolarsError) as exc:
        raise ValueError(invalid) from exc
    unique = names.unique(maintain_order=True).to_list()
    # Python strip in the downstream packer also removes some control
    # characters that Polars keeps. A second trim could drop an owner.
    if any(not name or name != name.strip() for name in unique):
        raise ValueError(f"Missing or ambiguous {side} owner")
    if len(unique) != series.n_unique():
        raise ValueError(f"Ambiguous {side} owner aliases")
    return names, unique


def _layout(groups, owners, rows):
    """Check the V35 width before paying for any Forward work."""
    counts = np.bincount(owners, minlength=len(groups))
    start = np.r_[0, counts.cumsum()]
    slots = np.argsort(owners, kind="stable")
    for owner in np.flatnonzero(counts > 42):
        if len(groups[owner]) and len(np.unique(rows[slots[start[owner] : start[owner + 1]]])) > 42:
            raise ValueError("V35 supports at most 42 distinct candidates per acquisition")
    return start, slots


def _rank(incumbent, slots, challenger, valid):
    """Use the validated grouped order, then undo the grouping exactly."""
    ranked = incumbent.apply(challenger[slots], valid[slots])
    scores = np.empty_like(ranked.scores)
    scores[slots] = ranked.scores
    order = slots[ranked.order]
    scores.flags.writeable = order.flags.writeable = False
    return ranking.Ranking(scores, order, ranked.start)


def _host(forward):
    # Retain only the fields both projections need. Each tensor crosses the
    # device boundary once and the device grid can die before either readout.
    return SimpleNamespace(
        scan_ids=forward.scan_ids,
        rows=forward.rows,
        off=forward.off,
        obs=forward.obs.cpu(),
        global_scores=forward.global_scores.cpu(),
    )


class LiveReader:
    """Reuse one loaded physical reader and the four frozen neural arms."""

    def __init__(self, raw, weights_bytes: bytes, sha256: str):
        self.raw = raw
        self.models = live_model.load(weights_bytes, sha256, raw.device)

    def _score_block(self, out, block, store, spectra):
        raw = self.raw
        evidence = _host(
            raw._score_unique(
                raw.model,
                store,
                spectra,
                block.ids,
                block.rows,
                raw.device,
                graph_first=True,
                fragments=131071,
                instances=511,
            )
        )
        stride = len(spectra.kept)
        block.write(out, evidence, stride, raw.issuer, raw._projection)
        data, order = grid.project(block, evidence, stride)
        del evidence
        scores = live_model.score(self.models, data, raw.device)
        for name, values in grid.means(scores, block.off, order).items():
            out[name][block.slots] = values

    def score_packed(
        self,
        store,
        spectra,
        scan_groups,
        slot_owner,
        slot_rows,
        *,
        keys=None,
        direct=None,
        challenger="full",
        limit=25,
    ) -> Result:
        """Use uncapped accepted scans and the caller's complete, unsplit roster.

        Supply both canonical keys and aligned float64 Direct scores for rank
        exchange. Use ranking.order for emission, including exact Direct ties.
        Each ranked owner needs at least one slot and distinct keys.
        Each store row must carry the same key across the ranked call.
        Repeated rows are valid for score-only callers. Short slates emit their full roster.
        Owners without scans keep their Direct order and have NaN reader means.
        """
        groups = tuple(scan_groups)
        out, blocks = serving.plan(store, spectra, groups, slot_owner, slot_rows)
        owners = np.asarray(slot_owner, dtype=np.int64)
        rows = np.asarray(slot_rows, dtype=np.int64)
        start, slots = _layout(groups, owners, rows)
        if (keys is None) != (direct is None):
            raise ValueError("Supply canonical keys and Direct scores together")
        if challenger not in ARMS + serving.SCORES:
            raise ValueError("Unknown challenger arm")
        incumbent = None
        if keys is not None:
            keys = np.asarray(keys, dtype=object)
            direct = np.asarray(direct)
            if keys.shape != slots.shape or direct.shape != slots.shape:
                raise ValueError("Expected one key and Direct score per slot")
            incumbent = ranking.validate(start, keys[slots], direct[slots], limit)
            # A row names one drawing in this store even across owners.
            order = np.argsort(rows, kind="stable")
            if ((np.diff(rows[order]) == 0) & (keys[order[:-1]] != keys[order[1:]])).any():
                raise ValueError("Conflicting canonical keys for one drawing row")
        out.update({arm: np.full(len(slots), np.nan) for arm in ARMS})
        for block in blocks:
            if len(block.ids):
                self._score_block(out, block, store, spectra)
        ranked = None
        if incumbent is not None:
            ranked = _rank(incumbent, slots, out[challenger], out["n_scans"] > 0)
        return Result(out, ranked)

    def score(self, observations, store, slot_ids, slot_rows, **options) -> Result:
        """Pack measured observations with the supplied RawReader's domain rules.

        slot_ids are the molecule IDs aligned to slot_rows. Consistent outer
        padding on either side is trimmed. Ambiguous spellings within one axis
        fail. Ranking follows first-seen scan order even for interleaved rosters.
        """
        required = {"molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"}
        if not observations.height or not required.issubset(observations.columns):
            raise ValueError("Missing required acquisition columns or rows")
        ids, expected = _owner_ids(observations["molecule_id"], "acquisition")
        names, _ = _owner_ids(slot_ids, "candidate")
        spectra, groups, by_id = self.raw.pack(observations.with_columns(ids))
        if len(groups) != len(expected) or by_id != {name: i for i, name in enumerate(expected)}:
            raise ValueError("Packed acquisition owner order changed")
        owner = names.replace_strict(by_id, default=-1).to_numpy()
        if (owner < 0).any():
            raise ValueError("Candidate for unknown query")
        return self.score_packed(store, spectra, groups, owner, slot_rows, **options)
