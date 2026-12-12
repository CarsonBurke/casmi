"""Score supplied slates with V34 and V35 from one Forward grid per block.

The staged caller supplies an authenticated RawReader, the separately bound
V35 weights and a roster of store rows. No fitted assets, historical slates,
Direct scores or key mappings are discovered from the working directory.
"""

from __future__ import annotations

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


def _layout(groups, owners, rows):
    """Check the V35 width before paying for any Forward work."""
    counts = np.bincount(owners, minlength=len(groups))
    start = np.r_[0, counts.cumsum()]
    slots = np.argsort(owners, kind="stable")
    for owner in np.flatnonzero(counts > 42):
        if len(groups[owner]) and len(np.unique(rows[slots[start[owner] : start[owner + 1]]])) > 42:
            raise ValueError("V35 supports at most 42 distinct candidates per acquisition")
    return start, slots


def _rank(start, slots, keys, direct, challenger, valid, limit):
    """Group interleaved owners for exchange, then undo the grouping exactly."""
    ranked = ranking.rank(start, keys[slots], direct[slots], challenger[slots], valid[slots], limit)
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
        Each owner needs at least one slot. Short slates emit their full roster.
        Owners without scans keep their Direct order and have NaN reader means.
        """
        groups = tuple(scan_groups)
        out, blocks = serving.plan(store, spectra, groups, slot_owner, slot_rows)
        owners = np.asarray(slot_owner, dtype=np.int64)
        start, slots = _layout(groups, owners, np.asarray(slot_rows, dtype=np.int64))
        if (keys is None) != (direct is None):
            raise ValueError("Supply canonical keys and Direct scores together")
        if challenger not in ARMS + serving.SCORES:
            raise ValueError("Unknown challenger arm")
        if keys is not None:
            keys = np.asarray(keys, dtype=object)
            direct = np.asarray(direct)
            if keys.shape != slots.shape or direct.shape != slots.shape:
                raise ValueError("Expected one key and Direct score per slot")
            if direct.dtype != np.float64 or not np.isfinite(direct).all():
                raise ValueError("Expected finite float64 Direct scores")
        out.update({arm: np.full(len(slots), np.nan) for arm in ARMS})
        for block in blocks:
            if len(block.ids):
                self._score_block(out, block, store, spectra)
        ranked = None
        if keys is not None:
            ranked = _rank(start, slots, keys, direct, out[challenger], out["n_scans"] > 0, limit)
        return Result(out, ranked)

    def score(self, observations, store, slot_ids, slot_rows, **options) -> Result:
        """Pack measured observations with the supplied RawReader's domain rules.

        slot_ids are the molecule IDs aligned to slot_rows. Ranking owners follow
        the packer's first-seen molecule order, even for interleaved rosters.
        """
        import polars as pl

        required = {"molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"}
        if not observations.height or not required.issubset(observations.columns):
            raise ValueError("Missing required acquisition columns or rows")
        ids = observations["molecule_id"].cast(pl.String).str.strip_chars()
        if ids.null_count() or (ids == "").any():
            raise ValueError("Missing acquisition owner")
        spectra, groups, by_id = self.raw.pack(observations.with_columns(ids))
        try:
            owner = [by_id[str(name).strip()] for name in slot_ids]
        except KeyError as exc:
            raise ValueError("Candidate for unknown query") from exc
        return self.score_packed(store, spectra, groups, owner, slot_rows, **options)
