"""Bind live inverse observations to the V35 reader and local CSV contract.

The caller authenticates all inputs, including the raw acquisitions, full
pre-cutoff v32 primary search with its original likelihoods, fitted issuers,
and the literal SMILES index for this store generation. The index can be
checked for conflicts here, but an arbitrary row permutation cannot be
authenticated from the numerical store alone.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.metric import MAX_RANK
from casmi.v32.input import CachedMetricKeys
from casmi.v33.live_writer import _OPTIONAL, _RAW
from scripts.discovery.direct_issue import DirectIssuer
from scripts.discovery.live_inverse import LiveInverse
from scripts.v35 import submit_contract
from scripts.v35.live_reader import LiveReader, Result, _owner_ids


@dataclass(frozen=True, slots=True)
class Roster:
    """Slots and result share one axis. Only nonempty owners enter the reader."""

    acquisition_ids: tuple[str, ...]
    owner_ids: tuple[str, ...]
    _slots: pl.DataFrame
    result: Result
    challenger: str
    key_of: CachedMetricKeys

    @property
    def slots(self) -> pl.DataFrame:
        """Inspect a cheap clone without changing the scored literal spelling."""
        return self._slots.clone()

    def write_submission(
        self, path: Path, required_ids: Sequence[str], *, fallback_ids: Collection[str] = ()
    ) -> submit_contract.Submission:
        """Name every missing, short or unsupported owner explicitly for issuance."""
        required = submit_contract._ids(required_ids, "required")
        if not set(self.acquisition_ids).issubset(required):
            raise ValueError("Acquisition outside the required roster")
        return submit_contract.write_submission(
            path,
            required,
            self.owner_ids,
            self._slots,
            self.result,
            key_of=self.key_of,
            challenger=self.challenger,
            fallback_ids=fallback_ids,
        )


def _acquisitions(observations):
    if not _RAW <= set(observations.columns) <= _RAW | _OPTIONAL:
        raise ValueError("Expected only raw acquisition fields")
    ids, owners = _owner_ids(observations["molecule_id"], "acquisition")
    if not all(name.isprintable() for name in owners):
        raise ValueError("Invalid acquisition owner")
    scans = observations["spectrum_id"]
    if (
        scans.null_count()
        or scans.n_unique() != len(scans)
        or not (scans.dtype.is_integer() or scans.dtype == pl.String)
        or (scans.dtype == pl.String and (scans.str.strip_chars() == "").any())
    ):
        raise ValueError("Expected unique raw spectrum IDs")
    return observations.with_columns(ids), tuple(owners)


def _slots(raw, inverse, writer, search, issuer):
    # Group indices, leaving peak arrays in the original frame. A Python copy
    # of at most one acquisition is needed at a time.
    groups = raw.select("molecule_id").with_row_index().group_by("molecule_id", maintain_order=True)
    names, keys, smiles, logits = [], [], [], []
    for name, indices in groups.agg("index").iter_rows():
        rows = tuple(raw[indices].iter_rows(named=True))
        observed = inverse.query(rows, writer=writer, search=search)
        slate = observed.slate
        retained = set(slate.keys)
        if (
            len(retained) != len(slate.keys)
            or observed.drawings.keys() != retained
            or observed.evidence.keys() != retained
            or not all(map(submit_contract._canonical, retained))
        ):
            raise ValueError("Expected one drawing and observation per distinct canonical key")
        if not retained:
            continue
        if len(retained) > 42:
            raise ValueError("V35 cannot score more than 42 candidates without splitting the slate")
        # Neither Observation.ranked nor DirectIssuer.rank preserves the tail.
        direct = issuer.score(slate, observed.evidence)
        if (
            not isinstance(direct, np.ndarray)
            or direct.dtype != np.float64
            or direct.shape != (len(retained),)
            or not np.isfinite(direct).all()
        ):
            raise ValueError("Expected a finite float64 Direct logit per retained key")
        names.extend([name] * len(retained))
        keys.extend(slate.keys)
        smiles.extend(observed.drawings[k] for k in slate.keys)
        logits.append(direct)
    if not logits:
        raise ValueError("No acquisition has a retained candidate")
    return pl.DataFrame(
        {"molecule_id": names, "key": keys, "smiles": smiles, "direct": np.concatenate(logits)}
    ).with_row_index("slot")


def _bind(slots, store, rows_of, key_of):
    drawings = slots["smiles"].to_list()
    unique = tuple(dict.fromkeys(drawings))
    if any(not s or not s.isascii() or not s.isprintable() or " " in s or ";" in s for s in unique):
        raise ValueError("Invalid retained SMILES")
    key_of.prefetch(unique)
    canonical = {s: key_of(s) for s in unique}
    if any(canonical[s] != k for s, k in zip(drawings, slots["key"], strict=True)):
        raise ValueError("Canonical key mismatch for retained drawing")
    found = rows_of(unique)
    if not isinstance(found, Mapping) or any(s not in found for s in unique):
        raise ValueError("Missing drawing in supplied store mapping")
    view = store() if callable(store) else store
    lookup = {}
    for s in unique:
        row = found[s]
        integer = type(row) is int or (isinstance(row, np.integer) and row.dtype.kind in "iu")
        if not integer or not 0 <= int(row) < len(view):
            raise ValueError("Expected valid integer store row")
        lookup[s] = int(row)
    if len(set(lookup.values())) != len(unique):
        raise ValueError("Distinct exact drawings cannot share a store row")
    rows = np.fromiter(map(lookup.__getitem__, drawings), np.int64, count=len(drawings))
    if not np.isin(view.status[rows], [0, 1]).all():
        raise ValueError("Unsupported molecule in retained roster")
    return view, slots.with_columns(store_row=pl.Series(rows))


def score(
    observations: pl.DataFrame,
    store,
    *,
    inverse: LiveInverse,
    writer,
    search,
    issuer: DirectIssuer,
    reader: LiveReader,
    rows_of,
    key_of: CachedMetricKeys,
    challenger: str = "full",
) -> Roster:
    """Score every retained key once in first-seen acquisition order.

    rows_of(tuple_of_distinct_smiles) must supply a verified spelling→row
    mapping. For V34 parity construct ServeMolCache(use_heavy_3cut=False),
    call ensure_smiles in rows_of, return its smi_to_row and pass cache.view
    as store to open after binding.
    A fixed store view also works. Owners with no proposals are missing at
    issuance. Owners with no reader support keep Direct order. Both require
    explicit fallback, as do short slates. A wholly empty roster fails.
    """
    raw, acquired = _acquisitions(observations)
    slots = _slots(raw, inverse, writer, search, issuer)
    view, slots = _bind(slots, store, rows_of, key_of)
    owners = tuple(slots["molecule_id"].unique(maintain_order=True))
    if len(owners) != len(acquired):
        raw = raw.filter(pl.col("molecule_id").is_in(owners))
    result = reader.score(
        raw,
        view,
        slots["molecule_id"],
        slots["store_row"].to_numpy(),
        keys=slots["key"].to_numpy(),
        direct=slots["direct"].to_numpy(),
        challenger=challenger,
        limit=MAX_RANK,
    )
    return Roster(acquired, owners, slots, result, challenger, key_of)
