"""Local V35 CSV issuance for a supplied, authenticated candidate roster.

Only a reader result with an explicit rank order is eligible. A missing slot,
invalid key or changed drawing must never move a later prediction up a rank.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl

from casmi.metric import MAX_RANK
from casmi.v32.input import CachedMetricKeys, guarantee_unique_top_k, strip_stereo_smiles
from casmi.v33.serve_pipeline import write_submission_csv_atomic
from casmi.v34.serving import SCORES
from casmi.v35 import ranking
from casmi.v35.choice import ARMS
from scripts.v35.live_reader import Result


class Submission(NamedTuple):
    path: Path
    missing: tuple[str, ...]
    padded: dict[str, int]
    direct_ranks: dict[str, tuple[int, ...]]


def _ids(values, name):
    if isinstance(values, str) or (name != "fallback" and isinstance(values, (set, frozenset))):
        raise ValueError(f"Expected ordered {name} IDs")
    ids = tuple(values)
    if not all(isinstance(x, str) and x.strip() == x and x and x.isprintable() for x in ids):
        raise ValueError(f"Invalid {name} ID")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate {name} ID")
    return ids


def _check_slots(slots, owners, result, challenger):
    schema = slots.schema
    if not (
        all(schema.get(k) == pl.String for k in ("molecule_id", "smiles", "key"))
        and schema.get("direct") == pl.Float64
        and "slot" in schema
        and schema["slot"].is_integer()
        and np.array_equal(slots["slot"].to_numpy(), np.arange(slots.height))
    ):
        raise ValueError("Expected original contiguous slot numbers, string IDs, SMILES, keys and f64 Direct")
    ids = slots["molecule_id"].to_list()
    if set(ids) != set(owners):
        raise ValueError("Orphan slot or owner without a candidate")
    by_id = {name: i for i, name in enumerate(owners)}
    owner = np.fromiter(map(by_id.__getitem__, ids), dtype=np.int64, count=len(ids))
    group = np.argsort(owner, kind="stable")
    start = np.r_[0, np.bincount(owner).cumsum()]

    scans, values = result.scores.get("n_scans"), result.scores.get(challenger)
    if (
        challenger not in ARMS + SCORES
        or result.ranking is None
        or not isinstance(scans, np.ndarray)
        or scans.shape != owner.shape
        or scans.dtype != np.int64
        or (scans < 0).any()
        or not isinstance(values, np.ndarray)
        or values.shape != owner.shape
        or values.dtype != np.float64
        or not np.isnan(values[scans == 0]).all()
    ):
        raise ValueError("Expected ranked reader output and aligned scores with explicit scan support")
    # Check all candidates, even those below rank 25. Replaying the exchange
    # catches stale key/score alignment and verifies ties at the cutoff.
    replay = ranking.rank(
        start,
        slots["key"].to_numpy()[group],
        slots["direct"].to_numpy()[group],
        values[group],
        scans[group] > 0,
        limit=MAX_RANK,
    )
    ranked = result.ranking
    scores = np.empty_like(replay.scores)
    scores[group] = replay.scores
    for field, expected in (
        (ranked.start, replay.start),
        (ranked.order, group[replay.order]),
        (ranked.scores, scores),
    ):
        if (
            not isinstance(field, np.ndarray)
            or field.dtype != expected.dtype
            or not np.array_equal(field, expected)
        ):
            raise ValueError("Ranking does not match the supplied slots, scores or top-25 order")
    return {name for name, n in zip(ids, scans, strict=True) if n == 0}


def _canonical(key):
    return isinstance(key, str) and len(key) == 14 and key.isascii() and key.isalpha() and key.isupper()


def _drawings(slots, key_of):
    smiles = slots["smiles"].to_list()
    unique = dict.fromkeys(smiles)
    if any(not s or not s.isascii() or not s.isprintable() or " " in s or ";" in s for s in unique):
        raise ValueError("Expected nonempty SMILES without whitespace or separators")
    key_of.prefetch(unique)
    keys = {s: key_of(s) for s in unique}
    for s, k in zip(smiles, slots["key"], strict=True):
        if not _canonical(keys[s]) or keys[s] != k:
            raise ValueError("Canonical key mismatch for supplied SMILES")
    # The scorer canonicalizes as drawn. Stereo can constrain its tautomer
    # enumeration. Preserve literal achiral spellings and verify any rewrite.
    stereo = {s: strip_stereo_smiles(s) for s in unique if any(c in s for c in "@/\\")}
    key_of.prefetch(stereo.values())
    for s, out in stereo.items():
        if any(c in out for c in "@/\\") or key_of(out) != keys[s]:
            raise ValueError("Stereo removal changed the canonical key")
    return [stereo.get(s, s) for s in smiles]


def write_submission(
    path: Path,
    required_ids: Sequence[str],
    owner_ids: Sequence[str],
    slots: pl.DataFrame,
    result: Result,
    *,
    key_of: CachedMetricKeys,
    challenger: str = "full",
    fallback_ids: Collection[str] = (),
) -> Submission:
    """Issue one row per required ID, in exact roster order, after full validation.

    Pass the packed owner order and the original LiveReader input frame with
    columns slot (zero-based original ordinal), molecule_id, smiles, key and
    direct (Float64). Use the run's cached_metric_key_fn() as key_of.

    Explicitly name every missing owner, short slate or owner with unsupported
    slots in fallback_ids. Unsupported positions retain Direct order. Only
    missing trailing positions receive V33's curated fallback. The return
    value records padding counts and one-based retained Direct ranks separately.
    The caller authenticates the inputs, including the SMILES-to-store mapping.
    """
    required = _ids(required_ids, "required")
    owners = _ids(owner_ids, "reader")
    allowed = set(_ids(fallback_ids, "fallback"))
    present = set(owners)
    if not required or not owners or not present.issubset(required):
        raise ValueError("Empty roster or reader ID outside the required roster")
    unsupported = _check_slots(slots, owners, result, challenger)
    ranked = result.ranking
    by_id = {
        name: ranked.order[i:j]
        for name, i, j in zip(owners, ranked.start[:-1], ranked.start[1:], strict=True)
    }
    missing = tuple(name for name in required if name not in present)
    padded = {name: MAX_RANK - len(by_id.get(name, ())) for name in required}
    padded = {name: count for name, count in padded.items() if count}
    if allowed != unsupported | padded.keys():
        raise ValueError("fallback_ids must exactly cover missing, short and unsupported owners")

    drawings = _drawings(slots, key_of)
    fallback = []
    if padded:
        fallback = guarantee_unique_top_k([], top_k=MAX_RANK, mk_fn=key_of)
        if len(fallback) != MAX_RANK or not all(_canonical(key_of(s)) for s in fallback):
            raise ValueError("Insufficient curated fallback keys")
    rows, direct_ranks = [], {}
    for name in required:
        order = by_id.get(name, ())
        issued = [drawings[i] for i in order]
        if name in unsupported:
            direct_ranks[name] = tuple(j for j, i in enumerate(order, 1) if result.scores["n_scans"][i] == 0)
        if name in padded:
            used = {key_of(s) for s in issued}
            issued += [s for s in fallback if key_of(s) not in used][: padded[name]]
        rows.append((name, issued))
    return Submission(write_submission_csv_atomic(rows, path, top_k=MAX_RANK), missing, padded, direct_ranks)
