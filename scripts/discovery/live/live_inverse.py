"""Resolve V5 and v32 production offers into one fresh Direct observation.

The production search callback receives (clean_bag, window_scorer, encoding).
Return its *full* primary roster, before any top-k cut. Alternate hypotheses
are permitted on input but never supply scores or drawings. The caller binds
the frozen v32 scores, Spec2FP-v4 weights, LiveWriter and Direct package.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from scripts.discovery import direct_issue as direct

if TYPE_CHECKING:
    from casmi.v33.live_writer import Proposal


@dataclass(frozen=True, slots=True)
class SearchHit:
    key: str  # canonical metric key of the issued drawing
    metric_key: str  # original v32 row key, including spelling before canonicalization
    smiles: str
    fp: bytes | np.ndarray
    score: float
    log_p_ppm: float
    log_p_iso: float
    log_L_E: float
    is_alt_precursor_hyp: int


@dataclass(frozen=True, slots=True)
class Observation:
    slate: direct.Shortlist
    evidence: Mapping[str, direct.Evidence]
    drawings: Mapping[str, str]

    def ranked(self, issuer: direct.DirectIssuer) -> tuple[tuple[str, str], ...]:
        keys = issuer.rank(self.slate, self.evidence)
        return tuple((k, self.drawings[k]) for k in keys)


def _string(s):
    if not isinstance(s, str) or not s or s != s.strip():
        raise ValueError("missing or ambiguous drawing identifier")
    return s


def _fp(x):
    # The catalogue uses 32 uint64 words, the writer uses exactly 256 bytes.
    # Preserve byte order on the host. Never unpack and then repack the bits.
    if isinstance(x, np.ndarray) and x.shape == (32,) and x.dtype == np.uint64:
        x = np.ascontiguousarray(x).view(np.uint8)
    return direct._packed(x)


def resolve(primary: Iterable[SearchHit], writer: Iterable[Proposal], projection, encoding) -> Observation:
    """Bind only retained keys. A shared key always uses its winning search drawing."""
    best, raw_keys = {}, set()
    for hit in primary:
        if type(hit) is not SearchHit or not isinstance(hit.is_alt_precursor_hyp, (int, np.integer)):
            raise ValueError("expected a v32 candidate with an explicit precursor flag")
        if hit.is_alt_precursor_hyp == 1:
            continue
        if hit.is_alt_precursor_hyp != 0:
            raise ValueError("invalid precursor hypothesis")
        key, raw = direct._key(hit.key), _string(hit.metric_key)
        if raw in raw_keys:
            raise ValueError("duplicate primary row key")
        raw_keys.add(raw)
        score = direct._number(hit.score)
        old = best.get(key)
        if old is None or (-score, raw) < (-float(old.score), old.metric_key):
            best[key] = hit

    offers = {}
    for item in writer:
        offers.setdefault(direct._key(item.key), item)
    slate = direct.shortlist(((k, row.score) for k, row in best.items()), offers.keys())
    fps, physical, drawings = {}, {}, {}
    for key in slate.keys:
        if key in best:
            item = best[key]
            physical[key] = item.log_p_ppm, item.log_p_iso, item.log_L_E
        else:
            item = offers[key]
        drawings[key] = _string(item.smiles)
        fps[key] = _fp(item.fp)
    observed = projection.evidence(slate, fps, physical, z_spec=encoding.z_spec, z_rank=encoding.z_rank)
    return Observation(slate, MappingProxyType(observed), MappingProxyType(drawings))


def _anonymous(rows):
    """Validate one group before generation, then strip identifiers from search."""
    from casmi.v33.live_writer import _OPTIONAL, _RAW

    output, ids = [], set()
    uid = None
    for row in rows:
        if not isinstance(row, Mapping) or not _RAW <= row.keys() <= _RAW | _OPTIONAL:
            raise ValueError("expected only raw acquisition fields")
        current, sid = row["molecule_id"], row["spectrum_id"]
        if not output:
            uid = current
        if (
            type(current) not in (str, int)
            or current == ""
            or current != uid
            or type(sid) not in (str, int)
            or sid == ""
            or sid in ids
        ):
            raise ValueError("expected one query with unique scan IDs")
        ids.add(sid)
        # group_rows_to_bags tests list truthiness. Array inputs must retain
        # their values without NumPy's ambiguous boolean or a float downcast.
        output.append(
            dict(
                row,
                molecule_id="query",
                spectrum_id=len(output),
                ms2_mzs=list(row["ms2_mzs"]),
                ms2_normalized_intensities=list(row["ms2_normalized_intensities"]),
            )
        )
    if not output:
        raise ValueError("empty acquisition")
    return output


class LiveInverse:
    """One projection per frozen WindowScorer and one encoding per new query."""

    def __init__(self, scorer):
        self._scorer = scorer
        self._projection = direct.InverseProjection(
            scorer.mol_m2_weight_t, scorer.mol_bias, scorer.tau_joint, scorer.nb_coeff
        )

    def query(self, rows, *, writer, search) -> Observation:
        """Read a raw group once, with independent native Writer and search preprocessing."""
        from casmi.v32.input import group_rows_to_bags

        raw = _anonymous(rows)
        (issued,) = writer.stream(raw)
        if issued[0] != "query":
            raise ValueError("wrong writer acquisition")
        (bag,) = group_rows_to_bags(raw)
        encoding = self._scorer.encode_single_bag(bag)
        primary = search(bag, self._scorer, encoding)
        return resolve(primary, issued[1], self._projection, encoding)
