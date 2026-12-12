"""Direct probabilities on retained search, new writer, pruned search and absent answers.

The caller supplies the complete primary search after removal of alternative
precursors, and evidence from the winning drawing of each canonical key.
No response, family, estimator fit or owner metadata enters the menu features.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.special import log_softmax

from scripts.discovery import direct_issue as direct

SEARCH, WRITER, PRUNED, ABSENT = range(4)
ROUTES = ("search", "writer", "pruned", "absent")
# Fixed units of the Direct inverse, mass and physical inputs. All records
# share these scales, including queries where one measurement is unavailable.
SCALE = np.array([4.0, 0.10, 55.0, 0.12, 3.0, 4.0, 5.0])
EVIDENCE = direct.Evidence._fields
LOCAL = (
    "neg_log_search_rank",
    "search_gap",
    "neg_log_writer_rank",
    "shared",
    *(f"relative_{field}" for field in EVIDENCE),
    *(f"has_{field}" for field in EVIDENCE),
)
SUMMARY = (
    "log_width",
    *(f"{name}_{stat}" for name in ("score", *EVIDENCE) for stat in ("best", "density", "coverage")),
)
CONTEXT = (
    "bias",
    "log_shared",
    *(f"{route}_{name}" for route in ROUTES[:3] for name in SUMMARY),
)


def _freeze(*arrays):
    for value in arrays:
        value.setflags(write=False)


def _measure(row, writer_only):
    if row is None:
        return [np.nan] * len(EVIDENCE)
    if type(row) is not direct.Evidence:
        raise ValueError("Expected a Direct evidence row or explicit None")
    if writer_only and any(item is not None for item in row[4:]):
        raise ValueError("Writer-exclusive key cannot have primary search physics")
    return [np.nan if x is None else direct._number(x) for x in row]


def _block(score, data):
    """Shape of each available feature distribution and within-source logit features."""
    n = len(score)
    if not n:
        return np.zeros(len(SUMMARY)), np.empty((0, 2 * len(EVIDENCE)))
    # log(mean(exp(x - best))) describes concentration independently of width.
    # No missing row contributes to a maximum or denominator.
    values = np.column_stack((score, data / SCALE))
    valid = np.isfinite(values)
    counts = valid.sum(0)
    best = np.where(valid, values, -np.inf).max(0)
    best[counts == 0] = 0
    diff = np.where(valid, values - best, 0.0)
    density = np.log((np.where(valid, np.exp(diff), 0).sum(0) + (counts == 0)) / np.maximum(counts, 1))
    stats = np.column_stack((np.arcsinh(best), density, counts / n))
    local = np.column_stack((np.arcsinh(diff[:, 1:]), valid[:, 1:]))
    return np.r_[np.log1p(n), stats.ravel()], local


@dataclass(frozen=True, slots=True)
class Menu:
    """Keys begin in exact Direct order. Exclusive pruned keys follow them."""

    keys: tuple[str, ...]
    widths: tuple[int, int, int]
    context: np.ndarray
    local: np.ndarray

    @property
    def retained(self):
        return self.widths[SEARCH] + self.widths[WRITER]

    def __post_init__(self):
        if (
            len(self.widths) != 3
            or any(type(n) is not int or n < 0 for n in self.widths)
            or sum(self.widths) != len(self.keys)
            or len(set(self.keys)) != len(self.keys)
            or self.context.shape != (len(CONTEXT),)
            or self.local.shape != (len(self.keys), len(LOCAL))
            or not np.isfinite(self.context).all()
            or not np.isfinite(self.local).all()
        ):
            raise ValueError("Invalid ragged menu")
        _freeze(self.context, self.local)


def prepare(
    primary: Iterable[tuple[str, float]],
    writer: Iterable[str],
    evidence: Mapping[str, direct.Evidence | None],
    *,
    primary_count: int,
) -> Menu:
    """Construct one query. Require an external count of distinct pre-cut primary keys.

    Aliases share a best search score and one caller-resolved evidence row.
    Use the primary winner for a shared key and first distinct writer order.
    Every union key needs a mapping entry. Use None for unobserved evidence,
    including individual missing fields. A zero is an actual measurement.
    """
    if isinstance(primary, Mapping) or isinstance(writer, (set, frozenset, Mapping, str, bytes)):
        raise ValueError("Expected primary pairs and ordered writer keys")
    best = {}
    for k, s in primary:
        direct._key(k)
        best[k] = max(direct._number(s), best.get(k, -np.inf))
    if type(primary_count) is not int or primary_count != len(best):
        raise ValueError("Incomplete pre-cut primary support")
    slate = direct.shortlist(best.items(), writer)
    search = sorted(best, key=lambda k: (-best[k], k))
    retained = set(slate.keys)
    tail = tuple(k for k in search if k not in retained)
    keys = slate.keys + tail
    if not isinstance(evidence, Mapping) or evidence.keys() != set(keys):
        raise ValueError("Evidence must cover the full canonical union")
    h = int(np.isfinite(slate.search_rank).sum())
    w = len(slate.keys) - h
    widths = h, w, len(tail)
    score = np.array([best[k] for k in search], np.float64)
    if tail:
        # Midranks include every primary key, also shared keys below the cutoff.
        edge = np.r_[0, 1 + np.flatnonzero(score[1:] != score[:-1]), len(score)]
        mid = np.repeat((edge[1:] + edge[:-1] + 1) * 0.5, np.diff(edge))
        rank = dict(zip(search, mid, strict=True))
    full = np.array([best.get(k, np.nan) for k in keys], np.float64)
    if len(score):
        with np.errstate(over="raise", invalid="raise"):
            full -= score[0]
    origin = np.zeros((len(keys), 4))
    origin[: h + w] = slate.origin[:, (0, 1, 3, 4)]
    origin[:h, 2] = slate.origin[:h, 5]
    if tail:
        origin[h + w :, 0] = -np.log([rank[k] for k in tail])
        origin[h + w :, 1] = -np.log1p(-full[h + w :])
    rows = [_measure(evidence[k], h <= i < h + w) for i, k in enumerate(keys)]
    matrix = np.asarray(rows, dtype=float).reshape(-1, len(EVIDENCE))
    blocks = []
    start = 0
    with np.errstate(over="raise", invalid="raise"):
        for count in widths:
            end = start + count
            blocks.append(_block(full[start:end], matrix[start:end]))
            start = end
    summary, local = zip(*blocks, strict=True)
    context = np.r_[1.0, np.log1p(origin[:, 3].sum()), np.concatenate(summary)]
    return Menu(keys, widths, context, np.column_stack((origin, np.vstack(local))))


def from_observation(observed, primary, discarded, *, primary_count):
    """Extend a live Direct observation with full search scores and omitted evidence."""
    slate = observed.slate
    retained = set(slate.keys)
    if (
        set(discarded).intersection(retained)
        or observed.evidence.keys() != retained
        or observed.drawings.keys() != retained
        or not all(isinstance(s, str) and s.strip() for s in observed.drawings.values())
    ):
        raise ValueError("Wrong retained evidence")
    writer = [slate.keys[j] for j in np.argsort(slate.writer_rank) if np.isfinite(slate.writer_rank[j])]
    pairs = tuple(primary)
    check = direct.shortlist(pairs, writer)
    if (
        check.keys != slate.keys
        or not np.array_equal(check.search_score, slate.search_score, equal_nan=True)
        or not np.array_equal(check.search_rank, slate.search_rank)
        or not np.array_equal(check.writer_rank, slate.writer_rank)
    ):
        raise ValueError("Different Direct shortlist")
    return prepare(pairs, writer, {**observed.evidence, **discarded}, primary_count=primary_count)


class Batch(NamedTuple):
    owners: tuple[str, ...]
    context: np.ndarray
    widths: np.ndarray
    local: np.ndarray
    offsets: np.ndarray


def batch(menus: Mapping[str, Menu], *, tail_context: bool) -> Batch:
    if (
        not isinstance(menus, Mapping)
        or not menus
        or any(not isinstance(k, str) or not k or not isinstance(m, Menu) for k, m in menus.items())
    ):
        raise ValueError("Expected nonempty owner mapping of menus")
    context = np.stack([m.context for m in menus.values()])
    if not tail_context:
        # Identical keys and structurally possible events. Remove only the
        # statistics of discarded competitors from the owner-level design.
        context[:, -len(SUMMARY) :] = 0
    widths = np.array([m.widths for m in menus.values()], np.int64)
    offsets = np.r_[0, widths.sum(1).cumsum()]
    return Batch(tuple(menus), context, widths, np.vstack([m.local for m in menus.values()]), offsets)


def ragged_logsoftmax(values, sizes):
    """Normalize contiguous nonempty segments, returning one log probability per row."""
    if not len(sizes):
        return np.empty(0)
    start = sizes.cumsum() - sizes
    shifted = values - np.repeat(np.maximum.reduceat(values, start), sizes)
    return shifted - np.repeat(np.log(np.add.reduceat(np.exp(shifted), start)), sizes)


@dataclass(frozen=True, slots=True)
class Forecast:
    keys: tuple[str, ...]
    widths: tuple[int, int, int]
    log_event: np.ndarray  # Search, writer-exclusive, pruned and nowhere
    log_given: np.ndarray  # Key conditional on its event

    @property
    def log_source(self):
        return np.r_[self.log_event[:2], np.logaddexp(*self.log_event[2:])]

    @property
    def log_key(self):
        return self.log_given + np.repeat(self.log_event[:3], self.widths)

    def rank(self, *, wide=False, limit=direct.DEPTH):
        if type(limit) is not int or limit < 1:
            raise ValueError("Invalid rank limit")
        n = len(self.keys) if wide else sum(self.widths[:2])
        if n == 0:
            return ()
        order = np.lexsort((self.keys[:n], -self.log_key[:n]))[:limit]
        return tuple(self.keys[i] for i in order)


@dataclass(frozen=True, slots=True)
class Calibrator:
    source: np.ndarray  # two coefficient rows relative to outside
    censored: np.ndarray  # pruned versus absent, conditional on outside
    identity: np.ndarray  # one conditional logit model per source
    tail_context: bool = True

    def __post_init__(self):
        coefficients = (self.source, self.censored, self.identity)
        if (
            not all(isinstance(v, np.ndarray) and v.dtype == np.float64 for v in coefficients)
            or self.source.shape != (2, len(CONTEXT))
            or self.censored.shape != (len(CONTEXT),)
            or self.identity.shape != (3, len(LOCAL))
            or not all(np.isfinite(v).all() for v in coefficients)
            or type(self.tail_context) is not bool
        ):
            raise ValueError("Invalid fitted model")
        _freeze(*coefficients)

    def predict(self, menus: Mapping[str, Menu]) -> dict[str, Forecast]:
        data = batch(menus, tail_context=self.tail_context)
        logits = np.column_stack((data.context @ self.source.T, np.zeros(len(menus))))
        logits[:, :2][data.widths[:, :2] == 0] = -np.inf
        source = log_softmax(logits, axis=1)
        tail = np.where(data.widths[:, PRUNED] > 0, data.context @ self.censored, -np.inf)
        events = np.column_stack(
            (source[:, :2], source[:, 2] - np.logaddexp(0, -tail), source[:, 2] - np.logaddexp(0, tail))
        )
        group = np.repeat(np.tile(np.arange(3), len(menus)), data.widths.ravel())
        score = np.empty(len(group))
        for r, beta in enumerate(self.identity):
            rows = group == r
            score[rows] = data.local[rows] @ beta
        given = ragged_logsoftmax(score, data.widths[data.widths > 0])
        _freeze(given, events)
        return {
            uid: Forecast(menus[uid].keys, menus[uid].widths, events[i], given[a:b])
            for i, (uid, a, b) in enumerate(
                zip(data.owners, data.offsets[:-1], data.offsets[1:], strict=True)
            )
        }


def pack_weights(model: Calibrator) -> bytes:
    """Canonical numerical payload, no responses, cached features or owner identifiers."""
    doc = dict(
        schema="casmi.discovery.decision-calibration.v1",
        routes=ROUTES,
        context=CONTEXT,
        local=LOCAL,
        scales=SCALE.tolist(),
        depth=direct.DEPTH,
        writer_depth=direct.WRITER_DEPTH,
        tail_context=model.tail_context,
        source=model.source.tolist(),
        censored=model.censored.tolist(),
        identity=model.identity.tolist(),
    )
    return json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()


def load_weights(payload: bytes, sha256: str) -> Calibrator:
    """Require caller-authenticated bytes and exact feature order, signs and units."""
    if type(payload) is not bytes or hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError("Different calibration digest")
    doc = json.loads(payload)
    try:
        weights = (np.asarray(doc[k]) for k in ("source", "censored", "identity"))
        result = Calibrator(*weights, tail_context=doc["tail_context"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Malformed calibration weights") from exc
    # Requiring the canonical representation rejects stale schema, extra keys
    # and duplicate fields even when the supplied digest matches those bytes.
    if pack_weights(result) != payload:
        raise ValueError("Different calibration contract")
    return result
