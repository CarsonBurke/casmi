"""Portable source controls on a batch of already selected canonical slots.

One row per distinct key per owner, in any order within each owner. Shared
keys use the winning primary drawing. `generated` is that drawing's flag or
True for writer-only keys. `channel` codes are in CHANNELS order. Supply
one start per owner, including empty ones, without a terminal offset.

The two finite float64 feature matrices are slot-aligned, with zeroes on
inapplicable rows. Catalogue is active on nongenerated primary drawings,
route on generated primary drawings. No scores, IDs, training metadata or
observations are accepted. Proposal membership is itself spectrum-dependent.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

import numpy as np

SCHEMA = "casmi.v35.prior-packet.v1"
CHANNELS = ("search_only", "shared", "writer_only")
CATALOGUE = (
    "in_coconut",
    "in_lotus",
    "n_curated_dbs",
    "pc_lit",
    "synonyms",
    "n_cids",
    "organism_count",
    "patents",
)
ROUTE = (
    "in_isorefine",
    "c3_n_support",
    "c3_op_prior",
    "in_analog_delta_m",
    "in_beam2step",
    "in_brics",
    "in_move_regio",
    "c3_brics_core_retention",
    "in_guided",
)
CONTROLS = ("flat", "source", "source_library", "catalogue", "route", "balanced_route")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _matrix(x, rows, width):
    a = np.asarray(x)
    _require(a.shape == (rows, width) and a.dtype.kind in "fiu", "invalid coefficient matrix")
    a = a.astype(np.float64)
    _require(np.isfinite(a).all(), "nonfinite coefficient")
    return a.tolist()


def pack(catalogue, route, source, source_library):
    """Fixed coefficient order. Search-only is the reference source, with intercept zero."""
    doc = dict(
        schema=SCHEMA,
        catalogue_fields=CATALOGUE,
        route_fields=ROUTE,
        channels=CHANNELS,
        catalogue=_matrix(catalogue, 5, len(CATALOGUE)),
        route=_matrix(route, 5, len(ROUTE)),
        source=_matrix(source, 5, 2),
        source_library=_matrix(source_library, 8, 2),
    )
    return json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _read(packet, sha256):
    _require(type(packet) is bytes and hashlib.sha256(packet).hexdigest() == sha256, "prior digest mismatch")
    obj = json.loads(packet)
    names = ("catalogue", "route", "source", "source_library")
    _require(isinstance(obj, dict) and all(k in obj for k in names), "missing coefficient matrix")
    _require(pack(*(obj[k] for k in names)) == packet, "noncanonical prior packet")
    return tuple(np.asarray(obj[k]) for k in names)


def _types(generated, channel):
    _require(
        isinstance(generated, np.ndarray)
        and generated.ndim == 1
        and generated.dtype == bool
        and isinstance(channel, np.ndarray)
        and channel.shape == generated.shape
        and channel.dtype.kind in "ui"
        and ((channel >= 0) & (channel < len(CHANNELS))).all()
        and generated[channel == 2].all(),
        "invalid source flags",
    )


def project(generated, channel, fields: Mapping):
    """Optional adapter for the exact named, slot-aligned raw fields.

    Merge the guided route indicator into in_guided before calling. Supply
    two catalogue flags and six raw counts. This adapter applies log1p to
    counts and support, and clips core retention to [0, 1].
    """
    _types(generated, channel)
    _require(isinstance(fields, Mapping) and fields.keys() == set(CATALOGUE + ROUTE), "wrong metadata")
    for col in fields.values():
        _require(
            isinstance(col, np.ndarray)
            and col.shape == generated.shape
            and col.dtype.kind in "biuf"
            and np.isfinite(col).all(),
            "invalid metadata array",
        )
    c, r = (np.column_stack([fields[k] for k in names]).astype(np.float64) for names in (CATALOGUE, ROUTE))
    c[generated] = 0
    r[~generated | (channel == 2)] = 0
    c[:, 2:] = np.log1p(np.maximum(0, c[:, 2:]))
    r[:, 1] = np.log1p(np.maximum(0, r[:, 1]))
    r[:, 7] = r[:, 7].clip(0, 1)
    return c, r


def _balance(start, generated, logits):
    width = np.diff(np.r_[start, len(logits)])
    group = np.repeat(2 * np.arange(len(start)), width) + generated
    z = np.full(2 * len(width), -np.inf)
    # A common summation order for every permutation within an owner.
    order = np.argsort(logits)
    np.logaddexp.at(z, group[order], logits[order])
    present = np.isfinite(z).reshape(-1, 2).sum(1)
    return logits - z[group] - np.repeat(np.log(np.maximum(1, present)), width)


def _dot(x, weights):
    # A fixed reduction order avoids position-dependent last-bit ties in
    # the tail of a BLAS batch and uses only one temporary column.
    score = np.zeros(len(x))
    for j in np.flatnonzero(weights):
        score += x[:, j] * weights[j]
    return score


class PriorIssuer:
    """A fixed scorer. Both row selectors are required for external replay.

    For genuinely new owners omit both. That uses arithmetic means of the
    fold coefficients before channel normalization. Never average the models
    on the development archive. Only the source_library column uses the
    alternative eight-row selector.
    """

    __slots__ = ("_catalogue", "_route", "_source", "_library")

    def __init__(self, packet: bytes, sha256: str, *, panel=None, library=None):
        c, r, s, t = _read(packet, sha256)
        _require(
            (panel is None and library is None)
            or (
                type(panel) is int and 0 <= panel < len(c) and type(library) is int and 0 <= library < len(t)
            ),
            "invalid external selector",
        )
        if panel is None:
            c, r, s, t = (a.mean(0) for a in (c, r, s, t))
        else:
            c, r, s, t = c[panel], r[panel], s[panel], t[library]
        self._catalogue, self._route = c, r
        self._source, self._library = np.r_[0.0, s], np.r_[0.0, t]
        for a in (self._catalogue, self._route, self._source, self._library):
            _require(np.isfinite(a).all(), "invalid reduced weights")
            a.setflags(write=False)

    def score(self, start, generated, channel, catalogue, route):
        """Return six read-only float64 slot vectors. Higher values rank first."""
        _types(generated, channel)
        n = len(generated)
        _require(
            isinstance(start, np.ndarray)
            and start.ndim == 1
            and start.dtype.kind in "ui"
            and (
                (len(start) == 0 and not n)
                or (len(start) > 0 and start[0] == 0 and start[-1] <= n and (start[1:] >= start[:-1]).all())
            ),
            "invalid slate starts",
        )
        for x, names in ((catalogue, CATALOGUE), (route, ROUTE)):
            _require(
                isinstance(x, np.ndarray)
                and x.dtype == np.float64
                and x.shape == (n, len(names))
                and np.isfinite(x).all(),
                "invalid projected features",
            )
        _require(
            not catalogue[generated].any() and not route[~generated | (channel == 2)].any(),
            "features on inapplicable slots",
        )
        with np.errstate(over="raise", invalid="raise"):
            c = _dot(catalogue, self._catalogue)
            total = _dot(route, self._route)
            total += c
            result = dict(
                flat=np.zeros(n),
                source=self._source[channel],
                source_library=self._library[channel],
                catalogue=c,
                route=total,
                balanced_route=_balance(start.astype(np.intp, copy=False), generated, total),
            )
        for a in result.values():
            _require(np.isfinite(a).all(), "nonfinite prior")
            a.setflags(write=False)
        return result
