"""Standalone v32 primary search + V5 Direct ranker. Only NumPy is required.

The caller supplies canonical keys, a complete primary search list and ordered
writer proposals. For every shared key use the same best primary drawing for
its fingerprint and physics, breaking equal scores by ascending raw key.
The writer drawing is used only for a novel key.

There is no query metadata, label, family or domain in either scoring call.
The external evaluator selects a fixed coefficient row before scoring. An
average over rows is defined only for genuinely new queries.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from numbers import Real
from typing import NamedTuple

import numpy as np

SCHEMA = "casmi.discovery.direct.v1"
GLOBAL = ("search_rank", "search_gap", "writer", "writer_rank", "shared", "shared_rank")
DIRECT = GLOBAL + (
    "retrieval",
    "embedding",
    "bit_score",
    "agreement",
    "evidence",
    "ppm",
    "isotope",
    "new_retrieval",
    "both_retrieval",
    "both_evidence",
)
DEPTH = 25
WRITER_DEPTH = 16


def _key(k):
    if not isinstance(k, str) or not re.fullmatch("[A-Z]{14}", k):
        raise ValueError("expected a canonical metric key")
    return k


def _number(x):
    if not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x):
        raise ValueError("expected a finite number")
    return float(x)


def _matrix(rows, width):
    a = np.asarray(rows)
    if (
        a.dtype.kind not in "iuf"
        or a.shape not in ((5, width), (8, width))
        or not np.isfinite(a).all()
        or (a[:, 0] <= 0).any()
        or (a[:, [1, 3, 5]] < 0).any()
    ):
        raise ValueError("invalid rank weights")
    return a.astype(np.float64)


def pack_weights(direct, global_) -> bytes:
    """Serialize rank parameters only. Both arrays have the same external fold order."""
    d, g = _matrix(direct, len(DIRECT)), _matrix(global_, len(GLOBAL))
    if len(d) != len(g):
        raise ValueError("mismatched coefficient rows")
    return json.dumps(
        dict(schema=SCHEMA, features=DIRECT, direct=d.tolist(), **{"global": g.tolist()}),
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


class Evidence(NamedTuple):
    retrieval: float
    embedding: float
    bit_score: float
    agreement: float
    ppm: float | None = None
    isotope: float | None = None
    log_l_e: float | None = None


class Shortlist:
    """Build once before gathering per-key observations or scoring either variant."""

    __slots__ = ("keys", "origin", "search_rank", "search_score", "writer_rank")

    def __init__(self, search: Iterable[tuple[str, float]], writer: Iterable[str]):
        if isinstance(search, (str, bytes, Mapping)) or isinstance(writer, (str, bytes, Mapping)):
            raise ValueError("expected ordered proposal lists")
        best, ranks = {}, {}
        for k, value in search:
            _key(k)
            best[k] = max(_number(value), best.get(k, -math.inf))
        for k in writer:
            ranks.setdefault(_key(k), len(ranks) + 1)
        if len(ranks) > WRITER_DEPTH:
            raise ValueError("too many distinct writer proposals")
        # Search ties have average rank on *all* search keys. Trim only
        # search-exclusive keys and include every member of the cutoff tie.
        keys = sorted(best, key=lambda k: (-best[k], k))
        score = np.fromiter((best[k] for k in keys), np.float64, len(keys))
        writer_rank = np.fromiter((ranks.get(k, np.inf) for k in keys), np.float64, len(keys))
        excl = np.flatnonzero(~np.isfinite(writer_rank))
        if len(excl) > DEPTH:
            keep = np.flatnonzero((score >= score[excl[DEPTH - 1]]) | np.isfinite(writer_rank))
        else:
            keep = np.arange(len(keys))
        extra = sorted(ranks.keys() - best.keys())
        n = len(keep)
        self.keys = (*[keys[i] for i in keep], *extra)
        self.search_score = np.full(len(self.keys), np.nan)
        self.search_score[:n] = score[keep]
        self.writer_rank = np.fromiter((ranks.get(k, np.inf) for k in self.keys), np.float64, len(self.keys))
        self.search_rank = np.full(len(self.keys), np.inf)
        if n:
            edges = np.r_[0, 1 + np.flatnonzero(score[:-1] != score[1:]), len(score)]
            self.search_rank[:n] = np.repeat((edges[1:] + edges[:-1] + 1) * 0.5, np.diff(edges))[keep]
        self.origin = x = np.zeros((len(self.keys), len(GLOBAL)))
        with np.errstate(over="raise", invalid="raise"):
            if n:
                x[:n, 0] = -np.log(self.search_rank[:n])
                x[:n, 1] = -np.log1p(score[0] - score[keep])
            x[n:, 2] = 1
            x[n:, 3] = -np.log(self.writer_rank[n:])
            shared = np.flatnonzero(np.isfinite(self.writer_rank[:n]))
            x[shared, 4] = 1
            x[shared, 5] = -np.log(self.writer_rank[shared])
        for a in (self.search_score, self.search_rank, self.writer_rank, self.origin):
            a.setflags(write=False)


def shortlist(search: Iterable[tuple[str, float]], writer: Iterable[str]) -> Shortlist:
    return Shortlist(search, writer)


def _observations(slate, evidence):
    if not isinstance(evidence, Mapping) or evidence.keys() != set(slate.keys):
        raise ValueError("observations must cover exactly the retained keys")
    selected = np.isfinite(slate.search_rank)
    raw = np.empty((len(slate.keys), 7))
    for i, k in enumerate(slate.keys):
        row = evidence[k]
        if type(row) is not Evidence:
            raise ValueError("expected an Evidence record")
        raw[i, :4] = [_number(x) for x in row[:4]]
        if selected[i]:
            raw[i, 4:] = [_number(x) for x in row[4:]]
        elif row[4:] != (None, None, None):
            raise ValueError("unexpected search physics on a writer-only key")
    raw[~selected, 4:] = 0
    return raw, selected


def _features(slate, observations):
    raw, selected = observations
    # Relative maxima are on retained keys. Search physics is missing for
    # writer-only keys. Exclude them from both maxima and the resulting terms.
    inv = raw[:, :4]
    phys = raw[selected, 4:]
    inv = np.arcsinh((inv - inv.max(axis=0)) / [4.0, 0.10, 55.0, 0.12])
    aux = np.zeros((len(inv), 3))
    aux[selected] = np.arcsinh((phys - phys.max(axis=0)) / [3.0, 4.0, 5.0])
    novel, both = slate.origin[:, 2], slate.origin[:, 4]
    return np.column_stack(
        (
            slate.origin,
            0.5
            * np.column_stack(
                (inv, aux[:, [2, 0, 1]], novel * inv[:, 0], both * inv[:, 0], both * aux[:, 2])
            ),
        )
    )


class DirectIssuer:
    __slots__ = ("_weights", "_direct")

    def __init__(self, package: bytes, *, fold: int | None = None, variant: str = "direct"):
        obj = json.loads(package)
        if (
            not isinstance(obj, dict)
            or set(obj) != {"schema", "features", "direct", "global"}
            or obj["schema"] != SCHEMA
            or obj["features"] != list(DIRECT)
            or variant not in ("direct", "global")
        ):
            raise ValueError("unknown Direct schema or variant")
        models = {}
        for name, width in (("direct", len(DIRECT)), ("global", len(GLOBAL))):
            rows = obj[name]
            if not isinstance(rows, list) or any(
                not isinstance(row, list) or any(type(v) not in (int, float) for v in row) for row in rows
            ):
                raise ValueError("invalid rank packet")
            models[name] = _matrix(rows, width)
        v = models[variant]
        if len(models["global"]) != len(models["direct"]):
            raise ValueError("mismatched coefficient rows")
        if fold is not None and (type(fold) is not int or not 0 <= fold < len(v)):
            raise ValueError("unknown coefficient row")
        self._direct = variant == "direct"
        self._weights = v.mean(axis=0) if fold is None else v[fold].copy()
        self._weights.setflags(write=False)

    def score(self, slate: Shortlist, evidence: Mapping[str, Evidence]) -> np.ndarray:
        """Return float64 scores aligned to slate.keys, with no padding."""
        if type(slate) is not Shortlist or not isinstance(evidence, Mapping):
            raise ValueError("expected a shortlist and per-key evidence")
        search = np.isfinite(slate.search_rank).any()
        writer = np.isfinite(slate.writer_rank).any()
        observed = (
            _observations(slate, evidence) if evidence or (search and writer and self._direct) else None
        )
        if not search:
            return 1 / slate.writer_rank
        if not writer:
            return slate.search_score.copy()
        with np.errstate(over="raise", invalid="raise"):
            x = _features(slate, observed) if self._direct else slate.origin
            scores = x @ self._weights
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite rank output")
        return scores

    def rank(self, slate: Shortlist, evidence: Mapping[str, Evidence]) -> list[str]:
        """Choose deterministic top-25 by descending logit, then ascending canonical key."""
        scores = self.score(slate, evidence)
        return [slate.keys[i] for i in np.lexsort((slate.keys, -scores))[:DEPTH]]


def _array(a, shape):
    if not isinstance(a, np.ndarray) or a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
        raise ValueError(f"expected finite float32 array of shape {shape}")
    return a


def _packed(row):
    if isinstance(row, bytes):
        row = np.frombuffer(row, dtype=np.uint8)
    if not isinstance(row, np.ndarray) or row.shape != (256,) or row.dtype != np.uint8 or not row.any():
        raise ValueError("expected one nonempty packed 2048-bit Morgan fingerprint")
    return row


class InverseProjection:
    """Spec2FP-v4 window projection for previously unscored writer proposals.

    The two arrays below are the last molecule projection weights; the
    per-acquisition spectrum embedding and bit logits are supplied separately.
    This keeps any owner lookup in the caller, outside the numerical path.
    """

    __slots__ = ("_weight", "_bias", "_tau", "_nb")

    def __init__(self, mol_m2_weight_t: np.ndarray, mol_bias: np.ndarray, tau_joint: float, nb_coeff: float):
        self._weight = _array(mol_m2_weight_t, (2048, 256)).copy()
        self._bias = _array(mol_bias, (256,)).copy()
        self._tau, self._nb = _number(tau_joint), _number(nb_coeff)
        self._weight.setflags(write=False)
        self._bias.setflags(write=False)

    def evidence(
        self,
        slate: Shortlist,
        fingerprints: Mapping[str, bytes | np.ndarray],
        physical: Mapping[str, tuple[float, float, float]],
        *,
        z_spec: np.ndarray,
        z_rank: np.ndarray,
    ) -> dict[str, Evidence]:
        """Gather per canonical key, using primary drawings where available.

        Each fingerprint is 256 cached bytes, Morgan radius 2, big bit order.
        Supply exactly (log_p_ppm, log_p_iso, log_L_E) on retained search keys.
        """
        _array(z_spec, (256,))
        _array(z_rank, (2048,))
        selected = {k for k, v in zip(slate.keys, slate.search_score, strict=True) if math.isfinite(v)}
        if fingerprints.keys() != set(slate.keys) or physical.keys() != selected:
            raise ValueError("fingerprints or physical rows differ from shortlist")
        if not slate.keys:
            return {}
        packed = np.stack([_packed(fingerprints[k]) for k in slate.keys])
        bits = np.unpackbits(packed, axis=1, bitorder="big").astype(np.float32)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            latent = bits @ self._weight + self._bias
            latent /= np.maximum(np.linalg.norm(latent, axis=1, keepdims=True), 1e-6)
            cosine = latent @ z_spec
            bit_score = bits @ z_rank
            retrieval = self._tau * cosine + self._nb * bit_score
            p = 1 / (1 + np.exp(-np.clip(z_rank, -20, 20)))
            intersection = bits @ p
            agreement = intersection / (bits.sum(axis=1) + p.sum() - intersection)
        out = {}
        for i, k in enumerate(slate.keys):
            extras = ()
            if k in selected:
                row = physical[k]
                if not isinstance(row, tuple) or len(row) != 3:
                    raise ValueError("expected (log_p_ppm, log_p_iso, log_L_E)")
                extras = tuple(map(_number, row))
            out[k] = Evidence(retrieval[i], cosine[i], bit_score[i], agreement[i], *extras)
        return out
