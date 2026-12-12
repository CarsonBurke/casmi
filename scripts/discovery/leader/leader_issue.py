"""Standalone inference for the frozen pooled-pair leader price.

Prepare one Menu from the complete primary search and ordered writer offers.
Its slate is a direct_issue.Shortlist, so the same projected Evidence mapping
works for both the receiver and the priced variant. No family, query identity
or training target crosses the inference interface.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import numpy as np

if __package__:
    from ..direct import direct_issue as direct
else:  # run as a file: direct_issue is in another group, beside this one's (`casmi.lab.layout`)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "direct"))
    import direct_issue as direct

SCHEMA = "casmi.pooled-leader.v1"
DEPTH = direct.DEPTH
Evidence = direct.Evidence
DirectIssuer = direct.DirectIssuer
shortlist = direct.shortlist
VIEWS = ("search", "writer", "inverse")
COLUMNS = (
    *(f"{view}_{part}" for view in VIEWS for part in ("first", "advantage")),
    "search_gap",
    "inverse_gap",
    *(f"{a}_at_{b}" for a in VIEWS for b in VIEWS if a != b),
)


class SearchHit(NamedTuple):
    key: str
    score: float
    generated: bool


class Retrieval(NamedTuple):
    """Only the global receiver or an unpriced search fallback can omit the other evidence."""

    retrieval: float


class RankedKey(NamedTuple):
    key: str
    score: float


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate package field")
    return result


def _wire(payload):
    return json.dumps(payload, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()


def pack(receiver: bytes, global_price, direct_price) -> bytes:
    """Bind each row's receiver to its own nonlinear price. No metadata slots."""
    payload = {
        "schema": SCHEMA,
        "columns": COLUMNS,
        "receiver": json.loads(receiver, object_pairs_hook=_unique),
        "global": global_price,
        "direct": direct_price,
    }
    return _wire(dict(payload, digest=hashlib.sha256(_wire(payload)).hexdigest()))


def _read(package, variant, fold):
    if type(package) is not bytes:
        raise ValueError("expected serialized coefficient package")
    data = json.loads(package, object_pairs_hook=_unique)
    if (
        not isinstance(data, dict)
        or set(data) != {"schema", "columns", "receiver", "global", "direct", "digest"}
        or data["schema"] != SCHEMA
        or data["columns"] != list(COLUMNS)
    ):
        raise ValueError("invalid leader package")
    if data.pop("digest") != hashlib.sha256(_wire(data)).hexdigest():
        raise ValueError("changed receiver or price")
    # Let the Direct decoder check both receiver matrices, its basis, the
    # variant and the requested fold once, independent of ensemble size.
    receiver = DirectIssuer(_wire(data["receiver"]), variant=variant, fold=fold)
    count = len(data["receiver"][variant])
    for name in ("direct", "global"):
        rows = data[name]
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError("invalid price fold count")
        for row in rows:
            if (
                not isinstance(row, list)
                or len(row) != 2 + len(COLUMNS)
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)
                or row[1] < 0
            ):
                raise ValueError("invalid pooled coefficients")
    take = slice(None) if fold is None else slice(fold, fold + 1)
    weights = np.asarray(data["receiver"][variant][take], dtype=np.float64)
    prices = np.asarray(data[variant][take], dtype=np.float64)
    weights.setflags(write=False)
    prices.setflags(write=False)
    return receiver, weights, prices


def _retrieval(slate, evidence):
    if evidence.keys() != set(slate.keys) or any(type(v) is not Retrieval for v in evidence.values()):
        raise ValueError("expected retrieval evidence for each retained key")
    return [direct._number(evidence[k].retrieval) for k in slate.keys]


class Menu:
    """Build once, then use menu.slate for evidence gathering and base scoring."""

    __slots__ = ("slate", "generated", "mixed", "both_sources")

    def __init__(self, search, writer):
        if isinstance(search, (Mapping, str, bytes)):
            raise ValueError("expected search hits")
        members = set()

        def scored():
            for hit in search:
                if type(hit) is not SearchHit or type(hit.generated) is not bool:
                    raise ValueError("expected SearchHit rows with Boolean provenance")
                # A lower-scoring retrieved alias still proves membership.
                if not hit.generated:
                    members.add(hit.key)
                yield hit.key, hit.score

        self.slate = slate = shortlist(scored(), writer)
        self.generated = g = np.fromiter((k not in members for k in slate.keys), bool, len(slate.keys))
        g.setflags(write=False)
        self.mixed = bool(g.any() and not g.all())
        self.both_sources = bool(
            np.isfinite(slate.search_rank).any() and np.isfinite(slate.writer_rank).any()
        )

    def _design(self, evidence, *, physical):
        """Validate the live projection once. Global can also consume retrieval alone."""
        slate = self.slate
        if physical or (evidence and type(next(iter(evidence.values()))) is Evidence):
            observed = direct._observations(slate, evidence)
            x = direct._features(slate, observed) if physical else slate.origin
            inverse = observed[0][:, 0]
        else:
            x = slate.origin
            inverse = _retrieval(slate, evidence) if evidence or self.mixed else None
        if not self.mixed:
            return x, None
        # The archived inverse ranks and gap use float32 before concatenation
        # with float64 features. Direct's own basis stays in float64.
        return x, _contrasts(slate, self.generated, np.asarray(inverse, dtype=np.float32))


def retained_keys(search, writer) -> tuple[str, ...]:
    """Select the exact observation requests, including tied boundary rows."""
    return Menu(search, writer).slate.keys


def _contrasts(slate, generated, inverse):
    """The 14 pooled inputs, without historical release constants or fit code."""
    keys = np.asarray(slate.keys)
    n = len(keys)
    inverse_rank = np.empty(n)
    inverse_rank[np.lexsort((keys, -inverse))] = np.arange(1, n + 1)
    ranks = (slate.search_rank, slate.writer_rank, inverse_rank)
    log_ranks = [
        np.log(np.where(np.isfinite(rank), rank, missing))
        for rank, missing in zip(ranks, (50.0, 17.0, n + 1), strict=True)
    ]
    leaders = []
    out = []
    for rank, scaled in zip(ranks, log_ranks, strict=True):
        pair = []
        for side in (~generated, generated):
            ids = np.flatnonzero(side & np.isfinite(rank))
            pair.append(ids[np.lexsort((keys[ids], rank[ids]))[0]] if len(ids) else -1)
        m, g = pair
        leaders.append(pair)
        out.append(float(g >= 0 and (m < 0 or rank[g] < rank[m])))
        out.append(np.clip(scaled[m] - scaled[g], -3, 3) if min(pair) >= 0 else 0.0)
    for view, raw in ((0, slate.search_score), (2, inverse)):
        m, g = leaders[view]
        out.append(np.arcsinh((raw[g] - raw[m]) / 4) if min(m, g) >= 0 else 0.0)
    for view, rank in enumerate(log_ranks):
        for other, (m, g) in enumerate(leaders):
            if view != other:
                out.append(np.clip(rank[m] - rank[g], -3, 3) if min(m, g) >= 0 else 0.0)
    return np.asarray(out, dtype=np.float64)


def _mass(score):
    if len(score) > DEPTH:
        score = np.partition(score, -DEPTH)[-DEPTH:]
    return np.logaddexp.reduce(score)


class LeaderIssuer:
    """A single held model for verification, or adjusted-logit mean for unseen lists."""

    __slots__ = ("_receiver", "_weights", "_prices", "_direct")

    def __init__(self, package: bytes, *, variant: str, fold: int | None = None):
        self._receiver, self._weights, self._prices = _read(package, variant, fold)
        self._direct = variant == "direct"

    def score(self, menu: Menu, evidence: dict[str, Evidence | Retrieval]) -> np.ndarray:
        """Return logits in menu.slate.keys order. No labels or identity metadata."""
        if type(menu) is not Menu or type(evidence) is not dict:
            raise ValueError("expected a prepared menu and per-key evidence")
        slate = menu.slate
        with np.errstate(over="raise", invalid="raise"):
            x, contrasts = menu._design(evidence, physical=self._direct and menu.both_sources)
            g = menu.generated
            fallback = None if menu.both_sources else self._receiver.score(slate, {})
            total = np.zeros(len(slate.keys))
            for weights, beta in zip(self._weights, self._prices, strict=True):
                score = x @ weights if fallback is None else fallback
                if contrasts is not None:
                    odds = _mass(score[g]) - _mass(score[~g])
                    shift = beta[0] + (beta[1] - 1) * odds + beta[2:] @ contrasts
                    score = score + g * shift
                total += score
            total /= len(self._weights)
        if not np.isfinite(total).all():
            raise ValueError("nonfinite channel score")
        return total

    def rank(self, menu: Menu, evidence: dict[str, Evidence | Retrieval], *, limit: int | None = DEPTH):
        """Order canonical keys by adjusted score then ascending key."""
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("bad limit")
        total = self.score(menu, evidence)
        keys = menu.slate.keys
        order = np.lexsort((keys, -total))[:limit]
        return [RankedKey(keys[i], float(total[i])) for i in order]

    def issue(self, search, writer, evidence: dict[str, Evidence | Retrieval], *, limit: int | None = DEPTH):
        """One-shot interface for callers with observations already gathered."""
        return self.rank(Menu(search, writer), evidence, limit=limit)
