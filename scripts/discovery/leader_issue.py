"""Standalone inference for the frozen pooled-pair leader price.

Ship alongside direct_issue.py. One call handles one anonymous acquisition.
Pass every primary search hit before canonical alias removal, V5's ordered
canonical keys, then observations only for retained_keys(search, writer).
No family, query identity or training target crosses this interface.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from numbers import Real
from typing import NamedTuple

import numpy as np

if __package__:
    from .direct_issue import DirectIssuer, Evidence, shortlist
else:
    from direct_issue import DirectIssuer, Evidence, shortlist


SCHEMA = "casmi.pooled-leader.v1"
DEPTH = 25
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


def _read(package):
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
    if (
        not isinstance(data["global"], list)
        or not isinstance(data["direct"], list)
        or len(data["global"]) != len(data["direct"])
        or len(data["direct"]) not in (5, 8)
        or not isinstance(data["receiver"], dict)
        or not isinstance(data["receiver"].get("direct"), list)
        or len(data["receiver"]["direct"]) != len(data["direct"])
    ):
        raise ValueError("invalid price fold count")
    for row in data["global"] + data["direct"]:
        if (
            not isinstance(row, list)
            or len(row) != 2 + len(COLUMNS)
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)
            or row[1] < 0
        ):
            raise ValueError("invalid pooled coefficients")
    return data


def _menu(search, writer):
    member = set()
    rows = []
    if isinstance(search, (Mapping, str, bytes)) or isinstance(writer, (Mapping, str, bytes)):
        raise ValueError("expected search and writer lists")
    for item in search:
        if type(item) is not SearchHit or type(item.generated) is not bool:
            raise ValueError("expected exact SearchHit rows with Boolean provenance")
        if not item.generated:
            member.add(item.key)
        rows.append((item.key, item.score))
    slate = shortlist(rows, writer)
    # Any retrieved alias has precedence, even when another drawing scores better.
    generated = np.fromiter((k not in member for k in slate.keys), bool, len(slate.keys))
    return slate, generated


def retained_keys(search, writer) -> tuple[str, ...]:
    """Select the exact observation requests, including tied boundary rows."""
    return _menu(search, writer)[0].keys


def _inverse(keys, evidence, direct):
    retrieval = []
    for key in keys:
        value = evidence[key]
        if (
            type(value) is not (Evidence if direct else Retrieval)
            or not isinstance(value.retrieval, Real)
            or isinstance(value.retrieval, bool)
            or not math.isfinite(value.retrieval)
        ):
            raise ValueError("expected finite inverse retrieval for each retained key")
        retrieval.append(value.retrieval)
    # The archived inverse columns are float32. Leader selection and the
    # difference followed by arcsinh ran in that dtype before concatenation
    # into the float64 price design. Direct's separate model uses float64.
    with np.errstate(over="raise"):
        return np.asarray(retrieval, dtype=np.float32)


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

    __slots__ = ("_models", "_variant")

    def __init__(self, package: bytes, *, variant: str, fold: int | None = None):
        if variant not in ("global", "direct"):
            raise ValueError("unknown receiver")
        data = _read(package)
        receiver = _wire(data["receiver"])
        rows = data[variant]
        if fold is not None and (type(fold) is not int or not 0 <= fold < len(rows)):
            raise ValueError("unknown fold")
        self._models = tuple(
            (DirectIssuer(receiver, variant=variant, fold=i), np.array(row, dtype=np.float64))
            for i, row in enumerate(rows)
            if fold is None or fold == i
        )
        self._variant = variant

    def issue(self, search, writer, evidence: dict[str, Evidence | Retrieval], *, limit: int | None = DEPTH):
        """Return unique canonical keys by adjusted logit then ascending key.

        A mixed menu needs inverse retrieval on all retained keys.
        A direct receiver with both sources additionally needs the other
        Direct observations. With no learned operation, pass an empty dict.
        """
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("bad limit")
        slate, generated = _menu(search, writer)
        mixed = generated.any() and not generated.all()
        direct = (
            self._variant == "direct"
            and np.isfinite(slate.writer_rank).any()
            and np.isfinite(slate.search_rank).any()
        )
        if type(evidence) is not dict or ((mixed or direct or evidence) and set(evidence) != set(slate.keys)):
            raise ValueError("evidence must cover exactly the retained keys")
        inverse = _inverse(slate.keys, evidence, direct) if evidence else None
        if not slate.keys:
            return []
        with np.errstate(over="raise", invalid="raise"):
            features = _contrasts(slate, generated, inverse) if mixed else None
            total = np.zeros(len(slate.keys))
            for model, beta in self._models:
                score = model.score(slate, evidence if direct else {})
                if mixed:
                    odds = _mass(score[generated]) - _mass(score[~generated])
                    shift = beta[0] + (beta[1] - 1) * odds + beta[2:] @ features
                    score = score + generated * shift
                total += score
            total /= len(self._models)
        if not np.isfinite(total).all():
            raise ValueError("nonfinite channel score")
        order = np.lexsort((slate.keys, -total))[:limit]
        return [RankedKey(slate.keys[i], float(total[i])) for i in order]
