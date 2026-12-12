"""Controller-side contract for the 37164 four-ballot issuer evaluated by 37178.

Read only the published receipts and code here. The controller supplies authenticated
parameter bytes and source masks in compact-owner order. Never expose masks to inference.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi import _moved
from scripts.discovery import sibling

FIT = "d20e61f86c286187054d47ad1a2717da4a5c50c7f4180c5db0f8b1ff55ce901e"
GRAPH = "327b563c732f9854746c5f8f2f036d0dedddceda3c3f2afd7649dd9731aef291"
UNION = "43246165442f435abdf3053f6dd1e74e3300ee314b682377f58e3120efb4a56b"
ISSUE = "69120dfccadd10a285e09c08fb37ae03c535bbb547afdf23f5df05e3ffd8153d"
ROLES = ("parent", "site", "pure", "mixed")
N_MASKS, N_OWNERS, N_FEATURES = 32, 4492, 44


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _sha(blob):
    return hashlib.sha256(blob).hexdigest()


def _receipt(path, digest):
    raw = path.read_bytes()
    _require(_sha(raw) == digest, f"changed receipt {path}")
    return json.loads(raw)


def _weight_hash(row):
    stream = io.BytesIO()
    np.save(stream, row, allow_pickle=False)
    return _sha(stream.getvalue())


def _axes(deployment, eligible, weights, n):
    _require(
        deployment.shape == eligible.shape == (n, N_OWNERS)
        and deployment.dtype == eligible.dtype == bool
        and n > 0
        and deployment.any(1).all()
        and len({row.tobytes() for row in deployment}) == n,
        "invalid or duplicate deployment mask",
    )
    _require(
        np.array_equal(eligible, deployment & eligible.any(0))
        and not eligible[:, 2::5].any()
        and eligible.any(1).all(),
        "inconsistent fit eligibility",
    )
    _require(
        weights.shape == (n, N_FEATURES) and weights.dtype == np.float64 and np.isfinite(weights).all(),
        "invalid coefficients",
    )


@dataclass(frozen=True)
class FrozenRows:
    deployment: np.ndarray
    eligible: np.ndarray
    weights: np.ndarray

    def indices(self, masks):
        """Exact source deployment only. Distinct source masks can have byte-identical coefficients."""
        _require(masks.ndim == 2 and masks.shape[1] == N_OWNERS and masks.dtype == bool, "wrong source axis")
        lookup = {v.tobytes(): i for i, v in enumerate(self.deployment)}
        return np.array([lookup.get(row.tobytes(), -1) for row in masks], dtype=np.int64)

    def coefficients(self, mask):
        _require(mask.shape == (N_OWNERS,), "wrong deployment mask")
        index = int(self.indices(mask[None])[0])
        _require(index >= 0, "new deployment requires a separate fit proof")
        return self.weights[index]

    def verify_projection(self, *, deployment, eligible, historical, group, weights, matched):
        """Check the caller's fit ledger against independently authenticated per-query donor masks.

        Return the novel rows. This cannot attest their optimization or a donor column that
        was absent from every old deployment. The new producer must bind its fit separately.
        """
        n = len(deployment)
        _axes(deployment, eligible, weights, n)
        _require(
            group.ndim == 1
            and group.dtype.kind in "iu"
            and matched.dtype == bool
            and matched.shape == (len(group), N_OWNERS)
            and np.array_equal(np.unique(group), np.arange(n))
            and np.array_equal(deployment[group], matched),
            "query-to-deployment mismatch",
        )
        indices = self.indices(deployment)
        _require(
            historical.dtype.kind == "i" and np.array_equal(historical, indices), "incorrect historical index"
        )
        known = self.deployment.any(0)
        expected = deployment[:, known] & self.eligible.any(0)[known]
        _require(np.array_equal(eligible[:, known], expected), "changed supervision mask")
        seen = indices >= 0
        _require(
            self.weights[indices[seen]].tobytes() == weights[seen].tobytes(),
            "changed historical coefficients",
        )
        return np.flatnonzero(~seen)


@dataclass(frozen=True)
class Contract:
    parameters: str
    row_hashes: tuple[str, ...]

    def bind(self, archive: bytes):
        """Authenticate the entire original archive, then both historical per-worker projections."""
        _require(_sha(archive) == self.parameters, "changed parameter archive")
        with np.load(io.BytesIO(archive), allow_pickle=False) as src:
            rows = FrozenRows(src["deployment"], src["eligible"], src["weights"])
        _axes(rows.deployment, rows.eligible, rows.weights, N_MASKS)
        _require(
            tuple(map(_weight_hash, rows.weights)) == self.row_hashes, "wrong deployed coefficient order"
        )
        for a in (rows.deployment, rows.eligible, rows.weights):
            a.flags.writeable = False
        return rows


def load(root=Path("data/tmp")):
    """Verify original parameter, evidence, graph and ordered ballot metadata without a panel read."""
    bank = root / "discovery_assembly_rank_20261211"
    fit = _receipt(bank / "fit.json", FIT)
    graph = _receipt(bank / "graphs.json", GRAPH)
    union = _receipt(root / "discovery_assembly_union_20261211/issued/issue.json", UNION)
    issue = _receipt(bank / "issued/issue.json", ISSUE)
    _require(
        (issue["train"], issue["bank"], issue["union"], issue["release"])
        == (FIT, GRAPH, UNION, union["release"])
        and graph["union"] == UNION
        and graph["builder"] == fit["scripts"]["assembly_rank_graph.py"],
        "inconsistent parent receipts",
    )
    sources = {
        **fit["scripts"],
        "assembly_rank.py": issue["worker"],
        "assembly_rank_run.py": issue["controller"],
        "assembly_union.py": union["ranker"],
        "assembly_union_run.py": union["runner"],
    }
    for name, expected in sources.items():
        path = sibling(name)
        _require(expected in _moved.digests(path, _sha(path.read_bytes())), f"changed source {name}")
    hashes = []
    for i, (entry, stat) in enumerate(zip(issue["logs"], fit["stats"], strict=True)):
        digest = entry["query"]["weights.npy"]
        _require(
            entry["index"] == i
            and entry["owners"] == stat["owners"]
            and digest == entry["placebo"]["weights.npy"],
            "inconsistent projection receipt",
        )
        hashes.append(digest)
    _require(len(hashes) == N_MASKS, "incomplete projection receipt")
    return Contract(fit["parameters"], tuple(hashes))


def verify_response(ballots, graphs, spectrum, coefficients, response):
    """Check one adapter fixture in the original worker's units, ordering and charged positions.

    Supply named ballots, the trusted (certificate, packed-path) map by spelling, and the
    one-query output of assembly_rank.measurements. This does not authenticate their source.
    """
    from scripts.discovery import assembly_rank as worker

    _require(set(ballots) == set(ROLES) and worker.ROLES == ROLES, "wrong four-ballot contract")
    _require(
        coefficients.shape == (N_FEATURES,)
        and coefficients.dtype == np.float64
        and np.isfinite(coefficients).all(),
        "wrong coefficient vector",
    )
    expected = worker.predict([ballots[k] for k in ROLES], spectrum, coefficients, graphs)
    for name in worker.TERMS + worker.METHODS:
        _require(name in response and np.array_equal(response[name], expected[name]), f"changed {name}")
