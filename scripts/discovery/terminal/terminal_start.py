"""Run the frozen writer's terminal selector before loading any answer data."""

import hashlib
import json

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.inverse.terminal_start import POLICIES, propose
from casmi.structure.certify import csr_of
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_bound as bound
from scripts.discovery import join_proposals, panel_targets
from scripts.discovery import unified_grade as grade
from scripts.discovery import writer_closure as oracle
from scripts.discovery.frontier_real import require
from scripts.discovery.frontier_repair import _component

STRUCTURE = "8e769294ececcdc78cdd900f9d658931abf90671be728d902399f80f0c227686"
DEPTHS = np.array([1, 4, 16, 64, 1_000_000])


@njit(cache=True)
def ends(row):
    atoms, pairs, feat = oracle.unpack(row[: row[-1]])
    n = len(atoms)
    off, nbr, edge = csr_of(n, pairs, np.arange(len(pairs)))
    queue = np.empty(n, np.int64)
    marked = np.empty(n, np.bool_)
    limit = max(3, (n + 2) // 3)
    sides = []
    for j in range(len(pairs)):
        if feat[j, 0] != 1:
            continue
        u, v = pairs[j]
        marked[:] = False
        k = _component(u, off, nbr, edge, j, j, marked, queue)
        if limit <= k <= n - limit:
            if marked[v] or _component(v, off, nbr, edge, j, j, marked, queue[k:]) != n - k:
                raise ValueError("disconnected proposal")
            sides.append(bound.marked_piece(atoms, pairs, feat, queue[:k], u))
            sides.append(bound.marked_piece(atoms, pairs, feat, queue[k:], v))
    return sides


def issue():
    menu, prices = join_proposals.issued("structure", STRUCTURE)
    digest = hashlib.sha256()
    proposals = []
    known = {}
    for start, stop in zip(menu["ptr"][:-1], menu["ptr"][1:], strict=True):
        order = np.argsort(-prices[start:stop], kind="stable")[:25] + start
        drawings = []
        for j in menu["slots"][order]:
            if j not in known:
                known[j] = tuple(sorted({code.tobytes() for code in ends(menu["exact"][j])}))
            drawings.append(known[j])
        policy = propose(drawings, prices[order])
        for name in POLICIES:
            keys = policy[name]
            digest.update(len(keys).to_bytes(4, "little"))
            for key in keys:
                digest.update(len(key).to_bytes(4, "little"))
                digest.update(key)
        proposals.append(policy)
    print("frozen", digest.hexdigest(), len(known), flush=True)
    return menu["owners"], menu["group"], proposals


def paired(values, family):
    _, g = np.unique(family, return_inverse=True)
    n = np.bincount(g)
    rng = np.random.default_rng(38454)
    weight = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=4096)
    differences = values[:, 1:].astype(float) - values[:, :1]
    sums = np.zeros((len(n), 2))
    np.add.at(sums, g, differences)
    means = differences.mean(axis=0)
    boot = (weight @ sums) / (weight @ n)[:, None]
    radius = np.quantile(np.abs(boot - means).max(1), 0.95)
    return means.tolist(), float(radius)


def hit(x, answer):
    return np.array(
        [next((i for i, k in enumerate(x[name], 1) if k in answer), oracle.NEVER) for name in POLICIES]
    )


def evaluate(owners, groups, proposals):
    doc = json.loads(grade.verified(oracle.ROOT / "grade.json", oracle.GRADE).read_bytes())
    require(doc["pins"]["structure"] == STRUCTURE, "different source")
    with np.load(
        grade.verified(oracle.ROOT / "decisions.npz", doc["decisions_sha"]), allow_pickle=False
    ) as f:
        require(np.array_equal(f["owners"], owners), "wrong sample")
        missing = f["missing"]
        family = f["family"]
        reached = f["audit"][:, doc["treatments"].index("live_structure"), 2] > 0
    labels = panel_targets.load()
    where = labels.indices(owners)
    require(
        (labels.fold[where] == 0).all() and np.array_equal(labels.family[where], family), "foreign answers"
    )
    columns = grammar.model.store_columns()
    parts = [oracle.available(grammar.graph_arrays(columns, r)) for r in labels.rows[where]]
    cache.release_random()
    available = np.array([np.any(s[:, 2]) for s in oracle.supported(parts)])
    ranks = np.empty((len(owners), 3), np.int64)
    peer = np.full(len(owners), np.nan)
    counts = np.array([len(p["support"]) for p in proposals])
    for k, choices in enumerate(parts):
        target = {oracle.arm(np.frombuffer(a, "<i4"))[0].astype("<i4").tobytes() for p in choices for a in p}
        ranks[k] = hit(proposals[k], target)
        others = np.flatnonzero((groups == groups[k]) & (owners != owners[k]))
        if len(others):
            peer[k] = np.mean([hit(proposals[j], target)[0] <= 16 for j in others])
    require(
        available[missing].sum() == 348 and (ranks[missing] < oracle.NEVER).sum(axis=0).tolist() == [351] * 3,
        "different closure",
    )
    for label, subset in dict(
        absent=missing,
        miss=missing & ~reached,
        pruned=missing & ~reached & available,
        outside=missing & ~available,
        idx=~missing,
    ).items():
        sample = ranks[subset]
        summary = (sample[:, :, None] <= DEPTHS).sum(axis=0)
        pairs = subset & np.isfinite(peer)
        print(
            label,
            int(subset.sum()),
            np.quantile(counts[subset], [0.1, 0.5, 0.9]),
            summary.tolist(),
            "peers",
            int(pairs.sum()),
            float((ranks[pairs, 0] <= 16).mean()),
            float(peer[pairs].mean()),
        )
    print("paired", paired(ranks[missing] <= 16, family[missing]))


if __name__ == "__main__":
    with usage.Scope() as scope:
        evaluate(*issue())
    print(usage.process(), scope.report())
