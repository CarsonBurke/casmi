"""Map four new diagnostic orders to previous corrections or a shared physical request."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import deployment_regate_issue as issuer
from scripts.discovery import selection_depth_inputs as depth
from scripts.discovery.refit_model_data import require, sha

ORDER = "538dddb66a30f4e7e39c9ad9b9ccea5582139f1c3a6cc67a5fda7fc6a9e13a97"
DEPTH = "aa8891c1016c1a7b5c1aa8ec56425ab0949a3b48044a8c19fbdf679cdca0d09a"
ROLES = ("history", "prospective")
SIZES = {"history": 845, "prospective": 1438}
POLICIES = ("products", "full")
ARMS = ("mixed", "balanced")
WIDTH = 128


def keys(owner, sid):
    require(
        owner.shape == sid.shape and (owner >= 0).all() and (sid >= 0).all() and (sid < 2**31).all(),
        "invalid physical identity",
    )
    return owner.astype(np.int64) * (1 << 31) + sid


def locate(sorted_keys, sought):
    """Return positions in the requested inventory only, skipping unrelated old rows."""
    if len(sorted_keys) == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32)
    at = np.searchsorted(sorted_keys, sought).clip(max=len(sorted_keys) - 1)
    selected = np.flatnonzero(sorted_keys[at] == sought)
    return selected, at[selected]


def canonical(views, n, width):
    """Verify each repeated drawing has one immutable formula and raw score address."""
    axes = []
    order = (issuer.ORIGINAL, *ARMS)
    for arm in order:
        for policy in POLICIES:
            m = views[arm][0][policy]
            require(
                m.valid.shape == (n, width)
                and np.array_equal(m.valid, m.sid >= 0)
                and np.array_equal(m.valid, m.groups >= 0)
                and np.array_equal(m.valid, m.positions >= 0)
                and not (m.valid[:, 1:] & ~m.valid[:, :-1]).any(),
                "changed offer shape or missing prefix",
            )
            i, j = np.nonzero(m.valid)
            key = keys(i, m.sid[i, j])
            require(len(np.unique(key)) == len(i), "duplicate owner drawing")
            axes.append((key, m.positions[i, j], m.groups[i, j], j.astype(np.int16)))
    key, pos, group, _ = map(np.concatenate, zip(*axes, strict=True))
    unique, first, back = np.unique(key, return_index=True, return_inverse=True)
    require(
        np.array_equal(group, group[first][back])
        and np.array_equal(pos, pos[first][back])
        and len(np.unique(pos[first])) == len(first),
        "changed position, owner or formula",
    )
    prior = np.full(len(unique), -1, np.int16)
    for j in (1, 0):
        k, _, _, col = axes[j]
        prior[np.searchsorted(unique, k)] = j * width + col
    baseline = views[issuer.ORIGINAL][0][POLICIES[0]]
    served = baseline.valid[:, 0]
    for arm in order:
        for policy in POLICIES:
            require(np.array_equal(views[arm][0][policy].valid[:, 0], served), "changed served owners")
    return unique, prior, back, axes


def index_role(views, n, shift, width=WIDTH):
    """Use -1 for padding, -2-col for old exposure, positive or zero for new addresses."""
    unique, prior, back, axes = canonical(views, n, width)
    keep = prior <= 0
    added = prior < 0
    requested = unique[keep]
    owner = (requested >> 31).astype(np.int32)
    sid = (requested % (1 << 31)).astype(np.int32)
    ordinal = np.cumsum(keep, dtype=np.int32) - 1 + shift
    sentinel = np.full(n, -1, np.int32)
    sentinel[(unique[prior == 0] >> 31)] = ordinal[prior == 0]
    require((sentinel[owner] >= 0).all(), "missing original sentinel")
    products = np.where(added, ordinal, -2 - prior.astype(np.int32))
    full = products.copy()
    ids, _, _, columns = axes[1]
    full[np.searchsorted(unique, ids)] = -2 - width - columns
    lookup = {}
    cursor = sum(len(a[0]) for a in axes[:2])
    for arm in ARMS:
        lookup[arm] = {}
        for policy in POLICIES:
            m = views[arm][0][policy]
            count = int(m.valid.sum())
            result = np.full((n, width), -1, np.int32)
            code = products if policy == "products" else full
            result[m.valid] = code[back[cursor : cursor + count]]
            lookup[arm][policy] = result
            cursor += count
    require(cursor == len(back), "incomplete mapping")
    return owner, sid, sentinel, lookup


def pack(owner, width=WIDTH):
    require(
        len(owner) and (owner >= 0).all() and (np.diff(owner) >= 0).all() and width > 0,
        "unordered acquisition rows",
    )
    active, start, n = np.unique(owner, return_index=True, return_counts=True)
    blocks = (n + width - 1) // width
    rows = np.repeat(active, blocks)
    slot = np.full((len(rows), width), -1, np.int32)
    loc = np.arange(len(owner)) - np.repeat(start, n)
    slots = np.repeat(blocks.cumsum() - blocks, n) + loc // width
    slot[slots, loc % width] = np.arange(len(owner), dtype=np.int32)
    i, j = np.nonzero(slot >= 0)
    require(
        np.array_equal(slot[i, j], np.arange(len(owner))) and np.array_equal(rows[i], owner),
        "crossed packed positions",
    )
    return rows, slot


@dataclass
class Plan:
    original: dict
    roster: dict
    owner: np.ndarray
    sid: np.ndarray
    sentinel: np.ndarray
    address: dict
    report: dict

    def subset(self, stride):
        if stride == 1:
            return self
        require(stride > 1, "unknown subset")
        select = self.owner % stride == 0
        sent = self.sentinel.copy()
        applicable = (sent >= 0) & (np.arange(len(sent)) % stride == 0)
        sent[~applicable] = -1
        sent[applicable] = (select.cumsum() - 1)[sent[applicable]]
        return Plan(self.original, self.roster, self.owner[select], self.sid[select], sent, {}, self.report)


def plan():
    views, doc = issuer.load(ORDER)
    old, roster, address, report = {}, {}, {}, {}
    owners, sids, controls = [], [], []
    o = start = 0
    for role in ROLES:
        original = views[role][issuer.ORIGINAL][0]
        old[role] = {k: (original[k], None) for k in POLICIES}
        roster[role] = doc["reports"][role]["owners"]
        who, sid, sentinel, lookup = index_role(views[role], SIZES[role], start)
        counts = {}
        for name, maps in lookup.items():
            ix = np.unique(np.concatenate([m[m >= 0] for m in maps.values()]))
            require(
                len(ix) == doc["reports"][role]["models"][name]["support"]["new_work"], "source order drift"
            )
            counts[name] = len(ix)
        report[role] = dict(arms=counts, sentinel=int((sentinel >= 0).sum()), requests=len(sid), sid=sha(sid))
        owners.append(who + o)
        sids.append(sid)
        controls.append(sentinel)
        address[role] = lookup
        o += SIZES[role]
        start += len(sid)
    return Plan(
        old, roster, np.concatenate(owners), np.concatenate(sids), np.concatenate(controls), address, report
    )


def match(plan, v, owners):
    row, col = np.nonzero(v.index)
    identity = keys(owners[v.owner[row]], v.sid[v.index[row, col]])
    old, dest = locate(keys(plan.owner, plan.sid), identity)
    require(len(np.unique(dest)) == len(dest), "ambiguous assignment")
    return (row[old] * v.index.shape[1] + col[old]).astype(np.int32), dest


if __name__ == "__main__":
    start = perf_counter()
    with usage.Scope() as scope:
        p = plan()
        owner, slot = pack(p.owner)
        print("Plan", p.report, len(p.sid), len(np.unique(p.sid)), slot.shape, perf_counter() - start)
        v, k, owner, _, _ = depth.load(DEPTH)
        ix, dest = match(p, v, owner)
        print(
            "Depth",
            len(ix),
            int(np.isin(dest, p.sentinel).sum()),
            len(np.intersect1d(p.sid, v.sid)),
            perf_counter() - start,
        )
    print(usage.process(), scope.report())
