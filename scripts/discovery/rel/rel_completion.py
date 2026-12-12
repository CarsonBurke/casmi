"""Spend the last quarter of a writer's physical graph calls on supported open sites."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from casmi.inverse import completion as c
from casmi.inverse.terminal_start import propose
from casmi.structure.certify import csr_of
from casmi.structure.pickled import ELEMENT_OF
from scripts.discovery import inverse_writer_absent_issue as search
from scripts.discovery import inverse_writer_bits as bits
from scripts.discovery.frontier_real import require
from scripts.discovery.inverse_writer_bound import marked_piece

ENDS = 16
SEEDS = 25
RETRIEVE = 64
REWRITE = 4


@njit(cache=True)
def cuts(first, last):
    """Retain both the exact port identity and the richer graph for feature computation."""
    labels, edges, order = bits.stitch(first, last)
    n = len(labels)
    off, nbr, edge = csr_of(n, edges, np.arange(len(edges)))
    seen = np.empty(n, np.bool_)
    queue = np.empty(n, np.int64)
    minimum = max(3, (n + 2) // 3)
    pairs = []
    for j in range(len(edges)):
        if order[j] != 1:
            continue
        u, v = edges[j]
        c._connected(u, off, nbr, edge, j, seen, queue)
        if seen[v] or not minimum <= seen.sum() <= n - minimum:
            continue
        for side in range(2):
            root = u if side == 0 else v
            nodes = np.flatnonzero(seen if side == 0 else ~seen)
            feat = order.reshape(-1, 1)
            key = marked_piece(labels & (c.RING - 1), edges, feat, nodes, root)
            full = marked_piece(labels, edges, feat, nodes, root)
            pairs.append((key, full))
    return pairs


def roots(lex, paths, values):
    """Choose roots on previously paid evidence only. Keep their best observed opposite half."""
    partners, drawings = {}, []
    order = np.argsort(-values, kind="stable")[:SEEDS]
    for first, last in paths[order]:
        pieces = cuts(lex["key"][first, : lex["length"][first]], lex["key"][last, : lex["length"][last]])
        drawing = []
        for i, (port, full) in enumerate(pieces):
            key = port.tobytes()
            partners.setdefault(key, (full, pieces[i ^ 1][1]))
            drawing.append(key)
        drawings.append(drawing)
    chosen = propose(drawings, values[order])["coverage"][:ENDS]
    return [partners[k] for k in chosen]


def inventory(key):
    labels = key[1 : key[0] + 1]
    elements = ELEMENT_OF[labels & 255]
    require((elements >= 0).all() and not (elements == 1).any(), "unsupported atoms")
    out = np.bincount(elements, minlength=16)
    out[1] = ((labels >> 13) & 31).sum()
    return out.astype(np.int16)


def charge(key):
    return int((((key[1 : key[0] + 1] >> 8) & 31) - 16).sum())


@dataclass
class Postings:
    groups: dict[bytes, np.ndarray]
    witness: dict[bytes, int]
    charges: np.ndarray

    @classmethod
    def build(cls, lex, index):
        vectors, offset, order = index
        groups = {f.tobytes(): order[a:b] for f, a, b in zip(vectors, offset[:-1], offset[1:], strict=True)}
        singles = np.flatnonzero(lex["freq"] == 1)
        witness = {lex["key"][i, : lex["length"][i]].tobytes(): int(lex["source"][i]) for i in singles}
        keys = lex["key"]
        charges = np.zeros(len(keys), np.int32)
        for j in range(1, keys[:, 0].max() + 1):
            charges += (((keys[:, j] >> 8) & 31) - 16) * (j <= keys[:, 0])
        return cls(groups, witness, charges)

    def donors(self, lex, key, residual, cap):
        candidates = self.groups.get(residual.tobytes())
        if candidates is None:
            return np.empty(0, np.int32)
        keep = self.charges[candidates] == -charge(key)
        source = self.witness.get(key.tobytes())
        if source is not None:
            keep &= (lex["source"][candidates] != source) | (lex["freq"][candidates] > 1)
        candidates = candidates[keep]
        return candidates[np.argsort(-cap[candidates], kind="stable")[:RETRIEVE]]


def ordered_routes(keys, lengths, scores, direct):
    """Interleave local search fronts so a common terminal cannot consume all graph calls."""
    orders = np.empty((3, len(keys)), np.int64)
    orders[0] = np.argsort(-scores[:, 0], kind="stable")
    orders[1] = np.argsort(-scores[:, 1], kind="stable")
    orders[2] = np.r_[np.argsort(-scores[:direct, 0], kind="stable"), np.full(len(keys) - direct, -1)]
    return keys, lengths, orders


def residuals(lex, query, root, partner, donors):
    """Admit direct compatible halves, then repair the observed partner and strong alternatives."""
    width = max(lex["key"].shape[1], len(root), len(partner))
    keys = np.zeros((len(donors) + 1, width), np.int32)
    keys[0, : len(partner)] = partner
    keys[1:, : lex["key"].shape[1]] = lex["key"][donors]
    sizes = np.r_[np.int32(len(partner)), lex["length"][donors]]
    # The first row is the actual opposite side of the best supporting drawing.
    # Repeating that half as a donor adds no new physical trial.
    valid = np.r_[True, (keys[1:] != keys[:1]).any(1)]
    keys, sizes = keys[valid], sizes[valid]
    names, lengths, values = c.rank_residuals(root, keys, sizes, min(len(keys), REWRITE), query)
    return ordered_routes(names, lengths, values, len(keys))


def keyview(rows):
    return rows.view(f"V{rows.shape[1] * rows.dtype.itemsize}").ravel()


def initial(lex, pairs, scores, index, baseline):
    """Recover exact order prior to reading any historical whole-graph energy."""
    ids = search.best(pairs, *index[1:], lex["source"], lex["freq"], scores, False, search.K)
    paths = np.column_stack((ids // search.BASE, ids % search.BASE)).astype(np.int32)
    products = search.certify(lex["key"], lex["length"], paths[:, 0], paths[:, 1])
    unique, first = np.unique(keyview(products), return_index=True)
    require(np.array_equal(unique, keyview(baseline)), "changed physical prefix")
    order = np.argsort(first)
    return order, paths[first[order]]


def route_table(root, partners, width):
    """Use one common ordered set of residual routes for all three isolated policies."""
    names, lengths, order = partners
    left = np.zeros((1, names.shape[1]), np.int32)
    left[0, : len(root)] = root
    take = lengths + len(root) < width
    usable = order >= 0
    usable &= take[order]
    order = np.stack([np.where(ok, row, -1) for row, ok in zip(order, usable, strict=True)])
    return np.vstack((left, names)), np.r_[len(root), lengths], order


def complete(baseline, order, tables):
    """Select unique physical products. Unspent slots return to the original additive order.

    A nonnegative ID indexes this owner's original positions. Negative handles
    name additional rows shared across ablations for *pricing* only. Each arm
    owns an independent duplicate set and full-graph budget.
    """
    n = len(order)
    paid = n - n // 4
    require(np.array_equal(np.sort(order), np.arange(n)), "bad control order")
    count = len(c.ARMS)
    controls = {row.tobytes(): i for i, row in enumerate(baseline)}
    require(len(controls) == n, "duplicate control")
    known = dict(controls)
    new = []
    kept = [dict.fromkeys(order[:paid].tolist()) for _ in c.ARMS]
    width = max((table[0].shape[1] for table in tables), default=0)
    probes = 0
    depth = max((x[2].shape[1] for x in tables), default=0)
    if depth:
        # Round-robin over terminals, separately in each arm's residual order.
        # Certify only the needed prefix, extending it when routes collapse.
        sides, sizes = [], []
        choices = np.full((count, depth, len(tables)), -1, dtype=np.int64)
        for j, (keys, lengths, ranks) in enumerate(tables):
            start = len(sizes)
            if keys.shape[1] < width:
                keys = np.pad(keys, ((0, 0), (0, width - keys.shape[1])))
            sides.append(keys)
            sizes.extend(lengths)
            choices[:, : ranks.shape[1], j] = np.where(ranks < 0, -1, start * search.BASE + start + ranks + 1)
        keys = np.concatenate(sides)
        lengths = np.asarray(sizes)
        require(len(keys) < search.BASE, "oversized continuation")
        choices = choices.reshape(count, -1)
        named = {}
        lo = 0
        while lo < choices.shape[1] and any(len(group) < n for group in kept):
            hi = lo + max(n - min(map(len, kept)), len(tables))
            jobs = choices[:, lo:hi].copy()
            for j, group in enumerate(kept):
                if len(group) == n:
                    jobs[j].fill(-1)
            routes = [v for v in np.unique(jobs) if v >= 0 and v not in named]
            if routes:
                probes += len(routes)
                x, y = np.divmod(np.array(routes), search.BASE)
                exact = search.certify(keys, lengths, x.astype(np.int32), y.astype(np.int32))
                require(exact.shape[1] >= baseline.shape[1], "changed key width")
                if exact.shape[1] > baseline.shape[1]:
                    require((exact[:, -1] < baseline.shape[1]).all(), "oversized output")
                    exact[:, baseline.shape[1] - 1] = exact[:, -1]
                    exact = exact[:, : baseline.shape[1]]
                for route, product, a, b in zip(routes, exact, x, y, strict=True):
                    named[route] = (product.tobytes(), a, b)
            for group, requests in zip(kept, jobs, strict=True):
                for route in requests:
                    if route < 0:
                        continue
                    code, a, b = named[route]
                    if code not in known:
                        new.append((code, keys[a, : lengths[a]], keys[b, : lengths[b]]))
                        known[code] = -len(new)
                    group[known[code]] = None
                    if len(group) == n:
                        break
            lo = hi
    selected = []
    filled = []
    for group in kept:
        filled.append(n - len(group))
        for handle in order[paid:]:
            if len(group) == n:
                break
            group[int(handle)] = None
        selected.append(list(group))
    return np.asarray(selected, np.int32), new, probes, filled


def search_owner(lex, index, postings, pairs, original, formula, cap_scores, read_prefix, query):
    order, paths = initial(lex, pairs, cap_scores, index, original)
    paid = len(order) - len(order) // 4
    # The callable only returns checkpoint scores for the paid prefix.
    starts = roots(lex, paths[:paid], read_prefix(order[:paid]))
    tables = []
    for key, partner in starts:
        need = formula.astype(np.int16) - inventory(key)
        require(np.array_equal(need, inventory(partner)), "incorrect residual inventory")
        if charge(key) + charge(partner):
            continue
        donors = postings.donors(lex, key, need, cap_scores)
        options = residuals(lex, query[:2048], key, partner, donors)
        tables.append(route_table(key, options, original.shape[1]))
    decisions, extra, probes, fill = complete(original, order, tables)
    return decisions, extra, [paid, len(tables), sum(len(rows) - 1 for rows, _, _ in tables), probes, *fill]
