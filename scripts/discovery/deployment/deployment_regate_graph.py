"""One ordered graph stream for missing boundary records and native topology."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from casmi.compile_cache import grant
from casmi.inverse import trajectory_site_inputs as topology
from scripts.discovery import observed_geometry, trajectory_site_fit
from scripts.discovery import selection_depth_inputs as depth
from scripts.discovery import trajectory_site_archive as archive
from scripts.discovery.refit_model_data import require, sha

portable = depth.portable
raw = portable.secondary.raw
witness = depth.witness
PINS = {r: trajectory_site_fit.PINS[r] for r in depth.ROLES}


def _subset(cols, ids):
    """Preserve edge IDs local to a drawing while selecting a native sub-tile."""
    if len(ids) == len(cols["status"]):
        return cols
    out = {"status": cols["status"][ids]}
    for offset, arrays in (("atom_off", ("atom",)), ("bond_off", ("bond", "bond_feat"))):
        width, take = depth.parity.gather(cols[offset], ids)
        out[offset] = np.r_[np.int64(0), width.cumsum(dtype=np.int64)]
        for key in arrays:
            out[key] = cols[key][take]
    for a in out.values():
        a.flags.writeable = False
    return out


class Physical:
    """One sorted primary axis. Graph words and spans retain local incidence order."""

    def __init__(self, sid):
        require(len(sid) > 1 and sid[0] == -1 and (np.diff(sid) > 0).all(), "invalid dictionary")
        self.sid = sid
        self.source = np.full(len(sid), -1, np.int16)
        self.source[0] = -2
        self.ordinal = np.zeros(len(sid), np.int32)
        self.drawings = []
        self.known = {}
        self.visited = np.zeros(len(sid), bool)
        self.visited[0] = True
        self.index = np.zeros((len(sid), 3), np.int32)
        self.degree = self.bonds = self.pairs = 0
        self.words = []
        self.spans = []

    def add(self, dest, block):
        require(
            len(dest) == len(block.offset) - 1 == len(block.pairs) - 1
            and not self.visited[dest].any()
            and 2 * block.offset[-1] == len(block.words)
            and block.pairs[-1] == len(block.span),
            "invalid or repeated native topology",
        )
        self.visited[dest] = True
        self.index[dest, 0] = self.bonds + block.offset[:-1]
        self.index[dest, 1] = np.diff(block.offset)
        self.index[dest, 2] = self.pairs + block.pairs[:-1]
        self.bonds += int(block.offset[-1])
        self.pairs += int(block.pairs[-1])
        self.degree = max(self.degree, int(block.degree))
        require(self.bonds < 2**30 and self.pairs < 2**31, "native incidence overflow")
        self.words.append(block.words)
        self.spans.append(block.span)

    def reuse(self, name, v, k, *, role=None):
        unknown = np.flatnonzero(self.source == -1)
        idx = np.searchsorted(v.sid, self.sid[unknown]).clip(max=len(v.sid) - 1)
        hit = v.sid[idx] == self.sid[unknown]
        dest, rows = unknown[hit], idx[hit]
        self.known[name] = len(rows)
        if not len(rows):
            return
        self.source[dest] = len(self.drawings)
        self.ordinal[dest] = np.arange(1, len(dest) + 1, dtype=np.int32)
        subset = np.r_[np.int32(-1), self.sid[dest]]
        one = depth.resolve.ext.inventory(subset, [v])
        off, ring, group, exposure = witness.reuse._take(k, rows)
        two = witness.k2.Inventory(
            np.r_[np.int32(0), off], ring, group, np.vstack([np.zeros((1, 2), np.int32), exposure])
        )
        self.drawings.append((dest, one, two))
        if role is not None:
            arcs = archive.opened(role, PINS[role])
            require(sha(v.sid) == arcs.sid, "different archived topology")
            self.add(dest, archive._reused(one, two, (v, k, arcs), self.ordinal[dest], rows))

    def _block(self, rows, cols):
        """Identify boundary work before any graph transformation."""
        cached = self.source[rows]
        pieces = []
        fresh = None
        for kind in np.unique(cached):
            selected = np.flatnonzero(cached == kind)
            local = _subset(cols, selected)
            dest = rows[selected]
            if kind < 0:
                _, sites, one, two = portable._tile(slice(0, len(dest)), local)
                block = observed_geometry.topology(local, one, two)
                fresh = (
                    dest,
                    sites,
                    one.whole,
                    np.diff(one.cut_off),
                    one.cuts.copy(),
                    one.mask.copy(),
                    np.diff(two.ring_off),
                    two.ring.copy(),
                    two.group.copy(),
                    two.exposure.copy(),
                )
            else:
                _, one, two = self.drawings[kind]
                block = topology.block(one, two, local, self.ordinal[dest])
            pieces.append((dest, block))
        return fresh, pieces

    def _stream(self):
        rows = np.flatnonzero(~self.visited)
        if not len(rows):
            return
        pending = deque()
        n = max(1, grant() - 1)
        with ThreadPoolExecutor(max_workers=n) as pool:
            for sl, col in portable.native.ordered(raw.ROOT, self.sid[rows], raw.PIN):
                pending.append(pool.submit(self._block, rows[sl], col))
                if len(pending) >= n * 2:
                    yield pending.popleft().result()
            for future in pending:
                yield future.result()

    def assemble(self):
        parts = []
        for fresh, blocks in self._stream():
            if fresh is not None:
                parts.append(fresh)
            for dest, piece in blocks:
                self.add(dest, piece)
        self.known["new"] = int((self.source == -1).sum())
        docs = [one for _, one, _ in self.drawings]
        covered = [
            (dest, (two.ring_off[1:], two.ring, two.group, two.exposure[1:]))
            for dest, _, two in self.drawings
        ]
        if parts:
            rows, sites, whole, n, cuts, masks, m, rings, groups, exposure = map(
                np.concatenate, zip(*parts, strict=True)
            )
            parts.clear()
            require(np.array_equal(rows, np.flatnonzero(self.source == -1)), "missing boundary records")
            docs.append(
                SimpleNamespace(
                    sid=np.r_[np.int32(-1), self.sid[rows]],
                    sites=np.concatenate([np.zeros((1, 48, 8), np.uint8), sites]),
                    whole=np.concatenate([np.zeros((1, 24), np.uint8), whole]),
                    cut_off=np.r_[np.int32(0), np.int32(0), n.cumsum(dtype=np.int32)],
                    cuts=cuts,
                    mask=masks,
                )
            )
            covered.append((rows, (np.r_[np.int32(0), m.cumsum(dtype=np.int32)], rings, groups, exposure)))
        require(self.visited.all() and sum(self.known.values()) == len(self.sid) - 1, "partial dictionary")
        one = depth.resolve.ext.inventory(self.sid, docs)
        two = portable.codec.assemble(len(self.sid), covered)
        n = np.diff(one.cut_off)
        require(
            (one.whole[1:, 5] > 0).all()
            and np.array_equal(two.exposure[:, 0], n * (n - 1) // 2)
            and np.all(self.index[:, 1] >= n + np.diff(two.ring_off))
            and self.pairs == two.exposure[:, 0].sum(),
            "changed boundary or topology order",
        )
        graph = observed_geometry.Graph(
            self.index, np.concatenate(self.words), np.concatenate(self.spans), self.degree
        )
        self.drawings.clear()
        self.words.clear()
        self.spans.clear()
        return one, two, graph
