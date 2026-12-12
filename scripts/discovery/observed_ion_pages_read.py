"""Read, subset and link the signed K1/K2 ion increments.

load returns only additional evidence. .origin indexes the original virtual
row. A nonempty candidate at column c always belongs to the original column
c. A .peer identifier under 96 points to the retained slot. Otherwise
divmod(id, 96) gives the one-based extra page and original within-page
position. .links() resolves these directional references in any subset.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from scripts.discovery import observed_ion_pages_issue as issue
from scripts.discovery import observed_ion_pages_release as release
from scripts.discovery import observed_two_channel_issue as physical
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


@njit(cache=True, nogil=True)
def _compact(off, hits, labels, rows, mapping, width):
    spans = np.zeros(len(rows) * width + 1, np.int32)
    total = 0
    for j, r in enumerate(rows):
        for c in range(width):
            s = r * width + c
            for p in range(off[s], off[s + 1]):
                total += mapping[j, hits[p, 0]] >= 0
            spans[j * width + c + 1] = total
    values = np.empty((total, 8), np.uint8)
    counts = np.empty(total, np.uint8)
    n = 0
    for j, r in enumerate(rows):
        for s in range(r * width, (r + 1) * width):
            for p in range(off[s], off[s + 1]):
                new = mapping[j, hits[p, 0]]
                if new >= 0:
                    values[n, 0] = new
                    for d in range(1, 8):
                        values[n, d] = hits[p, d]
                    counts[n] = labels[p]
                    n += 1
    return spans, values, counts


@dataclass(frozen=True, slots=True, eq=False)
class Increment:
    bridge: object
    two: object
    isotope: np.ndarray
    origin: np.ndarray
    ordinal: np.ndarray
    channel: np.ndarray
    occurrences: np.ndarray
    partner: np.ndarray
    flags: np.ndarray
    peer: np.ndarray
    mark: np.ndarray
    base_occurrences: np.ndarray
    base_partner: np.ndarray
    base_flags: np.ndarray
    base_peer: np.ndarray
    support: np.ndarray

    @property
    def sha256(self):
        return self.bridge.sha256

    @property
    def cost(self):
        """Counts in K1 cuts, K1 events, K2 ring coordinates, K2 events order."""
        v = self.bridge
        k = v.index.shape[1]
        return np.stack(
            (
                np.diff(v.cut_off)[v.index].sum(1),
                np.diff(v.hit_off[::k]),
                np.diff(self.two.ring_off)[v.index].sum(1),
                np.diff(self.two.off[::k]),
            ),
            1,
        )

    def links(self):
        """Return [base rows + added rows, 96] flattened counterpart addresses.

        The directed partner is the strongest fractional response in another
        eligible scan. A missing/filtered partner has index -1. Do not gather
        that address. The 39332 release has one observation profile per
        (origin, ordinal). A future split requires per-candidate lookup.
        """
        n = len(self.base_peer)
        require(
            len(np.unique(np.stack((self.origin, self.ordinal), 1), axis=0)) == len(self.origin),
            "distinct candidate carrier groups require per-slot matching",
        )
        end = np.zeros(n, np.int32)
        np.maximum.at(end, self.origin, self.ordinal)
        sizes = (end + 1) * 96
        offsets = sizes.cumsum(dtype=np.int64) - sizes
        targets = np.full(sizes.sum(), -1, np.int32)
        j = np.arange(n, dtype=np.int32)
        a, b = np.nonzero(self.base_occurrences >= 0)
        targets[offsets[a] + b] = a * 96 + b
        a, b = np.nonzero(self.occurrences >= 0)
        targets[offsets[self.origin[a]] + self.mark[a, b]] = (a + n) * 96 + b
        out = np.full((n + len(self.origin), 96), -1, np.int32)
        for start, ids, key in ((0, j, self.base_peer), (n, self.origin, self.peer)):
            a, b = np.nonzero((key >= 0) & (key < sizes[ids, None]))
            out[start + a, b] = targets[offsets[ids[a]] + key[a, b]]
        return out

    def select(self, *, rows=None, max_pages=None, require_flags=0, keep=None):
        """Filter whole pages, then optionally measured marks before any scoring.

        rows indexes the current page array and may be noncontiguous. keep
        is a [P,96] boolean array. require_flags accepts a bit mask from
        observed_ion_tail. Retained marks move to the left to preserve the
        first scan count, original response order and acquisition intensities.
        """
        n = len(self.origin)
        if rows is None:
            rows = np.arange(n, dtype=np.int32)
        else:
            rows = np.asarray(rows)
            require(
                rows.ndim == 1
                and rows.dtype.kind in "iu"
                and np.all(rows < n)
                and np.all(rows >= 0)
                and len(np.unique(rows)) == len(rows),
                "invalid or repeated page index",
            )
            rows = rows.astype(np.int32, copy=False)
        if max_pages is not None:
            require(max_pages >= 0, "negative page count")
            rows = rows[self.ordinal[rows] <= max_pages]
        valid = self.occurrences[rows] >= 0
        if require_flags:
            require(0 < require_flags < 256, "bad recurrence bit mask")
            valid &= (self.flags[rows] & require_flags) == require_flags
        if keep is not None:
            require(keep.shape == self.flags.shape and keep.dtype == np.bool_, "wrong mark selection")
            valid &= keep[rows]
        live = np.any(valid, axis=1)
        rows = rows[live]
        valid = valid[live]
        mapping = np.where(valid, valid.cumsum(1) - 1, -1).astype(np.int16)
        a, b = np.nonzero(valid)

        def take(array, fill):
            out = np.full((len(rows), *array.shape[1:]), fill, array.dtype)
            out[a, mapping[a, b]] = array[rows[a], b]
            return out

        v = self.bridge
        x = self.two
        k = v.index.shape[1]
        first = _compact(v.hit_off, v.hits, self.isotope, rows, mapping, k)
        second = _compact(x.off, x.hits, x.isotope, rows, mapping, k)
        flags = take(self.flags, 0)
        counts = issue._coverage(v.index[rows], flags, *first[:2], *second[:2])
        counts[:, 0, 0] -= (96 - valid.sum(1)) * (v.index[rows] > 0).sum(1)
        pin = hashlib.sha256((self.sha256 + data.sha(rows) + data.sha(mapping)).encode()).hexdigest()
        return Increment(
            replace(
                v,
                index=v.index[rows],
                values=take(v.values, 0),
                owners=v.owners[rows],
                hit_off=first[0],
                hits=first[1],
                sha256=pin,
                menu=pin,
            ),
            replace(x, off=second[0], hits=second[1], isotope=second[2], sha256=pin, bridge=pin, menu=pin),
            first[2],
            self.origin[rows],
            self.ordinal[rows],
            take(self.channel, 0),
            take(self.occurrences, -1),
            take(self.partner, -1),
            flags,
            take(self.peer, -1),
            take(self.mark, -1),
            self.base_occurrences,
            self.base_partner,
            self.base_flags,
            self.base_peer,
            counts,
        )


def load(role, virtual, inventory):
    root = issue.ROOT / role
    receipt = issue.ROOT / "receipt.json"
    require(
        role in issue.observations.RAW
        and root.resolve() == root.absolute()
        and not receipt.is_symlink()
        and data.digest(receipt) == release.PIN,
        "wrong ion increment pin",
    )
    doc = json.loads(receipt.read_bytes())
    require(doc["binding"] == issue.binding(), "different observation source")
    report = doc["reports"][role]
    require(report["axes"] == issue.axes(virtual, inventory, role), "different inventory or virtual rows")
    spec = issue.layout(**report["size"])
    require(set(spec) == {p.name for p in root.iterdir()}, "incomplete increment")
    cols = {name: physical._open(root / name, *desc, report["files"][name]) for name, desc in spec.items()}
    origin = cols["origin"]
    ordinal = cols["ordinal"]
    index = cols["index"]
    require(
        np.all((index == 0) | (index == virtual.index[origin])) and np.all(ordinal >= 1),
        "changed candidate order",
    )
    pin = release.PIN
    bridge = replace(
        virtual.source,
        index=index,
        values=cols["values"],
        hit_off=cols["k1_off"],
        hits=cols["k1_hits"],
        menu=pin,
        sha256=pin,
        owners=virtual.source.owners[virtual.owner[origin]],
        native=None,
        scores=None,
        groups=None,
    )
    two = replace(
        inventory,
        off=cols["k2_off"],
        hits=cols["k2_hits"],
        isotope=cols["k2_isotope"],
        sha256=pin,
        bridge=pin,
        menu=pin,
    )
    mark = np.where(cols["occurrences"] >= 0, 96 * ordinal[:, None] + np.arange(96, dtype=np.int32), -1)
    return Increment(
        bridge,
        two,
        cols["k1_isotope"],
        origin,
        ordinal,
        cols["channel"],
        cols["occurrences"],
        cols["partner"],
        cols["flags"],
        cols["peer"],
        mark,
        cols["base_occurrences"],
        cols["base_partner"],
        cols["base_flags"],
        cols["base_peer"],
        cols["support"],
    )
