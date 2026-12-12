"""Read coherent paths in the signed virtual placement order.

For a virtual slot p = 128*v + j, use events[off[p]:off[p+1]]. The original
physical owner is q = owner[v]. For any event byte row r, the component index
g = axis[q] + r[0] + 256*r[1]. Its raw scan trajectory occupies the contiguous
range starts[g]:starts[g+1]. Each trajectory mark has a global scan id, its
original occurrence id, and measured m/z and scan fraction. The acquisition
count in the event includes only distinct scans corroborating this route.
The component order, scan and owner identities are for addressing only.

Table ABI
0,1  component within owner, little endian
2:5  original K1 or K2 hit[1:4] with K2 flag in high bit of byte 2
5    low two bits 0 measured, 1 plus, 2 minus. Bits 2:4 isotope, 4:6 high
     bits of local acquisition ordinal, 6:8 high bits of projected count
6,7  low bytes of acquisition ordinal within component and projected count
8,9  direct and conditional loss residual divided by 5 ppm of observed m/z
     and hypot(m/z, precursor), respectively. Decode as (x-128)/127
10   distinct same-formula candidates supporting this window, self included
11   modal carrier branch ordinal and ambiguity flags per observed_bridge_channel

All three windows have symmetric eligibility. Apply one shared likelihood
model and take its paired contrast. Never feed the window index to the
likelihood or multiply a count by the number of supporting route aliases.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from casmi.compile_cache import grant
from scripts.discovery import path_archive
from scripts.discovery import recurrence_routes_issue as source
from scripts.discovery import refit_model_data as metadata
from scripts.discovery.refit_model_data import require

CONTEXT = source.context.CONTEXT
SCAN = source.context.SCAN
MARK = source.context.MARK
SHIFT = source.rr.windows.SHIFT
K = source.K


@dataclass(frozen=True, slots=True, eq=False)
class Inputs:
    role: str
    sha256: str
    origin: dict
    owner: np.ndarray
    off: np.ndarray
    events: np.ndarray
    axis: np.ndarray
    context: np.ndarray
    support: np.ndarray
    starts: np.ndarray
    member_scan: np.ndarray
    occurrence: np.ndarray
    mark: np.ndarray
    scans: np.ndarray
    scan: np.ndarray

    def bind(self, v, two=None):
        """Reject a crossed virtual or physical candidate order."""
        origin = self.origin
        require(
            self.role == v.role
            and v.policy == "products"
            and v.sha256 == origin["bridge"]
            and v.menu == origin["menu"]
            and np.array_equal(self.owner, v.owner)
            and metadata.sha(v.source.owners) == origin["physical"]
            and metadata.sha(v.position) == origin["position"]
            and metadata.sha(v.index) == origin["index"]
            and metadata.sha(v.source.groups) == origin["groups"]
            and (two is None or two.sha256 == origin["paths"]),
            "crossed virtual or physical owner axes",
        )

    def decode(self, slots):
        """Sparse CPU reference for a one-dimensional vector of flattened slots."""
        slots = np.asarray(slots)
        require(
            slots.ndim == 1
            and slots.dtype.kind in "iu"
            and np.all(slots >= 0)
            and np.all(slots < len(self.off) - 1),
            "invalid recurrent slot",
        )
        slots = slots.astype(np.int32, copy=False)
        n = self.off[slots + 1] - self.off[slots]
        ix = np.repeat(self.off[slots] - (np.cumsum(n) - n), n) + np.arange(int(n.sum()))
        p = np.repeat(slots, n)
        q = self.owner[p // K]
        r = self.events[ix].astype(np.int32)
        g = self.axis[q] + r[:, 0] + 256 * r[:, 1]
        mark = self.starts[g] + r[:, 6] + ((r[:, 5] & 48) << 4)
        phase = r[:, 5] & 3
        second = (r[:, 2] & 128) != 0
        r[:, 2] &= 127
        return dict(
            slot=p,
            owner=q,
            component=g,
            member=mark,
            scan=self.member_scan[mark],
            occurrence=self.occurrence[mark],
            phase=phase,
            isotope=(r[:, 5] >> 2) & 3,
            second=second,
            hit=r[:, 2:5],
            projected=r[:, 7] + ((r[:, 5] & 192) << 2),
            errors=(r[:, 8:10].astype(np.float32) - 128) / 127,
            siblings=r[:, 10],
            supported=self.support[g, phase],
            carrier=r[:, 11],
        )


def columns(role, pin):
    """Authenticated column descriptors. Column.read verifies contents."""
    require(role in source.ROLES and len(pin) == 64, "unknown or unsigned recurrence role")
    root = source.ROOT / role
    doc = path_archive._receipt(root, pin, source.binding(role))
    spec = source.layout(**doc["size"])
    fields = path_archive._columns("recurrence", root, spec, doc["files"])
    require(
        doc["files"]["owner"] == doc["origin"]["virtual"]
        and sum(c.size for c in fields) == doc["stats"]["bytes"],
        "misaligned recurrent payload",
    )
    return doc, sorted(fields, key=lambda c: -c.size)


def load(role, pin, *, stage=None, workers=None, staged=None, stats=None):
    """Return read-only host views, optionally staging opaque authenticated bytes."""
    start = perf_counter()
    doc, fields = columns(role, pin)
    threads = min(grant(), 4 if workers is None else workers)
    require(threads > 0 and (stage is None or staged is not None), "invalid recurrent loader")
    arrays, pending = {}, {}
    with ThreadPoolExecutor(max_workers=threads) as pool:
        handles = [(c, pool.submit(c.read, stage)) for c in fields]
        for c, h in handles:
            values, scratch, identity = h.result()
            require(
                c.path.resolve() == c.path.absolute() and path_archive._identity(c.path.lstat()) == identity,
                "changed recurrent column",
            )
            arrays[c.path.name] = values
            if scratch is not None:
                pending[c.key] = scratch
    result = Inputs(role=role, sha256=pin, origin=doc["origin"], **arrays)
    require(
        result.owner[0] == 0
        and result.owner[-1] + 2 == len(result.axis)
        and np.isin(np.diff(result.owner), [0, 1]).all()
        and result.off[0] == result.axis[0] == result.starts[0] == result.scans[0] == 0
        and result.off[-1] == len(result.events)
        and result.starts[-1] == len(result.mark)
        and result.axis[-1] == len(result.context)
        and result.scans[-1] == len(result.scan)
        and np.all(result.axis[1:] >= result.axis[:-1])
        and np.all(result.scans[1:] >= result.scans[:-1])
        and np.all(result.off[1:] >= result.off[:-1])
        and np.all(result.starts[1:] >= result.starts[:-1] + 2),
        "wrong sparse offsets",
    )
    if staged is not None:
        staged.update(pending)
    if stats is not None:
        stats.update(seconds=perf_counter() - start, bytes=doc["stats"]["bytes"], workers=threads)
    return result
