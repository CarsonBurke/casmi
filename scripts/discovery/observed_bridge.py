"""Physical bridge input on arbitrary observed menus using a portable graph package.

build() needs only the query-independent graph package, a menu of physical
catalogue ids (pad -1) and the 96 signed peak tuples. Index and event units
are identical to scripts.discovery.ion_bridge. Every drawing keeps an entire
native K1 inventory, even if no measured ion is assigned to it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit

from casmi import chem
from scripts.discovery import ion_bridge_graph as graph
from scripts.discovery import ion_bridge_match as match
from scripts.discovery import observed_sites, rel_sites
from scripts.discovery.observed_sites import require

# The signed order is part of rel_ions_encode.FIELDS. Serving does not
# access a training corpus to reconstruct the 22 physical formula deltas.
ADDUCTS = (
    "[M+2Na-H]+",
    "[M+C2H4N]+",
    "[M+C2H4O2-H]-",
    "[M+CH2O2-H]-",
    "[M+CH5O]+",
    "[M+Cl]-",
    "[M+H]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Na]+",
    "[M-2H2O+H]+",
    "[M-2H]-",
    "[M-C3H6NO2]-",
    "[M-CH3]-",
    "[M-H2N]+",
    "[M-H2O+H]+",
    "[M-H2O-H]-",
    "[M-H2O]+",
    "[M-H5O3]+",
    "[M-H]-",
    "[M]+",
    "[M]-",
)


@lru_cache(maxsize=1)
def carriers():
    require(
        hashlib.sha256("\n".join(ADDUCTS).encode()).hexdigest() == match.panel_spectra.ADDUCTS_SHA,
        "wrong portable carrier order",
    )
    out = np.zeros((len(ADDUCTS), 17), np.int16)
    for i, name in enumerate(ADDUCTS):
        parsed = chem.parse_adduct(name)
        require(
            parsed is not None and parsed.n_mol == 1 and abs(parsed.charge) == 1,
            "unsupported physical carrier",
        )
        out[i, :16] = chem.formula_vector(dict(parsed.delta))
        out[i, 16] = parsed.charge
    out.setflags(write=False)
    return out


@dataclass(frozen=True, slots=True, eq=False)
class Inputs:
    sid: np.ndarray
    sites: np.ndarray
    values: np.ndarray
    whole: np.ndarray
    cut_off: np.ndarray
    cuts: np.ndarray
    mask: np.ndarray
    index: np.ndarray
    hit_off: np.ndarray
    hits: np.ndarray
    role: str = "observed"
    menu: str = ""
    sha256: str = ""
    policy: str = ""
    owners: np.ndarray | None = None
    groups: np.ndarray | None = None
    scores: np.ndarray | None = None
    native: np.ndarray | None = None


def axes(sid):
    """Map [policy,owner,slot] to physical and owner-local incidence tables."""
    sid = np.asarray(sid)
    require(
        sid.ndim == 3
        and sid.dtype.kind == "i"
        and sid.size > 0
        and sid.min() >= -1
        and sid.max() < observed_sites.PHYSICAL,
        "invalid observed menu addresses",
    )
    physical = np.unique(sid)
    if physical[0] != -1:
        physical = np.r_[-1, physical]
    physical = physical.astype(np.int32, copy=False)
    index = np.searchsorted(physical, sid).astype(np.int32)
    p, n, k = index.shape
    horizontal = index.transpose(1, 0, 2).reshape(n, p * k)
    # A single entry for each (owner,physical) pair. Every row includes
    # leading zero padding, even if no policy on that owner was padded.
    key = horizontal.astype(np.int64) + np.arange(n, dtype=np.int64)[:, None] * len(physical)
    which, back = np.unique(key, return_inverse=True)
    owner, slot = np.divmod(which, len(physical))
    live = slot > 0
    width = np.bincount(owner[live], minlength=n)
    col = np.arange(live.sum()) - np.repeat(np.cumsum(width) - width, width) + 1
    merged = np.zeros((n, int(width.max()) + 1), np.int32)
    merged[owner[live], col] = slot[live]
    column = np.zeros(len(which), np.int32)
    column[live] = col
    reverse = column[back.ravel()].reshape(n, p, k).transpose(1, 0, 2)
    gather = reverse + np.arange(n, dtype=np.int64)[None, :, None] * merged.shape[1]
    require(np.array_equal(merged.ravel()[gather], index), "owner/candidate incidence mismatch")
    return physical, index, merged, gather


def drawings(root, physical, pin, *, cached=None):
    """Read every distinct graph once. Optional cache holds authenticated K1 prefixes."""
    whole = np.zeros((len(physical), 24), np.uint8)
    off = np.zeros(len(physical) + 1, np.int32)
    sites = np.zeros((len(physical), rel_sites.SITES, rel_sites.WIDTH), np.uint8)
    chunks = [np.empty((0, 24), np.uint8)]
    words = [np.empty((0, 2), np.uint64)]
    if cached is None:
        rows = np.full(len(physical) - 1, -1, np.int32)
        frag = None
    else:
        rows, frag = cached
        require(len(rows) == len(physical) - 1, "different cached prefix support")
    for span, cols in observed_sites.ordered(root, physical[1:], pin):
        a, b = span.start + 1, span.stop + 1
        seq = np.arange(b - a, dtype=np.int32)
        sites[a:b] = rel_sites.encode(cols, seq)
        part, _ = graph._part(seq, rows[span], cols, frag, False)
        whole[a:b] = part.whole
        require(int(off[a]) + len(part.cuts) < 2**31, "observed cut offset overflow")
        off[a + 1 : b + 1] = off[a] + part.cut_off[1:]
        # The native pack allocates a one-bridge-per-atom upper bound. Keep
        # just realized rows while other selected tiles are being decoded.
        chunks.append(part.cuts.copy())
        words.append(part.mask.copy())
    require(np.all(whole[1:, 5] > 0), "uncovered raw physical address")
    inventory = graph.Inventory(whole, off, np.concatenate(chunks), np.concatenate(words))
    return sites, inventory


@njit(cache=True, nogil=True)
def _reindex(take, off, hits):
    result = np.zeros(len(take) + 1, np.int32)
    n = 0
    for i, pos in enumerate(take):
        n += off[pos + 1] - off[pos]
        if n >= 2**31:
            raise ValueError("observed hit offset overflow")
        result[i + 1] = n
    data = np.empty((n, 8), np.uint8)
    for i, pos in enumerate(take):
        first = off[pos]
        for j in range(off[pos + 1] - first):
            for k in range(8):
                data[result[i] + j, k] = hits[first + j, k]
    return result, data


def incidence(merged, values, inventory):
    match.validate(merged, values, inventory)
    return match._match(
        merged, values, inventory.cut_off, inventory.cuts, inventory.whole, carriers(), merged.size * 6
    )


def build(root, sid, pin, values):
    """[N,K] int menu + [N,96,16] float observations → packed model inputs."""
    sid = np.asarray(sid)
    physical, index, merged, gather = axes(sid[None])
    sites, inv = drawings(root, physical, pin)
    off, events = incidence(merged, values, inv)
    hit_off, hits = _reindex(gather[0].ravel(), off, events)
    return Inputs(
        physical,
        sites,
        values,
        inv.whole,
        inv.cut_off,
        inv.cuts,
        inv.mask,
        index[0],
        hit_off,
        hits,
        menu=hashlib.sha256(np.ascontiguousarray(sid, dtype=np.int32)).hexdigest(),
    )
