"""Sparse measured-ion incidence indexed by exact neutral-side masses.

For raw side F and complement G, signed atomic adduct A and product carrier
C, a hydrogen transfer h corresponds to product F+C+h*H-z*electron and
loss G+A-C-h*H. Their residuals sum to the measured parent residual up to
the rounding of the signed ion tuples. Both witnesses describe one event.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numba import njit

from casmi import chem
from scripts.discovery import panel_spectra
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rel_ions_encode import ADDUCTS, FEATURES, PEAKS

H = chem.MONOISOTOPIC["H"]
MASSES = chem.ELEMENT_MASSES
ELECTRON = chem.ELECTRON
UNIT = 1e-5
MIN_DA = 0.020
RELATIVE = 50e-6
# Hashing only narrows the search. Final inclusion uses double precision.
BINS = 8192
SCALE = 8
TRANSFER = 3
BLOCK = 256


@lru_cache(maxsize=1)
def carriers():
    """Signed elemental delta and charge on the authenticated observation axis."""
    path = panel_spectra.CORPUS / "adducts.txt"
    require(digest(path) == panel_spectra.ADDUCTS_SHA, "changed carrier axis")
    labels = path.read_text().splitlines()
    require(len(labels) == ADDUCTS, "incomplete carrier axis")
    table = np.zeros((len(labels), 17), np.int16)
    for i, name in enumerate(labels):
        a = chem.parse_adduct(name)
        require(a is not None and abs(a.charge) == 1 and a.n_mol == 1, "unsupported adduct")
        table[i, :16] = chem.formula_vector(dict(a.delta))
        table[i, 16] = a.charge
    table.setflags(write=False)
    return table


@njit(cache=True, inline="always")
def _mass(row, first):
    ans = 0.0
    for k in range(16):
        ans += row[first + k] * MASSES[k]
    return ans


@njit(cache=True, inline="always")
def _bucket(x):
    return int(np.floor(x * SCALE))


@njit(cache=True)
def _index(peaks, table, heads, links, metadata, keys):
    """Index both measurements once per owner, independently of any formula."""
    heads.fill(-1)
    count = aliases = 0
    for p, peak in enumerate(peaks):
        if peak[0] == 0:
            continue
        code = int(peak[6])
        if not (0 <= code < len(table) and code == peak[6] and peak[7] == table[code, 16]):
            raise ValueError("crossed ion charge or adduct")
        parent = table[code]
        z = parent[16]
        pdelta = _mass(parent, 0)
        tol = max(MIN_DA, RELATIVE * peak[2])
        for carrier in range(2):
            if carrier and pdelta == z * H:
                continue
            # Pure-H differences between declared and proton carriers can
            # denote the same product. Suppress the alias only where the
            # proton channel's H shift also fits this particular cut.
            h_only = carrier and pdelta == parent[1] * H
            atom_delta = pdelta if carrier else z * H
            for h in range(-TRANSFER, TRANSFER + 1):
                product = np.float64(peak[0]) - atom_delta + z * ELECTRON - h * H
                loss = np.float64(peak[1]) - pdelta + atom_delta + h * H
                keys[count, 0] = product
                keys[count, 1] = loss
                keys[count, 2] = tol
                metadata[count, 0] = p
                metadata[count, 1] = code
                metadata[count, 2] = carrier
                metadata[count, 3] = h
                metadata[count, 4] = abs(h + parent[1] - z) if h_only else 127
                for branch in range(2):
                    center = keys[count, branch]
                    for cell in range(_bucket(center - tol), _bucket(center + tol) + 1):
                        if aliases >= len(links):
                            raise ValueError("unsupported m/z range")
                        bucket = cell & (BINS - 1)
                        links[aliases, 0] = heads[branch, bucket]
                        links[aliases, 1] = count
                        heads[branch, bucket] = aliases
                        aliases += 1
                count += 1


@njit(cache=True, inline="always")
def _feasible(whole, side, adduct, direction, carrier, h):
    # Test the product and lost atom counts only on the rare mass hit.
    for k in range(16):
        total = np.int32(whole[8 + k])
        part = np.int32(side[8 + k])
        inside = total - part if direction else part
        transfer = adduct[k] if carrier else 0
        if k == 1:
            transfer += h if carrier else h + adduct[16]
        if inside + transfer < 0 or total - inside + adduct[k] - transfer < 0:
            return False
    return True


@njit(cache=True, inline="always")
def _code(delta):
    return min(32767, max(-32768, int(np.rint(delta / UNIT))))


@njit(cache=True)
def _grow(old):
    new = np.empty((max(16, 2 * len(old)), 8), np.uint8)
    new[: len(old)] = old
    return new


@njit(cache=True, nogil=True)
def _match(index, values, cut_off, cuts, whole, table, initial):
    heads = np.empty((2, BINS), np.int32)
    max_keys = PEAKS * 2 * (2 * TRANSFER + 1)
    links = np.empty((max_keys * 2 * 6, 2), np.int32)
    metadata = np.empty((max_keys, 5), np.int16)
    keys = np.empty((max_keys, 3), np.float64)
    off = np.zeros(index.size + 1, np.int32)
    hits = np.empty((initial, 8), np.uint8)
    pos = n = 0
    for i in range(len(index)):
        _index(values[i], table, heads, links, metadata, keys)
        for slot in index[i]:
            pos += 1
            full = whole[slot]
            total = _mass(full, 8)
            start = cut_off[slot]
            for cut in range(start, cut_off[slot + 1]):
                row = cuts[cut]
                order = row[4]
                if not 1 <= order <= TRANSFER:
                    raise ValueError("nonphysical bridge bond order")
                a = _mass(row, 8)
                b = total - a
                for direction in range(2):
                    inside = b if direction else a
                    outside = a if direction else b
                    for branch in range(2):
                        cell = _bucket(outside if branch else inside) & (BINS - 1)
                        link = heads[branch, cell]
                        while link >= 0:
                            rec = links[link, 1]
                            link = links[link, 0]
                            p, code, carrier, h, alias = metadata[rec]
                            if abs(h) > order or alias <= order:
                                continue
                            direct = keys[rec, 0] - inside
                            loss = keys[rec, 1] - outside
                            tol = keys[rec, 2]
                            if branch:
                                if abs(loss) > tol or abs(direct) <= tol:
                                    continue
                            elif abs(direct) > tol:
                                continue
                            if not _feasible(full, row, table[code], direction, carrier, h):
                                continue
                            if n == len(hits):
                                hits = _grow(hits)
                            out = hits[n]
                            m, loss_code = _code(direct), _code(loss)
                            out[0], out[1], out[2] = p, cut - start, direction
                            out[3] = h + 4 + 8 * carrier
                            out[4], out[5] = m & 255, (m >> 8) & 255
                            out[6], out[7] = loss_code & 255, (loss_code >> 8) & 255
                            n += 1
            off[pos] = n
    return off, hits[:n]


def validate(index, values, inventory):
    require(
        index.ndim == 2
        and index.dtype == np.int32
        and index.size > 0
        and index.min() >= 0
        and index.max() < len(inventory.whole)
        and values.shape == (len(index), PEAKS, FEATURES)
        and values.dtype == np.float32
        and inventory.whole.ndim == 2
        and inventory.whole.shape[1] == 24
        and inventory.cuts.ndim == 2
        and inventory.cuts.shape[1] == 24
        and inventory.cuts.dtype == inventory.whole.dtype == np.uint8
        and inventory.cut_off.dtype == np.int32
        and inventory.cut_off.shape == (len(inventory.whole) + 1,)
        and inventory.cut_off[0] == 0
        and inventory.cut_off[-1] == len(inventory.cuts)
        and np.all(inventory.cut_off[1:] >= inventory.cut_off[:-1])
        and np.max(np.diff(inventory.cut_off)) < 128,
        "invalid menu or graph axis",
    )
    require(
        np.isfinite(values).all()
        and (values[:, :, 0] >= 0).all()
        and np.all((values[:, :, 0] == 0) | ((values[:, :, 2] > 0) & (values[:, :, 2] <= 5000))),
        "invalid measured tuple",
    )


def block(index, values, inventory):
    return _match(
        index, values, inventory.cut_off, inventory.cuts, inventory.whole, carriers(), index.size * 6
    )
