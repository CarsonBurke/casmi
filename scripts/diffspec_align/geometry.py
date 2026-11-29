"""Project a partial, directional graph diff into native measured donor fragments."""

from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.analog_ctx.pack import atom_map, pack_graphs
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES
from casmi.structure.graph import CHARGE, HS, OK, clipped, graph_cache

H_MASS = float(ELEMENT_MASSES[ELEMENT_INDEX["H"]])
GEOMETRY = ("touch_excess", "stable_excess", "local_delta_Da", "mapped_fragment_fraction", "support")


class GraphStore:
    """Read exact drawn rows and batch only the distinct structures used by a chunk."""

    def __init__(self, cache=None):
        self.cache = graph_cache() if cache is None else cache
        self.columns = {k: np.asarray(a) for k, a in self.cache.columns().items()}
        self.binding = {"root": str(self.cache.root), "generation": self.cache.generation()}

    def rows(self, drawings) -> np.ndarray:
        """Cache rows in caller order, with -1 for entries without a usable drawing."""
        if not isinstance(drawings, pl.Series):
            drawings = pl.Series("smiles", drawings, dtype=pl.String)
        requests = drawings.rename("smiles").to_frame()
        names = requests["smiles"].drop_nulls()
        # Atom isotopes and these bond orders are absent from the drawn arrays.
        names = names.filter(~names.str.contains(r"\[\d|<-|->|\$"))
        # The shared append-only lookup may see rows committed after these mmaps.
        offsets = self.cache.found(names).filter(pl.col("row") < len(self.columns["status"]))
        offsets = offsets.filter(pl.Series(self.columns["status"][offsets["row"].to_numpy()] == OK))
        return (requests.join(offsets, on="smiles", how="left", validate="m:1", maintain_order="left")
                ["row"].fill_null(-1).cast(pl.Int64).to_numpy())

    def atom_count(self, row: int) -> int:
        if not 0 <= row < len(self.columns["status"]):
            return 0
        a, b = self.columns["atom_off"][row:row + 2]
        return int(b - a)

    def donor_order(self, row: int, packed, packed_row: int) -> bool:
        """Bind both words of a native fragment to the exact cached donor atom order."""
        if not self.atom_count(row):
            return False
        a0, a1 = self.columns["atom_off"][row:row + 2]
        b0, b1 = self.columns["bond_off"][row:row + 2]
        edges, kinds = packed.bond_arrays(packed_row)
        return (np.array_equal(packed.atoms(packed_row), clipped(self.columns["atom"][a0:a1]))
                and np.array_equal(edges, self.columns["bond"][b0:b1])
                and np.array_equal(kinds, self.columns["bond_feat"][b0:b1]))

    def donor_orders(self, rows: np.ndarray, packed, packed_rows: np.ndarray) -> np.ndarray:
        if rows.shape != packed_rows.shape or rows.ndim != 1:
            raise ValueError("donor order checks require paired row ordinals")
        cols = self.columns
        return _donor_orders(rows, packed_rows, cols["atom"], cols["atom_off"], cols["bond"], cols["bond_feat"],
                             cols["bond_off"], packed.atom_feat, packed.atom_off, packed.bonds,
                             packed.bond_feat, packed.bond_off)

    def encode(self, candidate_rows: np.ndarray, donor_rows: np.ndarray, low: np.ndarray,
               high: np.ndarray, context: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (N,P,5) geometry and (N,2) [mapped atom count, donor atom count].

        Each pair has one candidate and one donor row. Its context indexes (D,P,A)
        native donor fragment words, with unique nonzero masks and zero padding. A context
        can be reused across all candidates for a physical donor acquisition.
        """
        if (candidate_rows.ndim != 1 or candidate_rows.shape != donor_rows.shape
                or context.shape != candidate_rows.shape or low.shape != high.shape or low.ndim != 3
                or low.dtype != np.uint64 or high.dtype != np.uint64):
            raise ValueError("geometry expects aligned pair rows and two uint64 (context, peak, option) tapes")
        if (np.any(context < 0) or np.any(context >= len(low))
                or np.any(candidate_rows >= len(self.columns["status"]))
                or np.any(donor_rows >= len(self.columns["status"]))):
            raise ValueError("geometry rows are outside their native stores")
        pair_rows = np.stack((candidate_rows, donor_rows), axis=-1)
        distinct, inverse = np.unique(pair_rows, return_inverse=True)
        present = distinct >= 0
        values = distinct[present]
        local_rows = inverse.reshape(pair_rows.shape)
        if not len(values):
            return np.zeros((len(context), low.shape[1], len(GEOMETRY)), np.float32), np.zeros((len(context), 2), np.int32)

        # Missing structures get a negative local ID, so their pair abstains.
        offsets = self.columns["atom_off"]
        width = int((offsets[values + 1] - offsets[values]).max())
        graphs = pack_graphs(values, self.columns["atom"], offsets, self.columns["bond"],
                            self.columns["bond_feat"], self.columns["bond_off"], width)
        local_map = np.full(len(distinct), -1, dtype=np.int32)
        local_map[present] = np.arange(len(values), dtype=np.int32)
        pairs = local_map[local_rows]
        return _encode(pairs, context, low, high, *graphs)


@njit(cache=True, nogil=True, parallel=True)
def _donor_orders(rows, packed_rows, atom, atom_off, bonds, bond_feat, bond_off,
                  packed_atom, packed_atom_off, packed_bonds, packed_bond_feat, packed_bond_off):
    result = np.zeros(len(rows), np.bool_)
    for i in prange(len(rows)):
        row, source = rows[i], packed_rows[i]
        if not 0 <= row < len(atom_off) - 1 or not 0 <= source < len(packed_atom_off) - 1:
            continue
        a, z = atom_off[row], atom_off[row + 1]
        b, w = bond_off[row], bond_off[row + 1]
        pa, pb = packed_atom_off[source], packed_bond_off[source]
        if (a == z or z - a != packed_atom_off[source + 1] - pa
                or w - b != packed_bond_off[source + 1] - pb):
            continue
        match = True
        for j in range(z - a):
            for col in range(atom.shape[1]):
                value = int(atom[a + j, col])
                if col == HS:
                    value = min(value, 4)
                elif col == CHARGE:
                    value = min(2, max(-2, value)) + 2
                if value != packed_atom[pa + j, col]:
                    match = False
                    break
            if not match:
                break
        if not match:
            continue
        for j in range(w - b):
            for col in range(bonds.shape[1]):
                if bonds[b + j, col] != packed_bonds[pb + j, col]:
                    match = False
                    break
            for col in range(bond_feat.shape[1]):
                if bond_feat[b + j, col] != packed_bond_feat[pb + j, col]:
                    match = False
                    break
            if not match:
                break
        result[i] = match
    return result


@njit(cache=True, nogil=True)
def _local_map(candidate, donor, atoms, n_atoms, adjacent, bonds, hashes):
    nc, nr = int(n_atoms[candidate]), int(n_atoms[donor])
    mapping = np.full(nc, -1, dtype=np.int8)
    changed = np.zeros(nc, dtype=np.bool_)
    atom_map(candidate, donor, atoms, n_atoms, adjacent, bonds, hashes, mapping, changed)
    mapped = np.count_nonzero(mapping >= 0)
    if mapped >= 2:
        return mapping, changed, mapped, 1.

    # Exact local environment anchors can survive when the previous,
    # deliberately strict radius-2 unique-core requirement has none.
    pair = np.array((candidate, donor))
    relaxed = hashes[pair].copy()
    relaxed[:, :, 3] = relaxed[:, :, 2]
    relaxed[:, :, 2] = relaxed[:, :, 1]
    spare = np.full(nc, -1, dtype=np.int8)
    declined = np.zeros(nc, dtype=np.bool_)
    pair_atoms, pair_counts = atoms[pair], n_atoms[pair]
    pair_links, pair_bonds = adjacent[pair], bonds[pair]
    atom_map(0, 1, pair_atoms, pair_counts, pair_links, pair_bonds, relaxed, spare, declined)
    n_spare = np.count_nonzero(spare >= 0)
    if n_spare >= 2 and n_spare > mapped:
        return spare, declined, n_spare, .75

    # A repeated local environment gives equivalent possible anchors. Pin
    # one pair for the search and average equal donor environments below.
    # Only radius-1 agreement is allowed to seed this weaker search.
    for a in range(nc):
        for b in range(nr):
            if hashes[candidate, a, 1] != hashes[donor, b, 1]:
                continue
            relaxed[0, a, 3] = np.uint64(0)
            relaxed[1, b, 3] = np.uint64(0)
            spare[:] = -1
            declined[:] = False
            atom_map(0, 1, pair_atoms, pair_counts, pair_links, pair_bonds, relaxed, spare, declined)
            n_spare = np.count_nonzero(spare >= 0)
            if n_spare > mapped:
                return spare, declined, n_spare, .5
            return mapping, changed, mapped, .5
    return mapping, changed, mapped, .5


@njit(cache=True, nogil=True)
def _mass(atom):
    return ELEMENT_MASSES[atom[0]] + H_MASS * atom[HS]


@njit(cache=True, nogil=True)
def _component_delta(atoms, adjacency, mapping, touches, delta, added):
    """Keep actual donor removed atoms and project additions to mapped boundaries."""
    n = len(atoms)
    visited = mapping >= 0
    stack = np.empty(n, np.int32)
    group = np.empty(n, np.int32)
    borders = np.zeros(len(touches), np.bool_)
    for root in range(n):
        if visited[root]:
            continue
        top = 1
        n_group = 0
        mass = 0.
        stack[0] = root
        visited[root] = True
        borders[:] = False
        while top:
            top -= 1
            a = stack[top]
            group[n_group] = a
            n_group += 1
            mass += _mass(atoms[a])
            for b in adjacency[a]:
                if b == -1:
                    break
                if mapping[b] >= 0:
                    borders[mapping[b] if added else b] = True
                elif not visited[b]:
                    visited[b] = True
                    stack[top] = b
                    top += 1
        n_borders = np.count_nonzero(borders)
        if not n_borders:
            continue
        for p in range(len(borders)):
            if borders[p]:
                touches[p] = 1.
                if added:
                    delta[p] += mass / n_borders
        if not added:
            for j in range(n_group):
                a = group[j]
                touches[a] = 1.
                delta[a] -= _mass(atoms[a])


@njit(cache=True, nogil=True)
def _keeps_bonds(local, remote, a, b, mapping, adjacent, bonds):
    for edge, x in enumerate(adjacent[local, a]):
        if x == -1:
            break
        mapped = mapping[x]
        if mapped < 0:
            continue
        kind = bonds[local, a, edge, 0]
        found = False
        for other_edge, y in enumerate(adjacent[remote, b]):
            if y == -1:
                break
            if mapped == y and kind == bonds[remote, b, other_edge, 0]:
                found = True
                break
        if not found:
            return False
    return True


@njit(cache=True, nogil=True)
def _changes(candidate, donor, atoms, adjacent, bonds, hashes, mapping, changed, nr):
    inverse = np.full(nr, -1, dtype=np.int32)
    touch = np.zeros(nr, dtype=np.float64)
    delta = np.zeros(nr, dtype=np.float64)
    for a, b in enumerate(mapping):
        if b >= 0:
            inverse[b] = a

    for a, b in enumerate(mapping):
        if b < 0:
            continue
        c, d = atoms[candidate, a], atoms[donor, b]
        delta[b] = _mass(c) - _mass(d)
        if (c[HS] != d[HS] or c[CHARGE] != d[CHARGE] or c[4] != d[4]
                or not _keeps_bonds(candidate, donor, a, b, mapping, adjacent, bonds)
                or not _keeps_bonds(donor, candidate, b, a, inverse, adjacent, bonds)):
            touch[b] = 1.
        elif changed[a]:
            touch[b] = .25

    _component_delta(atoms[candidate, :len(mapping)], adjacent[candidate], mapping, touch, delta, True)
    _component_delta(atoms[donor, :nr], adjacent[donor], inverse, touch, delta, False)

    matched = (inverse >= 0).astype(np.float64)
    stable = matched * (1. - touch)
    # Equivalent local environments do not support a choice of one native
    # position. This shares uncertainty across the native positions and
    # conserves the expected per-reference total mass change.
    group_done = np.zeros(nr, np.bool_)
    for pos in range(nr):
        if group_done[pos]:
            continue
        h = hashes[donor, pos, 2]
        members = 0
        touched = unchanged = dm = m = 0.
        for atom in range(pos, nr):
            if hashes[donor, atom, 2] == h:
                members += 1
                touched += touch[atom]
                unchanged += stable[atom]
                dm += delta[atom]
                m += matched[atom]
        for atom in range(pos, nr):
            if hashes[donor, atom, 2] == h:
                touch[atom] = touched / members
                stable[atom] = unchanged / members
                delta[atom] = dm / members
                matched[atom] = m / members
                group_done[atom] = True
    return touch, stable, delta, matched


@njit(cache=True, nogil=True)
def _random_fragment(values):
    """Exact expected products under a uniform donor subset of each size."""
    result = np.zeros(len(values) + 1)
    result[0] = 1.
    for index, value in enumerate(values):
        n = index + 1
        for k in range(n, 0, -1):
            result[k] = ((n - k) * result[k] + k * value * result[k - 1]) / n
    return result


@njit(cache=True, inline="always")
def _bit(mask, bit):
    return (mask >> np.uint64(bit)) & np.uint64(1)


@njit(cache=True, nogil=True)
def _project(low, high, touch, stable, delta, mapped, confidence, out):
    nr = len(touch)
    no_touch = 1. - touch
    rand_touch = _random_fragment(no_touch)
    rand_stable = _random_fragment(stable)
    for p in range(len(out)):
        attempts = used = 0
        touch_sum = stable_sum = mass_sum = mapped_sum = 0.
        for a in range(low.shape[1]):
            left, right = low[p, a], high[p, a]
            if not (left or right):
                continue
            attempts += 1
            if (nr < 64 and (right or left >> np.uint64(nr))) or (
                    64 <= nr < 128 and right >> np.uint64(nr - 64)):
                continue
            count = 0
            fragment_mapped = mass = 0.
            remains = unedited = 1.
            for pos in range(nr):
                inside = _bit(left, pos) if pos < 64 else _bit(right, pos - 64)
                if not inside:
                    continue
                count += 1
                fragment_mapped += mapped[pos]
                mass += delta[pos]
                remains *= no_touch[pos]
                unedited *= stable[pos]
            if not fragment_mapped > 0. or count == nr:
                continue
            used += 1
            touch_sum += rand_touch[count] - remains
            stable_sum += unedited - rand_stable[count]
            mass_sum += mass
            mapped_sum += fragment_mapped / count
        if used:
            out[p, 0] = touch_sum / used
            out[p, 1] = stable_sum / used
            out[p, 2] = mass_sum / used
            out[p, 3] = mapped_sum / used
            out[p, 4] = confidence * used / attempts


@njit(cache=True, nogil=True, parallel=True)
def _encode(pairs, context, low, high, atoms, n_atoms, adjacent, bonds, hashes):
    out = np.zeros((len(pairs), low.shape[1], len(GEOMETRY)), dtype=np.float32)
    counts = np.zeros((len(pairs), 2), dtype=np.int32)
    for row in prange(len(pairs)):
        candidate, donor = pairs[row]
        if candidate < 0 or donor < 0:
            continue
        nr = int(n_atoms[donor])
        if not nr or not n_atoms[candidate]:
            continue
        counts[row, 1] = nr
        if candidate == donor:
            counts[row, 0] = nr
            continue
        mapping, changed, nm, confidence = _local_map(candidate, donor, atoms, n_atoms, adjacent, bonds, hashes)
        counts[row, 0] = nm
        if not nm:
            continue
        touch, stable, delta, matched = _changes(candidate, donor, atoms, adjacent, bonds, hashes, mapping, changed, nr)
        if not np.any(touch) and not np.any(delta):
            continue
        c = context[row]
        _project(low[c], high[c], touch, stable, delta, matched, confidence, out[row])
    return out, counts
