"""Signed chemistry slots and measured seed evidence for the supervised bridge."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
from numba import njit

from casmi import receipt
from casmi.chem import ELECTRON, ELEMENT_MASSES, MONOISOTOPIC, PROTON, parse_adduct
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.specworld.data import check_unsealed
from scripts.specworld.discrete_data import DEFAULT_KEKULE, DiscreteData
from scripts.specworld.train_generator import ATOMIC_NUMBERS

SEED = 28733
DOSE_FREQUENCY = (.18, .13, .13, .12, .12, .08, .08, .08, .08)
REAL_PROBABILITY = .85
ENGINE_FIRST_PROBABILITY = .75
IDENTITY, MASKED, SWITCHED, ANALOG, ENGINE = range(5)
ATOMIC_MASS = np.zeros(int(max(ATOMIC_NUMBERS)) + 1, dtype=np.float64)
ATOMIC_MASS[ATOMIC_NUMBERS] = ELEMENT_MASSES
HYDROGEN_MASS = MONOISOTOPIC["H"]


@dataclass
class CorruptedSeed:
    elements: np.ndarray
    bonds: np.ndarray
    charges: np.ndarray
    hydrogens: np.ndarray
    observed_pairs: np.ndarray
    observed_atoms: np.ndarray
    distance: np.ndarray
    case: np.ndarray


@njit(cache=True, nogil=True)
def _component(bonds, active, first, cut_left=-1, cut_right=-1):
    n = len(active)
    reached = np.zeros(n, np.bool_)
    stack = np.empty(n, np.int32)
    stack[0], end = first, 1
    reached[first] = True
    while end:
        end -= 1
        left = stack[end]
        for right in range(n):
            cut = (left == cut_left and right == cut_right) or (right == cut_left and left == cut_right)
            if bonds[left, right] and active[right] and not reached[right] and not cut:
                reached[right] = True
                stack[end] = right
                end += 1
    return reached


@njit(cache=True, nogil=True)
def _switched(row, target, left, right, budget):
    """Two-edge switch preserves individual atom valence and H count."""
    tried = 0
    n = len(left)
    touched = np.zeros(row.shape, np.bool_)
    active = np.ones(len(row), np.bool_)
    while budget >= 4 and n >= 2 and tried < 24:
        tried += 1
        u, v = np.random.randint(n), np.random.randint(n)
        a, b, c, d = left[u], right[u], left[v], right[v]
        if np.random.randint(2):
            c, d = d, c
        order = row[a, b]
        if (a in (c, d) or b in (c, d) or not order or row[c, d] != order
                or row[a, c] or row[b, d] or target[a, c] or target[b, d]
                or touched[a, b] or touched[c, d] or touched[a, c] or touched[b, d]):
            continue
        row[a, b] = row[b, a] = row[c, d] = row[d, c] = 0
        row[a, c] = row[c, a] = row[b, d] = row[d, b] = order
        if not _component(row, active, 0).all():
            row[a, c] = row[c, a] = row[b, d] = row[d, b] = 0
            row[a, b] = row[b, a] = row[c, d] = row[d, c] = order
            continue
        touched[a, b] = touched[b, a] = touched[c, d] = touched[d, c] = True
        touched[a, c] = touched[c, a] = touched[b, d] = touched[d, b] = True
        budget -= 4
    return budget, touched


@njit(cache=True, nogil=True)
def _corrupt(bonds, observed, active, doses, permit_switch, seed, priority):
    np.random.seed(seed)
    b = len(active)
    result = bonds.copy()
    actual = np.zeros(b, np.int64)
    family = np.zeros(b, np.int64)
    for row in range(b):
        n = active[row].sum()
        draft = result[row, :n, :n]
        labels = bonds[row, :n, :n]
        left, right = np.nonzero(np.triu(labels, 1))
        order = np.argsort(np.asarray([priority[row, left[i], right[i]] for i in range(len(left))]))
        remaining = doses[row]
        touched = np.zeros(draft.shape, np.bool_)
        if permit_switch[row] and remaining >= 4:
            remaining, touched = _switched(draft, labels, left, right, remaining)
        changed = doses[row] - remaining
        removed = 0
        for i in order:
            if removed == remaining:
                break
            a, d = left[i], right[i]
            if touched[a, d]:
                continue
            draft[a, d] = draft[d, a] = 0
            observed[row, a, d] = observed[row, d, a] = False
            removed += 1
        family[row] = 2 if changed else int(removed > 0)
        actual[row] = changed + removed
    return result, actual, family


def corrupt_seed(elements, bonds, charges, hydrogens, doses, *, seed, switch=True):
    """Mask observed positives or apply connected valence-preserving graph switches."""
    rng = np.random.default_rng(seed)
    active = elements > 0
    observed = active[:, :, None] & active[:, None, :]
    observed &= ~np.eye(active.shape[1], dtype=bool)
    allowance = rng.random(len(elements)) < .5 if switch else np.zeros(len(elements), dtype=bool)
    priority = rng.random(bonds.shape, dtype=np.float32)
    seed_bonds, actual, case = _corrupt(bonds, observed, active, np.asarray(doses, np.int64), allowance,
                                        int(rng.integers(2**31)), priority)
    return CorruptedSeed(elements.copy(), seed_bonds, charges.copy(), hydrogens.copy(), observed,
                         active, actual, case)


@njit(cache=True, nogil=True)
def _seed_fragments(elements, hydrogens, bonds):
    """Uncharged neutral atom inventories of components and single bridge cuts."""
    n = len(elements)
    active = elements > 0
    memberships = np.zeros((2 * n, n), np.bool_)
    group = np.full(n, -1, np.int32)
    count = 0
    for node in range(n):
        if active[node] and group[node] < 0:
            reached = _component(bonds, active, node)
            memberships[count] = reached
            for a in range(n):
                if reached[a]:
                    group[a] = count
            count += 1
    for left in range(n):
        for right in range(left + 1, n):
            if not bonds[left, right] or not active[left] or not active[right]:
                continue
            reached = _component(bonds, active, left, left, right)
            if reached[right]:
                continue
            memberships[count] = reached
            memberships[count + 1] = memberships[group[left]] & ~reached
            count += 2
    masses = np.zeros(count, np.float64)
    for fragment in range(count):
        for atom in range(n):
            if memberships[fragment, atom]:
                masses[fragment] += ATOMIC_MASS[elements[atom]] + HYDROGEN_MASS * hydrogens[atom]
    return masses, memberships[:count]


@njit(cache=True, nogil=True)
def seed_mismatch(elements, hydrogens, bonds, mz, peak_weight, peak_scan, peak_valid, scan_adduct, adduct):
    """Read unexplained peaks and unmatched one-cut fragments from a seed graph."""
    b, peaks = mz.shape
    peak_residual = np.zeros((b, peaks, 2), np.float32)
    atom_residual = np.zeros(elements.shape, np.float32)
    missing_mass = np.zeros(b, np.float32)
    residual_valid = np.zeros(b, np.bool_)
    for row in range(b):
        masses, memberships = _seed_fragments(elements[row], hydrogens[row], bonds[row])
        if not len(masses):
            continue
        seen = np.zeros(len(masses), np.bool_)
        for p in range(peaks):
            if not peak_valid[row, p]:
                continue
            index = scan_adduct[row, peak_scan[row, p]]
            if index < 0 or index >= len(adduct):
                continue
            scale, carrier, proton = adduct[index]
            if scale <= 0:
                continue
            residual_valid[row] = True
            m = mz[row, p]
            tolerance = max(MATCH_ABS, MATCH_PPM * 1.e-6 * m)
            covered = False
            for f in range(len(masses)):
                if (abs((masses[f] + carrier) * scale - m) <= tolerance
                        or abs(masses[f] + proton - m) <= tolerance):
                    seen[f] = True
                    covered = True
            if not covered:
                peak_residual[row, p, 0] = peak_weight[row, p]
        if not residual_valid[row]:
            continue
        missing = masses[~seen].sum()
        missing_mass[row] = missing / masses.sum()
        for atom in range(elements.shape[1]):
            support, absent = 0, 0
            for f in range(len(masses)):
                if memberships[f, atom]:
                    support += 1
                    absent += not seen[f]
            if support:
                atom_residual[row, atom] = absent / support
        for p in range(peaks):
            if peak_valid[row, p]:
                peak_residual[row, p, 1] = missing_mass[row]
    return peak_residual, atom_residual, missing_mass, residual_valid


def adduct_masses(vocab):
    result = np.zeros((len(vocab), 3), np.float64)
    for name, index in vocab.items():
        parsed = parse_adduct(name)
        if parsed is not None and parsed.n_mol == 1:
            result[index] = (1 / abs(parsed.charge), parsed.delta_mass - parsed.charge * ELECTRON,
                             np.sign(parsed.charge) * PROTON)
    return result


def seed_residuals(seed, spectra, adduct, native_rows=None):
    """Use the whole native seed for residuals and map atom evidence back to formula slots."""
    peaks = spectra[:5]
    peak, atom, mass, valid = seed_mismatch(seed.elements, seed.hydrogens, seed.bonds, *peaks, adduct)
    if native_rows:
        for q, (native, source) in native_rows.items():
            z = ATOMIC_NUMBERS[native.element][None]
            rp, ra, rm, rv = seed_mismatch(z, native.hs[None], native.bonds[None],
                                           *(x[q:q + 1] for x in peaks), adduct)
            peak[q] = rp[0]
            atom[q] = np.where(source >= 0, ra[0, np.maximum(source, 0)], 0.)
            mass[q], valid[q] = rm[0], rv[0]
    return peak, atom, mass, valid


def seed_slot_map(elements, seed_atomic_numbers):
    """Place a native seed's atoms using only the target formula's elemental slots."""
    order = np.argsort(seed_atomic_numbers, kind="stable")
    placed = np.full(len(elements), -1, dtype=np.int32)
    for z in np.unique(elements[elements > 0]):
        slots = np.flatnonzero(elements == z)
        source = order[seed_atomic_numbers[order] == z][:len(slots)]
        placed[slots[:len(source)]] = source
    return placed


def align_seed_slots(elements, donor):
    """Return serving-aligned dense labels together with the native source slot IDs."""
    atomic_numbers = ATOMIC_NUMBERS[donor.element]
    source = seed_slot_map(elements, atomic_numbers)
    present = source >= 0
    take = np.maximum(source, 0)
    slot_atoms = np.where(present, atomic_numbers[take], 0)
    charges = np.where(present, donor.charge.astype(np.int16)[take] + 2, 0).astype(np.uint8)
    hydrogens = np.where(present, donor.hs[take], 0).astype(np.uint8)
    observed = present[:, None] & present[None, :]
    np.fill_diagonal(observed, False)
    bonds = np.where(observed, donor.bonds[np.ix_(take, take)], 0).astype(np.uint8)
    return source, slot_atoms, bonds, charges, hydrogens, observed, present


def reorder_labels(elements, target, source, mapping):
    """Reindex the observed target into the already fixed seed-only atom slots."""
    target_atomic_numbers = ATOMIC_NUMBERS[target.element]
    inverse = {int(j): i for i, j in enumerate(mapping) if j >= 0}
    target_order = np.array([inverse.get(j, -1) if j >= 0 else -1 for j in source], dtype=np.int32)
    for z in np.unique(elements[elements > 0]):
        slots = np.flatnonzero((elements == z) & (target_order < 0))
        rest = np.setdiff1d(np.flatnonzero(target_atomic_numbers == z), target_order, assume_unique=False)
        if len(slots) != len(rest):
            raise ValueError("seed-to-target alignment changes the exact formula")
        target_order[slots] = rest
    live = elements > 0
    if not np.array_equal(target_atomic_numbers[target_order[live]], elements[live]):
        raise ValueError("near-pair certificate is not element preserving")
    take = np.maximum(target_order, 0)
    charges = np.where(live, target.charge.astype(np.int16)[take] + 2, 0).astype(np.uint8)
    hydrogens = np.where(live, target.hs[take], 0).astype(np.uint8)
    bonds = np.where(live[:, None] & live[None, :], target.bonds[np.ix_(take, take)], 0).astype(np.uint8)
    return target_order, bonds, charges, hydrogens


def witnessed_changes(seed, target_order, source, target_bonds, target_charges, target_hydrogens,
                      seed_bonds, seed_charges, seed_hydrogens):
    """Charge every unmatched native atom, bond, and nonzero node label."""
    old_atoms, target_atoms = source >= 0, target_order >= 0
    lost = np.setdiff1d(np.arange(len(seed)), source)
    lost_atoms = np.zeros(len(seed), bool)
    lost_atoms[lost] = True
    lost_pairs = lost_atoms[:, None] | lost_atoms[None, :]
    b = np.count_nonzero(np.triu(target_bonds != seed_bonds, 1))
    b += np.count_nonzero(np.triu((seed.bonds != 0) & lost_pairs, 1))
    inserted = target_atoms & ~old_atoms
    h = np.count_nonzero(target_hydrogens != seed_hydrogens) + np.count_nonzero(seed.hs[lost])
    q = np.count_nonzero((~inserted) & (target_charges != seed_charges))
    q += np.count_nonzero(target_charges[inserted] != 2) + np.count_nonzero(seed.charge[lost])
    return int(len(lost) + inserted.sum() + h + b + q)


class SeededBridgeData:
    def __init__(self, base, analogs, engine, plan_binding):
        self.base, self.flow = base, base.flow
        self.analogs, self.engine = analogs, engine
        self.binding = {
            "flow": base.binding, "labels": base.kekule_binding,
            "analog": analogs.binding if analogs is not None else None,
            "engine": engine.binding if engine is not None else None,
            "plan": plan_binding, "seed": SEED,
            "dose_frequency": list(DOSE_FREQUENCY), "select_real_probability": REAL_PROBABILITY,
            "engine_first_probability": ENGINE_FIRST_PROBABILITY,
            "residual": "signed measured masses vs deterministic component and one-bridge cut inventories",
            "source": receipt.file_digest(Path(__file__)),
        }
        self.fit_owners, self.selection_owners = self.flow.fit, self.flow.selection
        self.adduct = adduct_masses(self.flow.vocab)

    def batch_count(self, batch_size, split):
        buckets = np.bincount(self.flow.bands[self.flow._population(split)])
        return int(((buckets + batch_size - 1) // batch_size).sum())

    def batches(self, batch_size, *, split, epoch, skip_batches=0):
        from scripts.specworld.train_seeded_bridge import SeededBridgeBatch

        if split not in ("fit", "selection"):
            raise ValueError("seed fitter only admits fit and selection")
        count = self.batch_count(batch_size, split)
        if not 0 <= skip_batches < count:
            raise ValueError("seeded batch offset is outside this owner pass")
        start = epoch * count + skip_batches if split == "fit" else 0
        stream = self.flow.batches(batch_size, split=split, skip_batches=start)
        for ordinal, item in enumerate(islice(stream, count - skip_batches), start=skip_batches):
            fixed_epoch = epoch if split == "fit" else 0
            rng = np.random.default_rng([SEED, int(fixed_epoch), ordinal, int(split == "selection")])
            elements, charges, hydrogens, bonds = self.base._graphs(item.indices, item.atom_width)
            dose = rng.choice(9, len(item.indices), p=DOSE_FREQUENCY)
            seed = corrupt_seed(elements, bonds, charges, hydrogens, dose, seed=int(rng.integers(2**31)))
            real = self._real(item.indices, rng, seed, elements, bonds, charges, hydrogens) if split == "fit" else {}
            arrays = item.spectra
            peak, atom, mass, valid = seed_residuals(seed, arrays, self.adduct, real)
            yield SeededBridgeBatch(
                item.indices, elements, item.formulas, bonds, charges, hydrogens,
                seed.elements, seed.bonds, seed.charges, seed.hydrogens, seed.observed_pairs, seed.observed_atoms,
                peak, arrays, item.analog_adduct, seed.case, seed.distance, atom, mass, valid,
            )

    def _real(self, indices, rng, draft, elements, bonds, charges, hydrogens):
        from scripts.specworld.seed_analog_roles import packed_tensors

        found = {}
        for q, member in enumerate(indices):
            if rng.random() >= REAL_PROBABILITY:
                continue
            engine_slice = self.engine.for_target(member) if self.engine is not None else slice(0, 0)
            analog_slice = self.analogs.for_target(member) if self.analogs is not None else slice(0, 0)
            choices = (ENGINE, ANALOG) if rng.random() < ENGINE_FIRST_PROBABILITY else (ANALOG, ENGINE)
            for family in choices:
                pair = engine_slice if family == ENGINE else analog_slice
                if pair.start == pair.stop:
                    continue
                candidate = int(rng.integers(pair.start, pair.stop))
                if family == ENGINE:
                    donor, mapping = self.engine.seed(candidate), self.engine.alignment(candidate)
                else:
                    row = self.analogs.pairs[candidate]
                    donor, mapping = packed_tensors(self.base, int(row[1])), self.analogs.alignment(candidate)
                target = packed_tensors(self.base, int(member))
                aligned = align_seed_slots(elements[q], donor)
                source, seed_elements, sb, sc, sh, observed, seen = aligned
                order, tb, tc, th = reorder_labels(elements[q], target, source, mapping)
                delta = witnessed_changes(donor, order, source, tb, tc, th, sb, sc, sh)
                if delta > 8:
                    continue
                draft.elements[q], draft.bonds[q], draft.charges[q], draft.hydrogens[q] = seed_elements, sb, sc, sh
                draft.observed_pairs[q], draft.observed_atoms[q] = observed, seen
                bonds[q], charges[q], hydrogens[q] = tb, tc, th
                draft.distance[q], draft.case[q] = delta, family
                found[q] = (donor, source)
                break
        return found


def open_data(plan: Path):
    """Bind the plan and its two physically qualified real seed sources."""
    from scripts.specworld.seed_analog_roles import SeedAnalogRoles
    from scripts.specworld.seed_engine_roles import EngineNearRoles

    path = check_unsealed(plan)
    config = json.loads(path.read_text())
    if config.get("format") != "casmi-specworld-seeded-bridge-plan-v1":
        raise ValueError("expected a signed near-seed fit plan")
    base = DiscreteData(check_unsealed(Path(config.get("kekule", DEFAULT_KEKULE))))
    analog = SeedAnalogRoles.open(check_unsealed(Path(config["analogs"])), base)
    engine = EngineNearRoles.open(check_unsealed(Path(config["engine"])), base)
    return SeededBridgeData(base, analog, engine, receipt.file_digest(path))
