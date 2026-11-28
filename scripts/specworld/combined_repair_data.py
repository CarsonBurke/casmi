"""Signed fit-only supervision for the combined one-pass molecular repair head."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import fields
from functools import lru_cache
from itertools import combinations, islice
from pathlib import Path

import numpy as np
from numba import njit

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.specworld import seeded_bridge_data as prior
from scripts.specworld.seed_analog_roles import packed_tensors

FORMAT = "casmi-specworld-v4-combined-repair-mix-v1"
CASE_NAMES = (
    "identity", "masked", "switched", "analog", "engine", "visible_order", "visible_remove",
    "visible_add", "visible_charge", "visible_mixed",
)
ORDER, REMOVE, ADD, CHARGE, MIXED = range(5, 10)
OPERATIONS = ("order", "remove", "add", "charge")
DOSE_FREQUENCY = (.18, .04, .04, .04, .16, .10, .12, .14, .18)
MASK_FRACTION = .15
UNIFORM_MIX = .10
SEED = 29387


def observed_signature(bonds, charges, hydrogens, seed_bonds, seed_charges, seed_hydrogens, seen_pairs, seen_atoms):
    left, right = np.nonzero(np.triu(seen_pairs, 1) & (bonds != seed_bonds))
    target, offered = bonds[left, right], seed_bonds[left, right]
    return (int(np.count_nonzero((target > 0) & (offered > 0))), int(np.count_nonzero(offered == 0)),
            int(np.count_nonzero(target == 0)), int(np.count_nonzero(seen_atoms & (charges != seed_charges))),
            int(np.count_nonzero(seen_atoms & (hydrogens != seed_hydrogens))))


def _closed_switch(bonds, offered, dose):
    """Check whether all changed edges partition into one or two exact two-edge switches."""
    removed = list(zip(*np.nonzero(np.triu((bonds > 0) & (offered == 0), 1)), strict=True))
    added = set(zip(*np.nonzero(np.triu((bonds == 0) & (offered > 0), 1)), strict=True))
    choices = []
    for (a, b), (c, d) in combinations(removed, 2):
        order = bonds[a, b]
        if len({a, b, c, d}) < 4 or bonds[c, d] != order:
            continue
        for x, y in ((c, d), (d, c)):
            u, v = tuple(sorted((a, x))), tuple(sorted((b, y)))
            if u in added and v in added and offered[u] == offered[v] == order:
                choices.append({(a, b), (c, d), u, v})
    return bool(choices) if dose == 4 else any(not a & b for a, b in combinations(choices, 2))


def _source_census(provider, family):
    roles = provider.analogs if family == prior.ANALOG else provider.engine

    @lru_cache(maxsize=512)
    def packed(member):
        return packed_tensors(provider.base, int(member))

    signatures = [Counter() for _ in range(9)]
    owner_counts = np.zeros(9, dtype=np.int64)
    switches = np.zeros(9, dtype=np.int64)
    shifted, accepted, read = 0, 0, 0
    for member in np.flatnonzero(np.diff(roles.member_off)):
        target = packed(member)
        elements = np.sort(prior.ATOMIC_NUMBERS[target.element])
        bounds = roles.for_target(member)
        seen_doses = set()
        for row in range(bounds.start, bounds.stop):
            read += 1
            donor = packed(int(roles.pairs[row, 1])) if family == prior.ANALOG else roles.seed(row)
            source, _, sb, sc, sh, seen, atoms = prior.align_seed_slots(elements, donor)
            order, tb, tc, th = prior.reorder_labels(elements, target, source, roles.alignment(row))
            distance = prior.witnessed_changes(donor, order, source, tb, tc, th, sb, sc, sh)
            native = int(roles.pairs[row, 5] if family == prior.ANALOG else roles.distance[row, 1])
            shifted += int(native != distance)
            if distance > 8:
                continue
            accepted += 1
            seen_doses.add(distance)
            signature = (*observed_signature(tb, tc, th, sb, sc, sh, seen, atoms), int((~atoms).sum()),
                         int(len(donor) - atoms.sum()), int(np.count_nonzero(np.triu((tb > 0) & ~seen, 1))))
            signatures[distance][signature] += 1
            if (distance in (4, 8) and signature[1] == signature[2] == distance // 2
                    and not (signature[0] or any(signature[3:]))):
                switches[distance] += int(_closed_switch(tb, sb, distance))
        for distance in seen_doses:
            owner_counts[distance] += 1
    return {"read": read, "accepted": accepted, "rejected_after_reindex": read - accepted,
            "reindex_changed_witness": shifted, "zero_graph_pairs": sum(signatures[0].values()),
            "owners_by_dose": owner_counts.tolist(), "closed_switches_by_dose": switches.tolist(),
            "pairs_by_dose": [sum(row.values()) for row in signatures],
            "patterns_by_dose": [[{"counts": sig, "pairs": n} for sig, n in sorted(row.items())] for row in signatures]}


def _synthetic_mix(census):
    """Estimate a per-seed, per-distance mix of observed integral label errors."""
    totals, pairs = np.zeros((9, 4)), np.zeros(9)
    for source in census.values():
        for dose, patterns in enumerate(source["patterns_by_dose"]):
            for pattern in patterns:
                counts = np.asarray(pattern["counts"][:4], dtype=np.float64)
                if counts.sum():
                    totals[dose] += pattern["pairs"] * counts / counts.sum()
                    pairs[dose] += pattern["pairs"]
    pooled = totals[4:].sum(axis=0)
    if pooled.sum() <= 0:
        raise ValueError("signed fit-near archive lacks 4–8 visible errors")
    pooled /= pooled.sum()
    estimated = np.broadcast_to(pooled, totals.shape).copy()
    np.divide(totals, pairs[:, None], out=estimated, where=pairs[:, None] > 0)
    return ((1.0 - UNIFORM_MIX) * estimated + UNIFORM_MIX / len(OPERATIONS)).tolist()


def _switch_mix(census):
    swaps = np.sum([source["closed_switches_by_dose"] for source in census.values()], axis=0)
    counts = np.sum([source["pairs_by_dose"] for source in census.values()], axis=0)
    return np.divide(swaps, counts, out=np.zeros(9), where=counts > 0).tolist()


@njit(cache=True, nogil=True)
def _visible(bonds, charges, active, modes, operations, seed):
    """Change at most one observed label per draw and retain every observation bit."""
    np.random.seed(seed)
    for q in range(len(bonds)):
        n = active[q].sum()
        draft = bonds[q, :n, :n]
        if modes[q] != MIXED:
            continue
        touched = np.zeros(draft.shape, np.bool_)
        charge_touched = np.zeros(n, np.bool_)
        first, mixed, changed = -1, False, 0
        for op in operations[q]:
            if op < 0:
                break
            if op == 3:
                candidates = np.flatnonzero(~charge_touched)
                if not len(candidates):
                    continue
                i = candidates[np.random.randint(len(candidates))]
                new = charges[q, i] + (1 if np.random.randint(2) else -1)
                charges[q, i] = 1 if new < 0 else (3 if new > 4 else new)
                charge_touched[i] = True
            else:
                wanted = (draft == 0) if op == 2 else (draft > 0)
                left, right = np.nonzero(np.triu(wanted & ~touched, 1))
                if not len(left):
                    continue
                picked = np.random.randint(len(left))
                i, j = left[picked], right[picked]
                old = draft[i, j]
                new = 0 if op == 1 else (1 if op == 2 or old > 1 else 2)
                draft[i, j] = draft[j, i] = new
                touched[i, j] = touched[j, i] = True
            changed += 1
            if first < 0:
                first = op
            elif op != first:
                mixed = True
        modes[q] = (MIXED if mixed else (ORDER + first if changed else prior.IDENTITY))
        operations[q, 0] = changed


def corrupt_seed(elements, bonds, charges, hydrogens, doses, *, seed, mix=None, switch=None, mask=True, visible=True):
    """Sample independent wrong-label visits and closed, valence-preserving switches.

    Visible interventions can leave chemically inconsistent conditioning labels. They
    never change formula slots or hydrogen labels, and their actual distance counts
    changed observed labels. The real-seed path preserves unmodified native chemistry.
    """
    doses = np.asarray(doses, dtype=np.int64)
    if doses.shape != (len(elements),) or ((doses < 0) | (doses > 8)).any():
        raise ValueError("combined repair doses must be in 0–8, one per graph")
    rng = np.random.default_rng(seed)
    chosen = rng.random(len(doses))
    active = elements > 0
    observed = active[:, :, None] & active[:, None, :]
    observed &= ~np.eye(active.shape[1], dtype=bool)
    switch_rate = np.zeros(len(doses)) if switch is None else np.asarray(switch, dtype=np.float64)[doses]
    switched = chosen < switch_rate
    masked = mask & (chosen >= switch_rate) & (chosen < switch_rate + MASK_FRACTION)
    masked_doses = np.where(masked, doses, 0)
    # The frozen helper's switch path additionally masks any unused budget. This
    # adapter emits a closed switch only when it realizes the entire requested dose.
    drafted, distance, case = prior._corrupt(bonds, observed, active, masked_doses, np.zeros_like(switched),
                                              int(rng.integers(2**31)), rng.random(bonds.shape, dtype=np.float32))
    closed = np.zeros(len(doses), dtype=bool)
    if switched.any():
        switch_rows = np.flatnonzero(switched)
        switched_observed = observed[switch_rows].copy()
        candidate, actual, kind = prior._corrupt(bonds[switch_rows], switched_observed, active[switch_rows],
                                                  doses[switch_rows], np.ones(len(switch_rows), dtype=bool),
                                                  int(rng.integers(2**31)),
                                                  rng.random(bonds[switch_rows].shape, dtype=np.float32))
        full = ((kind == prior.SWITCHED) & (actual == doses[switch_rows])
                & (switched_observed == observed[switch_rows]).all(axis=(1, 2)))
        rows = switch_rows[full]
        drafted[rows], distance[rows], case[rows], closed[rows] = candidate[full], actual[full], prior.SWITCHED, True
    charge = charges.copy()
    if visible:
        pool = np.full((9, 4), .25) if mix is None else _mix_array(mix)
        wrong = (doses > 0) & ~masked & ~closed
        cdf = np.cumsum(pool[doses], axis=1)[:, None, :]
        cdf[:, :, -1] = 1.0
        ops = np.count_nonzero(rng.random((len(doses), 8, 1)) > cdf, axis=2).astype(np.int8)
        ops[np.arange(8)[None, :] >= doses[:, None]] = -1
        case[wrong] = MIXED
        _visible(drafted, charge, active, case, ops, int(rng.integers(2**31)))
        distance[wrong] = ops[wrong, 0]
    return prior.CorruptedSeed(elements.copy(), drafted, charge, hydrogens.copy(), observed, active, distance, case)


def _mix_array(mix):
    values = np.asarray(mix, dtype=np.float64)
    if values.shape != (9, 4) or (values < 0).any() or not np.allclose(values.sum(axis=1), 1):
        raise ValueError("combined repair mix must normalize four interventions per dose")
    return values


class CombinedRepairData(prior.SeededBridgeData):
    def __init__(self, source, profile, mix, switch):
        super().__init__(source.base, source.analogs, source.engine, source.binding["plan"])
        self.mix = _mix_array(mix)
        self.switch = np.asarray(switch, dtype=np.float64)
        self.binding = {
            "seeded_bridge": source.binding, "profile": profile, "mix": self.mix.tolist(),
            "dose_frequency": list(DOSE_FREQUENCY), "switch_probability": self.switch.tolist(),
            "mask_fraction": MASK_FRACTION,
            "case_names": list(CASE_NAMES), "seed": SEED, "source": receipt.file_digest(Path(__file__)),
        }

    def _real_nonidentity(self, indices, dose, rng, seed, elements, bonds, charges, hydrogens):
        positions = np.flatnonzero(dose > 0)
        if not len(positions):
            return {}
        selected = prior.CorruptedSeed(*(getattr(seed, item.name)[positions] for item in fields(seed)))
        tb, tc, th = bonds[positions], charges[positions], hydrogens[positions]
        found = self._real(indices[positions], rng, selected, elements[positions], tb, tc, th)
        local = np.asarray(list(found), dtype=np.int64)
        rows = positions[local]
        bonds[rows], charges[rows], hydrogens[rows] = tb[local], tc[local], th[local]
        for item in fields(seed):
            getattr(seed, item.name)[rows] = getattr(selected, item.name)[local]
        return {int(positions[q]): value for q, value in found.items()}

    def batches(self, batch_size, *, split, epoch, skip_batches=0):
        from scripts.specworld.train_seeded_bridge import SeededBridgeBatch

        if split not in ("fit", "selection"):
            raise ValueError("combined repair admits fit and selection only")
        count = self.batch_count(batch_size, split)
        if not 0 <= skip_batches < count:
            raise ValueError("combined repair batch offset is outside this owner pass")
        start = epoch * count + skip_batches if split == "fit" else 0
        stream = self.flow.batches(batch_size, split=split, skip_batches=start)
        for ordinal, item in enumerate(islice(stream, count - skip_batches), start=skip_batches):
            fixed_epoch = epoch if split == "fit" else 0
            rng = np.random.default_rng([SEED, int(fixed_epoch), ordinal, int(split == "selection")])
            elements, charges, hydrogens, bonds = self.base._graphs(item.indices, item.atom_width)
            dose = rng.choice(9, len(item.indices), p=DOSE_FREQUENCY)
            seed = corrupt_seed(elements, bonds, charges, hydrogens, dose,
                                seed=int(rng.integers(2**31)), mix=self.mix, switch=self.switch)
            real = (self._real_nonidentity(item.indices, dose, rng, seed, elements, bonds, charges, hydrogens)
                    if split == "fit" else {})
            arrays = item.spectra
            peak, atom, mass, valid = prior.seed_residuals(seed, arrays, self.adduct, real)
            yield SeededBridgeBatch(
                item.indices, elements, item.formulas, bonds, charges, hydrogens,
                seed.elements, seed.bonds, seed.charges, seed.hydrogens, seed.observed_pairs, seed.observed_atoms,
                peak, arrays, item.analog_adduct, seed.case, seed.distance, atom, mass, valid,
            )


def open_data(plan: Path, profile: Path):
    """Use only the signed Gen-v4 fit sources named by the preregistered mix profile."""
    source = prior.open_data(plan)
    profile = check_unsealed(profile)
    config = json.loads(profile.read_text())
    if config.get("format") != FORMAT or config.get("data") != source.binding:
        raise ValueError("combined repair profile has a different signed fit source")
    mix = _synthetic_mix(config["measured"])
    switch = _switch_mix(config["measured"])
    if mix != config["synthetic_mix"] or switch != config["switch_probability"]:
        raise ValueError("combined repair intervention mix differs from the signed census")
    return CombinedRepairData(source, receipt.file_digest(profile), mix, switch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = check_unsealed(args.out)
    if out.exists():
        raise ValueError("combined corruption profile already exists")
    with usage.Scope() as scope:
        data = prior.open_data(args.data_plan)
        measured = {CASE_NAMES[family]: _source_census(data, family) for family in (prior.ANALOG, prior.ENGINE)}
        result = {"format": FORMAT, "data": data.binding, "measured": measured,
                  "synthetic_mix": _synthetic_mix(measured), "operations": OPERATIONS,
                  "signature_fields": (*OPERATIONS, "hydrogen", "unknown_target_atom", "unplaced_seed_atom",
                                       "unknown_target_positive_bond"),
                  "case_names": CASE_NAMES, "dose_frequency": DOSE_FREQUENCY,
                  "switch_probability": _switch_mix(measured), "mask_fraction": MASK_FRACTION,
                  "scope": scope.report(), "source": receipt.file_digest(Path(__file__))}
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(out, result)
    summary = {family: {name: value for name, value in source.items() if name != "patterns_by_dose"}
               for family, source in measured.items()}
    print(json.dumps({"measured": summary, "synthetic_mix": result["synthetic_mix"],
                      "switch_probability": result["switch_probability"], "scope": result["scope"]}),
          flush=True)


if __name__ == "__main__":
    main()
