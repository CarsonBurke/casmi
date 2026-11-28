"""Freeze copy-clean measured donor pairs with certified near integral graph alignments."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from casmi import receipt, usage
from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.compile_cache import grant
from casmi.e2s.coupling import couple_across
from casmi.e2s.graphs import MolTensors
from casmi.forward.refit import signed

FORMAT = "casmi-specworld-v4-near-measured-seeds-v1"
MAX_DISTANCE = 8
COLUMNS = ("target_member", "donor_member", "donor_scan", "donor_rank", "lower", "upper")
ARRAYS = ("pairs", "member_off", "permutation_off", "target_to_donor")
HYDROGEN = ELEMENT_INDEX["H"]
N_ELEMENTS = len(ELEMENTS)
_WORKER = {}


@dataclass(frozen=True)
class NearAlignment:
    lower: int
    upper: int
    target_to_donor: np.ndarray


def _invert(mapping, size):
    inverse = np.full(size, -1, np.int16)
    matched = np.flatnonzero(mapping >= 0)
    inverse[mapping[matched]] = matched
    return inverse


@njit(cache=True, nogil=True)
def _typed_edges(elements, endpoints, orders):
    values = np.empty(len(orders), np.uint16)
    for i, (left, right) in enumerate(endpoints):
        a, b = elements[left], elements[right]
        values[i] = (min(a, b) * N_ELEMENTS + max(a, b)) * 4 + orders[i]
    values.sort()
    return values


@njit(cache=True, nogil=True)
def _bond_lower(a, b):
    """Minimum bond-label mismatches on unrestricted pairs within each endpoint-element class."""
    i, j, total = 0, 0, 0
    end = N_ELEMENTS * N_ELEMENTS
    while i < len(a) or j < len(b):
        group = min(a[i] // 4 if i < len(a) else end, b[j] // 4 if j < len(b) else end)
        count_a, count_b, common = 0, 0, 0
        for order in range(1, 4):
            label = group * 4 + order
            begin_i, begin_j = i, j
            while i < len(a) and a[i] == label:
                i += 1
            while j < len(b) and b[j] == label:
                j += 1
            count_a += i - begin_i
            count_b += j - begin_j
            common += min(i - begin_i, j - begin_j)
        total += max(count_a, count_b) - common
    return total


def _check_graph(graph):
    if not len(graph) or graph.bonds.min(initial=0) < 0 or graph.bonds.max(initial=0) > 3:
        raise ValueError("near seeds require nonempty graphs in the integral 0–3 bond gauge")


def _bond_codes(graph):
    row, col = np.nonzero(np.triu(graph.bonds, 1))
    return _typed_edges(graph.element, np.stack((row, col), axis=-1), graph.bonds[row, col])


def _near(target, donor, lower, rounds):
    """Return an achievable threshold certificate, or the strongest lower bound obtained."""
    first = couple_across(target, donor, rounds=rounds)
    lower = max(lower, first.lower)
    if lower > MAX_DISTANCE:
        return None, lower
    if first.n_diff <= MAX_DISTANCE:
        return NearAlignment(lower, first.n_diff, first.perm.astype(np.int16)), lower
    reverse = couple_across(donor, target, rounds=rounds)
    lower = max(lower, reverse.lower)
    if reverse.n_diff <= MAX_DISTANCE:
        return NearAlignment(lower, reverse.n_diff, _invert(reverse.perm, len(target))), lower
    return None, lower


def near_alignment(target: MolTensors, donor: MolTensors, *, rounds=0) -> NearAlignment | None:
    """Certify ≤8 native graph-variable changes, with an element-preserving native map."""
    _check_graph(target)
    _check_graph(donor)
    inventory = (np.bincount(g.element, minlength=N_ELEMENTS) for g in (target, donor))
    a, b = inventory
    lower = int(np.abs(a - b).sum())
    hydrogen_delta = abs(int(target.hs.sum()) - int(donor.hs.sum()))
    h_step = max(int(target.hs.max(initial=0)), int(donor.hs.max(initial=0)), 1)
    lower += (hydrogen_delta + h_step - 1) // h_step
    if lower <= MAX_DISTANCE:
        lower += _bond_lower(_bond_codes(target), _bond_codes(donor))
    if lower > MAX_DISTANCE:
        return None
    return _near(target, donor, lower, rounds)[0]


def _read_graph(row, side, arrays):
    atom_off, atom, bond_off, endpoints, order_off, orders = arrays
    edge_start, edge_stop = bond_off[row:row + 2]
    labels = atom[atom_off[row]:atom_off[row + 1]]
    edges = endpoints[edge_start:edge_stop]
    integral = orders[order_off[side]:order_off[side + 1]]
    if len(integral) != len(edges):
        raise ValueError("signed integral labels disagree with packed edge offsets")
    adjacency = np.zeros((len(labels), len(labels)), np.uint8)
    left, right = edges.T
    adjacency[left, right] = adjacency[right, left] = integral
    return MolTensors(labels[:, 0], labels[:, 3].astype(np.int8) - 2, labels[:, 2], adjacency)


def packed_tensors(data, member: int) -> MolTensors:
    """Read one admitted V4 graph exactly as drawn by the integral-label store."""
    graph, labels = data.graph_data, data.kekule
    if not 0 <= member < len(graph.rows) or not labels.member_supported[member]:
        raise ValueError("member has no qualified graph labels")
    return _read_graph(graph.rows[member], labels.member_row[member], (
        graph.atom_offsets, graph.atom, labels.packed_off, labels.endpoints, labels.offsets, labels.orders,
    ))


def _admitted(data):
    """Read only gradient nominations that have usable signed graph support at both endpoints."""
    supported = data.kekule.member_supported
    fit = data.fit[supported[data.fit]]
    scans = data.flow._donors(fit)
    donors = np.where(scans >= 0, data.flow.scan_member[np.maximum(scans, 0)], -1)
    fitted = np.zeros(len(supported), dtype=bool)
    fitted[fit] = True
    mask = (donors >= 0) & fitted[np.maximum(donors, 0)]
    q, rank = np.nonzero(mask)
    target, donor, scan = fit[q], donors[q, rank], scans[q, rank]
    if (data.keys[target] == data.keys[donor]).any():
        raise ValueError("signed donor nomination reused the target's metric key")
    return np.stack((target, donor, scan, rank + 1), axis=-1).astype(np.int32)


@njit(cache=True, nogil=True)
def _edge_codes(sides, rows, atom_off, atom, bond_off, endpoints, order_off, orders):
    typed = np.empty(len(orders), np.uint16)
    for i in sides:
        row = rows[i]
        start, stop = bond_off[row:row + 2]
        elements = atom[atom_off[row]:atom_off[row + 1], 0]
        typed[order_off[i]:order_off[i + 1]] = _typed_edges(
            elements, endpoints[start:stop], orders[order_off[i]:order_off[i + 1]],
        )
    return typed


@njit(cache=True, nogil=True)
def _filter_lower(pair_roles, counts, member_row, edge_off, typed):
    result = np.empty(len(pair_roles), np.int16)
    for i in range(len(pair_roles)):
        target, donor = pair_roles[i, :2]
        left, right = counts[target], counts[donor]
        lower = 0
        for e in range(len(left)):
            difference = abs(int(left[e]) - int(right[e]))
            lower += (difference + 3) // 4 if e == HYDROGEN else difference
        if lower <= MAX_DISTANCE:
            a, b = member_row[target], member_row[donor]
            lower += _bond_lower(typed[edge_off[a]:edge_off[a + 1]], typed[edge_off[b]:edge_off[b + 1]])
        result[i] = lower
    return result


def _consolidate(data, roles, label_dir):
    graph, bond = data.graph_data, data.kekule
    rows = np.load(label_dir / "rows.npy", mmap_mode="r", allow_pickle=False)
    sides = np.unique(bond.member_row[roles[:, :2]])
    typed = _edge_codes(sides, rows, graph.atom_offsets, graph.atom, bond.packed_off, bond.endpoints,
                        bond.offsets, bond.orders)
    lower = _filter_lower(roles, graph.counts, bond.member_row, bond.offsets, typed)
    prefilter = roles[lower <= MAX_DISTANCE]
    physical = bond.member_row[prefilter[:, :2]].astype(np.uint32)
    lo, hi = np.sort(physical, axis=1).T
    keys = (lo.astype(np.uint64) << 32) | hi
    unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    tasks = np.stack((lo[first], hi[first], lower[lower <= MAX_DISTANCE][first]), axis=-1)
    return tasks, prefilter, inverse, len(roles) - len(prefilter), len(unique)


def _open_worker(packed, label_dir, rounds):
    mmap = lambda root, name: np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)  # noqa: E731
    arrays = [mmap(packed, name) for name in ("atom_off", "atom_feat", "bond_off", "bonds")]
    arrays += [mmap(label_dir, name) for name in ("offsets", "orders")]
    _WORKER.update(arrays=arrays, rows=mmap(label_dir, "rows"), rounds=rounds)
    _graph.cache_clear()


@lru_cache(maxsize=2048)
def _graph(side):
    return _read_graph(_WORKER["rows"][side], side, _WORKER["arrays"])


def _solve(task):
    result = []
    for index, (a, b, lower) in task:
        found, lower = _near(_graph(int(a)), _graph(int(b)), int(lower), _WORKER["rounds"])
        result.append((index, found, lower))
    return result, usage.process()


def _solve_tasks(tasks, packed, label_dir, rounds, workers):
    solutions = {}
    certified_far = 0
    stats = usage.Workers()
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("forkserver"),
        initializer=_open_worker, initargs=(packed, label_dir, rounds),
    ) as pool:
        batches = batched(enumerate(tasks), 128)
        for result, process in pool.map(_solve, batches, chunksize=1):
            for index, found, lower in result:
                if found is not None:
                    solutions[index] = found
                else:
                    certified_far += lower > MAX_DISTANCE
            stats.add(process)
    return solutions, certified_far, stats.report()


def _tables(data, tasks, prefilter, inverse, solutions):
    graph, labels = data.graph_data, data.kekule
    accepted = [(role, int(index)) for role, index in zip(prefilter, inverse, strict=True) if index in solutions]
    accepted.sort(key=lambda item: (int(item[0][0]), int(item[0][3])))
    pairs = np.empty((len(accepted), len(COLUMNS)), np.int32)
    widths = np.empty(len(accepted), np.int64)
    maps = []
    for i, ((target, donor, scan, rank), index) in enumerate(accepted):
        solved = solutions[index]
        source_member = labels.member_row[target]
        mapping = solved.target_to_donor
        if source_member != tasks[index, 0]:
            mapping = _invert(mapping, int(graph.atom_counts[target]))
        pairs[i] = target, donor, scan, rank, solved.lower, solved.upper
        widths[i] = len(mapping)
        maps.append(mapping)
    atom_map = np.concatenate(maps) if maps else np.empty(0, np.int16)
    member_counts = np.bincount(pairs[:, 0], minlength=len(graph.rows))
    return (
        pairs, np.r_[0, member_counts.cumsum()], np.r_[0, widths.cumsum()], atom_map,
    )


@dataclass(frozen=True)
class SeedAnalogRoles:
    """Member-indexed fit rows. Only the loss path receives target-to-donor alignments."""

    pairs: np.ndarray
    member_off: np.ndarray
    permutation_off: np.ndarray
    target_to_donor: np.ndarray
    binding: dict

    def for_target(self, member: int) -> slice:
        return slice(*self.member_off[member:member + 2])

    def alignment(self, pair: int) -> np.ndarray:
        return self.target_to_donor[slice(*self.permutation_off[pair:pair + 2])]

    @classmethod
    def open(cls, path: Path, data) -> SeedAnalogRoles:
        from casmi.specworld.data import check_unsealed

        path = check_unsealed(path)
        manifest_path = check_unsealed(path / "manifest.json")
        manifest = json.loads(manifest_path.read_text())
        if (manifest["format"] != FORMAT or manifest["columns"] != list(COLUMNS)
                or manifest["distance_cap"] != MAX_DISTANCE or manifest["flow"] != data.binding
                or manifest["bond_labels"] != data.kekule_binding):
            raise ValueError("measured seed roles bind different signed gradient or bond-label data")
        arrays = [
            np.load(signed(check_unsealed(path / f"{name}.npy"), manifest["outputs"][name]),
                    mmap_mode="r", allow_pickle=False) for name in ARRAYS
        ]
        role = cls(*arrays, receipt.file_digest(manifest_path))
        _validate(role, data)
        return role


@njit(cache=True, nogil=True)
def _valid_maps(pairs, off, mapping, rows, atom_off, elements):
    for i in range(len(pairs)):
        source, destination = rows[pairs[i, 0]], rows[pairs[i, 1]]
        target_start = atom_off[source]
        donor_start, donor_stop = atom_off[destination:destination + 2]
        seen = np.zeros(donor_stop - donor_start, np.bool_)
        for pos in range(off[i], off[i + 1]):
            match = mapping[pos]
            if match < 0:
                continue
            if match >= len(seen) or seen[match]:
                return False
            if elements[target_start + pos - off[i]] != elements[donor_start + match]:
                return False
            seen[match] = True
    return True


def _validate(role, data):
    pairs, off, perm_off, perm = role.pairs, role.member_off, role.permutation_off, role.target_to_donor
    n = len(data.graph_data.rows)
    if (pairs.ndim != 2 or pairs.shape[1] != len(COLUMNS) or pairs.dtype != np.int32
            or off.shape != (n + 1,) or perm_off.shape != (len(pairs) + 1,)
            or perm.ndim != 1 or perm.dtype != np.int16
            or off.dtype != np.int64 or perm_off.dtype != np.int64
            or off[0] != 0 or off[-1] != len(pairs) or (np.diff(off) < 0).any()
            or perm_off[0] != 0 or perm_off[-1] != len(perm) or (np.diff(perm_off) < 1).any()
            or (pairs[:, :2] < 0).any() or (pairs[:, :2] >= n).any()
            or (pairs[:, 4] < 0).any() or (pairs[:, 4] > pairs[:, 5]).any() or (pairs[:, 5] > MAX_DISTANCE).any()):
        raise ValueError("invalid measured seed row or ragged alignment geometry")
    expected = _admitted(data)
    lookup = expected[:, 0].astype(np.int64) * data.flow.max_analogs + expected[:, 3] - 1
    order = np.argsort(lookup)
    keys = pairs[:, 0].astype(np.int64) * data.flow.max_analogs + pairs[:, 3] - 1
    pos = np.searchsorted(lookup[order], keys)
    if (len(np.unique(keys)) != len(keys) or (pos >= len(order)).any()
            or not np.array_equal(pairs[:, :4], expected[order[pos]])
            or not np.array_equal(pairs[:, 0], np.repeat(np.arange(n), np.diff(off)))
            or not np.array_equal(np.diff(perm_off), data.graph_data.atom_counts[pairs[:, 0]])
            or (perm < -1).any()
            or not _valid_maps(pairs, perm_off, perm, data.graph_data.rows,
                               data.graph_data.atom_offsets, data.graph_data.atom[:, 0])):
        raise ValueError("measured seed records do not replay the signed graph-backed gradient nominations")


def run(args, scope):
    from casmi.specworld.data import check_unsealed
    from scripts.specworld.discrete_data import DiscreteData

    label_dir = check_unsealed(args.kekule)
    data = DiscreteData(label_dir)
    roles = _admitted(data)
    tasks, prefilter, inverse, screened_far, unique = _consolidate(data, roles, label_dir)
    count = {
        "gradient_owners": len(data.fit), "owner_slots": len(roles), "cheap_bound_rejected_slots": screened_far,
        "distinct_physical_solve_pairs": unique,
    }
    print(json.dumps(count), flush=True)
    if args.mode == "census":
        return
    solutions, certified_far, worker_usage = _solve_tasks(
        tasks, data.graph_data.source.packed, label_dir, args.rounds, min(args.workers, grant()),
    )
    arrays = _tables(data, tasks, prefilter, inverse, solutions)
    _validate(SeedAnalogRoles(*arrays, {}), data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as temp:
        stage = Path(temp)
        inputs = receipt.receipt({"original_bond_labels": label_dir / "manifest.json"}, {
            "gauge": "signed native integral bond, heavy element, H-count and charge arrays",
            "mapping": "target native atom to donor native atom, -1 when unmatched",
            "selection": "only copy-clean, graph-supported gradient queries and signed measured donors",
            "rounds": args.rounds,
        })
        outputs = {}
        for name, values in zip(ARRAYS, arrays, strict=True):
            path = stage / f"{name}.npy"
            np.save(path, values, allow_pickle=False)
            outputs[name] = receipt.file_digest(path)
        count.update(
            feasible_physical_pairs=len(solutions), solver_certified_far_pairs=certified_far,
            unresolved_physical_pairs=unique - len(solutions) - certified_far,
            emitted_slots=len(arrays[0]), emitted_owners=int(np.count_nonzero(np.diff(arrays[1]))),
        )
        receipt.write(stage / "manifest.json", inputs | {
            "format": FORMAT, "flow": data.binding, "bond_labels": data.kekule_binding, "outputs": outputs,
            "columns": COLUMNS, "distance_cap": MAX_DISTANCE, "counts": count, "workers": worker_usage,
            "usage": scope.report(),
        })
        stage.rename(args.out)
    print(json.dumps(count), flush=True)


def main():
    from casmi.specworld.data import check_unsealed
    from scripts.specworld.discrete_data import DEFAULT_KEKULE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("census", "build"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--kekule", type=Path, default=DEFAULT_KEKULE)
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.rounds < 0 or args.workers < 1 or (args.mode == "build") != (args.out is not None):
        parser.error("supply --out for build only, nonnegative rounds and at least one worker")
    if "MLQ_JOB_ID" not in os.environ:
        parser.error("use cpujob for signed structure preparation")
    if args.out is not None:
        args.out = check_unsealed(args.out)
        if args.out.exists():
            raise FileExistsError(args.out)
    with usage.Scope() as scope:
        run(args, scope)


if __name__ == "__main__":
    main()
