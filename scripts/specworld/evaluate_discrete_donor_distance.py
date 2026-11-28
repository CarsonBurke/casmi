"""Read admitted analog graph-edit bounds and exact@16 on locked gen-v3 draws."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.e2s.coupling import couple_across
from casmi.e2s.graphs import MolTensors

CUTS = (0, 4, 8, 12, 16, 24, 32)
GRAPH_ARRAYS = ("atom_off", "atom_feat", "bond_off", "bonds", "bond_feat")
_PACKED = {}


class EditBounds(NamedTuple):
    lower: int
    upper: int
    unmatched_atoms: int
    bond_changes: int
    node_changes: int
    forward_upper: int
    reverse_upper: int | None
    same_formula: bool


def _load_graphs(root, rounds):
    arrays = [np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in GRAPH_ARRAYS]
    _PACKED.update(arrays=arrays, rounds=rounds)
    _graph.cache_clear()


@lru_cache(maxsize=1536)
def _graph(row):
    atom_off, atom, bond_off, edges, bonds = _PACKED["arrays"]
    labels = atom[atom_off[row]:atom_off[row + 1]]
    start, stop = bond_off[row:row + 2]
    left, right = edges[start:stop].T
    adjacency = np.zeros((len(labels), len(labels)), np.uint8)
    adjacency[left, right] = adjacency[right, left] = bonds[start:stop, 0]
    return MolTensors(labels[:, 0], labels[:, 3] - 2, labels[:, 2], adjacency)


def _distance(a, b, rounds):
    """A feasible distance and a lower bound for the project’s packed graph-edit objective."""
    first = couple_across(a, b, rounds=rounds)
    best, lower = first, first.lower
    reverse = None
    if not first.proven:
        reverse = couple_across(b, a, rounds=rounds)
        lower = max(lower, reverse.lower)
        if reverse.n_diff < best.n_diff:
            best = reverse
    return EditBounds(
        lower, best.n_diff, best.n_atom, best.n_bond, best.n_node, first.n_diff,
        None if reverse is None else reverse.n_diff,
        best.n_atom == 0 and a.hs.sum() == b.hs.sum(),
    )


def _solve(pair):
    a, b = map(_graph, pair)
    return pair, _distance(a, b, _PACKED["rounds"]), usage.process()


def _pair_table(targets, donors, control_rows, packed, rounds, workers):
    roles = [(owner, rank, targets[owner], donor)
             for owner, group in donors.items() for rank, donor in enumerate(group, 1)]
    # One solve per unordered physical pair, even where several owner roles reuse it.
    controls = {(row, row) for row in control_rows}
    donor_keys = {tuple(sorted((a, b))) for _, _, a, b in roles}
    keys = sorted(donor_keys | controls)
    costs = {}
    stats = usage.Workers()
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("forkserver"),
        initializer=_load_graphs, initargs=(packed, rounds),
    ) as pool:
        for pair, result, process in pool.map(_solve, keys, chunksize=1):
            if (not 0 <= result.lower <= result.upper
                    or result.upper != result.unmatched_atoms + result.bond_changes + result.node_changes):
                raise ValueError(f"invalid packed coupling certificate for pair {pair}")
            costs[pair] = result
            stats.add(process)
    columns = ("owner", "donor_rank", "target_row", "donor_row", *EditBounds._fields)
    schema = {name: pl.Boolean if name == "same_formula" else pl.Int64 for name in columns}
    rows = [(owner, rank, a, b, *costs[tuple(sorted((a, b)))]) for owner, rank, a, b in roles]
    donor_costs = [costs[pair] for pair in donor_keys]
    gaps = [abs(row.forward_upper - row.reverse_upper) for row in donor_costs if row.reverse_upper is not None]
    compute = {
        "physical_pair_solves": len(donor_costs),
        "second_direction_solves": len(gaps),
        "directionally_unequal_solves": sum(gap > 0 for gap in gaps),
        "maximum_direction_gap": max(gaps, default=0),
        "worker_usage": stats.report(),
    }
    identity_controls = [{"row": row, "upper": costs[row, row].upper, "lower": costs[row, row].lower}
                         for row in sorted(control_rows)]
    return pl.DataFrame(rows, schema=schema, orient="row"), compute, identity_controls


def _owner_bounds(owners, pairs, cap):
    per_owner = {}
    for owner, rank, lower, upper in pairs.select("owner", "donor_rank", "lower", "upper").iter_rows():
        per_owner.setdefault(owner, []).append((rank, lower, upper))
    result = []
    for owner in owners:
        group = sorted(per_owner.get(owner, ()))
        lower, upper = None, None
        for k in range(1, cap + 1):
            if k <= len(group):
                _, lo, hi = group[k - 1]
                lower, upper = (lo, hi) if lower is None else (min(lower, lo), min(upper, hi))
            result.append((owner, k, min(k, len(group)), lower, upper))
    return pl.DataFrame(result, schema={name: pl.Int64 for name in ("owner", "top_k", "donors", "lower", "upper")},
                        orient="row")


def _exact_hits(roles, draws):
    bindings = roles.select("owner", truth=pl.col("key")).cast({"owner": draws.schema["owner"]})
    return draws.join(bindings, on="owner", how="left", validate="m:1").group_by("owner", "arm").agg(
        raw=pl.col("raw_key").eq(pl.col("truth")).any(),
        projected=pl.col("projected_key").eq(pl.col("truth")).any(),
    )


def _histogram(values):
    return [{"distance": value, "count": count} for value, count in sorted(Counter(values).items())]


def _bin(distance):
    return -1 if distance is None else int(np.searchsorted(CUTS, distance, side="left"))


def _recall(hits, owners, arms):
    subset = hits.filter(pl.col("owner").is_in(owners))
    records = {}
    for arm in arms:
        lane = subset.filter(pl.col("arm") == arm).sort("owner")
        counts = {name: int(lane[name].sum()) for name in ("raw", "projected")}
        records[arm] = {"owners": len(owners), "exact_at_16": counts}
    left, right = (subset.filter(pl.col("arm") == arm).sort("owner") for arm in arms[-2:])
    records["paired_full_minus_posterior"] = {
        name: {
            "gained": int((right[name] & ~left[name]).sum()),
            "lost": int((left[name] & ~right[name]).sum()),
        }
        for name in ("raw", "projected")
    }
    return records


def _summarize(bounds, hits, arms):
    labels = ["0", *(f"{a + 1}-{b}" for a, b in zip(CUTS[:-1], CUTS[1:], strict=True)),
              f">{CUTS[-1]}"]
    summary = {}
    for k in bounds["top_k"].unique().sort():
        lane = bounds.filter(pl.col("top_k") == k)
        covered = lane.filter(pl.col("donors") > 0)
        bins = {label: [] for label in ("no_donor", *labels)}
        stable, exact = Counter(), Counter()
        for owner, lower, upper in lane.select("owner", "lower", "upper").iter_rows():
            index = _bin(upper)
            label = "no_donor" if index < 0 else labels[index]
            bins[label].append(owner)
            stable[label] += upper is not None and _bin(lower) == index
            exact[label] += upper is not None and lower == upper
        summary[f"top_{k}"] = {
            "owners_with_donor": covered.height,
            "owners_reaching_proven_minimum": int(covered["lower"].eq(covered["upper"]).sum()),
            "feasible_minimum_histogram": _histogram(covered["upper"]),
            "guaranteed_and_possible_within_cut": [
                {"cut": cut, "guaranteed": int(covered["upper"].le(cut).sum()),
                 "possible": int(covered["lower"].le(cut).sum())} for cut in CUTS
            ],
            "exact_at_16_by_feasible_distance_bin": [
                {"bin": name, "owners": len(owners), "bin_certified_owners": stable[name],
                 "optimal_distance_owners": exact[name], "ladder": _recall(hits, owners, arms)}
                for name, owners in bins.items()
            ],
        }
    return summary


def evaluate(args, scope):
    from casmi.specworld.data import check_unsealed
    from scripts.specworld.discrete_data import DiscreteData
    from scripts.specworld.evaluate_discrete_scaffolds import _donor_rows, _read_locked
    from scripts.specworld.evaluate_latent_flow import _bind_roles
    from scripts.specworld.train_discrete import ARMS

    data = DiscreteData(check_unsealed(args.kekule))
    roles, draws, inputs, panel_digest = _read_locked(args, data)
    donors = _donor_rows(data, roles)
    indices = _bind_roles(roles, data.graph_data)
    targets = dict(zip(roles["owner"], data.graph_data.rows[indices].tolist(), strict=True))
    controls = {targets[owner] for owner in roles.sort("owner")
                .group_by("heavy_atom_band", "ring_band").first()["owner"]}
    pairs, compute, positive_controls = _pair_table(targets, donors, controls, data.graph_data.source.packed,
                                                   args.rounds, min(args.workers, grant()))
    cap = data.flow.max_analogs
    bounds = _owner_bounds(roles["owner"], pairs, cap)
    hits = _exact_hits(roles, draws)
    result = _summarize(bounds, hits, ARMS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    inputs["signed_locked_roles_reader"] = Path(__file__).with_name("evaluate_discrete_scaffolds.py")
    record = receipt.receipt(inputs, {
        "scope": "only the locked 768-owner V4 gen-v3 comparison",
        "distance": "element-preserving packed atom coupling with aromatic bond labels and packed H/charge counts",
        "units": "unmatched atoms + changed bond states + changed formal-charge and H-count labels",
        "method": "fixed-round feasible coupling in both directions unless first is proven; largest lower bound",
        "rank": "one-based spectral nomination order among admitted donor graphs",
        "binning": "query truth to donor. Feasible minima may exceed the optimal graph distance",
        "rounds_per_direction": args.rounds, "max_donors": cap, "edit_cutpoints": CUTS,
        "equal_formula_positive_control": "same packed graph in independently shuffled atom orders, one per stratum",
        "panel_digest": panel_digest, "signed_graph_arrays": data.kekule_binding["inputs"]["graph_files"],
    }) | {
        "pair_slots": pairs.height, "pairs_proven": int(pairs["lower"].eq(pairs["upper"]).sum()),
        "pair_slot_histogram": _histogram(pairs["upper"]), "unmatched_atom_histogram": _histogram(pairs["unmatched_atoms"]),
        "per_rank_feasible_histograms": {
            str(k): _histogram(pairs.filter(pl.col("donor_rank") == k)["upper"]) for k in range(1, cap + 1)
        },
        "formula_pair_strata": {
            name: {
                "slots": lane.height, "proven": int(lane["lower"].eq(lane["upper"]).sum()),
                "feasible_histogram": _histogram(lane["upper"]),
            }
            for name, lane in (
                ("equal_formula", pairs.filter("same_formula")), ("cross_formula", pairs.filter(~pl.col("same_formula"))),
            )
        },
        "equal_formula_positive_controls": positive_controls,
        "distance_and_recall": result, "compute": compute,
    }
    with TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as temp:
        stage = Path(temp)
        pair_path, owner_path = stage / "pairs.parquet", stage / "owners.parquet"
        pairs.write_parquet(pair_path)
        bounds.write_parquet(owner_path)
        record["usage"] = scope.report()
        record["outputs"] = {"pairs": receipt.file_digest(pair_path), "owners": receipt.file_digest(owner_path)}
        receipt.write(stage / "report.json", record)
        stage.rename(args.out)
    print(json.dumps({
        "pair_slots": pairs.height, "pairs_proven": record["pairs_proven"],
        "donor_covered_owners": result[f"top_{cap}"]["owners_with_donor"],
        "directionally_unequal_solves": compute["directionally_unequal_solves"],
    }), flush=True)


def main():
    from casmi.specworld.data import check_unsealed
    from scripts.specworld.discrete_data import DEFAULT_KEKULE

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tape", "development", "gate", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--kekule", type=Path, default=DEFAULT_KEKULE)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.rounds < 0 or args.workers < 1:
        parser.error("round count must be nonnegative and workers positive")
    if "MLQ_JOB_ID" not in os.environ:
        parser.error("run the distance audit through cpujob")
    args.out = check_unsealed(args.out)
    if args.out.exists():
        raise FileExistsError(args.out)
    with usage.Scope() as scope:
        evaluate(args, scope)


if __name__ == "__main__":
    main()
