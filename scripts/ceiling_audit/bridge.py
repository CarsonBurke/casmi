"""Measure Gen-v3's initial bond distance on the archived graft donor roles."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import formula_vector, parse_formula
from casmi.compile_cache import grant
from casmi.specworld.discrete_editor import align_bridge
from casmi.specworld.discrete_generator import MASK_BOND
from casmi.structure.graph import clipped, graph_cache
from scripts.ceiling_audit.proposals import GRAFT, file, interval, read_json, read_roster
from scripts.specworld.discrete_data import ARRAYS, FORMAT, kekule_orders
from scripts.specworld.physics_data import match_identity
from scripts.specworld.train_generator import ATOMIC_NUMBERS, HYDROGEN, MAX_ATOMS

PACK = Path("e2s/kmine2/packed")
SIDE = Path("cache/specworld_v4_bond_order_v1")
AUDIT = Path("tmp/path_ion_full_20261126/audit.json")
REBIND = Path("tmp/codex_fwd_cascade_20261127/device-rebind.json")
PAIR_FIELDS = ("atom_pairs", "truth_bonds", "retained_bonds", "retained_conflicts", "masked_truth_bonds", "zero_filled_edits")


def distances(initial: np.ndarray, truth: np.ndarray) -> dict[str, int]:
    """Count undirected differences, allowing unknown pairs either to match or to start empty."""
    if initial.shape != truth.shape or initial.ndim != 2 or len(initial) != initial.shape[1]:
        raise ValueError("initial and truth graphs must share square formula slots")
    ix = np.triu_indices(len(truth), 1)
    expected, started = truth[ix], initial[ix]
    retained = started != MASK_BOND
    conflicts = ((started != expected) & retained).sum()
    missing = ((expected > 0) & ~retained).sum()
    return dict(zip(PAIR_FIELDS, map(int, (len(expected), (expected > 0).sum(), retained.sum(),
                                            conflicts, missing, conflicts + missing)), strict=True))


def pack_slots(atoms, edges, orders, formula: str | None = None):
    if orders is None or not 0 < len(atoms) <= MAX_ATOMS or not np.isin(orders, (1, 2, 3)).all():
        return None
    elements = atoms[:, 0]
    if (elements == HYDROGEN).any():
        return None
    if formula is not None:
        want = formula_vector(parse_formula(formula))
        found = np.bincount(elements, minlength=len(want))
        found[HYDROGEN] = atoms[:, 2].sum()
        if not np.array_equal(want, found):
            return None
    numbers = ATOMIC_NUMBERS[elements]
    order = np.argsort(numbers, kind="stable")
    slot = np.empty(len(order), dtype=np.int64)
    slot[order] = np.arange(len(order))
    graph = np.zeros((len(order), len(order)), np.uint8)
    a, b = slot[edges].T
    graph[a, b] = graph[b, a] = orders
    return numbers[order], atoms[order, 3].astype(np.uint8), graph


def bind_packed(data: Path, inputs: dict, prep: dict):
    audit = read_json(file(data, AUDIT, inputs, prep["fit_binding"]["audit"]))
    layout = audit["fit_binding"]["layout"]
    if not layout["kmine_prefix_identity"]:
        raise ValueError("graft drawing ordinals are outside the signed packed graph prefix")
    side = read_json(file(data, SIDE / "manifest.json", inputs))
    if (side["format"] != FORMAT or side["inputs"]["audit"] != prep["fit_binding"]["audit"]
            or side["inputs"]["packed_rows"] != prep["fit_binding"]["packed_rows"]):
        raise ValueError("Kekulé sidecar and the signed graft archive bind different packed graph layouts")
    rebind = file(data, REBIND, inputs)
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(rebind.resolve()))
    witness = Path(layout["spectra"]) / "off.npy", layout["spectrum_files"]["off.npy"]
    packed = {}
    for name, expected in side["inputs"]["graph_files"].items():
        path = data / PACK / f"{name}.npy"
        match_identity(path, expected, witness)
        packed[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    inputs["packed_graph_file_identities"] = side["inputs"]["graph_files"]
    packed_orders = {name: np.load(file(data, SIDE / f"{name}.npy", inputs, side["outputs"][name]),
                                   mmap_mode="r", allow_pickle=False) for name in ARRAYS}
    return packed, packed_orders


def native_graph(packed: dict, row: int):
    a, b = packed["atom_off"][row:row + 2]
    c, d = packed["bond_off"][row:row + 2]
    return packed["atom_feat"][a:b], packed["bonds"][c:d], packed["bond_feat"][c:d, 0]


def draw_admitted(data: Path, inputs: dict, roster: pl.DataFrame, prep: dict) -> pl.DataFrame:
    menus = (pl.scan_parquet(file(data, GRAFT / "prepared/menus.parquet", inputs, prep["outputs"]["menus"]["digest"]))
             .filter(pl.col("panel") != "fit").select(
                 pl.col("panel").replace({"np500": "np500-k128"}), "qid",
                 donor_row=pl.col("seed_rows").list.first(), donor_key=pl.col("seed_keys").list.first(),
             ).collect())
    q = menus.join(roster.select("panel", "qid", "truth_key", "truth_formula", "truth_smiles"),
                   on=["panel", "qid"], validate="1:1")
    if q.height != 1143 or q.filter(pl.col("donor_key") == pl.col("truth_key")).height:
        raise ValueError("signed graft queries or the donor identity exclusion changed")
    stem = Path("e2s/kgroups/smiles.parquet")
    drawn = (pl.scan_parquet(file(data, stem, inputs, prep["inputs"]["drawings"]["digest"]))
             .filter(pl.col("smiles").is_in(q["truth_smiles"].unique().implode()))
             .select(truth_smiles="smiles", truth_row="row").collect())
    return q.join(drawn, on="truth_smiles", how="left", validate="m:1").sort("panel", "qid")


def measure(data: Path, inputs: dict) -> pl.DataFrame:
    roster = read_roster(data, inputs)
    prep = read_json(file(data, GRAFT / "prepared/prepare.json", inputs))
    q = draw_admitted(data, inputs, roster, prep)
    packed, side = bind_packed(data, inputs, prep)
    fallback = q.filter(pl.col("truth_row").is_null())["truth_smiles"].unique().sort()
    store = graph_cache(data / "cache")
    cached = dict(zip(fallback, store.rows(fallback, workers=min(2, grant())), strict=True)) if len(fallback) else {}
    c = store.columns()
    inputs["truth_drawn_cache"] = {"root": str(store.root.resolve()), "generation": store.generation()}

    def target(row):
        if row["truth_row"] is None:
            at = cached[row["truth_smiles"]]
            a, b = c["atom_off"][at:at + 2]
            lo, hi = c["bond_off"][at:at + 2]
            atom, edges, bond = clipped(c["atom"][a:b]), c["bond"][lo:hi], c["bond_feat"][lo:hi, 0]
        else:
            atom, edges, bond = native_graph(packed, row["truth_row"])
        orders = kekule_orders(atom, edges, bond) if (bond == 4).any() else bond
        return pack_slots(atom, edges, orders, row["truth_formula"])

    donors = {}
    for row in q["donor_row"].drop_nulls().unique():
        place = np.searchsorted(side["rows"], row)
        if place >= len(side["rows"]) or side["rows"][place] != row or not side["supported"][place]:
            raise ValueError(f"archived first donor {row} lacks its signed Gen-v3 orders")
        atom, edges, _ = native_graph(packed, row)
        lo, hi = side["offsets"][place:place + 2]
        orders = side["orders"][lo:hi]
        if len(orders) != len(edges):
            raise ValueError(f"donor {row} sidecar and native edge widths differ")
        donors[row] = pack_slots(atom, edges, orders)

    out = []
    for row in q.iter_rows(named=True):
        destination = target(row)
        source = donors.get(row["donor_row"])
        status = "eligible"
        result = dict.fromkeys(PAIR_FIELDS, None)
        if destination is None:
            status = "unsupported_truth_formula_or_graph"
        elif source is None:
            status = "no_donor" if row["donor_row"] is None else "unsupported_donor_graph"
        else:
            elements, _, truth = destination
            s_el, s_charge, s_bond = source
            _, initial, _ = align_bridge(elements[None], s_el[None, None], s_charge[None, None], s_bond[None, None])
            result = distances(initial[0], truth)
        out.append({**{k: row[k] for k in ("panel", "qid", "truth_formula", "donor_row", "truth_row")},
                    "status": status, **result})
    return pl.DataFrame(out)


def summarize(rows: pl.DataFrame) -> dict:
    rates = {
        "retained_pair_share": ("retained_bonds", "atom_pairs"),
        "retained_conflict_per_pair": ("retained_conflicts", "atom_pairs"),
        "retained_conflict_per_retained": ("retained_conflicts", "retained_bonds"),
        "zero_filled_edits_per_pair": ("zero_filled_edits", "atom_pairs"),
        "zero_filled_edits_per_truth_bond": ("zero_filled_edits", "truth_bonds"),
        "truth_bonds_masked_share": ("masked_truth_bonds", "truth_bonds"),
    }
    rng = np.random.default_rng(20261128)
    reports = {}
    for (panel,), all_rows in sorted(rows.partition_by("panel", as_dict=True).items()):
        status = all_rows.group_by("status").len()
        eligible = all_rows.filter(status="eligible")
        cluster = (eligible.group_by("truth_formula").agg(pl.col(*PAIR_FIELDS).sum(), n=pl.len())
                   .sort("truth_formula").select(*PAIR_FIELDS, "n"))
        report = {"counts": dict(status.iter_rows()), "roster": len(all_rows), "qualified": len(eligible),
                  "coverage": interval(all_rows.with_columns(covered=pl.col("status") == "eligible"), "covered")}
        if len(cluster) > 0:
            totals = cluster.to_numpy()
            samples = rng.multinomial(len(totals), np.full(len(totals), 1 / len(totals)), size=2000) @ totals
            fits = {f"mean_{x}": (x, "n") for x in PAIR_FIELDS} | rates
            sum_cols = dict(zip(cluster.columns, totals.sum(axis=0), strict=True))
            draws = dict(zip(cluster.columns, samples.T, strict=True))
            report["totals"] = {k: int(v) for k, v in sum_cols.items()}
            report["metrics"] = {}
            for name, (num, den) in fits.items():
                has = draws[den] > 0
                report["metrics"][name] = ({"value": float(sum_cols[num] / sum_cols[den]),
                                             "ci95": np.quantile(draws[num][has] / draws[den][has], [.025, .975]).tolist()}
                                            if sum_cols[den] else None)
        reports[panel] = report
    return reports


def main() -> None:
    import casmi.specworld.discrete_editor as editor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs = {"align_bridge_source": receipt.file_digest(Path(editor.__file__))}
    with usage.Scope() as scope:
        result = measure(args.data, inputs)
        metrics = summarize(result)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "bridge.parquet"
    result.write_parquet(target)
    receipt.write(args.out / "bridge.json", {"metrics": metrics, "inputs": inputs,
                                              "output": receipt.file_digest(target), "usage": scope.report()})
    print(result.group_by("panel", "status").len().sort("panel", "status"), flush=True)


if __name__ == "__main__":
    main()
