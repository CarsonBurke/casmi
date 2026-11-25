"""Test the actual sampled zero-delta edit actions for held exact products."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.cache import CACHE
from casmi.chem import hill, metric_key, parse_formula
from casmi.compile_cache import grant
from casmi.generate.site_actions import apply_action
from casmi.generate.switch import Graph, _apply, skeleton_hash, to_smiles
from scripts.editproposer.features import Graphs
from scripts.editproposer.guard import ATLAS, C3, H1, SIM, W1, input_path, output_path
from scripts.editproposer.pack import require_role


def held_targets(data: Path) -> tuple[pl.DataFrame, dict]:
    sim_dir, c3_dir = data / SIM, data / C3
    sim_file, c3_file = sim_dir / "manifest.json", c3_dir / "panels.json"
    sim, c3 = (json.loads(p.read_text()) for p in (sim_file, c3_file))
    files = {
        "sim_guard": sim_file, "c3_guard": c3_file, "atlas": input_path(data, sim, ATLAS),
        "keys": output_path(sim_dir, sim, "outer-keys.parquet"),
        "c3_keys": output_path(c3_dir, c3, "guard_keys.parquet"),
        "c3_labels": output_path(c3_dir, c3, "truths.parquet"),
        "w1_labels": input_path(data, sim, W1), "h1_labels": input_path(data, sim, H1),
    }
    atlas = pl.read_parquet(files["atlas"], columns=["mol_id", "key", "metric_key", "smiles", "formula"])
    keys = pl.concat([pl.read_parquet(files["keys"])["metric_key"],
                      pl.read_parquet(files["c3_keys"])["mkey"].rename("metric_key")]).unique()
    held = atlas.filter(pl.col("metric_key").is_in(keys.implode()) | pl.col("key").is_in(keys.implode()))
    targets = [
        held.select("formula", "smiles", "metric_key").with_columns(held_set=pl.lit("registered_corpus")),
        pl.read_parquet(files["c3_labels"]).select("formula", "smiles", metric_key=pl.col("mkey"), held_set=pl.col("pool")),
        pl.read_parquet(files["w1_labels"]).select("formula", "smiles", metric_key=pl.col("key"), held_set=pl.lit("w1")),
        pl.read_parquet(files["h1_labels"]).select(
            "formula", smiles=pl.col("drawing"), metric_key=pl.col("key"), held_set=pl.lit("h1"),
        ),
    ]
    return pl.concat(targets).drop_nulls().unique(), files


def topology(store: Graphs, drawing: str) -> Graph:
    """The atom skeleton used for screening does not require neutral bond orders."""
    row = store.drawn_rows[drawing]
    start, stop = store.drawn["atom_off"][row:row + 2]
    lo, hi = store.drawn["bond_off"][row:row + 2]
    atoms = store.drawn["atom"][start:stop]
    if len(atoms) < 2:
        raise ValueError("a same-formula protected drawing lacks an atom graph")
    src, dst = store.drawn["bond"][lo:hi].T
    bonds = np.zeros((len(atoms), len(atoms)), dtype=np.int8)
    bonds[src, dst] = bonds[dst, src] = 1
    return Graph(atoms[:, 0], atoms[:, 2], bonds)


def heavy_formulas(rows: pl.DataFrame) -> pl.DataFrame:
    def heavy(formula: str) -> str:
        counts = parse_formula(formula)
        counts.pop("H", None)
        return hill(counts)

    forms = rows["formula"].unique().to_list()
    keys = {f: heavy(f) for f in forms}
    return rows.with_columns(pl.col("formula").replace_strict(keys).alias("heavy_formula"))


@njit(cache=True)
def sampled_skeletons(element, hs, bonds, actions):
    out = np.empty(len(actions), dtype=np.uint64)
    tb, th = np.empty_like(bonds), np.empty_like(hs)
    for i in range(len(actions)):
        op, a, b, c, d = actions[i]
        if op != 0 or not _apply(bonds, hs, a, b, c, d, tb, th):
            raise ValueError("fit pack contains an action outside its legal menu")
        out[i] = skeleton_hash(element, th, tb)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if CACHE.parent.resolve() != (args.data / "cache").resolve():
        p.error("set CASMI_CACHE_ROOT to the shared data/cache")
    manifest = args.train / "pack.json"
    pair_path, pack_path = (args.train / name for name in ("pairs.parquet", "train.npz"))
    binding = json.loads(manifest.read_text())
    for path in (pair_path, pack_path):
        require_role(path, binding)
    with usage.Scope() as scope:
        targets, inputs = held_targets(args.data)
        pairs = (pl.read_parquet(pair_path).with_row_index("case")
                 .join(pl.read_parquet(inputs["atlas"], columns=["mol_id", "formula", "smiles"])
                       .rename({"mol_id": "parent_id", "smiles": "parent"}), on="parent_id", validate="m:1"))
        overlap = heavy_formulas(pairs).join(heavy_formulas(targets), on="heavy_formula", how="inner").sort(
            "case", "metric_key", "smiles",
        )
        found = []
        if len(overlap):
            drawings = pl.concat([overlap["parent"], overlap["smiles"]]).unique().sort()
            cache = Graphs(drawings, CACHE, grant())
            with np.load(pack_path, allow_pickle=False) as data:
                valid, packed = data["action_valid"], data["actions"]
            fingerprints = {}
            for drawing in overlap["smiles"].unique():
                g = topology(cache, drawing)
                fingerprints[drawing] = int(skeleton_hash(g.element, g.hs, g.bonds))
            exact_drawings = {}
            for group in overlap.partition_by("case", maintain_order=True):
                case = group.item(0, "case")
                parent = cache.open(group.item(0, "parent"))
                if parent is None:
                    raise ValueError("an active fitted parent lost its graph")
                g = parent[0]
                needed = {}
                for row in group.iter_rows(named=True):
                    needed.setdefault(fingerprints[row["smiles"]], set()).add((row["metric_key"], row["held_set"]))
                slots = np.flatnonzero(valid[case])
                spectra = sampled_skeletons(g.element, g.hs, g.bonds, packed[case, slots])
                for slot, tag in zip(slots, spectra, strict=True):
                    hit = needed.get(int(tag))
                    if not hit:
                        continue
                    product = apply_action(g, packed[case, slot])
                    if product is None or (drawing := to_smiles(product)) is None:
                        continue
                    if drawing not in exact_drawings:
                        exact_drawings[drawing] = metric_key(drawing)
                    for key, panel in sorted(hit):
                        if exact_drawings[drawing] == key:
                            found.append({"case": case, "slot": int(slot), "key": key, "held_set": panel})
        inputs.update(train_manifest=manifest, train_pack=pack_path, pair_sidecar=pair_path)
        report = {
            "binding": receipt.receipt(inputs, {"tested": "all fitted sampled actions at each shared heavy-element composition"}),
            "fit_cases": len(pairs), "compared_cases": overlap["case"].n_unique(),
            "comparisons": len(overlap), "known_held_targets": len(targets),
            "comparisons_by_source": overlap.group_by("held_set").len().sort("held_set").to_dicts(),
            "matches": found,
        }
    report["usage"] = scope.report()
    receipt.write(args.out, report)
    print(json.dumps({k: v for k, v in report.items() if k != "binding"}, indent=2), flush=True)
    if found:
        raise ValueError("one or more fitted actions emit a held metric key")


if __name__ == "__main__":
    main()
