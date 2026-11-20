"""Resolve a small synth2 shard to the exact database graphs used by the simulator."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.e2s.isomers import IsomerStore
from casmi.molstore import MolStore, mol_cache
from casmi.receipt import file_digest
from casmi.structure.graph import HS, clipped
from casmi.studies.prior import key_u64

PACK = Path("data/aligned/wpack2")
CORPUS = Path("data/denovo/corpus/corpus.parquet")
DB = Path("data/db/structures.parquet")
ISOMERS = Path("data/e2s/isomers")


def stamp(path):
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]


def sample_prior_rows(pack, present, formulas, width):
    """Nested, formula-balanced groups from existing prior offsets."""
    offsets, rows = (np.load(pack / f"f_{name}.npy", mmap_mode="r") for name in ("start", "rows"))
    order = (pl.DataFrame({"formula_id": np.flatnonzero(np.diff(offsets) >= 2)})
             .with_columns(order=pl.col("formula_id").hash(17)).sort("order", "formula_id")["formula_id"])
    selected = []
    for group in order:
        group_rows = rows[offsets[group]:offsets[group + 1]]
        # Start at a fixed offset and keep only rows with native simulated views.
        start = (group * 2654435761) % len(group_rows)
        local = np.r_[group_rows[start:], group_rows[:start]]
        use = local[present[local].any(axis=1)][:width]
        if len(use) >= 2:
            selected.append(use)
        if len(selected) == formulas:
            break
    if not selected:
        raise ValueError("No formula group has two readable simulated prior drawings")
    return np.sort(np.concatenate(selected)).astype(np.int64)


def prior_keys(pack, rows):
    """Sparse projection of aligned.pack.prior_keys, in the simulator's physical row order."""
    size = json.loads((pack / "build.json").read_text())["prior"]["corpus_rows"]
    body = (pl.scan_parquet(CORPUS).filter(~pl.col("excluded")).select(metric_key="ik14")
            .with_row_index("prior_row").filter(pl.col("prior_row").is_in(rows[rows < size].tolist()))
            .collect(engine="streaming"))
    added = (pl.read_parquet(pack / "prior_added.parquet", columns=["key"])
             .rename({"key": "metric_key"}).with_row_index("prior_row", offset=size)
             .filter(pl.col("prior_row").is_in(rows[rows >= size].tolist())))
    keys = pl.concat([body, added]).sort("prior_row")
    if not np.array_equal(keys["prior_row"].to_numpy(), rows):
        raise ValueError("The requested prior rows do not resolve to original key positions")
    if not np.array_equal(key_u64(keys["metric_key"]), np.load(pack / "prior_key.npy", mmap_mode="r")[rows]):
        raise ValueError("Corpus and evaluator-truth order disagree with the frozen prior key index")
    return keys


def graph_rows(store, selected, vectors):
    """Raw DB keys inside formula groups, with the original DB↔drawn row round trip."""
    rows = selected["prior_row"].to_numpy()
    wanted = selected.with_columns(group=pl.Series(store.groups_of(vectors[rows])))
    parts = []
    for (group,), part in wanted.group_by("group"):
        if group < 0:
            continue
        lo, hi = store.group_off[group:group + 2]
        needles = np.asarray(part["metric_key"], dtype="S14")
        candidates = np.asarray(store.ik14[lo:hi])
        hit = np.flatnonzero(np.isin(candidates, needles)) + lo
        raw = pl.DataFrame({"metric_key": store.ik14[hit].astype(str), "sid": hit, "db_row": store.db_row[hit]})
        if raw["metric_key"].is_duplicated().any():
            raise ValueError("The simulator's raw database keys must identify one drawing")
        parts.append(part.join(raw, on="metric_key", how="inner", validate="m:1").with_columns(
            formula=pl.lit(store.formula(group))))
    found = pl.concat(parts).sort("prior_row")
    if len(found) != len(selected):
        raise ValueError("A simulated prior row does not match its exact raw DB key and formula")
    if not np.array_equal(store.db_to_row[found["db_row"].to_numpy()], found["sid"].to_numpy()):
        raise ValueError("The simulator's DB-to-drawn row map disagrees with the exact key lookup")
    return found.with_columns(smiles=pl.Series(store.smiles(found["sid"].to_numpy()))).drop("group")


def assert_graphs(rows, graphs, vectors, mol=None):
    """Verify selected drawn graph bytes and, at publish, the shared molstore graph view."""
    cols = graphs.columns()
    witness = []
    have_mol = "row" in rows.columns
    for record in rows.iter_rows(named=True):
        sid = record["sid"]
        if cols["status"][sid] != 0:
            raise ValueError("A simulated prior row has no physical drawn graph")
        a = slice(cols["atom_off"][sid], cols["atom_off"][sid + 1])
        b = slice(cols["bond_off"][sid], cols["bond_off"][sid + 1])
        atoms, bonds, features = cols["atom"][a], cols["bond"][b], cols["bond_feat"][b]
        formula = np.bincount(atoms[:, 0], minlength=len(ELEMENTS))
        formula[ELEMENT_INDEX["H"]] += int(atoms[:, HS].sum())
        if not np.array_equal(formula, vectors[record["prior_row"]]):
            raise ValueError("Drawn graph formula differs from the simulator formula")
        h = hashlib.sha256()
        for values in (atoms, bonds, features):
            h.update(values.tobytes())
        witness.append(h.hexdigest())
        if have_mol:
            row = record["row"]
            graph = (clipped(atoms), bonds, features)
            shared = (mol.atoms(row), *mol.bond_arrays(row))
            if not all(np.array_equal(x, y) for x, y in zip(graph, shared, strict=True)):
                raise ValueError("Shared molstore row does not hold the simulator's physical drawing")
    return pl.Series("graph_sha256", witness, dtype=pl.String)


def inputs(synth, cache):
    graph = cache.graphs
    files = [synth / "build.json", PACK / "build.json", PACK / "index.json",
             ISOMERS / "meta.json", graph.root / "database.json"]
    arrays = [DB, CORPUS, PACK / "prior_added.parquet", PACK / "prior_key.npy", PACK / "prior_formula.npy",
              PACK / "f_start.npy", PACK / "f_rows.npy", synth / "present.npy"]
    arrays += [ISOMERS / f"{name}.npy" for name in ("db_row", "db_to_row", "ik14", "smiles_off", "smiles_heap")]
    return {
        "spectra_namespace": {"kind": "synth2", "build": file_digest(synth / "build.json")},
        "fragment_cache": cache.root.name, "cache_generation": cache.generation(), "graph_generation": graph.generation(),
        "inputs": {str(p): file_digest(p) for p in files}, "source_stamps": {str(p): stamp(p) for p in arrays},
    }


def inventory(synth, out, formulas, width):
    cache = mol_cache()
    binding = inputs(synth, cache)
    store = IsomerStore(unmasked=True)  # Resolve simulator rows. Synthetic roster applies split protection.
    graph_meta = json.loads((cache.graphs.root / "database.json").read_text())
    if store.meta["build"] != graph_meta["store_build"]:
        raise ValueError("The canonical graph store uses a different isomer DB generation")
    vectors = np.load(PACK / "prior_formula.npy", mmap_mode="r")
    present = np.load(synth / "present.npy", mmap_mode="r")
    if not len(vectors) == len(present) == json.loads((synth / "build.json").read_text())["prior_rows"]:
        raise ValueError("The simulated store and prior arrays have different row layouts")
    rows = sample_prior_rows(PACK, present, formulas, width)
    found = graph_rows(store, prior_keys(PACK, rows), vectors)
    found = found.with_columns(assert_graphs(found, cache.graphs, vectors))
    shared = cache.found(found["smiles"])
    found.write_parquet(out / "inventory.parquet")
    return {**binding, "inventory": file_digest(out / "inventory.parquet"), "rows": found.height,
            "formulas": found["formula"].n_unique(), "missing_rows": found.height - shared.height}


def publish(synth, out, workers):
    cache = mol_cache()
    binding = inputs(synth, cache)
    prior = json.loads((out / "inventory.json").read_text())
    if any(prior[k] != v for k, v in binding.items()) or file_digest(out / "inventory.parquet") != prior["inventory"]:
        raise ValueError("The source store or exact drawing inventory changed before publication")
    rows = pl.read_parquet(out / "inventory.parquet")
    exact = cache.graphs.found(rows["smiles"])
    expected = rows.join(exact, on="smiles", how="left", validate="m:1")
    if not (expected["row"] == expected["sid"]).fill_null(False).all():
        raise ValueError("A simulator spelling does not resolve to its registered graph SID")
    identity = np.load(ISOMERS / "ident.npy", mmap_mode="r")[rows["sid"].to_numpy()]
    row = cache.rows(rows["smiles"], workers=workers, chunk=8, commit_rows=512)
    rows = rows.with_columns(row=pl.Series(row), identity_row=pl.Series(identity))
    vectors = np.load(PACK / "prior_formula.npy", mmap_mode="r")
    witness = assert_graphs(rows, cache.graphs, vectors, MolStore(cache))
    if not witness.equals(rows["graph_sha256"]):
        raise ValueError("The selected physical graph bytes changed after preparation")
    rows.write_parquet(out / "drawings.parquet")
    return {**binding, "rows": rows.height, "drawings": file_digest(out / "drawings.parquet")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "publish"))
    parser.add_argument("synth2", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--formulas", type=int, default=320)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.formulas < 1 or args.width < 2 or not 1 <= args.workers <= 8:
        parser.error("Require positive formula count, at least two drawings and one to eight workers")
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        report = (inventory(args.synth2, args.out, args.formulas, args.width) if args.stage == "inventory"
                  else publish(args.synth2, args.out, args.workers))
    report.update(scope=scope.report(), main=usage.process())
    name = "inventory.json" if args.stage == "inventory" else "binding.json"
    (args.out / name).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
