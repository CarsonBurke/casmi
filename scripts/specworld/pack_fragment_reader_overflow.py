"""Restore exact three-cut fragment records for signed fold 0 truth drawings."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedStore, append_records, pack_store
from casmi.molstore import MAX_FRAGMENTS, MAX_K, _columns, record_from_graph
from casmi.specworld.data import check_unsealed
from casmi.structure.graph import HS, clipped, graph_cache
from scripts.specworld.lattice_batches import ordered_map
from scripts.specworld.physics_data import open_signed_fit
from scripts.specworld.union_spectrum_views import open_v4_slots


def exact_record(atoms, bonds, bond_feat):
    """Disable the store's fallback cap; the native enumerator sizes its own bound."""
    record = record_from_graph(clipped(atoms), bonds, bond_feat, atoms[:, HS], MAX_K, np.iinfo(np.int64).max)
    if record.status:
        raise ValueError("drawn graph did not produce exact three-cut membership")
    return record


def build(out: Path) -> dict:
    source = open_signed_fit(read_peak_features=False)
    native = PackedStore(source.packed)
    root = Path("data/tmp/ranker_union_20261128")
    role_dir = root / "family-routes"
    _, route = open_v4_slots(root / "formula-recipients", role_dir, 0)
    roles = require_digest(check_unsealed(role_dir / "keys.parquet"), route["roles"])
    owners = pl.read_parquet(roles, columns=["qid", "fold"]).filter(pl.col("fold") == 0)
    candidates = source.members.select(qid="mol_id", row="row").join(owners, on="qid", how="semi").select("row").unique()
    rows = candidates["row"].sort().to_numpy()
    rows = rows[native.status[rows] == 1]
    ids = pl.DataFrame({"row": rows})
    smile_path = check_unsealed(Path("data/e2s/kgroups/smiles.parquet"))
    selected = (
        pl.scan_parquet(smile_path).select("row", "smiles").join(ids.lazy(), on="row", how="semi")
        .sort("row").collect()
    )
    if not np.array_equal(selected["row"].to_numpy(), rows) or selected["smiles"].null_count():
        raise ValueError("the fold 0 overflow identities do not match the native drawing table")

    cache = graph_cache()
    workers = min(4, grant())
    graph_rows = cache.rows(selected["smiles"], workers=workers)
    graphs = cache.columns()

    def rebuild(i):
        row, graph_row = int(rows[i]), graph_rows[i]
        a, b = graphs["atom_off"][graph_row:graph_row + 2]
        u, v = graphs["bond_off"][graph_row:graph_row + 2]
        atom = graphs["atom"][a:b]
        bond = graphs["bond"][u:v]
        bfeat = graphs["bond_feat"][u:v]
        old_bond, old_bfeat = native.bond_arrays(row)
        if (not np.array_equal(native.atoms(row), clipped(atom))
                or not np.array_equal(old_bond, bond) or not np.array_equal(old_bfeat, bfeat)):
            raise ValueError(f"drawn graph changed the atom or cut-bond ordinals of native row {row}")
        record = exact_record(atom, bond, bfeat)
        old_formula, _ = native.formula_table(row)
        if len(record.frag_lo) <= MAX_FRAGMENTS or not np.array_equal(record.formulas[record.formula_mass.argmax()], old_formula[-1]):
            raise ValueError(f"exact overflow repair changed the precursor formula or failed to extend row {row}")
        return _columns([record])

    out.mkdir()
    pack = out / "packed"
    pack_store([], pack, threads=1)
    remap = append_records(
        pack, ordered_map(rebuild, range(len(rows)), workers), batch=64 << 20, threads=workers,
    )
    repaired = PackedStore(pack)
    if len(repaired) != len(rows) or np.any(repaired.status):
        raise RuntimeError("overflow pack has missing or incomplete rows")
    bridge = out / "row-map.parquet"
    ids.with_columns(exact_row=pl.Series(remap)).write_parquet(bridge)
    counts = np.diff(repaired.frag_off)
    return {
        "format": "casmi-specreader-frag-exact-overflow-v1", "fold": 0, "rows": len(rows),
        "max_fragments": int(counts.max()), "slots": int(counts.sum()), "fit": source.binding,
        "row_map": receipt.file_digest(bridge), "routes": route, "drawings": receipt.file_digest(smile_path),
        "packed": {p.name: receipt.file_identity(p) for p in pack.glob("*") if p.is_file()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = check_unsealed(parser.parse_args().out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp, usage.Scope() as scope:
        stage = Path(tmp) / "overflow"
        result = build(stage)
        receipt.write(stage / "manifest.json", result | {"usage": scope.report()})
        stage.rename(out)


if __name__ == "__main__":
    main()
