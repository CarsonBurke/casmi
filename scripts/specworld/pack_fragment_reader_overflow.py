"""Restore exact three-cut fragment records for signed V4 truth drawings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import disk, receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedStore, append_records, pack_store
from casmi.molstore import MAX_FRAGMENTS, MAX_K, _columns, record_from_graph
from casmi.specworld.data import check_unsealed
from casmi.structure.graph import HS, clipped, graph_cache
from scripts.specworld.fragment_reader_roster import FORMAT as ROSTER_FORMAT
from scripts.specworld.lattice_batches import ordered_map
from scripts.specworld.physics_data import open_signed_fit
from scripts.specworld.union_spectrum_views import open_v4_slots

ROUTE_ROOT = Path("data/tmp/ranker_union_20261128")
ROSTER_ROOT = ROUTE_ROOT / "specreader-hard-negatives/packed"
FORMAT = "casmi-specreader-frag-exact-overflow-v1"


def sealed_roster_fold(folder: Path, fold: int) -> tuple[dict, dict]:
    """Bind one child to the completed four-fold release without rehashing its tables."""
    folder = check_unsealed(folder)
    path = check_unsealed(folder.parent / "manifest.json")
    root = json.loads(path.read_text())
    parts = root.get("parts", ())
    if (root.get("format") != ROSTER_FORMAT or root.get("owners") != 240400
            or [p["fold"] for p in parts] != list(range(4))
            or sum(p["owners"] for p in parts) != root["owners"]
            or sum(p["negatives"] for p in parts) != root["negatives"]
            or fold not in range(4) or folder.name != parts[fold]["path"]):
        raise ValueError("the drawing fold is outside the complete signed V4 offer root")
    part = parts[fold]
    child = require_digest(check_unsealed(folder / "manifest.json"), part["manifest"])
    manifest = json.loads(child.read_text())
    if (manifest.get("format") != ROSTER_FORMAT or manifest.get("fold") != fold
            or manifest["owners"] != part["owners"] or manifest["negatives"] != part["negatives"]
            or root["inputs"][str(child)] != part["manifest"]
            or any(root["inputs"][str(check_unsealed(folder / name))] != manifest["outputs"][name]
                   for name in ("negatives.parquet", "owners.parquet"))):
        raise ValueError("the fold manifest disagrees with the full signed offer root")
    return root, receipt.file_digest(path)


def exact_record(atoms, bonds, bond_feat):
    """Disable the store's fallback cap; the native enumerator sizes its own bound."""
    record = record_from_graph(clipped(atoms), bonds, bond_feat, atoms[:, HS], MAX_K, np.iinfo(np.int64).max)
    if record.status:
        raise ValueError("drawn graph did not produce exact three-cut membership")
    return record


def build(out: Path, *, fold: int = 0, roster_root: Path | None = None, source=None) -> dict:
    source = open_signed_fit(read_peak_features=False) if source is None else source
    native = PackedStore(source.packed)
    role_dir = ROUTE_ROOT / "family-routes"
    if fold == 0 and roster_root is None:
        _, route = open_v4_slots(ROUTE_ROOT / "formula-recipients", role_dir, fold)
    else:
        sealed, binding = sealed_roster_fold((roster_root or ROSTER_ROOT) / f"fold-{fold}", fold)
        path = check_unsealed(role_dir / "manifest.json")
        route_manifest = json.loads(require_digest(path, sealed["inputs"][str(path)]).read_text())
        if any(route_manifest["overlap"].values()) or any(route_manifest["inherited_v4_overlap"].values()):
            raise ValueError("the complete roster routes are not family and copy closed")
        route = {"fold": fold, "roles": route_manifest["outputs"]["keys.parquet"], "roster_root": binding}
    roles = require_digest(check_unsealed(role_dir / "keys.parquet"), route["roles"])
    owners = pl.read_parquet(roles, columns=["qid", "fold"]).filter(pl.col("fold") == fold)
    candidates = source.members.select(qid="mol_id", row="row").join(owners, on="qid", how="semi").select("row").unique()
    rows = candidates["row"].sort().to_numpy()
    if (native.status[rows] > 1).any():
        raise ValueError(f"fold {fold} has an unusable signed truth drawing")
    rows = rows[native.status[rows] == 1]
    ids = pl.DataFrame({"row": rows})
    smile_path = check_unsealed(Path("data/e2s/kgroups/smiles.parquet"))
    selected = (
        pl.scan_parquet(smile_path).select("row", "smiles").join(ids.lazy(), on="row", how="semi")
        .sort("row").collect()
    )
    if not np.array_equal(selected["row"].to_numpy(), rows) or selected["smiles"].null_count():
        raise ValueError(f"the fold {fold} overflow identities do not match the native drawing table")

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

    disk.mkdir_uncompressed(out)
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
        "format": FORMAT, "fold": fold, "rows": len(rows),
        "max_fragments": int(counts.max(initial=0)), "slots": int(counts.sum()), "fit": source.binding,
        "row_map": receipt.file_digest(bridge), "routes": route, "drawings": receipt.file_digest(smile_path),
        "packed": {p.name: receipt.file_identity(p) for p in pack.glob("*") if p.is_file()},
    }


def prepare(out: Path, *, fold: int = 0, roster_root: Path | None = None, source=None) -> None:
    out = check_unsealed(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp, usage.Scope() as scope:
        stage = Path(tmp) / "overflow"
        result = build(stage, fold=fold, roster_root=roster_root, source=source)
        receipt.write(stage / "manifest.json", result | {"usage": scope.report()})
        stage.rename(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fold", type=int, choices=range(4), default=0)
    parser.add_argument("--roster-root", type=Path)
    args = parser.parse_args()
    prepare(args.out, fold=args.fold, roster_root=args.roster_root)


if __name__ == "__main__":
    main()
