"""Bind direct-parent switch products to the Stage 3 fit and extend its packed graph store."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import disk, receipt, usage
from casmi.chem import formula_vector, parse_formula
from casmi.compile_cache import grant
from casmi.e2s.kgroups import records
from casmi.e2s.kpack import PackedStore, append_store
from casmi.eval.candidates import metric_keys
from casmi.molstore import MolStore, mol_cache
from scripts.analog_ctx.coverage import checked
from scripts.iso_unified.lists_s3 import GUARD, KEYS, KMINE, certifications, load_signed

SWITCH = Path("decoys/switch1.parquet")
CORPUS = Path("corpus/structures.parquet")
KEY_PATTERN = r"^[A-Z]{14}$"
PER_OWNER = 2


def bind_parent(data: Path, parent: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.Series, dict]:
    manifest_path = parent / "manifest.json"
    parent_meta = load_signed(manifest_path)
    if parent_meta["format"] != "iso-unified-lists-s3-v1" or "reach_self_parent_rows" not in parent_meta["inputs"]:
        raise ValueError("the parent must be the ancestry-certified Stage 3 fit")
    expected = parent_meta["inputs"]
    fit, veto, members, _ = certifications(data)
    if any(expected[name] != value for name, value in fit.items()):
        raise ValueError("the certified Stage 3 roster belongs to a different joint fit")
    bags_file = checked(parent / "bags.parquet", parent_meta["outputs"]["bags.parquet"])
    lists_file = checked(parent / "lists_s3.parquet", parent_meta["outputs"]["lists_s3.parquet"])
    bags = pl.read_parquet(bags_file, columns=["bag_id", "mol_id", "truth_key", "truth_formula", "split"])
    if bags.is_empty() or bags["mol_id"].n_unique() != bags.height or bags["bag_id"].n_unique() != bags.height:
        raise ValueError("the parent roster must name one fit bag per owner")
    guard_path = data / GUARD / "manifest.json"
    guard = load_signed(guard_path)
    outer_path = checked(data / GUARD / "outer-keys.parquet", guard["outputs"]["outer-keys.parquet"])
    veto = pl.concat([veto, pl.read_parquet(outer_path)["metric_key"]]).unique().drop_nulls()
    exact_path = checked(data / KEYS, guard["inputs"][str(KEYS)])
    raw_path = checked(data / CORPUS, guard["inputs"][str(CORPUS)])
    switch_info = data / SWITCH.with_suffix(".json")
    owner_path = Path(load_signed(switch_info)["inputs"]["owners"])
    source_owners = pl.read_parquet(owner_path, columns=["mol_id", "key"]).rename({"key": "route_owner_key"})
    exact = pl.read_parquet(exact_path, columns=["mol_id", "smiles", "metric_key", "formula"]).rename(
        {"smiles": "cert_smiles", "formula": "cert_formula"})
    raw = pl.read_parquet(raw_path, columns=["mol_id", "key", "smiles", "formula"]).rename(
        {"key": "raw_key", "smiles": "parent_smiles", "formula": "parent_formula"})
    parents = (bags.cast({"mol_id": pl.UInt32})
               .join(members.select(pl.col("mol_id").cast(pl.UInt32), member_formula="formula"),
                     on="mol_id", how="left", validate="1:1")
               .join(exact, on="mol_id", how="left", validate="1:1")
               .join(raw, on="mol_id", how="left", validate="1:1")
               .join(source_owners, on="mol_id", how="left", validate="1:1"))
    valid = ((pl.col("split") == "fit") & pl.col("truth_key").str.contains(KEY_PATTERN)
             & ~pl.col("truth_key").is_in(veto.implode()) & (pl.col("truth_key") == pl.col("metric_key"))
             & (pl.col("truth_formula") == pl.col("cert_formula"))
             & (pl.col("truth_formula") == pl.col("parent_formula"))
             & (pl.col("truth_formula") == pl.col("member_formula"))
             & (pl.col("parent_smiles") == pl.col("cert_smiles"))
             & (pl.col("raw_key") == pl.col("route_owner_key")))
    if not parents.select(valid.fill_null(False).all()).item():
        raise ValueError("a Stage 3 owner is not the exact jointly guarded switch parent")
    parents = parents.select("bag_id", pl.col("mol_id").cast(pl.Int64), "truth_key", "truth_formula", "parent_smiles")
    existing = pl.read_parquet(lists_file, columns=["bag_id", "key"])
    inputs = fit | {"parent_manifest": receipt.file_digest(manifest_path), "parent_bags": parent_meta["outputs"]["bags.parquet"],
                    "parent_lists": parent_meta["outputs"]["lists_s3.parquet"], "guard": receipt.file_digest(guard_path),
                    "outer_keys": guard["outputs"]["outer-keys.parquet"], "exact_parent_rows": guard["inputs"][str(KEYS)],
                    "corpus_parent_rows": guard["inputs"][str(CORPUS)], "switch_protocol": receipt.file_digest(switch_info),
                    "switch_owners": receipt.file_digest(owner_path)}
    return parents, existing, veto, inputs


def base_spellings(data: Path, binding: dict, smiles: pl.Series) -> pl.DataFrame:
    """Look up packed drawings by exact spelling and exclude ambiguous row aliases."""
    kmine = data / KMINE
    base = checked(kmine / "smiles.parquet", binding["packed_base_spellings"])
    pool = checked(kmine / "pool.parquet", binding["kmine_pool"])
    sources = pl.concat([pl.scan_parquet(path).select("row", "smiles") for path in (base, pool)])
    wanted = (sources.join(smiles.unique().to_frame().lazy(), on="smiles", how="semi")
              .filter(pl.col("row") >= 0).select("row").unique().collect(engine="streaming"))
    return (sources.join(wanted.lazy(), on="row", how="semi").drop_nulls().unique()
            .filter(pl.len().over("row") == 1).sort("row").unique("smiles", keep="first", maintain_order=True)
            .rename({"row": "base_row"}).collect(engine="streaming"))


def full_formula_matches(store: MolStore, rows: np.ndarray, formulas: pl.Series) -> np.ndarray:
    """Verify the first fragment covers the entire drawing and has the requested element counts."""
    if not len(rows):
        return np.zeros(0, bool)
    if int(rows.min()) < 0 or int(rows.max()) >= len(store):
        raise ValueError("a switch drawing references an out-of-range physical record")
    first = store.frag_off[rows]
    good = (store.status[rows] < 2) & (first < store.frag_off[rows + 1])
    idx = np.flatnonzero(good)
    if not len(idx):
        return good
    sizes = store.atom_off[rows + 1] - store.atom_off[rows]
    lo, hi = (np.right_shift(np.uint64(0xffffffffffffffff), (64 - np.clip(sizes[idx] - shift, 0, 64)).astype(np.uint64))
              for shift in (0, 64))
    vectors = {f: formula_vector(parse_formula(f)) for f in formulas.gather(idx).unique()}
    expected = np.stack([vectors[f] for f in formulas.gather(idx)])
    frag_lo, frag_hi = store.frag_lo[first[idx]], store.frag_hi[first[idx]]
    at = store.formula_off[rows[idx]] + store.frag_formula[first[idx]]
    values = store.formulas[at]
    good[idx] = (frag_lo == lo) & (frag_hi == hi) & np.all(values == expected, axis=1)
    return good


def select_switch(products: pl.DataFrame, existing: pl.DataFrame, veto: pl.Series, key_for, geometry_for) -> tuple[pl.DataFrame, dict]:
    """Resolve only as many ranked drawings as each owner needs to fill two distinct edit slots."""
    remaining = products.sort(["mol_id", "base_row", "switch_row"], nulls_last=True)
    selected = None
    examined = unavailable_geometry = excluded_keys = 0
    while not remaining.is_empty():
        if selected is None:
            pending = remaining.group_by("mol_id", maintain_order=True).head(PER_OWNER)
        else:
            pending = (remaining.join(selected.group_by("mol_id").len(), on="mol_id", how="left", maintain_order="left")
                       .filter(pl.col("switch_row").cum_count().over("mol_id") <= PER_OWNER - pl.col("len").fill_null(0))
                       .drop("len"))
        if pending.is_empty():
            break
        remaining = remaining.join(pending.select("switch_row"), on="switch_row", how="anti", maintain_order="left")
        examined += pending.height
        pending = pending.select(products.columns).join(key_for(pending["smiles"].unique()), on="smiles", validate="m:1", maintain_order="left")
        valid = pending.filter(pl.col("key").str.contains(KEY_PATTERN) & ~pl.col("key").is_in(veto.implode())
                               & (pl.col("key") != pl.col("truth_key"))
                               & (pl.col("source_key").is_null() | (pl.col("key") == pl.col("source_key"))))
        valid = valid.join(existing, on=["bag_id", "key"], how="anti", maintain_order="left")
        if selected is not None:
            valid = valid.join(selected.select("bag_id", "key"), on=["bag_id", "key"], how="anti", maintain_order="left")
        excluded_keys += pending.height - valid.height
        usable = geometry_for(valid)
        unavailable_geometry += valid.height - usable.height
        usable = usable.unique(["mol_id", "key"], keep="first", maintain_order=True)
        selected = usable if selected is None else pl.concat([selected, usable])
    if selected is None or selected.is_empty():
        raise ValueError("no eligible new direct-parent switch products have physical records")
    return selected, {"examined": examined, "excluded_keys": excluded_keys, "unavailable_geometry": unavailable_geometry}


def physical_files(path: Path) -> dict[str, list[int]]:
    """Snapshot the store's physical files without reading the unchanged packed prefix."""
    result = {}
    for f in sorted(path.iterdir()):
        if not f.is_file() or f.is_symlink():
            raise ValueError(f"packed source requires a private regular file: {f}")
        st = f.stat()
        result[f.name] = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    return result


def build(data: Path, parent: Path, out: Path, final: Path, workers: int) -> dict:
    parents, existing, veto, inputs = bind_parent(data, parent)
    parent_meta = load_signed(parent / "manifest.json")
    expected = parent_meta["inputs"]
    if inputs["parent_manifest"] != receipt.file_digest(parent / "manifest.json"):
        raise ValueError("the certified Stage 3 manifest changed during the build")
    store_path = data / KMINE / "packed"
    store_meta = load_signed(checked(store_path / "packed.json", expected["packed_graph"]))
    if Path(parent_meta["stores"]["packed"]).resolve() != store_path.resolve() or store_meta != parent_meta["stores"]["packed_meta"]:
        raise ValueError("the certified Stage 3 roster belongs to a different packed row space")
    if not store_meta.get("rows_id") or not store_meta.get("formulas_sorted_by_mass"):
        raise ValueError("the packed prefix lacks a row generation or sorted formulas")
    snapshot = physical_files(store_path)
    base = PackedStore(store_path)
    if len(base) != store_meta["molecules"]:
        raise ValueError("the parent packed metadata and physical row count disagree")
    switch = checked(data / SWITCH, expected["switch_parent_rows"])
    products = (pl.scan_parquet(switch, row_index_name="switch_row")
                .select("switch_row", pl.col("mol_id").cast(pl.Int64), "formula", "smiles", "same_formula", source_key="key")
                .filter(pl.col("same_formula") & pl.col("smiles").is_not_null())
                .join(parents.lazy(), on="mol_id", validate="m:1")
                .filter(pl.col("formula") == pl.col("truth_formula")).drop("same_formula", "truth_formula")
                .collect(engine="streaming"))
    spelling = base_spellings(data, expected, products["smiles"])
    products = products.join(spelling, on="smiles", how="left", validate="m:1")
    cache = mol_cache()

    def geometry_for(valid: pl.DataFrame) -> pl.DataFrame:
        existing = valid.filter(pl.col("base_row").is_not_null())
        existing = (existing.filter(full_formula_matches(base, existing["base_row"].to_numpy(), existing["formula"]))
                    .with_columns(cache_row=pl.lit(None, pl.Int64)))
        new = valid.filter(pl.col("base_row").is_null())
        if new.is_empty():
            return existing
        mapping = records(new["smiles"], workers).rename({"idx": "cache_row"})
        new = new.join(mapping, on="smiles", validate="m:1").filter(pl.col("cache_row") >= 0)
        store = MolStore(cache)
        rows = new["cache_row"].to_numpy()
        new = new.filter((store.status[rows] < 2) & (store.frag_off[rows + 1] > store.frag_off[rows]))
        return pl.concat([existing, new]).sort("mol_id", "base_row", "switch_row", nulls_last=True)

    selected, stats = select_switch(products, existing, veto, lambda s: metric_keys(s.to_list(), workers), geometry_for)
    packed = out / "packed"
    disk.clone(store_path, packed)
    new = selected.filter(pl.col("cache_row").is_not_null()).select("smiles", "cache_row").unique().sort("cache_row")
    if new["cache_row"].n_unique() != new.height:
        raise ValueError("multiple switch spellings alias one molecule cache row")
    append_stats = []
    if not new.is_empty():
        projected = append_store(packed, MolStore(cache), new["cache_row"].to_numpy(), threads=min(workers, 4),
                                 block=8 << 20, log=append_stats.append)
        if not np.array_equal(projected, np.arange(len(base), len(base) + new.height)):
            raise ValueError("switch append shifted an original packed row")
        new = new.with_columns(row=pl.Series(projected))
    else:
        new = new.with_columns(row=pl.lit(None, pl.Int64))
    selected = (selected.join(new.select("cache_row", "row"), on="cache_row", how="left", validate="m:1")
                .with_columns(row=pl.coalesce("base_row", "row")).sort("mol_id", "switch_row"))
    packed_meta = load_signed(packed / "packed.json")
    if packed_meta != store_meta | {"molecules": len(base) + new.height} or snapshot != physical_files(store_path):
        raise ValueError("the physical parent store changed while the reflink extension was built")
    if not full_formula_matches(PackedStore(packed), selected["row"].to_numpy(), selected["formula"]).all():
        raise ValueError("a switch formula differs after packing")
    edits = selected.select("mol_id", "row", "key", "formula", kind=pl.lit(4, pl.Int64), origin=pl.lit("switch1"),
                            precursor_ppm=pl.lit(None, pl.Float64), smiles="smiles")
    edits.write_parquet(out / "edits.parquet")
    selected.select("bag_id", "mol_id", "truth_key", "parent_smiles", "switch_row", "smiles", "key", "formula",
                    "row", "base_row", "cache_row").write_parquet(out / "edit-proof.parquet")
    inputs.update({name: expected[name] for name in ("switch_parent_rows", "packed_graph", "kmine_pool", "packed_base_spellings")})
    widths = edits.group_by("mol_id").len()
    return {"format": "iso-unified-switch-pack-v1", "inputs": inputs, "outputs": {
                name: receipt.file_digest(out / name) for name in ("edits.parquet", "edit-proof.parquet", "packed/packed.json")},
            "stores": {"packed": str(final / "packed"), "spectra": parent_meta["stores"]["spectra"], "packed_meta": packed_meta,
                       "parent_packed": str(store_path), "parent_packed_meta": store_meta,
                       "molecule_cache": str(cache.root), "molecule_cache_generation": cache.generation()},
            "physical_prefix": snapshot, "packed_files": physical_files(packed), "stats": stats | {
                "eligible_parents": parents.height, "switch_opportunities": products.height, "edits": edits.height,
                "parents_with_one": widths.filter(pl.col("len") == 1).height,
                "parents_with_two": widths.filter(pl.col("len") == PER_OWNER).height,
                "reused_edit_rows": selected["base_row"].len() - selected["base_row"].null_count(),
                "appended_packed_rows": new.height, "append": append_stats}, "sources": receipt.source_digests() | {
                    "scripts.iso_unified.lists_s3": receipt.file_digest(Path(__file__).with_name("lists_s3.py"))["sha256"]}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    final = args.out.resolve()
    if final.exists():
        raise FileExistsError(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".switch-pack-", dir=final.parent) as tmp:
        stage = Path(tmp) / "pack"
        stage.mkdir()
        with usage.Scope() as scope:
            manifest = build(args.data.resolve(), args.parent.resolve(), stage, final, min(8, grant()))
        manifest["usage"] = scope.report()
        receipt.write(stage / "manifest.json", manifest)
        stage.rename(final)
    print(json.dumps(manifest["stats"], indent=2), flush=True)


if __name__ == "__main__":
    main()
