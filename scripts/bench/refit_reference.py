"""Prepare clean W1 donor reference masks and reuse the served spectral index."""

from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from casmi import analogs, receipt, usage
from casmi.eval.library import c1_mirrors, library_features
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from scripts.bench.incumbent_reference import cached_morgan, load_mask, pack_morgan, tanimoto_packed

KEYS = ("qid", "ik14")
CONFIRMATION_SHA = "36e61d184bb2d7cc8ae1785b61437c55f6b028a1ea03f5647a85c869f854441a"


def index_paths(data: Path) -> tuple[Path, Path]:
    frozen = data / "tmp/bench_20261120/incumbent-reference-v1"
    index = frozen / "index"
    return frozen, index


def prepare(data: Path, out: Path) -> dict:
    split = data / "splits"
    frozen, index = index_paths(data)
    manifest = json.loads((frozen / "manifest.json").read_text())
    corpus = Path(manifest["corpus"])
    store = SpectrumStore(corpus / "spectra_store")
    usable, _ = load_mask(frozen)
    if len(usable) != len(store):
        raise ValueError("the panel guard does not address the released W1 spectra")
    names = ("queries.parquet", "train_excluded_spectra.npy", "train_excluded_mols.npy", "panel_enveda_ext_frozen.parquet")
    query_path, scans_path, owners_path, confirmation = (split / name for name in names)
    inputs = {path.name: receipt.file_digest(path) for path in (query_path, scans_path, owners_path, confirmation)}
    if inputs[confirmation.name]["sha256"] != CONFIRMATION_SHA:
        raise ValueError("the confirmation embargo changed")
    owners = pl.read_parquet(corpus / "structures.parquet", columns=["mol_id", "key", "formula"])
    ext = pl.read_parquet(confirmation, columns=["key", "formula"])
    confirmation_owners = owners.filter(
        pl.col("key").is_in(ext["key"].unique().implode()) | pl.col("formula").is_in(ext["formula"].unique().implode()),
    )["mol_id"].to_numpy()
    analogue = usable & ~np.isin(store.mol_id, confirmation_owners)
    split_scans = np.load(scans_path, allow_pickle=False)
    analogue[split_scans[split_scans < len(store)]] = False
    all_queries = read_queries(query_path).with_columns(
        pl.col("spectra").list.eval(pl.element().filter(pl.element() < len(store))),
    )
    analogue[c1_mirrors(store, all_queries, analogue)] = False
    library = analogue & ~np.isin(store.mol_id, np.load(owners_path, allow_pickle=False))
    np.save(out / "library-usable.npy", library, allow_pickle=False)
    np.save(out / "analogue-usable.npy", analogue, allow_pickle=False)
    pl.DataFrame({"mol_id": np.unique(store.mol_id[library & store.meta["high_res"].to_numpy()])}).write_parquet(
        out / "usable-library-owners.parquet",
    )
    return {
        "corpus": str(corpus), "library-meta": receipt.file_digest(store.path / "meta.parquet"),
        "queries": inputs[query_path.name], "split_inputs": inputs, "guard": receipt.file_digest(frozen / "manifest.json"),
        "index": receipt.file_digest(index / "index.json"), "reference_scans": len(store),
        "library_retained": int(library.sum()), "analogue_retained": int(analogue.sum()),
    }


def checked(path: Path, digest: dict) -> Path:
    if receipt.file_digest(path) != digest:
        raise ValueError(f"the signed W1 donor input changed: {path}")
    return path


def reference_inputs(reference: Path, mode: str) -> tuple[dict, SpectrumStore, np.ndarray]:
    bound = json.loads((reference / "manifest.json").read_text())
    root = Path(bound["corpus"]) / "spectra_store"
    checked(root / "meta.parquet", bound["library-meta"])
    name = f"{mode}-usable.npy"
    return bound, SpectrumStore(root), np.load(checked(reference / name, bound["outputs"][name]), mmap_mode="r")


def search(data: Path, reference: Path, donor_queries: Path, out: Path, workers: int) -> dict:
    bound, store, usable = reference_inputs(reference, "analogue")
    frozen, root = index_paths(data)
    checked(frozen / "manifest.json", bound["guard"])
    checked(root / "index.json", bound["index"])
    index = analogs.AnalogIndex.published(root)
    donors = pl.read_parquet(donor_queries)
    queries = donors.with_columns(exclude_mol=pl.when(pl.col("cls") != "C1").then("mol_id").otherwise(-1))
    found = analogs.search_analogs(queries, store, index, workers, rows=True,
                                  exclude_index_rows=np.flatnonzero(~usable))
    rows = found["lib_row"].to_numpy()
    if (rows < 0).any() or (rows >= len(store)).any() or not usable[rows].all():
        raise ValueError("the donor analogue search recovered a held scan")
    found.write_parquet(out / "hits.parquet")
    return {"donors": receipt.file_digest(donor_queries), "reference": receipt.file_digest(reference / "manifest.json"),
            "queries": len(donors), "hits": found.height}


def features(pool: pl.DataFrame, queries: pl.DataFrame, reference: Path, hits: pl.DataFrame, out: Path, workers: int) -> dict:
    from casmi.cache import KeyIndex
    from scripts.bench.incumbent_replay import ordered_lookup

    KeyIndex.lookup = ordered_lookup
    bound, store, usable = reference_inputs(reference, "library")
    library_rows = pool.filter(pl.col("in_library")).select(*KEYS, "lib_mol_id")
    library = library_features(library_rows, queries, store, store, usable)
    structural_owners = pl.read_parquet(Path(bound["corpus"]) / "structures.parquet", columns=["mol_id", "smiles"])
    original = analogs.morgan_fingerprints, analogs.pack_morgan, analogs.tanimoto, analogs._pool
    analogs.morgan_fingerprints = cached_morgan
    analogs.pack_morgan = pack_morgan
    analogs.tanimoto = tanimoto_packed
    analogs._pool = ThreadPoolExecutor
    try:
        structural = analogs.analog_features(pool.select(*KEYS, "smiles"), hits,
                                             structural_owners.cast({"mol_id": pl.Int64}), workers)
    finally:
        analogs.morgan_fingerprints, analogs.pack_morgan, analogs.tanimoto, analogs._pool = original
    ids = pool.select(*KEYS, "smiles")
    if not structural.select(KEYS).equals(ids.select(KEYS)):
        raise ValueError("analogue features changed the signed physical row order")
    ids.join(library, on=KEYS, how="left", validate="1:1", maintain_order="left").write_parquet(out / "library.parquet")
    ids.hstack(structural.drop(KEYS)).write_parquet(out / "analogs.parquet")
    return {"rows": len(ids), "library_rows": len(library), "analogue_hits": len(hits)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "search", "features"))
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--donors", type=Path)
    p.add_argument("--roster", type=Path)
    p.add_argument("--hits", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--part", type=int)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 9))
    a = p.parse_args()
    required = {"prepare": (), "search": ("reference", "donors"), "features": ("reference", "donors", "roster", "hits")}
    if any(getattr(a, name) is None for name in required[a.stage]):
        p.error(f"{a.stage} requires {', '.join(required[a.stage])}")
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{a.out.name}-", dir=a.out.parent) as tmp:
        stage = Path(tmp)
        with usage.Scope(whole=True) as scope:
            if a.stage == "prepare":
                result = prepare(a.data, stage)
            elif a.stage == "search":
                result = search(a.data, a.reference, a.donors, stage, a.workers)
            else:
                hits = json.loads((a.hits / "manifest.json").read_text())
                donors = receipt.file_digest(a.donors)
                reference = receipt.file_digest(a.reference / "manifest.json")
                if hits["donors"] != donors or hits["reference"] != reference:
                    raise ValueError("analogue hits were scored on a different donor or reference set")
                columns = [*KEYS, "smiles", "in_library", "lib_mol_id"]
                roster = receipt.file_digest(a.roster)
                pool = pl.scan_parquet(a.roster).select(columns)
                part = None
                if a.plan is not None:
                    plan = json.loads((a.plan / "manifest.json").read_text())
                    if (plan["roster"], plan["donors"]) != (roster, donors) or a.part is None:
                        raise ValueError("the CPU feature partition belongs to a different physical stream")
                    part = plan["parts"][a.part]
                    pool = pool.slice(part["start"], part["stop"] - part["start"])
                rows = pool.collect()
                result = features(rows, pl.read_parquet(a.donors), a.reference,
                                  pl.read_parquet(checked(a.hits / "hits.parquet", hits["outputs"]["hits.parquet"])),
                                  stage, a.workers)
                result |= {"roster": roster, "donors": donors, "reference": reference, "part": part,
                           "hits": receipt.file_digest(a.hits / "manifest.json")}
        receipt.write(stage / "manifest.json", {"format": 1, **result, "scope": scope.report(),
                                               "outputs": {x.name: receipt.file_digest(x) for x in stage.iterdir()}})
        stage.rename(a.out)


if __name__ == "__main__":
    main()
