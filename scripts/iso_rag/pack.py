"""Pack certified spectral donors onto a frozen candidate and acquisition slate."""
from __future__ import annotations

import argparse
import json
from functools import cache
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.data.library import STORE_FILES as STORE_FILES
from casmi.e2s.kpack import PackedSpectra, rows_id
from casmi.isoformer.library_data import SPECTRA_INPUTS
from casmi.isoformer.library_pack import (
    DONOR_COLUMNS,
    REFERENCE_COLUMNS,
    build_sidecar,
    write_sidecar,
)
from casmi.isoformer.library_pack import MAX_DONORS as MAX_DONORS
from casmi.isoformer.library_pack import _check_spectra as _check_spectra
from casmi.omni.startup import file_identity
from casmi.spectra import SpectrumStore

FORMAT = "iso-rag-input-v1"
TABLES = {
    "bags": ("bags.parquet", ("bag_id", "spectra")),
    "candidates": ("lists_s3.parquet", ("bag_id", "row", "key", "formula")),
    "drawings": ("drawings.parquet", ("row", "smiles")),
    "donors": ("donors.parquet", DONOR_COLUMNS),
    "reference_structures": ("reference_structures.parquet", REFERENCE_COLUMNS),
}


def _identified(path: Path) -> tuple[Path, tuple[int, ...]]:
    resolved = path.resolve()
    return resolved, tuple(file_identity(resolved))


def _pack_input(spec_path: Path, out: Path, fingerprint, open_store, workers: int) -> dict:
    bound = {}

    def require_current():
        for path, identity in bound.items():
            if _identified(path) != identity:
                raise ValueError(f"signed source changed while packing: {path}")

    def digest(path):
        identity = _identified(path)
        if bound.setdefault(path, identity) != identity:
            raise ValueError(f"signed source changed while packing: {path}")
        return fingerprint(*identity)

    def checked(path, expected):
        if digest(path) != expected:
            raise ValueError(f"input differs from the signed manifest: {path}")
        return path

    inputs = {"origin": digest(spec_path)}
    spec = json.loads(spec_path.read_text())
    if spec["format"] != FORMAT:
        raise ValueError("another iso-rag input format")
    root = spec_path.parent
    blocked = spec.get("blocked_fit_bags")
    if blocked is not None:
        checked(root / blocked["path"], blocked["digest"])
        inputs["blocked-fit-bags.parquet"] = blocked["digest"]
    tables = []
    for role, (binding, columns) in TABLES.items():
        table = spec["tables"][role]
        tables.append(pl.read_parquet(checked(root / table["path"], table["digest"]), columns=columns))
        inputs[binding] = table["digest"]
    dirs = {}
    for role, names in (("packed", SPECTRA_INPUTS), ("query_store", STORE_FILES), ("reference_store", STORE_FILES),
                        ("graph", ("packed.json",))):
        location = spec["stores"][role]
        path = root / location["path"]
        prefix = "spectra" if role == "packed" else role
        descriptor = ("packed.json",) if role == "packed" and (path / "packed.json").exists() else ()
        for name in (*names, *descriptor):
            checked(path / name, location["files"][name])
            inputs[f"{prefix}/{name}"] = location["files"][name]
        dirs[role] = path
    graph_rows = rows_id(dirs["graph"])
    if not isinstance(graph_rows, str) or not graph_rows.strip():
        raise ValueError("signed graph descriptor requires a nonempty rows_id")
    raw = [open_store(dirs[role].resolve(), tuple(bound[dirs[role] / name] for name in STORE_FILES))
           for role in ("query_store", "reference_store")]
    sidecar = build_sidecar(*tables, PackedSpectra.load(dirs["packed"]), *raw,
                            width=spec.get("donor_width", MAX_DONORS),
                            peak_width=spec.get("peak_width"), workers=workers)
    require_current()
    write_sidecar(out, sidecar, inputs)
    return {"bags": len(sidecar.bag_ids), "candidates": len(sidecar.candidate_keys),
            "sparse_peaks": len(sidecar.peak_keys)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True, help="signed input inventory; repeat for shards")
    parser.add_argument("--out", type=Path, action="append", required=True, help="output for the corresponding input")
    args = parser.parse_args()
    if len(args.input) != len(args.out) or len(set(p.resolve() for p in args.out)) != len(args.out):
        parser.error("provide one distinct --out per --input in the same order")

    @cache
    def fingerprint(path, identity):
        result = receipt.file_digest(path)
        if tuple(file_identity(path)) != identity:
            raise ValueError(f"signed source changed while hashing: {path}")
        return result

    @cache
    def open_store(path, _files):
        return SpectrumStore(path)

    workers = grant()
    with usage.Scope() as scope:
        shards = [{"out": str(out), **_pack_input(source, out, fingerprint, open_store, workers)}
                  for source, out in zip(args.input, args.out, strict=True)]
    result = shards[0] if len(shards) == 1 else {"shards": shards}
    if len(shards) == 1:
        result.pop("out")
    print(json.dumps(result | {"usage": scope.report()}, indent=2))


if __name__ == "__main__":
    main()
