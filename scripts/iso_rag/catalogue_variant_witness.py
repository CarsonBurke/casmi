"""Replay the predeclared exact COCONUT and ChEBI catalogue witnesses."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.data.catalogue_variants import (
    FILENAME,
    FORMAT,
    DrawingVariants,
    compare_sources,
    eligible,
    publish,
    stage_drawings,
)
from scripts.iso_rag.c1_census import checked, output, read

COCONUT = "coconut-2026-10"
IDS = [
    "CNP0556096.1", "CNP0556096.2", "CNP0557645.1", "CNP0557645.2", "CNP0557645.3", "CHEBI:94744",
]
ISOMER_ROWS = {"PHKOJKSYBBXXED": 85_980_957, "ZYZCGGRZINLQBL": 89_919_401}


def bound_primary(path: Path, isomers: Path) -> pl.DataFrame:
    # Isomer rows are formula-ordered, distinct from the catalogue parquet ordinals.
    db_rows = np.load(isomers / "db_row.npy", mmap_mode="r")
    with pq.ParquetFile(path) as file:
        ends = np.cumsum([file.metadata.row_group(i).num_rows for i in range(file.num_row_groups)])
        selected = []
        for key, row in ISOMER_ROWS.items():
            index = int(db_rows[row])
            group = int(np.searchsorted(ends, index, side="right"))
            first = int(ends[group - 1]) if group else 0
            local = index - first
            for batch in file.iter_batches(batch_size=65_536, row_groups=[group], columns=["ik14", "smiles"]):
                if local < len(batch):
                    if batch["ik14"][local].as_py() != key:
                        raise ValueError(f"row {index} no longer has the audited standard key {key}")
                    selected.append((key, batch["smiles"][local].as_py()))
                    break
                local -= len(batch)
    if len(selected) != len(ISOMER_ROWS):
        raise ValueError("an audited primary row is missing")
    return pl.DataFrame(selected, schema=["source_ik14", "primary_smiles"], orient="row")


def verify_raw_provenance(data: Path, live: DrawingVariants, expected: pl.DataFrame, resolved: pl.DataFrame) -> None:
    """Confirm each accession and its real deposited drawing ID in the complete release."""
    catalogue = live.binding["inputs"]
    chebi = checked(data / "raw/chebi/structures.tsv.gz", catalogue["chebi_structures"])
    witnesses = expected.select(
        source_ik14="ik14", source=pl.col("source").replace({COCONUT: "coconut"}),
        accession="record_id", metric_key="metric_key", smiles="smiles",
    )
    key = ["source_ik14", "metric_key", "source", "accession", "structure_id"]
    deposited = witnesses.filter(pl.col("source") == "coconut").with_columns(structure_id=pl.col("accession")).select(key)
    chebi_rows = list(witnesses.filter(pl.col("source") == "chebi").iter_rows(named=True))
    with duckdb.connect(config={"threads": 1, "memory_limit": "512MB"}) as con:
        rows = []
        for record in chebi_rows:
            compound, accession = record["accession"].removeprefix("CHEBI:"), record["accession"]
            ids = con.execute(
                """
                SELECT id FROM read_csv(?, header=true, all_varchar=true, delim='\t')
                WHERE compound_id = ? AND smiles = ? AND left(standard_inchi_key, 14) = ?
                """,
                [str(chebi), compound, record["smiles"], record["source_ik14"]],
            ).fetchall()
            if not ids:
                raise ValueError(f"the archived ChEBI witness is absent from the complete raw release: {accession}")
            rows.extend({**record, "structure_id": structure_id} for (structure_id,) in ids)
    deposited = pl.concat([deposited, pl.DataFrame(rows).select(key)])
    observed = resolved.explode("provenance", empty_as_null=False).unnest("provenance").select(key)
    if deposited.join(observed, on=key, how="anti").height:
        raise ValueError("complete release lost one or more depositing accession/drawing IDs")



def run(data: Path, audit: Path, out: Path, complete: Path | None = None) -> dict:
    db = data / "db/structures.parquet"
    first = read(audit / "manifest.json")
    db_sig = first["inputs"]["db"]
    root = audit.parent / "source-structures"
    manifest = read(checked(root / "manifest.json", first["inputs"]["structure_sources"]))
    expected = (pl.scan_parquet(output(audit, first, "exact-source-witnesses.parquet"))
                .filter(pl.col("source").is_in([COCONUT, "chebi"]), pl.col("record_id").is_in(IDS))
                .select("source", "record_id", "ik14", "smiles", "metric_key", "formula").collect())
    source = (pl.scan_parquet(output(root, manifest, "source_structures.parquet"))
              .filter(pl.col("source").is_in([COCONUT, "chebi"]), pl.col("record_id").is_in(IDS), "admissible")
              .select("source", "record_id", "ik14", "smiles", "formula").collect())
    cols = ["source", "record_id", "ik14", "smiles", "formula"]
    if (source.height != len(IDS) or source.join(expected, on=cols, how="anti").height
            or expected.height != source.height):
        raise ValueError("registered source witnesses no longer match their exact catalogue rows")
    source = eligible(source.select(
        source_ik14="ik14", source=pl.col("source").replace({COCONUT: "coconut"}),
        accession="record_id", structure_id="record_id", smiles="smiles",
    ))
    workers = min(2, grant())
    if complete is None:
        checked(db, db_sig)
        isomers = data / "e2s/isomers"
        index = read(checked(isomers / "meta.json", first["inputs"]["isomer_index"]))
        if {name: index["database"][name] for name in db_sig} != db_sig:
            raise ValueError("isomer rows index a different primary catalogue")
        source = compare_sources(source, bound_primary(db, isomers))
    else:
        source = source.with_columns(primary_smiles=pl.lit(None, dtype=pl.String))
    variants = stage_drawings(source, workers, data=data)
    exact = expected.select(source_ik14="ik14", metric_key="metric_key", formula="formula").unique()

    scope = "targeted-witness" if complete is None else "complete"
    result = {
        "inputs": {"database": db_sig, "exact_source_audit": receipt.file_digest(audit / "manifest.json"),
                   "source_ledger": first["inputs"]["structure_sources"]},
        "config": {"format": FORMAT, "scope": scope, "projected_witness_drawings": variants.height},
        "source": receipt.source_digests(),
    }
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as directory:
        stage = Path(directory) / "witness"
        stage.mkdir()
        if complete is None:
            sidecar = stage / FILENAME
            publish(sidecar, variants, result)
        else:
            sidecar = complete
            result["inputs"]["complete_release"] = receipt.file_digest(complete)
        live = DrawingVariants(sidecar, db, scope=scope, data=data)
        if live.binding["inputs"]["database"] != db_sig:
            raise ValueError("reading a different primary database from the audited catalogue")
        resolved = pl.concat([live.window(mass, ppm=1, workers=workers)
                              for mass in variants["mono"].unique().to_list()])
        result["resolved_window_drawings"] = resolved.height
        if complete is not None:
            verify_raw_provenance(data, live, expected, resolved)
        resolved = resolved.join(exact, on=exact.columns, how="semi")
        if resolved.select(exact.columns).unique().sort(exact.columns).to_dicts() != exact.sort(exact.columns).to_dicts():
            raise ValueError("precursor-window lookup did not preserve all three audited scoring identities")
        resolved.write_parquet(stage / "resolved_drawings.parquet")
        result["outputs"] = {p.name: receipt.file_digest(p) for p in stage.iterdir()}
        result["resolved_drawings"] = resolved.height
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--complete", type=Path, help="verify a complete published variant index")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        summary = run(args.data, args.audit, args.out, args.complete)
    summary["usage"] = scope.report()
    receipt.write(args.out / "manifest.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
