"""Project local allowed structure releases into a signed coverage-audit ledger."""

from __future__ import annotations

import argparse
import gzip
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import polars as pl
import pyarrow as pa
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.data.structure_db import ALLOWED, MAX_MASS, MIN_MASS

CURATED = ("chebi", "hmdb", "lipidmaps", "npatlas")
RAW_RELEASES = {
    "coconut-2026-10": Path("coconut/coconut_csv-10-2026.csv"),
    "coconut-2026-11": Path("coconut/coconut_csv_lite-11-2026.zip"),
    "lotus": Path("lotus/260413_frozen_metadata.csv.gz"),
}
LIPIDMAPS_RELEASE = "lipidmaps-2026-11-24"
LIPIDMAPS_INPUT = Path("lipidmaps/lipidmaps_ids_cc0-2026-11-24.tsv")
CURATED_RAW = {
    "chebi": ("chebi/structures.tsv.gz", "chebi/compounds.tsv.gz"),
    "hmdb": ("hmdb/structures.zip",),
    "lipidmaps": ("lipidmaps/LMSD.sdf.zip",),
    "npatlas": ("npatlas/NPAtlas_download.tsv",),
}
COCONUT_COLUMNS = {
    "identifier": "record_id",
    "canonical_smiles": "smiles",
    "standard_inchi_key": "ik14",
    "molecular_formula": "formula",
    "exact_molecular_weight": "mono",
}
LOTUS_COLUMNS = {
    "structure_wikidata": "record_id",
    "structure_smiles_2D": "smiles",
    "structure_inchikey": "ik14",
    "structure_molecular_formula": "formula",
    "structure_exact_mass": "mono",
}
TEXT_COLUMNS = ("source", "record_id", "smiles", "ik14", "metric_key", "formula")
SCHEMA = pa.schema([*(pa.field(name, pa.large_string()) for name in TEXT_COLUMNS),
                    pa.field("mono", pa.float64()), pa.field("admissible", pa.bool_())])
OUTPUT = "source_structures.parquet"
STANDARD_KEY = r"^([A-Z]{14})(?:-[A-Z]{10}-[A-Z])?$"


@contextmanager
def csv_stream(path: Path):
    """Open the sole CSV member in a release archive without storing an inflated copy."""
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            names = [member for member in archive.infolist()
                     if not member.is_dir() and member.filename.lower().endswith(".csv")]
            if len(names) != 1:
                raise ValueError(f"{path}: expected one CSV release member")
            with archive.open(names[0]) as stream:
                yield stream
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as stream:
            yield stream


def admitted() -> pl.Expr:
    """The shared catalogue's mass, neutral-formula and drawing admission."""
    return (
        pl.col("mono").is_between(MIN_MASS, MAX_MASS) & pl.col("formula").str.starts_with("C")
        & (pl.col("formula").str.replace_all(ALLOWED, "") == "")
        & (pl.col("smiles").str.len_chars() > 0) & ~pl.col("smiles").str.contains(".", literal=True)
        & ~pl.col("smiles").str.contains(r"\[[0-9]+[A-Z]")
    ).fill_null(False)


def raw_batches(source: str, path: Path):
    """Keep source accession and drawings together, without transferring deposited keys to the metric."""
    columns = LOTUS_COLUMNS if source == "lotus" else COCONUT_COLUMNS
    with csv_stream(path) as stream:
        reader = arrow_csv.open_csv(
            stream, read_options=arrow_csv.ReadOptions(block_size=8 * 1024**2),
            parse_options=arrow_csv.ParseOptions(newlines_in_values=True),
            convert_options=arrow_csv.ConvertOptions(
                include_columns=list(columns), column_types={name: pa.string() for name in columns},
                strings_can_be_null=True,
            ),
        )
        for batch in reader:
            frame = pl.from_arrow(batch).rename(columns).with_columns(
                source=pl.lit(source), ik14=pl.col("ik14").str.extract(STANDARD_KEY),
                mono=pl.col("mono").cast(pl.Float64, strict=False), metric_key=pl.lit(None, dtype=pl.String),
            )
            yield frame.with_columns(admissible=admitted()).select(SCHEMA.names)


def curated_batches(source: str, path: Path):
    columns = [name if name != "record_id" else "source_id" for name in SCHEMA.names if name != "source"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32_768, columns=columns):
        frame = pl.from_arrow(batch).rename({"source_id": "record_id"})
        yield frame.with_columns(source=pl.lit(source)).select(SCHEMA.names)


def lipidmaps_current(path: Path, archived: Path) -> pl.DataFrame:
    # The release omits formula and mass. Reuse descriptor and key annotations only
    # on exact drawing matches, then ask the shared chemistry caches for new ones.
    from casmi.compile_cache import grant
    from casmi.data.corpus import build_structures

    frame = pl.read_csv(
        path, separator="\t", quote_char=None, infer_schema=False, columns=["lm_id", "inchi_key", "smiles"],
    ).select(record_id="lm_id", ik14=pl.col("inchi_key").str.extract(STANDARD_KEY), smiles="smiles")
    descriptors = ["metric_key", "formula", "mono"]
    known = pl.read_parquet(archived, columns=["smiles", *descriptors]).drop_nulls("smiles").unique()
    new = (frame.select("smiles").drop_nulls().unique().join(known.select("smiles"), on="smiles", how="anti")
           .rename({"smiles": "normalized_smiles"}))
    if new.height:
        derived = build_structures(new, max(1, min(2, grant()))).select(
            smiles="normalized_smiles", metric_key="key", formula="formula", mono="mass",
        )
        known = pl.concat([known, derived])
    return (frame.join(known, on="smiles", how="left", validate="m:1")
            .with_columns(source=pl.lit(LIPIDMAPS_RELEASE), admissible=admitted()).select(SCHEMA.names))


def pubchem_snapshot(data: Path) -> dict:
    """Reference the already ingested accession ledger without copying tens of millions of rows."""
    database = data / "db/structures.parquet"
    index_path = data / "e2s/isomers/meta.json"
    inputs = [data / "raw/pubchem" / name for name in ("CID-InChI-Key.gz", "CID-SMILES.gz", "CID-Mass.gz")]
    return {
        "accession_projection": ["cid", "ik14", "formula", "smiles", "in_pubchem"],
        "structures": {"path": str(database), **receipt.file_digest(database)},
        "current_index": {"path": str(index_path), **receipt.file_digest(index_path)},
        "local_raw_file_metadata": [{"path": str(path), "bytes": (stat := path.stat()).st_size,
                                     "mtime_ns": stat.st_mtime_ns} for path in inputs],
        "scope": "PubChem accessions admitted by the built catalogue; raw file stats identify the staged downloads",
    }


def build(data: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    raw = data / "raw"
    raw_inputs = {name: raw / path for name, path in RAW_RELEASES.items()}
    lipid_input = raw / LIPIDMAPS_INPUT
    curated_inputs = {name: data / "db/external" / f"{name}.parquet" for name in CURATED}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".source-structures-") as temp, usage.Scope() as scope:
        stage = Path(temp) / "result"
        stage.mkdir()
        ledger = stage / OUTPUT
        with pq.ParquetWriter(ledger, SCHEMA, compression="zstd", write_statistics=True) as writer:
            for paths, batches in ((raw_inputs, raw_batches), (curated_inputs, curated_batches)):
                for source, path in paths.items():
                    for frame in batches(source, path):
                        writer.write_table(frame.to_arrow().cast(SCHEMA))
            writer.write_table(lipidmaps_current(lipid_input, curated_inputs["lipidmaps"]).to_arrow().cast(SCHEMA))
        counts = (pl.scan_parquet(ledger).group_by("source").agg(
            records=pl.len(), admissible=pl.col("admissible").sum(),
            accessions=pl.col("record_id").drop_nulls().n_unique(),
            standard_keys=pl.col("ik14").filter(pl.col("admissible")).drop_nulls().n_unique(),
            metric_keys=pl.col("metric_key").filter(pl.col("admissible")).drop_nulls().n_unique(),
        ).sort("source").collect(engine="streaming").to_dicts())
        if {row["source"] for row in counts} != set(raw_inputs) | set(curated_inputs) | {LIPIDMAPS_RELEASE}:
            raise ValueError("a required release yielded no source records")
        inputs = {name: {"path": str(path), **receipt.file_digest(path)}
                  for name, path in (raw_inputs | curated_inputs | {LIPIDMAPS_RELEASE: lipid_input}).items()}
        report = {
            "format": "iso-rag-source-structures-v1",
            "inputs": inputs,
            "curated_raw": {name: [{"path": str(raw / path), **receipt.file_digest(raw / path)}
                                   for path in paths] for name, paths in CURATED_RAW.items()},
            "pubchem_snapshot": pubchem_snapshot(data),
            "counts": counts,
            "config": {
                "admissibility": "legacy catalogue mass, formula, elements, single-component and isotope rules",
                "row_unit": "raw source occurrence or archived curated accession",
                "metric_keys": "archived curated metric keys; COCONUT and LOTUS need exact key projection",
            },
            "outputs": {OUTPUT: receipt.file_digest(ledger)},
            "source": receipt.source_digests(),
            "usage": scope.report(),
        }
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.data.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
