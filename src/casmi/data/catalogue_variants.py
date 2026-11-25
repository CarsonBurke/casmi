"""Curated scoring identities omitted by the standard-key catalogue representatives."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import receipt
from casmi.cache import CACHE, cached_values
from casmi.chem import MetricKeys
from casmi.data.corpus import _INFO, INFO_CACHE, _structure_infos
from casmi.data.structure_db import ALLOWED, MAX_MASS, MIN_MASS

FILENAME = "drawing_variants.parquet"
FORMAT = "casmi-catalogue-drawing-variants-v2"
METADATA = b"casmi.catalogue.drawing_variants"
SOURCE_FIELDS = ("source_ik14", "source", "accession", "structure_id", "smiles")


def source_drawings(con: duckdb.DuckDBPyConnection, coconut: Path, chebi: Path, compounds: Path) -> pl.DataFrame:
    """Read pre-collapse source drawing rows. ChEBI's nondefault structures are eligible too."""
    return con.execute(
        """
        SELECT left(standard_inchi_key, 14) AS source_ik14, 'coconut' AS source,
               identifier AS accession, identifier AS structure_id, canonical_smiles AS smiles
          FROM read_csv(?, header=true, all_varchar=true)
        UNION ALL
        SELECT left(s.standard_inchi_key, 14), 'chebi', coalesce(c.chebi_accession, 'CHEBI:' || s.compound_id),
               s.id, s.smiles
          FROM read_csv(?, header=true, all_varchar=true, delim='\t') s
          LEFT JOIN read_csv(?, header=true, all_varchar=true, delim='\t') c ON s.compound_id = c.id
        """,
        [str(coconut), str(chebi), str(compounds)],
    ).pl()


def eligible(rows: pl.DataFrame) -> pl.DataFrame:
    """Drop incompatible source rows before opening the molecular-key cache."""
    return rows.select(SOURCE_FIELDS).filter(
        pl.col("source_ik14").str.contains(r"^[A-Z]{14}$"),
        pl.col("source").is_in(["coconut", "chebi"]),
        pl.col("accession").str.len_bytes() > 0,
        pl.col("structure_id").str.len_bytes() > 0,
        pl.col("smiles").str.len_bytes() > 0,
        ~pl.col("smiles").str.contains(".", literal=True),
        ~pl.col("smiles").str.contains(r"\[[0-9]+[A-Z]"),
    ).unique()


def primary_drawings(con: duckdb.DuckDBPyConnection, db: Path, rows: pl.DataFrame) -> pl.DataFrame:
    """Read indexed representatives for the source standard keys."""
    wanted = rows.select("source_ik14").unique()
    con.register("variant_source_drawings", wanted.to_arrow())
    try:
        return con.execute(
            """
            SELECT d.ik14 AS source_ik14, d.smiles AS primary_smiles
              FROM read_parquet(?) d
              JOIN variant_source_drawings s ON d.ik14 = s.source_ik14
            """,
            [str(db)],
        ).pl()
    finally:
        con.unregister("variant_source_drawings")


def compare_sources(rows: pl.DataFrame, primary: pl.DataFrame) -> pl.DataFrame:
    """Witness spellings absent as drawn, with their same-standard-key base representatives."""
    return (rows.join(primary, on="source_ik14", how="left", validate="m:1")
            .filter((pl.col("smiles") != pl.col("primary_smiles")).fill_null(True)))


def cache_directory(data: Path | None) -> Path:
    """Reuse the selected data root's chemistry cache or the process override."""
    override = os.environ.get("CASMI_CACHE_ROOT")
    if override:
        return Path(override) / CACHE.name
    return CACHE if data is None else data / "cache" / CACHE.name


def stage_drawings(rows: pl.DataFrame, workers: int, *, data: Path | None = None) -> pl.DataFrame:
    """Stage each physical drawing before computing any tautomer-canonical keys."""
    spelling = rows["smiles"].unique().sort()
    descriptors = []
    info_cache = cache_directory(data) / INFO_CACHE.name
    for first in range(0, len(spelling), 65_536):
        batch = spelling.slice(first, 65_536).to_list()
        info = cached_values(info_cache, batch, _structure_infos, _INFO, workers, chunk=256)
        descriptors.append(info.select("smiles", "formula", "mass", "charge"))
    info = pl.concat(descriptors) if descriptors else pl.DataFrame(
        schema={"smiles": pl.String, "formula": pl.String, "mass": pl.Float64, "charge": pl.Int64}
    )
    admissible = info.filter(
        pl.col("mass").is_between(MIN_MASS, MAX_MASS),
        pl.col("formula").str.starts_with("C"),
        pl.col("formula").str.replace_all(ALLOWED, "") == "",
        pl.col("charge") == 0,
    )
    return (
        rows.join(admissible.drop("charge"), on="smiles", validate="m:1")
        .group_by("source_ik14", "smiles", "primary_smiles", "formula", "mass")
        .agg(provenance=pl.struct("source", "accession", "structure_id").unique().sort())
        .rename({"mass": "mono"}).sort("mono", "source_ik14", "smiles")
    )


def resolve_drawings(rows: pl.DataFrame, workers: int, cache: MetricKeys) -> pl.DataFrame:
    """Resolve exact scoring identities for candidates in a retrieved mass window."""
    smiles = pl.concat([rows["smiles"], rows["primary_smiles"]]).drop_nulls().unique()
    keys = pl.Series(cache.keys(smiles, workers), dtype=pl.Binary).cast(pl.String)
    keyed = pl.DataFrame({"smiles": smiles, "metric_key": keys}).with_columns(
        metric_key=pl.when(pl.col("metric_key") != "").then(pl.col("metric_key")),
    )
    groups = ["qid", "source_ik14", "metric_key"] if "qid" in rows.columns else ["source_ik14", "metric_key"]
    return (
        rows.join(keyed, on="smiles", validate="m:1").join(
            keyed.rename({"smiles": "primary_smiles", "metric_key": "primary_metric_key"}),
            on="primary_smiles", how="left", validate="m:1",
        ).filter(
            pl.col("metric_key").is_not_null(),
            (pl.col("metric_key") != pl.col("primary_metric_key")).fill_null(True),
        )
        .sort("source_ik14", "smiles")
        .group_by(groups)
        .agg(
            pl.col("smiles", "formula", "mono", "primary_metric_key", "drawing_row").first(),
            provenance=pl.col("provenance").explode(empty_as_null=False).unique().sort(),
        )
        .sort([*groups[:-2], "mono", "source_ik14", "metric_key"])
    )


def publish(path: Path, variants: pl.DataFrame, binding: dict) -> None:
    """Bind the release to its base and publish the rows and metadata in one atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = variants.to_arrow()
    metadata = table.schema.metadata or {}
    table = table.replace_schema_metadata(metadata | {METADATA: json.dumps(binding, sort_keys=True).encode()})
    with TemporaryDirectory(prefix=".drawing-variants-", dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        pq.write_table(table, stage, compression="zstd")
        stage.replace(path)


def _generation(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def build(
    con: duckdb.DuckDBPyConnection, db: Path, coconut: Path, chebi: Path, compounds: Path,
    out: Path, workers: int, *, data: Path | None = None,
) -> dict:
    inputs = {"database": db, "coconut": coconut, "chebi_structures": chebi, "chebi_compounds": compounds}
    if any(out.resolve() == path.resolve() for path in inputs.values()):
        raise ValueError("drawing variants would overwrite a catalogue input")
    before = {role: _generation(path) for role, path in inputs.items()}
    rows = eligible(source_drawings(con, coconut, chebi, compounds))
    candidates = compare_sources(rows, primary_drawings(con, db, rows))
    variants = stage_drawings(candidates, workers, data=data)
    counts = {"eligible_source_rows": rows.height, "differing_source_rows": candidates.height,
              "staged_drawings": variants.height}
    binding = receipt.receipt(inputs, {"format": FORMAT, "scope": "complete", "counts": counts})
    if before != {role: _generation(path) for role, path in inputs.items()}:
        raise ValueError("catalogue input changed during drawing variant build")
    publish(out, variants, binding)
    return binding


class DrawingVariants:
    """Alternates relative to each standard-key parent in the bound database.

    An alternate metric key may also occur under a different standard key in the
    primary database. Consumers deduplicate output slots by the competition key.
    """

    def __init__(self, path: Path, database: Path, *, scope: str = "complete", data: Path | None = None):
        with path.open("rb") as stream:
            file = pq.ParquetFile(stream)
            binding = json.loads((file.schema_arrow.metadata or {}).get(METADATA, b"{}"))
            config = binding.get("config", {})
            if config.get("format") != FORMAT:
                raise ValueError(f"{path} is not a drawing variant release")
            if config.get("scope") != scope:
                raise ValueError(f"{path} has drawing variant scope {config.get('scope')!r}, expected {scope!r}")
            if binding.get("inputs", {}).get("database") != receipt.file_digest(database):
                raise ValueError("drawing variants were built from another catalogue database")
            self._rows = pl.from_arrow(file.read()).with_row_index("drawing_row")
        self._masses = self._rows["mono"].to_numpy()
        if (not self._rows["mono"].is_sorted() or not np.isfinite(self._masses).all()
                or self._rows.select("source_ik14", "smiles").is_duplicated().any()
                or self._rows.select("source_ik14", "primary_smiles").unique()["source_ik14"].is_duplicated().any()):
            raise ValueError(f"{path} has invalid mass or identity rows")
        self.binding = binding
        self.database = database.resolve()
        self._key_cache = MetricKeys(cache_directory(data) / MetricKeys.NAME)

    def window(self, mass: float, ppm: float, *, workers: int = 1) -> pl.DataFrame:
        """Return physical drawings in the neutral precursor window with their metric keys."""
        if not np.isfinite(mass) or mass <= 0 or not np.isfinite(ppm) or ppm < 0:
            raise ValueError("a precursor window needs finite positive mass and nonnegative ppm")
        lo = np.searchsorted(self._masses, mass * (1 - ppm * 1e-6))
        hi = np.searchsorted(self._masses, mass * (1 + ppm * 1e-6), side="right")
        return resolve_drawings(self._rows.slice(int(lo), int(hi - lo)), workers, self._key_cache)

    def windows(self, queries: pl.DataFrame, ppm: float, *, workers: int = 1) -> pl.DataFrame:
        """Resolve all query windows together, reading each distinct drawing key once."""
        masses = queries["query_mass"].to_numpy()
        if (not np.isfinite(masses).all() or np.any(masses <= 0) or not np.isfinite(ppm) or ppm < 0
                or queries["qid"].null_count() or queries["qid"].is_duplicated().any()):
            raise ValueError("candidate windows need distinct qids, positive finite masses and nonnegative ppm")
        lo = np.searchsorted(self._masses, masses * (1 - ppm * 1e-6))
        hi = np.searchsorted(self._masses, masses * (1 + ppm * 1e-6), side="right")
        counts = hi - lo
        offsets = np.cumsum(counts) - counts
        rows = np.repeat(lo - offsets, counts) + np.arange(int(counts.sum()))
        query_rows = np.repeat(np.arange(len(masses)), counts)
        pairs = self._rows[rows].with_columns(queries["qid"].gather(query_rows))
        return resolve_drawings(pairs, workers, self._key_cache)
