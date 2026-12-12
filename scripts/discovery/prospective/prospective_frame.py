"""Bind raw competition scans before annotations. No key, formula or mass errors enter this projection."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from casmi import usage

RAW = Path("data/raw/competition/train.parquet")
TEST = RAW.with_name("test.parquet")
ROOT = Path("data/tmp/discovery_prospective_raw_20261212")
FRAME = ROOT / "frame"
VOCAB = Path("data/corpus/spectra_store/adducts.txt")
EXPECTED = {"enveda-np-examples": 1184, "enveda-180": 1153785, "gnps": 220849, "massbank": 101727}
OBSERVED = (
    "ms2_mzs",
    "ms2_normalized_intensities",
    "base_peak_intensity",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_orig",
    "collision_energy_ev",
    "collision_energy_orig_units",
)
CHUNK = 8192


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def physical_digest(path):
    """Hash only source and observed Parquet pages. Skip annotations and bind all rows.

    The lengths delimit compressed dictionary + data pages. Projected columns
    are bound to their names and physical row-group boundaries, never to their
    offsets after molecular columns whose compressed sizes can change.
    """
    pf = pq.ParquetFile(path)
    fields = ("ingest_lib", *OBSERVED)
    digest = hashlib.sha256(b"competition source projection v2")
    digest.update(pa.schema([pf.schema_arrow.field(name) for name in fields]).serialize())
    buffer = memoryview(bytearray(1 << 20))
    size = 0
    with Path(path).open("rb", buffering=0) as stream:
        for i in range(pf.num_row_groups):
            group = pf.metadata.row_group(i)
            columns = {
                group.column(j).path_in_schema.split(".")[0]: group.column(j)
                for j in range(group.num_columns)
            }
            require(len(columns) == group.num_columns, "unexpected nested columns")
            digest.update(group.num_rows.to_bytes(8, "little"))
            for name in fields:
                col = columns[name]
                begin = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
                remaining = col.total_compressed_size
                require(begin >= 4 and remaining > 0, "invalid physical parquet span")
                size += remaining
                digest.update(remaining.to_bytes(8, "little"))
                stream.seek(begin)
                while remaining:
                    n = stream.readinto(buffer[: min(remaining, len(buffer))])
                    require(n, "short acquisition page")
                    digest.update(buffer[:n])
                    remaining -= n
    return digest.hexdigest(), size


def projected(path, sources=tuple(EXPECTED), *, columns=OBSERVED):
    """Use only source IDs and the ten fields present at deployment, in physical scan order."""
    pf = pq.ParquetFile(path)
    pos = 0
    keep = pa.array(sources)
    require(set(columns) <= set(OBSERVED), "non-acquisition column requested")
    for batch in pf.iter_batches(batch_size=CHUNK, columns=["ingest_lib", *columns], use_threads=False):
        raw = np.arange(pos, pos + len(batch), dtype="<u4")
        pos += len(raw)
        match = pc.is_in(batch["ingest_lib"], value_set=keep)
        ids = raw[match.to_numpy(zero_copy_only=False)]
        if len(ids):
            yield ids, batch.filter(match)
    require(pos == pf.metadata.num_rows, "physical row count mismatch")


def _count(a, values):
    return int(np.count_nonzero(pc.fill_null(a, values).to_numpy(zero_copy_only=False)))


def signature(path, vocabulary):
    expected = tuple(EXPECTED)
    digest, size = physical_digest(path)
    counts = [Counter() for _ in expected]
    rows, origin = [], []
    start = perf_counter()
    for ids, batch in projected(path, columns=("precursor_mz", "adduct", "collision_energy_ev")):
        rows.append(ids)
        group = pc.index_in(batch["ingest_lib"], value_set=pa.array(expected)).to_numpy()
        origin.append(group.astype(np.uint8))
        mass = batch["precursor_mz"]
        flags = {
            "invalid_precursor": pc.invert(pc.and_(pc.is_finite(mass), pc.greater(mass, 0))),
            "unsupported_adduct": pc.invert(pc.is_in(batch["adduct"], value_set=vocabulary)),
            "missing_adduct": pc.is_null(batch["adduct"]),
            "missing_ce": pc.equal(pc.list_value_length(batch["collision_energy_ev"]), 0),
        }
        for i in np.unique(group):
            selected = group == i
            tally = counts[i]
            tally["total"] += int(selected.sum())
            for col, value in flags.items():
                tally[col] += _count(value.filter(selected), True)
        if len(rows) == 8:
            print("Profile", sum(map(len, rows)), size, perf_counter() - start, usage.process(), flush=True)
    return (
        dict(sha256=digest, bytes=size, counts=dict(zip(expected, counts, strict=True))),
        np.concatenate(rows),
        np.concatenate(origin),
    )


def main():
    require(not FRAME.exists(), "refusing to overwrite frame")
    schema = pq.ParquetFile(TEST).schema_arrow
    require(schema.names == ["molecule_id", "spectrum_id", *OBSERVED], "changed test schema")
    ROOT.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp) / "frame"
        stage.mkdir()
        raw = RAW.stat()
        before = sha(__file__)
        report, ids, sources = signature(RAW, pa.array(VOCAB.read_text().splitlines()))
        require(RAW.stat() == raw and before == sha(__file__), "changed source")
        require(
            {k: d["total"] for k, d in report["counts"].items()} == EXPECTED and (ids[1:] > ids[:-1]).all(),
            "unexpected roster",
        )
        ids.tofile(stage / "ids")
        sources.tofile(stage / "origin")
        report.update(
            schema="casmi.raw.frame.v1",
            producer=before,
            columns=list(OBSERVED),
            chunk=CHUNK,
            raw_bytes=raw.st_size,
            raw_mtime_ns=raw.st_mtime_ns,
            physical=sha(stage / "ids"),
            source=sha(stage / "origin"),
            vocab=sha(VOCAB),
            test_schema=hashlib.sha256(schema.remove_metadata().serialize()).hexdigest(),
            process=usage.process(),
            scope=scope.report(),
            allow_promotion=False,
        )
        (stage / "frame.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(FRAME)
    print("Frame", sha(FRAME / "frame.json"), json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
