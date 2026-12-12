"""Build immutable memory maps for the archived development and formula-only training rosters."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.bench import INCUMBENTS, RELEASE, VERSION, require_release
from casmi.cache import locked
from casmi.structure.graph import graph_cache

LISTS = Path("eval_lists/v1")
ASTRA = Path("tmp/toys_20261119/astra")
STAGE_ONE = Path("eval_v2g/ranked_v3_frag_hn_nosid.parquet")
REGISTRY = Path("tmp/hardneg_20261120/c2/draw_split")
PRIOR = Path("denovo/corpus/corpus.parquet")
PRIOR_KEYS = Path("tmp/v13/execution_root_v4/arrays")
RAW = Path("raw/competition/train.parquet")
SPECTRA = Path("corpus/spectra.parquet")
CONFIRMATION = (Path("splits/panel_enveda_ext_frozen.parquet"), Path("splits/panel_policy_fresh.parquet"))
CANDIDATE_COLS = {
    "key": "S14",
    "formula_code": np.int32,
    "sid": np.int32,
    "score_sid": np.int32,
    "drawing_id": np.int32,
    "prior_row": np.int32,
    "pool_row": np.int32,
    "written": bool,
    "predicted_formula": bool,
    "truth_formula": bool,
    **dict.fromkeys(INCUMBENTS, np.float64),
}


def iter_rows(path: Path, columns: list[str], ids: np.ndarray, batch_size: int = 1 << 17) -> Iterator[pa.RecordBatch]:
    """Project ordered physical offsets, one batch of the requested parquet row groups at a time."""
    ids = np.asarray(ids)
    pf = pq.ParquetFile(path)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids[1:] <= ids[:-1])
            or (len(ids) and (ids[0] < 0 or ids[-1] >= pf.metadata.num_rows))):
        raise ValueError(f"{path}: row IDs must be increasing, unique and in range")
    offset = 0
    for group in range(pf.num_row_groups):
        end = offset + pf.metadata.row_group(group).num_rows
        left, right = np.searchsorted(ids, [offset, end])
        if left < right:
            start = offset
            for batch in pf.iter_batches(batch_size=batch_size, row_groups=[group], columns=columns,
                                         use_threads=False):
                stop = start + len(batch)
                after = left + np.searchsorted(ids[left:right], stop)
                if after > left:
                    yield batch.take(pa.array(ids[left:after] - start))
                    left = after
                if left == right:
                    break
                start = stop
        offset = end


def take_rows(path: Path, columns: list[str], ids: np.ndarray, batch_size: int = 1 << 17) -> pa.Table:
    schema = pq.read_schema(path)
    return pa.Table.from_batches(iter_rows(path, columns, ids, batch_size),
                                 schema=pa.schema([schema.field(c) for c in columns]))


def dev_queries(data: Path, panel: Path | None) -> pl.DataFrame:
    queries = pl.read_parquet(data / LISTS / "queries.parquet").select(
        "qid", "mol_id", "pool", "cls", pl.col("spectra").cast(pl.List(pl.UInt32)),
        pl.col("key").alias("truth_key"),
        pl.col("formula").alias("truth_formula"), pl.col("w1_formula").alias("formula"),
    )
    if panel is None:
        queries = queries.with_columns(panel=pl.lit("historical"), stratum=pl.col("pool") + "/" + pl.col("cls"))
    else:
        selected = pl.read_parquet(panel).select("qid", "panel", "stratum")
        queries = queries.join(selected, on="qid", how="inner", validate="1:1")
        if len(queries) != len(selected):
            raise ValueError("panel contains unknown qids")
    return queries.sort("qid").with_columns(query_id=pl.col("qid").cast(pl.String))


def release_binding(data: Path) -> dict:
    binding = receipt.file_digest(data / RELEASE)
    require_release(binding)
    return binding


def dev_rows(data: Path, queries: pl.DataFrame) -> pl.DataFrame:
    phys = ["qid", "source", "ik14", "metric_key"]
    issued = pl.scan_parquet(data / RELEASE)
    rows = (
        pl.scan_parquet(data / LISTS / "rows.parquet")
        .join(queries.lazy().select("qid"), on="qid", how="semi")
        .filter((pl.col("source") == "listed") | pl.col("admitted50"))
        .select(*phys, "prow", "issued_sid", "drawing_id", "formula", "w1_score", "weight2_score", "q_cond")
        .join(issued, on=phys, how="left", validate="1:1")
        .join(pl.scan_parquet(data / LISTS / "structures.parquet").select("drawing_id", score_sid="sid"),
              on="drawing_id", how="left", validate="m:1")
        .collect()
    )
    issued_count = issued.join(queries.lazy().select("qid"), on="qid", how="semi").select(pl.len()).collect().item()
    if rows["old_rank"].is_not_null().sum() != issued_count:
        raise ValueError("archived roster does not cover the release's ordered rows")
    listed = rows.filter(pl.col("source") == "listed").sort("prow")
    projected = pl.from_arrow(take_rows(data / STAGE_ONE, ["qid", "ik14", "rank_score"], listed["prow"].to_numpy()))
    if not listed.select("qid", "ik14").equals(projected.select("qid", "ik14")):
        raise ValueError("stage-one physical row binding differs from the archived roster")
    stage_one = listed.select("qid", "source", "ik14").with_columns(stage1=projected["rank_score"])
    return (
        rows.join(stage_one, on=["qid", "source", "ik14"], how="left", validate="1:1")
        .rename({"issued_sid": "sid", "metric_key": "key", "formula": "candidate_formula", "prow": "pool_row"})
        .with_columns(
            query_id=pl.col("qid").cast(pl.String), written=pl.col("source") == "written",
            stage2=pl.col("w1_score"), q=pl.col("q_cond"), stage2_q=pl.col("weight2_score"),
            release=-pl.col("old_rank").cast(pl.Float64), prior_row=pl.lit(None, pl.Int32),
        )
        .select("query_id", "candidate_formula", *[c for c in CANDIDATE_COLS if not c.endswith("_formula") and c != "formula_code"])
    )


def training_guards(data: Path, dev: pl.DataFrame, embargo: list[Path]) -> tuple[pl.Series, pl.Series]:
    paths = [*(data / p for p in CONFIRMATION), *embargo]
    confirm = pl.concat([pl.read_parquet(p, columns=["key", "formula"]) for p in paths])
    keys = pl.read_parquet(data / REGISTRY / "protected_keys.parquet", columns=["key"])["key"]
    return (
        pl.concat([keys, confirm["key"], dev["truth_key"]]).drop_nulls().unique(),
        pl.concat([confirm["formula"], dev["formula"], dev["truth_formula"]]).drop_nulls().unique(),
    )


def train_queries(data: Path, dev: pl.DataFrame, exclude_libs: list[str], embargo: list[Path]) -> pl.DataFrame:
    signed = data / REGISTRY / "c2rank"
    selection = signed / "allowed_bags.parquet"
    if receipt.file_digest(selection) != json.loads((signed / "split.json").read_text())["outputs"]["allowed_bags"]:
        raise ValueError("C2 training roster signature changed")
    keys, formulas = training_guards(data, dev, embargo)
    return (
        pl.read_parquet(selection)
        .filter(~pl.col("lib").str.split("+").list.eval(pl.element().is_in(exclude_libs)).list.any())
        .filter(~pl.col("hill_formula").is_in(formulas.implode()), ~pl.col("formula").is_in(formulas.implode()),
                ~pl.col("truth_key").is_in(keys.implode()))
        .select(
            query_id="bag_id", mol_id="mol_id", spectra="spectra", formula="formula",
            truth_formula="formula", truth_key="truth_key", stratum="lib", panel="role",
        )
        .sort("query_id")
    )


def train_rows(data: Path, queries: pl.DataFrame, dev: pl.DataFrame, limit: int, embargo: list[Path]) -> pl.DataFrame:
    from scripts.hardneg.catalogue import issue

    prior, keys_path = data / PRIOR, data / PRIOR_KEYS / "keys.npy"
    manifest = json.loads((keys_path.parent / "manifest.json").read_text())
    if (receipt.file_digest(prior)["sha256"] != manifest["inputs"]["corpus.parquet"]
            or receipt.file_digest(keys_path)["sha256"] != manifest["outputs"]["keys.npy"]):
        raise ValueError("the training catalogue differs from its normalized key sidecar")
    prior_keys = np.load(keys_path, mmap_mode="r")
    keys, _ = training_guards(data, dev, embargo)
    query_formulas = queries.select("formula").unique()
    rows = (
        pl.scan_parquet(prior, row_index_name="frozen_row")
        .filter(~pl.col("excluded"))
        .join(query_formulas.lazy(), on="formula", how="semi")
        .select("formula", "smiles", "np", "frozen_row")
        .collect(engine="streaming")
    )
    rows = rows.with_columns(metric_key=pl.Series(prior_keys[rows["frozen_row"].to_numpy()]).cast(pl.String))
    # Rank once per distinct formula; the same issuer then gives identical lists to all its bags.
    _, nominated = issue(query_formulas.with_columns(bag_id=pl.col("formula")), rows,
                         pl.DataFrame({"metric_key": keys}), limit=limit)
    store = graph_cache(data / "cache")
    drawings = nominated["smiles"].unique()
    sids = pl.DataFrame({"smiles": drawings, "sid": store.rows(drawings, workers=4)})
    return (
        nominated.drop("bag_id")
        .join(sids, on="smiles", how="left", validate="m:1")
        .join(queries.select("query_id", "formula"), on="formula")
        .rename({"metric_key": "key", "formula": "candidate_formula", "frozen_row": "prior_row"})
        .with_columns(
            *[pl.lit(None, pl.Float64).alias(name) for name in INCUMBENTS],
            score_sid=pl.col("sid"), drawing_id=pl.lit(None, pl.Int32), pool_row=pl.lit(None, pl.Int32),
            written=pl.lit(False),
        )
        .select("query_id", "candidate_formula", *[c for c in CANDIDATE_COLS if not c.endswith("_formula") and c != "formula_code"])
    )


def scans_used(data: Path, splits: tuple[pl.DataFrame, ...]) -> pl.DataFrame:
    rows = pl.concat([q["spectra"].explode(empty_as_null=False).drop_nulls() for q in splits]).unique().sort()
    columns = ["spec_id", "lib", "instrument", "domain", "high_res", "adduct", "charge", "mode",
               "precursor_mz", "ppm", "base_peak_intensity", "ce", "ce_units"]
    return (
        pl.from_arrow(take_rows(data / SPECTRA, columns, rows.to_numpy()))
        .with_columns(spectrum_row=rows)
        .sort("spec_id")
        .with_row_index("peak_row")
    )


def save_peaks(data: Path, out: Path, scans: pl.DataFrame) -> None:
    out.mkdir()
    columns = ["ingest_lib", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    raw = take_rows(data / RAW, columns, scans["spec_id"].to_numpy(), batch_size=4096)
    if not pl.from_arrow(raw.select(columns[:2])).rename({"ingest_lib": "lib"}).equals(
        scans.select("lib", "precursor_mz")
    ):
        raise ValueError("raw source positions disagree with the registered corpus metadata")
    off = None
    for source, name in zip(columns[2:], ("mz", "intensity"), strict=True):
        arr = raw[source].combine_chunks()
        offsets = arr.offsets.to_numpy().astype(np.int64)
        if arr.null_count or (off is not None and not np.array_equal(offsets, off)):
            raise ValueError("unexpected missing or mismatched release peak arrays")
        np.save(out / f"{name}.npy", arr.values.to_numpy())
        off = offsets
    np.save(out / "peak_off.npy", off)


def offsets(counts: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(counts, dtype=np.int64)]


def pack_split(
    out: Path, queries: pl.DataFrame, rows: pl.DataFrame, scans: pl.DataFrame, graph_generation: str
) -> dict:
    out.mkdir()
    queries = queries.with_row_index("query_index")
    rows = (
        rows.join(queries.select("query_id", "query_index", "formula", "truth_formula"), on="query_id",
                  validate="m:1")
        .sort("query_index", "written", "pool_row", "prior_row", "drawing_id")
        .with_columns(
            predicted_formula=(pl.col("candidate_formula") == pl.col("formula")).fill_null(False),
            truth_formula=(pl.col("candidate_formula") == pl.col("truth_formula")).fill_null(False),
        )
    )
    if (rows["key"].drop_nulls().str.len_bytes() != 14).any():
        raise ValueError("candidate keys exceed the fixed competition-key width")
    formulas = rows["candidate_formula"].drop_nulls().unique().sort().to_list()
    rows = rows.with_columns(formula_code=pl.col("candidate_formula").cast(pl.Enum(formulas))
                             .to_physical().cast(pl.Int32).add(1).fill_null(0))
    pl.DataFrame({"formula": [None, *formulas]}, schema={"formula": pl.String}).write_parquet(out / "formulas.parquet")
    np.save(out / "query_off.npy", offsets(np.bincount(rows["query_index"], minlength=len(queries))))
    np.save(out / "scan_off.npy", offsets(queries["spectra"].list.len().to_numpy()))
    scan_rows = (
        queries.select("spectra")
        .explode("spectra", empty_as_null=False)
        .drop_nulls()
        .rename({"spectra": "spectrum_row"})
        .join(scans, on="spectrum_row", how="left", maintain_order="left", validate="m:1")
    )
    if scan_rows["peak_row"].null_count():
        raise ValueError("a query scan is outside the packed raw peak table")
    queries.drop("spectra").write_parquet(out / "queries.parquet")
    scan_rows.write_parquet(out / "scans.parquet")
    for name, dtype in CANDIDATE_COLS.items():
        col = rows[name]
        if dtype == "S14":
            values = np.asarray(col.fill_null("").to_numpy(), dtype=dtype)
        elif dtype == np.int32:
            values = col.cast(pl.Int32).fill_null(-1).to_numpy()
        else:
            values = col.to_numpy().astype(dtype, copy=False)
        np.save(out / f"{name}.npy", values)
    manifest = {
        "version": VERSION,
        "columns": list(CANDIDATE_COLS),
        "queries": len(queries),
        "rows": len(rows),
        "graph_missing": rows["sid"].null_count(),
        "key_missing": rows["key"].null_count(),
        "graph_generation": graph_generation,
        "outputs": {p.name: receipt.file_digest(p) for p in out.iterdir()},
    }
    receipt.write(out / "binding.json", manifest)
    return manifest


def reuse_peaks(source: Path, out: Path, data: Path, scans: pl.DataFrame) -> pl.DataFrame:
    saved = json.loads((source / "binding.json").read_text())
    if saved["inputs"][str(RAW)] != receipt.file_digest(data / RAW):
        raise ValueError("raw release differs from the source pack")
    registered = pl.concat([
        pl.read_parquet(source / split / "scans.parquet", columns=["spec_id", "peak_row"])
        for split in ("dev", "train")
    ]).unique().sort("peak_row")
    scans = scans.drop("peak_row").join(registered, on="spec_id", how="left", validate="1:1")
    if scans["peak_row"].null_count():
        raise ValueError("the source pack does not contain all requested acquisition rows")
    out.mkdir()
    for name, sig in saved["peaks"].items():
        if receipt.file_digest(source / "peaks" / name) != sig:
            raise ValueError(f"the source peak array changed: {name}")
        os.link(source / "peaks" / name, out / name)
    return scans


def build(
    data: Path, out: Path, panel: Path | None, exclude_libs: list[str], limit: int,
    peak_source: Path | None = None, embargo: list[Path] | None = None,
) -> dict:
    data, out = data.resolve(), out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    embargo = sorted(p.resolve() for p in (embargo or []))
    request = {
        "data": str(data),
        "panel": receipt.file_digest(panel) if panel else None,
        "exclude_libs": sorted(exclude_libs),
        "embargo": {str(p): receipt.file_digest(p) for p in embargo},
        "limit": limit,
        "version": VERSION,
    }
    with locked(out.with_name(f".{out.name}.lock")):
        if out.exists():
            saved = json.loads((out / "binding.json").read_text())
            if saved["request"] != request:
                raise ValueError("a different request owns this bench path")
            require_release(saved["inputs"].get(str(RELEASE), {}))
            return saved
        tmp = out.with_name(f".{out.name}.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        try:
            with usage.Scope(whole=True) as scope:
                release = release_binding(data)
                dev = dev_queries(data, panel)
                train = train_queries(data, dev, exclude_libs, embargo)
                scans = scans_used(data, (dev, train))
                if peak_source:
                    scans = reuse_peaks(peak_source, tmp / "peaks", data, scans)
                else:
                    save_peaks(data, tmp / "peaks", scans)
                generation = graph_cache(data / "cache").generation()
                if generation is None:
                    raise ValueError("the shared graph-store generation is missing")
                dev_manifest = pack_split(tmp / "dev", dev, dev_rows(data, dev), scans, generation)
                train_manifest = pack_split(tmp / "train", train, train_rows(data, train, dev, limit, embargo), scans, generation)
                paths = [
                    LISTS / "build.json", LISTS / "queries.parquet", LISTS / "rows.parquet",
                    LISTS / "structures.parquet", REGISTRY / "split.json", REGISTRY / "protected_keys.parquet",
                    REGISTRY / "c2rank" / "split.json", REGISTRY / "c2rank" / "allowed_bags.parquet",
                    PRIOR_KEYS / "manifest.json", STAGE_ONE, SPECTRA, RAW, *CONFIRMATION,
                ]
                result = {
                    "request": request,
                    "dev": dev_manifest,
                    "train": train_manifest,
                    "scans": len(scans),
                    "peaks": {p.name: receipt.file_digest(p) for p in (tmp / "peaks").iterdir()},
                    "inputs": {str(RELEASE): release, **{str(path): receipt.file_digest(data / path) for path in paths}},
                    "source": receipt.source_digests(),
                    "versions": receipt.versions(),
                    "usage": scope.report(),
                    "process": usage.process(),
                }
                receipt.write(tmp / "binding.json", result)
                tmp.rename(out)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panel", type=Path)
    p.add_argument("--exclude-lib", action="append", default=[])
    p.add_argument("--limit", type=int, default=96)
    p.add_argument("--reuse-peaks", type=Path)
    p.add_argument("--embargo", type=Path, action="append", default=[])
    a = p.parse_args()
    result = build(a.data, a.out, a.panel, a.exclude_lib, a.limit, a.reuse_peaks, a.embargo)
    print(json.dumps({k: result[k] for k in ("dev", "train", "scans", "usage", "process")}, indent=2))


if __name__ == "__main__":
    main()
