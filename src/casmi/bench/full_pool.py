"""Pack the archived C2 pool in W1's inferred formula, with its original stage-one scores."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.bench import RELEASE, VERSION, Bench
from casmi.bench.build import LISTS, STAGE_ONE, dev_queries, iter_rows, offsets
from casmi.cache import CSRCache, locked
from casmi.molgraph import GraphStore
from casmi.molgraph import graph_cache as inverse_graph_cache
from casmi.structure.graph import graph_cache

POOL = Path("eval_v2g/pool.parquet")
QUERIES = LISTS / "queries.parquet"
ROSTER_SCOPE = "full_c2_w1_formula_before_shortlist"
PROJECTION = {"pool_rows.npy": ("pool_row", np.dtype(np.uint32)), "metric_keys.npy": ("key", np.dtype("S14"))}
ROW_COLS = {"sid": np.int32, "molgraph_row": np.int32, "formula_code": np.int32,
            "predicted_formula": bool, "written": bool, "stage1": np.float64}


def pool_blocks(path: Path, queries: pl.DataFrame, batch_size: int = 1 << 20) -> Iterator[pl.DataFrame]:
    """Read the same-formula rows in physical order and retain their source ordinals."""
    formula = queries.select("qid", "formula", "query_index", "formula_code").rename({"formula": "w1_formula"})
    offset = 0
    columns = ["qid", "ik14", "formula", "smiles"]
    for raw in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns, use_threads=False):
        batch = pl.from_arrow(raw).with_row_index("pool_row", offset)
        offset += len(raw)
        selected = (batch.join(formula, on="qid", how="inner", validate="m:1", maintain_order="left")
                    .filter(pl.col("formula") == pl.col("w1_formula")))
        if not selected.is_empty():
            yield selected


def ranked_blocks(
    pool: Path, stage: Path, queries: pl.DataFrame, positions: np.ndarray
) -> Iterator[tuple[pl.DataFrame, np.ndarray]]:
    """Verify both the complete physical selection and its aligned saved stage-one evidence."""
    key = ["qid", "ik14"]
    batches = iter_rows(stage, [*key, "rank_score"], positions)
    pending, matched = None, 0
    for rows in pool_blocks(pool, queries):
        end = matched + len(rows)
        if not np.array_equal(rows["pool_row"].to_numpy(), positions[matched:end]):
            raise ValueError("the key projection differs from the physical W1-formula roster")
        found, need = [], len(rows)
        while need:
            if pending is None or not len(pending):
                pending = next(batches, None)
                if pending is None:
                    raise ValueError("stage-one archive ended before the physical pool")
            take = min(need, len(pending))
            found.append(pending.slice(0, take))
            pending = pending.slice(take)
            need -= take
        stage_rows = pl.from_arrow(found)
        if not stage_rows.select(key).equals(rows.select(key)):
            raise ValueError("stage-one archive disagrees with the pool's qid and native identity")
        score = stage_rows["rank_score"].to_numpy()
        if np.isinf(score).any():
            raise ValueError("the stage-one archive has an infinite score")
        yield rows, score
        matched = end
    if matched != len(positions):
        raise ValueError("the key projection has rows outside the complete W1-formula roster")


def lookup_rows(store: CSRCache, names: pl.Series, size: int) -> np.ndarray:
    """Resolve literal physical spellings with the shared cache's read-only index."""
    found = store.found(names).filter(pl.col("row") < size)
    return (names.to_frame().join(found, on="smiles", how="left", validate="m:1", maintain_order="left")
            ["row"].fill_null(-1).cast(pl.Int32).to_numpy())


def graph_rows(
    names: pl.Series, canonical: CSRCache, status: np.ndarray, legacy: CSRCache, old_graphs: GraphStore
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Graph SIDs and, where the canonical graph is unusable, valid legacy ordinals."""
    sid = lookup_rows(canonical, names, len(status))
    valid = sid >= 0
    valid[valid] = status[sid[valid]] == 0
    fallback = np.full(len(sid), -1, dtype=np.int32)
    unsupported = np.flatnonzero(~valid)
    if len(unsupported):
        old = lookup_rows(legacy, names.gather(unsupported), len(old_graphs))
        found = np.flatnonzero(old >= 0)
        found = found[old_graphs.atoms(old[found]) > 0]
        fallback[unsupported[found]] = old[found]
    return sid, fallback, valid


def acquisitions(base: Bench, queries: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
    """Project ordered scan metadata and verify the signed base maps the same physical bags."""
    columns = ["query_id", "formula", "truth_formula", "truth_key"]
    registered = base.queries.select(*columns, "query_index")
    matched = queries.select(columns).join(registered, on=columns, how="left", validate="1:1",
                                         maintain_order="left", nulls_equal=True)
    if matched["query_index"].null_count():
        raise ValueError("base bench does not contain every archived C2 query")
    scans = []
    for i, expected in zip(matched["query_index"], queries["spectra"], strict=True):
        start, end = base.scan_off[i:i + 2]
        rows = base.scan_meta.slice(int(start), int(end - start))
        if not np.array_equal(rows["spectrum_row"].to_numpy(), expected):
            raise ValueError("base bench acquisitions differ from the archived query order")
        scans.append(rows)
    return pl.concat(scans), offsets(queries["spectra"].list.len().to_numpy())


def pack_rows(data: Path, out: Path, queries: pl.DataFrame, positions: np.ndarray) -> dict:
    store = graph_cache(data / "cache")
    legacy = inverse_graph_cache(data / "cache")
    generation, legacy_generation = store.generation(), legacy.generation()
    if generation is None or legacy_generation is None:
        raise ValueError("the shared and inverse graph stores must both be present")
    status = store.columns()["status"]
    old_graphs = GraphStore.cached(legacy)
    arrays = {name: np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dtype,
                                              shape=(len(positions),)) for name, dtype in ROW_COLS.items()}
    arrays["predicted_formula"][:] = True
    arrays["written"][:] = False
    counts = np.zeros(len(queries), dtype=np.int64)
    written, have_sid, canonical_ok, legacy_ok, stage_one_scored = 0, 0, 0, 0, 0
    previous = -1
    for rows, stage_one in ranked_blocks(data / POOL, data / STAGE_ONE, queries, positions):
        group = rows["query_index"].to_numpy()
        if group[0] < previous or np.any(group[1:] < group[:-1]):
            raise ValueError("the physical pool is not grouped in query order")
        previous = group[-1]
        counts += np.bincount(group, minlength=len(counts))
        sid, fallback, valid = graph_rows(rows["smiles"], store, status, legacy, old_graphs)
        end = written + len(rows)
        target = slice(written, end)
        arrays["sid"][target], arrays["molgraph_row"][target] = sid, fallback
        arrays["formula_code"][target], arrays["stage1"][target] = rows["formula_code"].to_numpy(), stage_one
        have_sid += int(np.count_nonzero(sid >= 0))
        canonical_ok += int(np.count_nonzero(valid))
        legacy_ok += int(np.count_nonzero(fallback >= 0))
        stage_one_scored += int(np.count_nonzero(np.isfinite(stage_one)))
        written = end
    for dest in arrays.values():
        dest.flush()
    np.save(out / "query_off.npy", offsets(counts))
    return {
        "rows": written,
        "stage1_scored": stage_one_scored,
        "graph_generation": generation,
        "molgraph_generation": legacy_generation,
        "graph_missing": written - have_sid,
        "canonical_graph_usable": canonical_ok,
        "legacy_graph_usable_without_canonical": legacy_ok,
        "graph_unusable_in_both": written - canonical_ok - legacy_ok,
    }


def build(base: Path, projection: Path, out: Path) -> dict:
    base, projection, out = (path.resolve() for path in (base, projection, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.with_name(f".{out.name}.lock")), usage.Scope(whole=True) as scope:
        if out.exists():
            raise FileExistsError(f"the full-pool bench is immutable: {out}")
        base_path = base / "binding.json"
        base_receipt = json.loads(base_path.read_text())
        key_path = projection / "binding.json"
        key_receipt = json.loads(key_path.read_text())
        data = Path(base_receipt["request"]["data"])
        inputs = {str(path): receipt.file_digest(data / path) for path in (POOL, QUERIES, STAGE_ONE)}
        if any(key_receipt["inputs"].get(str(path)) != inputs[str(path)] for path in (POOL, QUERIES)):
            raise ValueError("the keys were projected from another pool or archive query table")
        if base_receipt["inputs"].get(str(STAGE_ONE)) != inputs[str(STAGE_ONE)]:
            raise ValueError("stage-one score file differs from the archived shortlist binding")
        inputs.update({str(RELEASE): base_receipt["inputs"][str(RELEASE)], "base": receipt.file_digest(base_path),
                       "key_projection": receipt.file_digest(key_path)})
        arrays = {}
        for name, (_, dtype) in PROJECTION.items():
            path = projection / name
            if key_receipt["outputs"].get(name) != receipt.file_digest(path):
                raise ValueError(f"projected key input differs from its binding: {name}")
            arrays[name] = np.load(path, mmap_mode="r")
            if arrays[name].ndim != 1 or arrays[name].dtype != dtype:
                raise ValueError(f"unexpected projected key array layout: {name}")
        positions, keys = (arrays[name] for name in PROJECTION)
        if len(positions) != len(keys):
            raise ValueError("projected keys do not address the physical rows one-to-one")
        for name in ("queries.parquet", "scans.parquet", "scan_off.npy"):
            if receipt.file_digest(base / "dev" / name) != base_receipt["dev"]["outputs"][name]:
                raise ValueError(f"base acquisition metadata differs from its binding: {name}")
        source = Bench(base / "dev", data)
        queries = dev_queries(data, None).filter(pl.col("cls") == "C2").with_row_index("query_index")
        scans, scan_off = acquisitions(source, queries)
        formulary = queries["formula"].drop_nulls().unique().sort().to_list()
        queries = queries.with_columns(formula_code=pl.col("formula").cast(pl.Enum(formulary)).to_physical() + 1)
        tmp = out.with_name(f".{out.name}.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        target = tmp / "dev"
        target.mkdir(parents=True)
        try:
            (tmp / "peaks").mkdir()
            for name, expected in base_receipt["peaks"].items():
                raw = base / "peaks" / name
                if receipt.file_digest(raw) != expected:
                    raise ValueError(f"base raw acquisition array differs from its binding: {name}")
                os.link(raw, tmp / "peaks" / name)
            for name, (column, _) in PROJECTION.items():
                os.link(projection / name, target / f"{column}.npy")
            queries.drop("spectra", "formula_code").write_parquet(target / "queries.parquet")
            scans.write_parquet(target / "scans.parquet")
            pl.DataFrame({"formula": [None, *formulary]}, schema={"formula": pl.String}).write_parquet(
                target / "formulas.parquet")
            np.save(target / "scan_off.npy", scan_off)
            dev = pack_rows(data, target, queries, positions)
            dev.update(version=VERSION, roster_scope=ROSTER_SCOPE, rosters=["predicted"], incumbents=["stage1"],
                       queries=len(queries), key_missing=int(np.count_nonzero(keys == b"")),
                       columns=[*(column for column, _ in PROJECTION.values()), *ROW_COLS],
                       outputs={p.name: receipt.file_digest(p) for p in target.iterdir()})
            receipt.write(target / "binding.json", dev)
            result = {"request": {"data": str(data), "base": str(base), "keys": str(projection)},
                      "dev": dev, "peaks": base_receipt["peaks"], "inputs": inputs, "source": receipt.source_digests(),
                      "versions": receipt.versions(), "usage": scope.report(), "process": usage.process()}
            receipt.write(tmp / "binding.json", result)
            tmp.rename(out)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="archived all-query bench with uncapped raw scans")
    parser.add_argument("--keys", type=Path, required=True, help="signed pool_rows.npy and metric_keys.npy projection")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.base, args.keys, args.out), indent=2))


if __name__ == "__main__":
    main()
