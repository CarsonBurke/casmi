"""Map unique candidate–donor drawings and restore their native sparse slots."""

from __future__ import annotations

from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from casmi.compile_cache import pool_size
from casmi.e2s.kpack import PackedStore
from scripts.iso_rag.topology_sidecar import pack_sites

PAIR_COLUMNS = ("row", "smiles", "ref_draw")
_BLOCK_PAIRS = 8


@cache
def _open_graph(path: Path) -> PackedStore:
    return PackedStore(path)


def _map_pairs(
    graph: PackedStore, start: int, pairs: list[tuple[int, str, str]]
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    compact = (
        pl.DataFrame(pairs, schema=PAIR_COLUMNS, orient="row")
        .with_row_index("cell")
        .with_columns(pl.lit(0).alias("rank"))
    )
    cores, modified, valid = pack_sites(compact, graph, len(compact), 1)
    return start, cores[:, 0], modified[:, 0], valid[:, 0]


def _map_block(task: tuple[Path, int, list[tuple[int, str, str]]]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    path, start, pairs = task
    return _map_pairs(_open_graph(path), start, pairs)


def certify_parallel(
    selected: pl.DataFrame, graph_path: Path, workers: int
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Use one MCS result per native graph/donor drawing pair, even across bags.

    Workers share the signed graph store's memory-mapped files, receive at most
    eight pairs in each dynamically assigned task, and return compact atom words.
    Sorting by native graph keeps candidates together for graph and parse reuse.
    """
    selected = selected.sort("cell", "rank")
    if not len(selected):
        empty = np.empty((0, 2), dtype=np.int64)
        return selected, empty, empty.copy(), empty.copy()
    pairs = (
        selected.select(*PAIR_COLUMNS)
        .unique()
        .sort(*PAIR_COLUMNS)
        .with_row_index("_pair")
    )
    restore = selected.select(*PAIR_COLUMNS).join(
        pairs, on=PAIR_COLUMNS, how="left", validate="m:1", maintain_order="left"
    )["_pair"].to_numpy()

    path = graph_path.resolve()
    tasks = ((start, block.select(*PAIR_COLUMNS).rows())
             for start, block in zip(range(0, len(pairs), _BLOCK_PAIRS), pairs.iter_slices(_BLOCK_PAIRS), strict=True))
    core = np.empty((len(pairs), 2), dtype=np.int64)
    modified = np.empty_like(core)
    valid = np.empty(len(pairs), dtype=bool)
    size = min(pool_size(workers), (len(pairs) + _BLOCK_PAIRS - 1) // _BLOCK_PAIRS)

    def collect(results):
        for start, c, m, keep in results:
            stop = start + len(keep)
            core[start:stop], modified[start:stop], valid[start:stop] = c, m, keep

    if size == 1:
        graph = PackedStore(path)
        collect(_map_pairs(graph, start, block) for start, block in tasks)
    else:
        with get_context("forkserver").Pool(size) as pool:
            collect(pool.imap_unordered(_map_block, ((path, start, block) for start, block in tasks), chunksize=1))
    keep = valid[restore]
    rows = selected.filter(pl.Series(keep))
    keys = np.ascontiguousarray(rows.select("cell", "rank").to_numpy(), dtype=np.int64)
    return rows, keys, core[restore[keep]], modified[restore[keep]]
