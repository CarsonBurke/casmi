"""Candidate fix for the peak of `casmi.rank.read_rows(path, columns, rows)` (the shortlist gather of s2.sh's pool):
read only the row groups holding requested rows, one at a time, and keep those rows. Measures both ways' peak in
separate processes and checks the frames are equal.

    python scripts/e180fix/gather_mem_probe.py {current|by_group|both}
"""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import rank

M = Path(__file__).resolve().parents[2]
E = M / "data/eval_v2g"


def hwm_mb() -> float:
    return int(Path("/proc/self/status").read_text().split("VmHWM:")[1].split()[0]) / 1024


def by_group(path: Path, columns: list[str], rows: np.ndarray) -> pl.DataFrame:
    """The rows `rows` (sorted positions) of `columns`, reading only the row groups that hold them."""
    f = pq.ParquetFile(path)
    sizes = np.array([f.metadata.row_group(g).num_rows for g in range(f.metadata.num_row_groups)])
    starts = np.concatenate([[0], np.cumsum(sizes)])
    parts = []
    for g in np.unique(np.searchsorted(starts, rows, side="right") - 1):
        local = rows[(rows >= starts[g]) & (rows < starts[g + 1])] - starts[g]
        parts.append(pl.from_arrow(f.read_row_group(int(g), columns=columns).take(local)))
    return pl.concat(parts, rechunk=True)


def run(way: str, out: dict) -> None:
    full = rank.read_rows(E / "ranked_v3_frag_hn_nosid.parquet", [*rank.KEYS, "rank_score"])
    rows = np.flatnonzero(full.select(rank.shortlist(500))["rank_score"].to_numpy())
    del full
    path = E / "pool.parquet"
    columns = [c for c in pl.read_parquet_schema(path) if c not in rank.POOL_UNREAD]
    Path("/proc/self/clear_refs").write_text("5")
    frame = rank.read_rows(path, columns, rows) if way == "current" else by_group(path, columns, rows)
    out[way] = hwm_mb()
    frame.write_parquet(M / f"data/tmp/e180fix_20261109/gather_{way}.parquet")


if __name__ == "__main__":
    ways = ["current", "by_group"] if sys.argv[1] == "both" else [sys.argv[1]]
    out = mp.Manager().dict()
    for way in ways:
        p = mp.get_context("spawn").Process(target=run, args=(way, out))
        p.start()
        p.join()
        print(f"{way}: gather peak {out[way]:.0f} MB (VmHWM reset before the gather)", flush=True)
    if len(ways) == 2:
        a, b = (pl.read_parquet(M / f"data/tmp/e180fix_20261109/gather_{w}.parquet") for w in ways)
        print("frames equal:", a.equals(b), a.shape, flush=True)
        for w in ways:
            (M / f"data/tmp/e180fix_20261109/gather_{w}.parquet").unlink()
