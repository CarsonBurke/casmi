"""Complete measured training sets for a selection-aware challenger."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.v33 import response_judge as judge
from scripts.v33.response_tree import PAIR_PATH, publish

OUT = Path("data/tmp/v34_nomination_20261211")
SPECTRA = Path("data/cache/forward_v6_libopen2_epoch_v3_clean_b4/packed_spectra")


def roster():
    p = pl.read_parquet(checked(PAIR_PATH, judge.PAIRS)).filter(pl.col("fold") != 0)
    require(p.height == 13646 and p["fold"].min() == 1 and p["fold"].max() == 4, "bad training role")
    ids = p.select("s", "t").to_numpy().ravel().astype(np.int64)
    rows = p.select("row_x", "row_y").to_numpy().ravel().astype(np.int64)
    require(len(np.unique(ids)) == len(ids) == len(np.unique(rows)), "duplicate scan or drawing")
    cell = [p["formula"].to_numpy(), p["lib"].to_numpy(), p["domain"].to_numpy()]
    for key in ("charge", "domain_id", "adduct_id", "ce", "lib_id"):
        a = np.load(SPECTRA / f"{key}.npy", mmap_mode="r", allow_pickle=False)[ids].reshape(len(ids), -1)
        if key == "ce":
            a[~np.isfinite(a) | (a <= 0)] = 0
        require(np.array_equal(a[::2], a[1::2]), f"unmatched {key}")
        cell.extend(a[::2].T)
    code = (
        pl.DataFrame({str(j): v for j, v in enumerate(cell)})
        .select(pl.struct(pl.all()).rank("dense"))
        .to_series()
    )
    p = p.with_columns(cell=code)
    require(
        p.group_by("cell").agg(pl.col("component").n_unique())["component"].max() == 1, "components mixed"
    )
    return p, ids, rows


def nomination_grid(p, incremental=False):
    """CSR offsets and candidate indices into the flat rows of roster().

    Each query receives every matched drawing exactly once. The incremental
    schedule excludes both columns already scored on this observation.
    """
    cells = np.repeat(p["cell"].to_numpy(), 2)
    require(len(cells) > 0, "empty nomination roster")
    order = np.argsort(cells, kind="stable")
    sorted_cells = cells[order]
    left = np.searchsorted(sorted_cells, cells)
    n = np.searchsorted(sorted_cells, cells, side="right") - left
    start = np.r_[0, n.cumsum()]
    candidate = order[np.arange(start[-1]) + np.repeat(left - start[:-1], n)]
    if incremental:
        current = np.repeat(np.arange(len(cells)), n)
        candidate = candidate[candidate // 2 != current // 2]
        start = np.r_[0, np.cumsum(n - 2)]
    require(len(candidate) == start[-1], "incomplete nomination grid")
    return start, candidate


def census():
    OUT.mkdir(parents=True, exist_ok=True)
    p, _, _ = roster()
    cnt = p.group_by("cell").len()["len"].to_numpy().astype(np.int64) * 2
    result = dict(
        queries=int(cnt.sum()),
        cells=len(cnt),
        multi=int(cnt[cnt >= 4].sum()),
        max=int(cnt.max()),
        unscored=int(cnt @ (cnt - 2)),
        per_limit={
            str(k): dict(queries=int(cnt[cnt <= k].sum()), unscored=int(cnt[cnt <= k] @ (cnt[cnt <= k] - 2)))
            for k in (4, 6, 8, 16, 32, 64, 128)
        },
        source=judge.PAIRS,
        usage=process(),
    )
    print(publish(OUT / "census.json", result), json.dumps(result))


if __name__ == "__main__":
    census()
