"""Acquisition-matched multiway choices on the paired study's internal held role."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33.physical_correction_fit import FORWARD, PAIR_SHA, PAIRS, digest
from scripts.v33.response_tree import publish
from scripts.v34 import nomination

ROOT = Path("data/tmp/v34_nomination_hold_20261211")
CENSUS = ROOT / "census.json"
META = PAIRS.with_name("pairs.json")
MANIFEST = "6310865d6be7985119e646845733890dc006486130706c52ae696e1b6a95b979"


def separate(pairs):
    require(not any(pairs.null_count().row(0)), "null roster")
    held = pairs["fold"].to_numpy() == 0
    for key in ("formula", "component"):
        require(set(pairs[key].filter(held)).isdisjoint(pairs[key].filter(~held)), f"split crosses {key}")
    for fields in (("s", "t"), ("row_x", "row_y"), ("owner_x", "owner_y")):
        v = pairs.select(*fields).to_numpy().ravel()
        require(len(np.unique(v)) == len(v), f"repeated {fields}")
    return np.flatnonzero(np.repeat(held, 2))


def roster():
    """Generate cells only on held rows. Authenticate and inspect fit IDs for embargoes."""
    parent = json.loads(checked(META, MANIFEST).read_bytes())
    require(parent["sha256"] == PAIR_SHA, "wrong paired population")
    pairs = pl.read_parquet(checked(PAIRS, PAIR_SHA))
    original = separate(pairs)
    p = pairs.filter(pl.col("fold") == 0)
    require(len(pairs) == 16850 and len(p) == 3204 and p["component"].n_unique() == 1190, "changed held role")

    def flat(*cols):
        return p.select(*cols).to_numpy().ravel().astype(np.int64)

    ids, rows = flat("s", "t"), flat("row_x", "row_y")
    epoch = nomination.SPECTRA.parent
    scan_path = epoch / "scan_meta.parquet"
    inputs = parent["input_hashes"]
    path = next(Path(k) for k, v in inputs.items() if v == FORWARD).with_name("config.json")
    cfg = json.loads(checked(path, inputs[str(path)]).read_bytes())["oof_exclusion"]
    require(cfg["excluded_folds"] == [0, 1] and cfg["split_mode"] == "skeleton_disjoint_v1", "bad FoldA role")
    meta = pl.read_parquet(
        checked(scan_path, inputs[str(scan_path)]), columns=["scan_id", "mol_id", "lib", "domain", "adduct"]
    )
    view = pl.DataFrame({"scan_id": ids}).join(
        meta, on="scan_id", how="left", validate="1:1", maintain_order="left"
    )
    require(np.array_equal(view["mol_id"].to_numpy(), flat("owner_x", "owner_y")), "wrong owner")
    for key in ("lib", "domain"):
        require(np.array_equal(view[key].to_numpy(), np.repeat(p[key].to_numpy(), 2)), f"changed {key}")
    cell = {k: p[k] for k in ("formula", "lib", "domain")}
    for col in ("charge", "domain_id", "adduct_id", "ce", "lib_id"):
        a = np.load(nomination.SPECTRA / (col + ".npy"), mmap_mode="r", allow_pickle=False)[ids].reshape(
            len(ids), -1
        )
        if col == "ce":
            a[~np.isfinite(a) | (a <= 0)] = 0
            require((a.max(1) > 0).all(), "missing recorded CE")
        require(np.array_equal(a[::2], a[1::2]), f"unmatched {col}")
        cell.update({f"{col}_{j}": v for j, v in enumerate(a[::2].T)})
    code = pl.DataFrame(cell).select(pl.struct(pl.all()).rank("dense")).to_series()
    p = p.with_columns(cell=code)
    for v in (np.repeat(p["component"].to_numpy(), 2), view["adduct"].to_numpy()):
        tab = pl.DataFrame({"cell": np.repeat(code.to_numpy(), 2), "property": v})
        require(
            tab.group_by("cell").agg(pl.col("property").n_unique())["property"].max() == 1,
            "component or actual adduct varies in cell",
        )
    return p, ids, rows, original


def census():
    p, ids, rows, original = roster()
    start, candidate = nomination.nomination_grid(p)
    n = np.diff(start)
    cell = np.repeat(p["cell"].to_numpy(), 2)
    query = np.repeat(np.arange(len(n)), n)
    require(
        (n >= 2).all() and (n % 2 == 0).all() and np.array_equal(cell[candidate], cell[query]), "cell drift"
    )
    require(len(np.unique(query * len(n) + candidate)) == len(query), "duplicate candidate")
    require(
        np.array_equal(np.bincount(query[candidate // 2 == query // 2]), np.full(len(n), 2)),
        "paired draws missing",
    )
    require(np.array_equal(n, np.bincount(cell)[cell]), "incomplete acquisition cells")
    return dict(
        source=PAIR_SHA,
        manifest=MANIFEST,
        script=digest(Path(__file__)),
        cells=int(p["cell"].n_unique()),
        queries=len(ids),
        multi=int((n >= 4).sum()),
        slots=int(start[-1]),
        extra=int(start[-1] - 2 * len(n)),
        components=int(p.filter(n[::2] >= 4)["component"].n_unique()),
        max=int(n.max()),
        widths={str(int(k)): int((n == k).sum()) for k in np.unique(n)},
        near_multi=int(np.sum((n >= 4) & np.repeat(p["similarity"].to_numpy() >= 0.5, 2))),
    )


if __name__ == "__main__":
    with Scope() as scope:
        report = census()
    ROOT.mkdir(parents=True, exist_ok=True)
    receipt = publish(CENSUS, dict(report, usage=process(), scope=scope.report()))
    print(json.dumps(dict(receipt=receipt, **report, usage=process())))
