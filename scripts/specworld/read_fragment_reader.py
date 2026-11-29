"""Read fixed-slate Arm A conditional MRR and SwapGuard against the archived comparators."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import require_digest
from casmi.metric import grouped_rr
from casmi.specworld.data import check_unsealed
from scripts.forward_v3.report import LL, within_query_spearman
from scripts.iso_unified.evaluate import paired
from scripts.path_ion_fit.inputs import open_staged
from scripts.path_ion_fit.report import PHYSICAL, exact_identity
from scripts.specworld.lattice_structure_spread import PANELS
from scripts.specworld.physics_data import REBIND

PERM = "np500-table_perm"
RIGHT = "np500-table"
COLUMNS = (*PHYSICAL, "formula", "key", "scan_count", "forward_v4")
V5_REPORT = "e89184fb7e0b0d9415eed090f56a84de638dbc1734d8408214d2100bf87fa3d9"
V6_REPORT = "90872b82821828dd40b35bdb87fa02926847f6c91a6f8e09d2ed1cc6685dec2e"
QUARTER_PANELS = ("w1", RIGHT, PERM)
FULL_PANELS = (*PANELS, PERM)


def _release(root, expected, digest=None):
    path = check_unsealed(root / "report.json")
    stamp = receipt.file_digest(path)
    if digest is not None and stamp["sha256"] != digest:
        raise ValueError(f"Content differs from its receipt: {path}")
    report = json.loads(path.read_text())
    if report["format"] != expected:
        raise ValueError(f"{root}: expected {expected}")
    return report, stamp


def _read(root, stamp, filename, columns):
    path = require_digest(check_unsealed(root / filename), stamp["outputs"][filename])
    return pl.read_parquet(path, columns=columns)


def _ranks(rows, names):
    rows = rows.sort("bag_id")
    ids = rows["bag_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    if not len(rows):
        raise ValueError("cannot read empty fixed slates")
    truth = rows["is_true"].to_numpy()
    keys = rows["key"].to_numpy()
    return {name: grouped_rr(starts, truth, rows[name].to_numpy(), keys) for name in names}, starts


def _conditional(rows, queries, names):
    rows = rows.join(queries.select("bag_id", "truth_formula"), on="bag_id", validate="m:1", how="inner")
    rows = rows.filter(pl.col("formula") == pl.col("truth_formula"))
    competitive = rows.group_by("bag_id").agg(
        pl.col("is_true").any().alias("truth"), (~pl.col("is_true")).any().alias("rival"),
    ).filter(pl.col("truth") & pl.col("rival"))
    rows = rows.join(competitive.select("bag_id"), on="bag_id", how="semi").sort("bag_id")
    rr, starts = _ranks(rows, names)
    n = len(starts)
    families = rows["truth_formula"].to_numpy()[starts]
    return {
        "bags": n,
        "mrr_at_25": {name: float(score.mean()) for name, score in rr.items()},
        "paired": {
            f"{name}_vs_{ref}": paired(rr[name] - rr[ref], families, draws=5000)
            for i, name in enumerate(names) for ref in names[:i]
        },
    }


def stage_reference(name, current):
    lane = "eval" if name == "w1" else "eval-bounded"
    suffix = f"/path_ion_fit_20261126/{lane}/{name}/manifest.json"
    path, = (Path(p) for p in current["inputs"] if p.endswith(suffix))
    return require_digest(check_unsealed(path), current["inputs"][str(path)]), current["inputs"][str(path)]


def quarter_w1(rows, queries):
    """Lock the registered disjoint competitive truth-formula drawing roster."""
    same = rows.join(
        queries.filter("disjoint_1713").select("bag_id", "truth_formula"),
        on="bag_id", validate="m:1",
    ).filter(pl.col("formula") == pl.col("truth_formula"))
    competitive = same.group_by("bag_id").agg(
        pl.col("is_true").any().alias("truth"), (~pl.col("is_true")).any().alias("rival"),
    ).filter(pl.col("truth") & pl.col("rival"))
    if len(competitive) != 1181:
        raise ValueError("locked W1 requires the signed 1,181 competitive bags")
    return same.join(competitive.select("bag_id"), on="bag_id", how="semi").drop("truth_formula")


def stage_positions(rows, cell_index, scope):
    """Project the exact selected drawing set into signed physical acquisition order."""
    if not np.array_equal(rows["cell_index"].to_numpy(), np.arange(len(rows))):
        raise ValueError("physical drawing rows are outside signed cell order")
    cells = rows.join(scope.select(*PHYSICAL), on=PHYSICAL, how="semi")["cell_index"].to_numpy()
    if len(cells) != len(scope):
        raise ValueError("selected drawings differ from the signed physical stage")
    return np.flatnonzero(np.isin(cell_index, cells)), cells


def _reader_scores(root, manifest, name, current, scope=None):
    path, reference = stage_reference(name, current)
    if manifest["stages"][name] != reference:
        raise ValueError(f"{name}: the endpoint used a different acquisition stage")
    stage = open_staged(path.parent)
    scores = _read(root, manifest, f"{name}-scans.parquet", ["cell_index", "scan", "reader"])
    if scope is None:
        cells, scans = stage.cell_index, stage.i_spec
        rows = stage.rows
    else:
        positions, selected = stage_positions(stage.rows, stage.cell_index, scope)
        cells, scans = stage.cell_index[positions], stage.i_spec[positions]
        rows = stage.rows[selected]
    if (not np.array_equal(scores["cell_index"].to_numpy(), cells)
            or not np.array_equal(scores["scan"].to_numpy(), scans)
            or scores["reader"].null_count() or not scores["reader"].is_finite().all()):
        raise ValueError(f"{name}: reader scan scores differ from the physical drawing/scan tape")
    count = np.bincount(cells, minlength=len(stage.rows))
    totals = np.bincount(cells, scores["reader"].to_numpy(), minlength=len(stage.rows))
    selected = rows["cell_index"].to_numpy()
    return rows.select(*PHYSICAL).with_columns(scan_count=pl.Series(count[selected]), reader=pl.Series(totals[selected]))


def read(v5, v6, reader=None):
    legacy, legacy_digest = _release(v5, "casmi-specworld-physics-v5-held", V5_REPORT)
    current, current_digest = _release(v6, "casmi-specworld-physics-v6-held", V6_REPORT)
    arm, arm_digest = (None, None) if reader is None else _release(reader, "casmi-specreader-frag-held-v1")
    scope = arm.get("scope") if arm is not None else None
    if scope not in (None, "quarter", "full-v4"):
        raise ValueError("unrecognized held reader scope")
    panels = QUARTER_PANELS if scope == "quarter" else FULL_PANELS
    if scope is not None and (arm["v6"] != current_digest or set(arm["stages"]) != set(panels)
                              or set(arm["outputs"]) != {f"{name}-scans.parquet" for name in panels}):
        raise ValueError("held reader release does not bind the locked lanes and comparator")
    names = ("forward_v4", "physics_v5") if arm is None else ("forward_v4", "physics_v5", "reader")
    result = {}
    guard = {}
    for name in panels:
        filename = f"{name}.parquet"
        base = _read(v6, current, filename, [*COLUMNS, "is_true"])
        physics = _read(v5, legacy, filename, [*COLUMNS, "physics"]).rename({"physics": "physics_v5"})
        exact_identity(base, physics, COLUMNS, f"{name}: archived comparators")
        rows = base.join(physics.select(*PHYSICAL, "physics_v5"), on=PHYSICAL, validate="1:1")
        if name in PANELS:
            columns = ["bag_id", "truth_formula"]
            if name == "w1":
                columns.append("disjoint_1713")
            queries = _read(v6, current, f"{name}-rr.parquet", columns)
        locked_w1 = quarter_w1(rows, queries) if scope is not None and name == "w1" else None
        if locked_w1 is not None:
            rows = locked_w1
        if arm is not None:
            values = _reader_scores(reader, arm, name, current, locked_w1).cast(
                {key: rows.schema[key] for key in (*PHYSICAL, "scan_count")},
            )
            exact_identity(rows, values, (*PHYSICAL, "scan_count"), f"{name}: fragment reader")
            rows = rows.join(values.drop("scan_count"), on=PHYSICAL, validate="1:1")
        if any(rows[n].null_count() or not rows[n].is_finite().all() for n in names):
            raise ValueError(f"{name}: fixed drawing scores are incomplete")
        if name in PANELS:
            if name == "w1":
                queries = queries.filter("disjoint_1713")
            result[name] = _conditional(rows, queries, names)
            if name == "w1" and result[name]["bags"] != 1181:
                raise ValueError("conditional W1 scope differs from the 1,181-bag reference")
        if name in (RIGHT, PERM):
            guard[name] = rows
    perm, starts = _ranks(guard[PERM], names)
    if len(starts) != 500:
        raise ValueError("SwapGuard permutation denominator differs from the fixed 500 bags")
    swaps = {}
    for name in names:
        right, wrong = (guard[view].select("qid", "ik14", pl.col(name).alias(LL)) for view in (RIGHT, PERM))
        stats = within_query_spearman(right, wrong)
        mrr = np.nan_to_num(perm[name]).mean()
        rho = stats["median_rho"]
        swaps[name] = stats | {"perm_mrr_at_25": float(mrr), "pass": bool(mrr <= .090 and rho is not None and rho <= .12)}
    return {"physics_v5": legacy_digest, "physics_v6_slate": current_digest, "reader": arm_digest,
            "conditional": result, "swapguard": swaps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--v5", type=Path, required=True)
    parser.add_argument("--v6", type=Path, required=True)
    parser.add_argument("--reader", type=Path)
    args = parser.parse_args()
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(check_unsealed(REBIND)))
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    receipt.write(out, read(args.v5, args.v6, args.reader))


if __name__ == "__main__":
    main()
