"""Evaluate SpecDuel standalone on locked same-formula panels (W1, H1-k128, NP500-table, NP500-k128) + NP500 SwapGuard.

Compares paired family-bootstrap 95% CIs directly against archived Forward-v4.0 and Physics-v5
using the exact locked physical acquisition stages and metric definitions from read_fragment_reader.py.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.metric import grouped_rr
from casmi.specduel.infer import SpecDuelScorer, build_full_spectra, load_specduel
from casmi.specworld.data import check_unsealed
from scripts.forward_v3.report import LL, within_query_spearman
from scripts.frag_physics.roster import Inputs
from scripts.iso_unified.evaluate import paired
from scripts.path_ion_fit.report import PHYSICAL, exact_identity
from scripts.specworld.physics_data import REBIND, open_panel
from scripts.specworld.read_fragment_reader import (
    PERM,
    RIGHT,
    V5_REPORT,
    V6_REPORT,
    _read,
    _release,
    quarter_w1,
)

DEFAULT_V5 = Path("data/tmp/specworld_physics_v5_20261127/eval")
DEFAULT_V6 = Path("data/tmp/specworld_physics_v6_20261128/continuation-eval")
DEFAULT_FORWARD = Path("runs/forward/v4-cascade-normuon/ema_fixed.pt")
ALL_PANELS = ("np500-table", "np500-table_perm", "np500-k128", "h1-k128", "w1")


def _ranks(rows: pl.DataFrame, names: tuple[str, ...]):
    rows = rows.sort("bag_id")
    ids = rows["bag_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    truth = rows["is_true"].to_numpy()
    keys = rows["key"].to_numpy()
    return {name: grouped_rr(starts, truth, rows[name].to_numpy(), keys) for name in names}, starts


def _conditional(rows: pl.DataFrame, queries: pl.DataFrame, names: tuple[str, ...]) -> dict:
    rows = rows.join(queries.select("bag_id", "truth_formula"), on="bag_id", validate="m:1", how="inner")
    rows = rows.filter(pl.col("formula") == pl.col("truth_formula"))
    comp = rows.group_by("bag_id").agg(
        pl.col("is_true").any().alias("truth"), (~pl.col("is_true")).any().alias("rival"),
    ).filter(pl.col("truth") & pl.col("rival"))
    rows = rows.join(comp.select("bag_id"), on="bag_id", how="semi").sort("bag_id")
    rr, starts = _ranks(rows, names)
    families = rows["truth_formula"].to_numpy()[starts]
    return {
        "bags": int(len(starts)),
        "mrr_at_25": {name: float(score.mean()) for name, score in rr.items()},
        "paired": {
            f"{name}_vs_{ref}": paired(rr[name] - rr[ref], families, draws=5000)
            for i, name in enumerate(names) for ref in names[:i]
        },
    }


def score_locked_panel(name: str, data: Path, v6_root: Path, v6_report: dict, scorer: SpecDuelScorer) -> tuple[pl.DataFrame, dict]:
    """Score every same-formula (bag_id, formula) group in a locked physical panel."""
    t0 = time.monotonic()
    source = Inputs()
    panel = open_panel(name, source, data, max_cuts=3, load_native_features=False)
    rows = panel.rows

    # On W1, restrict to the locked 1,181 disjoint competitive same-formula bags.
    if name == "w1":
        queries = _read(v6_root, v6_report, "w1-rr.parquet", ["bag_id", "truth_formula", "disjoint_1713"])
        scope = quarter_w1(_read(v6_root, v6_report, "w1.parquet", [*PHYSICAL, "formula", "is_true"]), queries)
        rows = rows.join(scope.select(*PHYSICAL), on=PHYSICAL, how="semi")
    elif name in ("h1-k128", "np500-k128"):
        queries = _read(v6_root, v6_report, f"{name}-rr.parquet", ["bag_id", "truth_formula"])
        rows = rows.join(queries.select("bag_id", "truth_formula"), on="bag_id", how="inner").filter(
            pl.col("formula") == pl.col("truth_formula")
        ).drop("truth_formula")

    # Map cell_index -> physical scans from panel.cell / panel.scan.
    keep_cells = set(rows["cell_index"].to_list())
    cell_arr = panel.cell
    scan_arr = panel.scan
    cell_scans: dict[int, list[int]] = {}
    for c_i, s_i in zip(cell_arr.tolist(), scan_arr.tolist(), strict=True):
        if c_i in keep_cells:
            cell_scans.setdefault(c_i, []).append(s_i)

    unique_scans = np.array(sorted({s for sc in cell_scans.values() for s in sc}), dtype=np.int64)
    packed_spectra = build_full_spectra(panel.spectra.store, unique_scans)
    scan_to_slot = {int(s): idx for idx, s in enumerate(unique_scans.tolist())}
    stores = [panel.graph.store]

    # Group by (bag_id, formula) so every candidate competes inside its exact same-formula finalist set!
    out_cells: list[int] = []
    out_scores: list[float] = []
    out_copeland: list[float] = []
    out_ll: list[float] = []
    n_groups = 0

    for (bag_id, formula), grp in rows.group_by(["bag_id", "formula"], maintain_order=True):
        c_idxs = grp["cell_index"].to_list()
        m_rows = grp["row"].to_list()
        # All candidates in a bag share the bag's physical scan list (take sorted union to be exact).
        bag_scan_ids = sorted({s for c_i in c_idxs for s in cell_scans[c_i]})
        scan_slots = np.array([scan_to_slot[s] for s in bag_scan_ids], dtype=np.int64)
        mol_refs = [(0, int(r)) for r in m_rows]
        res = scorer.score_bag(stores, packed_spectra, mol_refs, scan_slots)
        out_cells.extend(c_idxs)
        out_scores.extend(res["score"].tolist())
        out_copeland.extend(res["copeland"].tolist())
        out_ll.extend(res["raw_ll"].tolist())
        n_groups += 1

    scored = pl.DataFrame({
        "cell_index": pl.Series(out_cells, dtype=rows.schema["cell_index"]),
        "specduel": pl.Series(out_scores, dtype=pl.Float64),
        "specduel_copeland": pl.Series(out_copeland, dtype=pl.Float64),
        "specduel_ll": pl.Series(out_ll, dtype=pl.Float64),
    })
    joined = rows.select(*PHYSICAL, "cell_index").join(scored, on="cell_index", how="left", validate="1:1").drop("cell_index")
    if joined["specduel"].null_count() or not joined["specduel"].is_finite().all():
        raise ValueError(f"{name}: non-finite or missing SpecDuel scores")
    dt = time.monotonic() - t0
    stats = {"panel": name, "rows": len(joined), "groups": n_groups, "scans": len(unique_scans), "wall_s": round(dt, 2)}
    print(json.dumps(stats), flush=True)
    return joined, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--forward", default=DEFAULT_FORWARD, type=Path)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--v5", default=DEFAULT_V5, type=Path)
    parser.add_argument("--v6", default=DEFAULT_V6, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--panel", action="append", choices=ALL_PANELS)
    args = parser.parse_args()

    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("SpecDuel standalone evaluation requires GPU via mlq and gpuscope")
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(check_unsealed(REBIND).resolve()))

    panels = tuple(args.panel) if args.panel else ALL_PANELS
    out = check_unsealed(args.out)
    out.mkdir(parents=True, exist_ok=True)

    v5_report, v5_digest = _release(check_unsealed(args.v5), "casmi-specworld-physics-v5-held", V5_REPORT)
    v6_report, v6_digest = _release(check_unsealed(args.v6), "casmi-specworld-physics-v6-held", V6_REPORT)

    device = torch.device("cuda")
    model = load_specduel(args.checkpoint, args.forward, device)
    scorer = SpecDuelScorer(model, device)

    names = ("forward_v4", "physics_v5", "specduel")
    conditional_res = {}
    guard_tables = {}
    panel_stats = {}

    with usage.Scope() as scope:
        for name in panels:
            sd_df, stats = score_locked_panel(name, check_unsealed(args.data), check_unsealed(args.v6), v6_report, scorer)
            panel_stats[name] = stats
            sd_df.write_parquet(out / f"{name}-scores.parquet")

            cols = (*PHYSICAL, "formula", "key", "scan_count", "forward_v4")
            base = _read(check_unsealed(args.v6), v6_report, f"{name}.parquet", [*cols, "is_true"])
            phys = _read(check_unsealed(args.v5), v5_report, f"{name}.parquet", [*cols, "physics"]).rename({"physics": "physics_v5"})
            exact_identity(base, phys, cols, f"{name}: archived comparators")
            merged = base.join(phys.select(*PHYSICAL, "physics_v5"), on=PHYSICAL, validate="1:1")

            if name == "w1":
                queries = _read(check_unsealed(args.v6), v6_report, "w1-rr.parquet", ["bag_id", "truth_formula", "disjoint_1713"])
                merged = quarter_w1(merged, queries)
                queries = queries.filter("disjoint_1713")
            elif name != PERM:
                queries = _read(check_unsealed(args.v6), v6_report, f"{name}-rr.parquet", ["bag_id", "truth_formula"])
            else:
                queries = None

            merged = merged.join(
                sd_df.cast({k: merged.schema[k] for k in PHYSICAL}).select(*PHYSICAL, "specduel"),
                on=PHYSICAL, how="inner" if name in ("h1-k128", "np500-k128") else "left", validate="1:1",
            )
            if merged["specduel"].null_count():
                raise ValueError(f"{name}: missing SpecDuel join rows")

            if queries is not None:
                conditional_res[name] = _conditional(merged, queries, names)
                print(json.dumps({"conditional": name, **conditional_res[name]}), flush=True)
            if name in (RIGHT, PERM):
                guard_tables[name] = merged

        swapguard = {}
        if RIGHT in guard_tables and PERM in guard_tables:
            perm_rr, starts = _ranks(guard_tables[PERM], names)
            if len(starts) != 500:
                raise ValueError(f"expected 500 SwapGuard bags, got {len(starts)}")
            for nm in names:
                r_df, w_df = (guard_tables[v].select("qid", "ik14", pl.col(nm).alias(LL)) for v in (RIGHT, PERM))
                st = within_query_spearman(r_df, w_df)
                mrr = float(np.nan_to_num(perm_rr[nm]).mean())
                rho = st["median_rho"]
                swapguard[nm] = st | {
                    "perm_mrr_at_25": mrr,
                    "pass_official": bool(mrr <= 0.100 and rho is not None and rho <= 0.25),
                    "pass_strict": bool(mrr <= 0.090 and rho is not None and rho <= 0.12),
                }
            print(json.dumps({"swapguard": swapguard}), flush=True)

        report = {
            "format": "casmi-specduel-standalone-eval-v1",
            "checkpoint": receipt.file_digest(check_unsealed(args.checkpoint)),
            "forward": receipt.file_digest(check_unsealed(args.forward)),
            "physics_v5": v5_digest,
            "physics_v6": v6_digest,
            "panels": panel_stats,
            "conditional": conditional_res,
            "swapguard": swapguard,
            "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30,
            "usage": scope.report(),
        }
        receipt.write(out / "report.json", report)


if __name__ == "__main__":
    main()
