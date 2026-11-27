"""Substitute the yield-trained independent likelihood into the guarded frontier."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from scripts.forward_v3.report import LL, within_query_spearman
from scripts.frontier_autopsy.ranking import (
    BASES,
    ENGINES,
    IDENTITY,
    Layout,
    _indices,
    blend,
    cross_fit,
    standard_matrix,
    values,
)
from scripts.frontier_autopsy.run import quarantine
from scripts.frontier_autopsy.sources import FORWARD, FORWARD_ENDPOINT, FORWARD_FIT, _read, panels
from scripts.iso_unified.evaluate import paired
from scripts.modifinder_align.read import family_folds, zscore
from scripts.shared_yield.train import checked_yield_endpoint
from scripts.subspec.panels import DRAW, MODEL_ROW, _require_same

TREATMENT_SHA = "beabdbed093efc197027beae8f72284bace7532fd32aac58835517e1237ee164"
FRONTIER = Path("tmp/codex_frontier_autopsy_20261126")
FOUR = "four_engine_oof"


def treatment_tape(data: Path, root: Path, run: Path):
    guard = data / FORWARD_FIT
    saved, result = checked_yield_endpoint(run, guard)
    seal = _read(root / "scores.json")
    key = seal["binding"]
    old = _read(data / FORWARD / "scores.json")
    if (result["checkpoint"]["sha256"] != TREATMENT_SHA or key["checkpoint"] != result["checkpoint"]
            or key["fit_result"] != receipt.file_digest(run / "result.json")
            or key["endpoint_admission"] != saved["config"]["endpoint_admission"]
            or any(key[item] != old["binding"][item] for item in ("guard", "endpoint_admission", "matching_law"))):
        raise ValueError("new likelihood does not bind the registered yield treatment and frozen held geometry")
    signed(data / FORWARD_ENDPOINT, key["endpoint_admission"])
    paths = [root / "scores.json", run / "result.json", run / "ema_fixed.pt",
             run / "schedule.npy", guard, data / FORWARD_ENDPOINT]
    return seal, old, paths


def replace_forward(data: Path, root: Path, panel, seal: dict, original: dict):
    lane = "w1" if panel.name == "w1-disjoint" else panel.name
    old_dir = data / FORWARD
    old_marker = signed(old_dir / f"{lane}.json", original["panels"][lane])
    marker = signed(root / f"{lane}.json", seal["panels"][lane])
    base, new = _read(old_marker), _read(marker)
    if (any(new["binding"].get(k) != v for k, v in seal["binding"].items())
            or any(new["binding"][k] != base["binding"][k] for k in ("panel", "stage", "peaks"))
            or any(new[k] != base[k] for k in ("rows", "instances", "steps", "matching"))):
        raise ValueError(f"{lane}: held physical score bindings changed")
    score_path = signed(root / f"{lane}.parquet", new["output"])
    reference = signed(old_dir / f"{lane}.parquet", base["output"])
    identity = [*MODEL_ROW, "row", "scan_count"]
    src = pl.read_parquet(score_path)
    old = pl.read_parquet(reference, columns=[*identity, LL])
    _require_same(src, old, identity, f"{lane} yield versus archived physical rows and scans")
    if (src.height != new["rows"] or src["scan_count"].sum() != new["instances"]
            or not (src["panel"] == lane).all() or not src[LL].is_finite().all()):
        raise ValueError(f"{lane}: missing or nonfinite per-drawing likelihood")
    keys = DRAW if lane.startswith("np500-") else MODEL_ROW
    score_cols = ["forward", "forward_explained"]
    change = src.select(*keys, pl.col(LL).alias("forward"), pl.col("mean_explained").alias("forward_explained"))
    keep = panel.rows.select(*keys)
    change = change.join(keep, on=keys, how="semi")
    _require_same(keep, change, keys, f"{lane} frozen native frontier roster")
    archived = old.select(*keys, pl.col(LL).alias("forward")).join(keep, on=keys, how="semi")
    _require_same(panel.rows, archived, [*keys, "forward"], f"{lane} original frontier likelihood")
    return replace(panel, rows=panel.rows.drop(score_cols).join(change, on=keys, validate="1:1")), [
        old_marker, marker, reference, score_path,
    ]


def replay_weights(panel, fits, *, project: bool = True):
    """Apply the archived fold's coefficients without inspecting a held ranking."""
    queries, rows = panel.queries.sort("qid"), panel.rows.sort(IDENTITY)
    fold, _ = family_folds(queries)
    qids = queries["qid"].to_numpy()
    indices = np.searchsorted(qids, rows["qid"].to_numpy())
    row_folds = fold[indices]
    z, supported = standard_matrix(rows)
    scores = np.full(len(rows), np.nan)
    for i, fit in enumerate(fits):
        if fit["fold"] != i or fit["n"] != int((fold == i).sum()):
            raise ValueError(f"{panel.name}: archived family fold changed")
        row = row_folds == i
        weights = np.asarray([fit["weights"][name] for name in ENGINES], np.float64)
        scores[row] = blend(z[row], supported[row], weights)
    per = queries.select("qid", "family").with_columns(
        pl.Series(FOUR, Layout.from_rows(rows, queries).rr(scores)),
    )
    if project and BASES[panel.name]:
        parent = panel.shelf.sort(IDENTITY) if panel.shelf is not None else rows
        shelf = Layout.from_rows(parent, queries)
        index = _indices(parent, rows) if panel.shelf is not None else np.arange(len(rows))
        increment = np.zeros(len(parent))
        increment[index] = np.where(supported, scores, 0.)
        parent_q = parent["qid"].to_numpy()
        active = np.isin(parent_q, qids[np.unique(indices[supported])])
        parent_fold = fold[np.searchsorted(qids, parent_q)]
        for base in BASES[panel.name]:
            norm = parent.select(zscore(base).alias(base))[base].to_numpy()
            dose = np.asarray([fit["incremental"][base] for fit in fits])[parent_fold]
            combined = np.where(active & (dose > 0.), norm + dose * increment, values(parent, base))
            per = per.with_columns(pl.Series(f"{base}_plus_four", shelf.rr(combined)))
    return per, rows.select(*DRAW, "forward").with_columns(pl.Series(FOUR, scores))


def compare(new: pl.DataFrame, old: pl.DataFrame, columns: tuple[str, ...]) -> dict:
    keys = ["qid", "family"]
    _require_same(new, old, keys, "frozen family cohort")
    joined = new.select(*keys, *columns).join(old.select(*keys, *columns), on=keys, validate="1:1", suffix="_old")
    return {
        col: {
            "previous_mrr": joined[f"{col}_old"].mean(), "mrr": joined[col].mean(),
            **paired((joined[col] - joined[f"{col}_old"]).to_numpy(), joined["family"].to_numpy()),
        }
        for col in columns
    }


def np_gates(right, swap, swap_per):
    result = {}
    for col in ("forward", FOUR):
        rho = within_query_spearman(right.select(*DRAW, pl.col(col).alias(LL)),
                                   swap.select(*DRAW, pl.col(col).alias(LL)))
        perm = swap_per[col].mean() if col in swap_per.columns else None
        result[col] = {
            "perm_mrr": perm, "right_vs_swap": rho,
            "passes_both": (perm is not None and perm <= .100 and rho["median_rho"] is not None
                            and rho["median_rho"] <= .25),
        }
    return result


def replay(data: Path, root: Path, run: Path, frontier: Path, out: Path):
    old_root = frontier / "copy-qualified"
    veto = frontier / "treecross-copy-veto.json"
    seal, original, source_paths = treatment_tape(data, root, run)
    audit = _read(veto)["config"]
    sources = iter(panels(data))
    right = next(sources)
    swap = next(sources)
    if (right.name, swap.name) != ("np500-table", "np500-table_perm"):
        raise ValueError("expected the frozen paired K64 lanes first")
    frozen_swap = quarantine(swap, veto, audit, right)
    frozen_right = quarantine(right, veto, audit)
    new_swap, perm_proof = replace_forward(data, root, frozen_swap, seal, original)
    out.mkdir(parents=True, exist_ok=False)
    result = {}
    for base in chain((frozen_right,), (quarantine(p, veto, audit) for p in sources)):
        name = base.name
        member = old_root / f"{name}.json"
        saved = _read(member)
        paths = [*base.inputs, *(frozen_swap.inputs if name == right.name else [])]
        original_digests = saved["inputs"]["inputs"]
        if any(receipt.file_digest(p) not in original_digests for p in set(paths)):
            raise ValueError(f"{name}: comparator source changed since the copy-qualified run")
        previous_path = signed(old_root / f"{name}-queries.parquet", saved["inputs"]["outputs"][0])
        previous = pl.read_parquet(previous_path)
        current, newer = replace_forward(data, root, base, seal, original)
        config, per, _ = cross_fit(current, new_swap if name == right.name else None)
        fits = saved["config"]["fits"]
        before, before_rows = replay_weights(base, fits)
        after, _ = replay_weights(current, fits)
        columns = (FOUR, *(f"{c}_plus_four" for c in BASES[name]))
        for col, summary in compare(before, previous, columns).items():
            if summary["delta"] != 0. or not np.allclose(summary["ci95"], [0., 0.], atol=1e-14, rtol=0.):
                raise ValueError(f"{name}: archived {col} differs under its original weights")
        result[name] = {
            "rank": config,
            "refit_vs_previous": compare(per, previous, ("forward", *columns)),
            "frozen_vs_previous": compare(after, previous, columns),
        }
        if name == right.name:
            paths += perm_proof
            old_swap_per, old_swap_rows = replay_weights(frozen_swap, fits)
            perm, swap_rows = replay_weights(new_swap, config["fits"])
            frozen_perm, frozen_swap_rows = replay_weights(new_swap, fits)
            _, refit_rows = replay_weights(current, config["fits"])
            _, frozen_rows = replay_weights(current, fits)
            for observed, expected in ((perm[FOUR], per["swap_four_oof"]),
                                       (old_swap_per[FOUR], previous["swap_four_oof"])):
                if not observed.equals(expected, check_names=False):
                    raise ValueError("held swap replay changed reciprocal ranks")
            old_swap_per = old_swap_per.with_columns(pl.lit(saved["config"]["swap_standalone"]["forward"]).alias("forward"))
            perm = perm.with_columns(pl.lit(config["swap_standalone"]["forward"]).alias("forward"))
            frozen_perm = frozen_perm.with_columns(perm["forward"])
            result[name]["gates"] = {
                "original": np_gates(before_rows, old_swap_rows, old_swap_per),
                "refit": np_gates(refit_rows, swap_rows, perm),
                "frozen": np_gates(frozen_rows, frozen_swap_rows, frozen_perm),
            }
        ranks_path = out / f"{name}-queries.parquet"
        refit = [*columns, *ENGINES]
        per.select("qid", "family", *refit).join(
            after.select("qid", *(pl.col(c).alias(f"{c}_frozen") for c in columns)),
            on="qid", validate="1:1",
        ).write_parquet(ranks_path)
        result[name]["binding"] = receipt.receipt(
            {"inputs": sorted(set([*paths, *newer, *source_paths, member, previous_path])),
             "outputs": [ranks_path],
             "scripts": [Path(__file__), *sorted((Path(__file__).parents[1] / "frontier_autopsy").glob("*.py"))]},
            {"checkpoint": seal["binding"]["checkpoint"], "frozen_coefficients": fits},
        )
        print(json.dumps({"panel": name, **{k: result[name][k] for k in ("refit_vs_previous", "frozen_vs_previous")}}),
              flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path, default=Path("runs/forward/v4-yield-quartet"))
    parser.add_argument("--scores", type=Path, default=Path("data/tmp/codex_shared_yield_20261126/treatment-scores"))
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    with usage.Scope() as scope:
        result = replay(opts.data.resolve(), opts.scores.resolve(), opts.run.resolve(), opts.data.resolve() / FRONTIER, opts.out)
    receipt.write(opts.out / "report.json", {"panels": result, "usage": scope.report()})


if __name__ == "__main__":
    main()
