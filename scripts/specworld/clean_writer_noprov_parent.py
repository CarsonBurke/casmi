"""Reproduce and export the archived Stage2-v5.3 noprov SwapGuard control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from casmi.stage2_v5.features import ACQ_CONTEXT_COLS, PanelFeatureCache, fit_spread_floors
from casmi.stage2_v5.serve import export_stage2_bundle
from scripts.compset_align.read import _rhos
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.frontier_autopsy.ranking import Layout
from scripts.specworld.clean_writer_guard_preflight import ARCHIVE_SHA, CLEAN_ROOT, LANES, SHELF_SHA, _fixed_views
from scripts.specworld.fit_clean_writer_incumbent import LAW
from scripts.specworld.fit_union_incumbent_plus import _bound_archive
from scripts.specworld.read_union_incumbent import DRAW, REPORT, _artifact, _read
from scripts.stage2_v5.train_eval import fit_oof_panel, predict_zero_shot

FORMAT = "casmi-clean-writer-noprov-parent-v1"
PREDICT = dict(arm="noprov", include_s1=False, include_shelf_flag=False, swap_clean=True)


def _w1_native(data: Path, inputs: Inputs, expected: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
    shelf = data / CLEAN_ROOT / "shelf"
    stamp = _read(inputs, shelf / "manifest.json", SHELF_SHA)
    queries, _, _, _ = _bound_archive(data, inputs)
    acq = pl.read_parquet(_artifact(inputs, shelf, stamp, "queries.parquet")).sort("qid")
    if (
        stamp["format"] != LAW
        or len(queries) != expected["queries"]
        or not queries.select("qid").equals(acq.select("qid"))
    ):
        raise ValueError("W1 acquisitions must preserve the archived Stage2-v5.3 native owners")
    queries = queries.hstack(acq.select(ACQ_CONTEXT_COLS))
    rows = (
        pl.scan_parquet(_artifact(inputs, shelf, stamp, "features.parquet"))
        .filter(pl.col("in_k128") == 1)
        .collect(engine="streaming")
        .sort(*DRAW)
    )
    if (
        len(rows) != expected["rows"]
        or rows.select(DRAW).is_duplicated().any()
        or rows["from_clean_writer"].any()
        or rows["writer_pmi"].is_finite().any()
    ):
        raise ValueError("W1 native projection changed the historical shortlist or primary Writer coverage")
    rows = (
        rows.join(queries.select("qid", "truth_key"), on="qid", validate="m:1", maintain_order="left")
        .with_columns(is_true=(pl.col("key") == pl.col("truth_key")).fill_null(False))
        .drop("truth_key")
    )
    return rows, queries


def run(data: Path, out: Path) -> dict:
    data, out = map(check_unsealed, (data, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as work:
        archive = _read(inputs, data / REPORT, ARCHIVE_SHA)
        reference = archive["panels"][LANES[0]]["models"]["zs_w1d_noprov"]
        if not reference["swap_clean"] or not reference["swap"]["passed"]:
            raise ValueError("expected the archived passing noprov SwapGuard reference")
        config = archive["config"]
        threads = config["threads"]
        if grant() < threads:
            raise ValueError(f"run with {threads} admitted CPU threads to preserve the archived fit")
        rows, queries = _w1_native(data, inputs, archive["panels"]["w1-disjoint-k128"])
        recipe = dict(
            **PREDICT, rounds=config["rounds"], num_leaves=31, min_child_samples=50, lr=config["lr"], threads=threads,
        )
        fit = fit_oof_panel(rows, queries, **recipe)
        if fit["folds_source"] != "archived":
            raise ValueError("the native W1 parent must use the same archived family folds")
        rows.select("qid", "ik14", "key").with_columns(score=pl.Series(fit["scores"])).write_parquet(
            work / "w1-oof.parquet"
        )
        queries.select("qid", "fold_family").write_parquet(work / "w1-folds.parquet")

        right, perm = _fixed_views(data, inputs, archive["provenance"])
        r_rows, r_q = right
        r_cache = PanelFeatureCache.from_panel(r_rows, r_q)
        np_floors = fit_spread_floors(r_rows, r_q, np.ones(len(r_q), dtype=bool), cache=r_cache)
        score_tapes, mrr = [], []
        for tag, (held_rows, held_q), cache in zip(("right", "perm"), (right, perm), (r_cache, None), strict=True):
            scores = predict_zero_shot(
                fit["boosters"], [np_floors] * len(fit["boosters"]), held_rows, held_q, **PREDICT, cache=cache,
            )
            tape = held_rows.select("qid", "ik14", "key").with_columns(score=pl.Series(scores))
            tape.write_parquet(work / f"np500-{tag}.parquet")
            score_tapes.append(tape)
            mrr.append(float(Layout.from_rows(held_rows, held_q).rr(scores).mean()))
        rho, _ = _rhos(*score_tapes, ("score",), r_q)
        rho_value = rho["score"]["median_rho"]
        target = (reference["mrr"], reference["swap"]["perm_mrr"], reference["swap"]["median_rho"])
        observed = (*mrr, rho_value)
        if rho_value is None or tuple(round(value, 5) for value in observed) != target:
            raise ValueError(f"historical NP500 parent failed numerical parity ({observed} versus {target})")

        splits, gains = [], []
        for index, (booster, floors) in enumerate(zip(fit["boosters"], fit["floors"], strict=True)):
            export_stage2_bundle(
                work / f"fold-{index}", booster, fit["spec"], floors, tag=f"w1-noprov-swap-clean-fold-{index}",
            )
            splits.append(booster.feature_importance(importance_type="split"))
            gains.append(booster.feature_importance(importance_type="gain"))
        feature_usage = {
            name: {"splits": int(split.sum()), "fold_splits": split.tolist(), "gain": float(gain.sum())}
            for name, split, gain in zip(fit["spec"].names, np.asarray(splits).T, np.asarray(gains).T, strict=True)
        }
        writer_splits = sum(item["splits"] for name, item in feature_usage.items() if name.startswith("writer_"))
        result = {
            "format": FORMAT,
            "scope": "W1 native K128 family folds and archived NP500 fixed K64 ensemble",
            "recipe": recipe,
            "feature_names": list(fit["spec"].names),
            "feature_usage": feature_usage,
            "writer_splits": writer_splits,
            "w1_oof_mrr25": fit["mrr"],
            "w1_queries": len(queries),
            "w1_rows": len(rows),
            "np500_right_mrr25": mrr[0],
            "np500_perm_mrr25": mrr[1],
            "np500_rho": rho["score"],
            "np500_shared_right_floors": {"cols": list(np_floors.cols), "floors": np_floors.floors.tolist()},
            "historical_reference": reference,
            "historical_parity": True,
            "release_qualification": False,
            "inputs": inputs.digests,
            "source": receipt.file_digest(Path(__file__)),
            "outputs": {
                str(path.relative_to(work)): receipt.file_digest(path)
                for path in sorted(work.rglob("*")) if path.is_file()
            },
            "usage": scope.report(),
        }
        receipt.write(work / "manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    result = run(**vars(parser.parse_args()))
    print(json.dumps({name: result[name] for name in (
        "w1_oof_mrr25", "np500_right_mrr25", "np500_perm_mrr25", "np500_rho", "usage",
    )}), flush=True)


if __name__ == "__main__":
    main()
