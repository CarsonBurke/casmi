"""Run the signed fitted formula posterior on a label-free acquisition roster."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numba
import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.compile_cache import grant
from casmi.generate.formula_score import N_FEATURES, ion_channels
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_feedback_verify import snapshot
from scripts.editsearch.c3_formula_diagnose import _physical_scans
from scripts.editsearch.c3_formula_fit_features import FORMAT as FEATURE_FORMAT
from scripts.editsearch.c3_formula_fit_features import (
    PPM,
    RESIDUALS,
    _batch,
    _feature_rows,
    _formula_menu,
    _vector_formula,
)
from scripts.editsearch.c3_formula_fit_read import FIT_FORMAT, _score
from scripts.editsearch.c3_macro_inputs import _neutral_masses

FORMAT = "c3-formula-prediction-v1"
CHUNK = 128
PAIR_SCHEMA = {"spectrum_row": pl.Int64, "foreign_row": pl.Int64, "foreign_precursor": pl.Float64}


def predict(queries: Path, spectra: Path, fitted: Path, features: Path, index: Path, out: Path,
            *, controls: bool = False, prefix: int | None = None) -> None:
    """Predict from measured scan ordinals and immutable learned coefficients."""
    if prefix is not None and (prefix < 1 or controls):
        raise ValueError("a positive issuance prefix requires a prediction-only run")
    fit_path, feature_path = fitted / "manifest.json", features / "manifest.json"
    fit = read_json(fit_path)
    tape = read_json(require_digest(feature_path, fit["inputs"]["features"]))
    if (fit["config"]["format"] != FIT_FORMAT or tape["config"]["format"] != FEATURE_FORMAT
            or tape["config"]["ppm"] != PPM):
        raise ValueError("the fitted posterior requires its native 20 ppm feature definition")
    winner = fit["config"]["winner"]
    model_path = require_digest(fitted / f"{winner}.txt", fit["outputs"][f"{winner}.txt"])
    cfg = fit["config"]["fit"][winner]
    columns, t = tuple(cfg["columns"]), float(cfg["temperature"])
    if not np.isfinite(t) or t <= 0:
        raise ValueError("invalid fitted formula temperature")
    workers = min(grant(), numba.config.NUMBA_NUM_THREADS, 4)
    numba.set_num_threads(workers)
    src = {"query_roster": queries, "fit": fit_path, "features": feature_path, "coef": model_path}
    for name, file in zip(("index", "mass", "formula"), ("meta.json", "group_mass.npy", "group_formula.npy"), strict=True):
        src[f"native_{name}"] = require_digest(index / file, tape["inputs"][f"native_{name}"])
    physical = spectra / "meta.parquet"

    with usage.Scope() as scope:
        before = snapshot(spectra)
        q = pl.read_parquet(queries, columns=["qid", "spectra"]).cast({"qid": pl.Int64, "spectra": pl.List(pl.Int64)})
        if not q.height or q.null_count().sum_horizontal().item() or q["qid"].is_duplicated().any():
            raise ValueError("measurement input requires one unique qid and scan list per query")
        rows = q["spectra"].explode(empty_as_null=False)
        if rows.null_count() or rows.is_duplicated().any() or (len(rows) and rows.min() < 0):
            raise ValueError("each physical scan must have one query assignment")
        measured = (_neutral_masses(q, physical) if len(rows)
                    else pl.DataFrame(schema={"qid": pl.Int64, "query_mass": pl.Float64}))
        q = (q.join(measured, on="qid", how="left", validate="1:1")
             .with_columns(pool=pl.lit("query")).sort("qid"))
        scans = _physical_scans(q, physical).filter(scan_status="usable")
        ions = [name for name in scans["adduct"].unique() if ion_channels(name)]
        scans = (scans.filter(pl.col("adduct").is_in(ions))
                 .with_columns(pool=pl.lit("query"), lib=pl.lit(None, pl.String))
                 .sort("qid", "adduct", "spectrum_row"))
        mass, formula = (np.load(src[f"native_{name}"], mmap_mode="r", allow_pickle=False)
                         for name in ("mass", "formula"))
        name = lru_cache(32768)(lambda i: _vector_formula(formula[i]))
        model = lgb.Booster(model_file=str(model_path))
        scores, precursor = [], []
        no_foreign = pl.DataFrame(schema=PAIR_SCHEMA)
        for part in q.iter_slices(CHUNK):
            scans_part = scans.join(part.select("qid"), on="qid", how="semi")
            if scans_part.is_empty():
                base, _, groups = _formula_menu(part, mass, name)
                base = base.with_columns(pl.lit(0.).alias(k) for k in RESIDUALS[3:6])
                block = _feature_rows(base, formula[groups], np.zeros((len(base), N_FEATURES)))
            else:
                frames, _, _, _ = _batch(part, scans_part, no_foreign, spectra, mass, formula, name, workers)
                block = frames.get("right")
            if block is not None and block.height:
                ranked = _score(block.sort("pool", "qid", "abs_ppm", "formula"), model, "fitted", columns, t, workers)
                if prefix is not None:
                    ranked = ranked.filter(pl.col("rank") <= prefix)
                scores.append(ranked.select("qid", "formula", "score", "posterior", "rank"))
                if controls:
                    precursor.append(block.select("qid", "formula", "abs_ppm")
                                     .sort("qid", "abs_ppm", "formula")
                                     .with_columns(rank=pl.col("formula").cum_count().over("qid"))
                                     .select("qid", "formula", "rank"))
        if before != snapshot(spectra):
            raise ValueError("the physical spectra changed during formula inference")
        schema = {"qid": pl.Int64, "formula": pl.String, "score": pl.Float64,
                  "posterior": pl.Float64, "rank": pl.UInt32}
        order = pl.concat(scores).select(*schema).cast(schema) if scores else pl.DataFrame(schema=schema)

    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        order.write_parquet(dest / "ranks.parquet")
        if controls:
            right = order.select("qid", "formula", "rank").with_columns(arm=pl.lit("right"))
            mass_only = (pl.concat(precursor) if precursor else right.head(0).drop("arm"))
            pl.concat((right, mass_only.with_columns(arm=pl.lit("precursor")))).write_parquet(dest / "controls.parquet")
        q.select("qid", "query_mass").write_parquet(dest / "queries.parquet")
        config = {"format": FORMAT, "rows": len(order), "queries": len(q), "ppm": PPM, "workers": workers,
                  "physical": before, "scope": scope.report()}
        if prefix is not None:
            config["prefix"] = prefix
        meta = receipt.receipt(src | {"code": Path(__file__)}, config)
        meta["outputs"] = {p.name: receipt.file_digest(p) for p in sorted(dest.iterdir())}
        receipt.write(dest / "prediction.json", meta)
    print({"queries": len(q), "formula_hypotheses": len(order)}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("queries", "spectra", "fitted", "features", "index", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--controls", action="store_true", help="seal right and exact mass-only ranks on the same menu")
    parser.add_argument("--prefix", type=int, help="seal at most this many hypotheses per query")
    predict(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
