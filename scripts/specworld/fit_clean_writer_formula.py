"""Fit the historical Stage-2 recipe with formula-relative clean Writer features."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import paired_report
from casmi.stage2_v5.features import ACQ_CONTEXT_COLS, FeatureSpec, build_features
from casmi.stage2_v5.serve import Stage2V5Ranker, export_stage2_bundle
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.fit_clean_writer_incumbent import LAW
from scripts.specworld.fit_union_incumbent_plus import (
    DRAW_KEY,
    FOLD_COUNTS,
    RECIPE,
    _bound_archive,
    _key_scores,
    _outputs,
)
from scripts.specworld.read_union_incumbent import DRAW, KEY, _artifact, _read
from scripts.stage2_v5.export_bundle import fit_full_booster
from scripts.stage2_v5.train_eval import fit_oof_panel

FORMAT = "casmi-clean-writer-formula-center-v1"
SHELF_SHA = "3ee62c7b4e867f0ea4d314dc027ffba56a247f0c8b1b83b7c02831b80b3d276e"
OLDER_OOF = Path("data/tmp/ranker_union_20261128/clean-writer-reach-and-order/oof")
OLDER_OOF_SHA = "52afd29680991ffa37bc6117d8d12d1a49394bf702dc925aa02ae44ba0a9c6db"
WRITER_SCORES = ("writer_clean_canon", "writer_clean_pmi", "writer_clean_issued")
SUFFIX = (*(f"{name}_formula_center" for name in WRITER_SCORES), "writer_clean_log_rank", "writer_clean_source")
MONOTONE = (1, 1, 1, -1, 0)


def formula_features(rows: pl.DataFrame, matrix: np.ndarray, spec: FeatureSpec):
    """Only finite clean Writer evidence from the same query and formula defines its mean."""
    values = rows.select(
        "qid", "formula", "from_clean_writer",
        pl.col("writer_clean_source_rank").cast(pl.Float32),
        *(pl.when(pl.col("from_clean_writer") & pl.col(name).is_finite()).then(pl.col(name)).alias(name)
          for name in WRITER_SCORES),
    )
    extra = values.select(
        *((pl.col(name) - pl.col(name).mean().over("qid", "formula")).cast(pl.Float32).alias(label)
          for name, label in zip(WRITER_SCORES, SUFFIX[:3], strict=True)),
        pl.col("writer_clean_source_rank").log1p().alias(SUFFIX[3]),
        pl.col("from_clean_writer").cast(pl.Float32).alias(SUFFIX[4]),
    )
    return np.concatenate((matrix, extra.to_numpy()), axis=1, dtype=np.float32), replace(
        spec, names=(*spec.names, *SUFFIX), monotone=(*spec.monotone, *MONOTONE),
    )


class FormulaPredictor:
    def __init__(self, ranker: Stage2V5Ranker):
        if ranker.spec.names[-len(SUFFIX):] != SUFFIX or ranker.spec.monotone[-len(SUFFIX):] != MONOTONE:
            raise ValueError("unexpected formula-centered Writer features")
        self.ranker = ranker

    def score_frame(self, rows: pl.DataFrame, queries: pl.DataFrame) -> np.ndarray:
        ordered = rows.with_row_index("_original_row").sort(DRAW)
        spec = self.ranker.spec
        matrix, base = build_features(ordered, queries.sort("qid"), self.ranker.floors,
                                      arm=spec.arm, include_s1=spec.include_s1,
                                      include_shelf_flag=spec.include_shelf_flag, swap_clean=spec.swap_clean)
        matrix, actual = formula_features(ordered, matrix, base)
        if actual != spec:
            raise ValueError("prediction differs from the fitted feature contract")
        return self.ranker.booster.predict(matrix)[np.argsort(ordered["_original_row"].to_numpy())]

    __call__ = score_frame


def load_predictor(path: Path, inputs: Inputs) -> FormulaPredictor:
    manifest = _read(inputs, path / "manifest.json")
    if (manifest["format"] != FORMAT or manifest["phase"] != "export"
            or manifest["recipe"] != RECIPE or manifest["source"] != receipt.file_digest(Path(__file__))):
        raise ValueError("external prediction requires the signed formula-centered W1 export")
    for name in ("model.txt", "stage2_v5.json"):
        _artifact(inputs, path, manifest, name)
    return FormulaPredictor(Stage2V5Ranker(path))


def _training(data: Path, shelf: Path, inputs: Inputs):
    signed = _read(inputs, shelf / "manifest.json", SHELF_SHA)
    if signed["format"] != LAW:
        raise ValueError("expected the verified W1 clean Writer K16 shelf")
    q, weights, baseline, _ = _bound_archive(data, inputs)
    acq = pl.read_parquet(_artifact(inputs, shelf, signed, "queries.parquet")).sort("qid")
    if not acq.select("qid").equals(q.select("qid")):
        raise ValueError("shelf acquisition owners changed")
    q = q.hstack(acq.select(ACQ_CONTEXT_COLS))
    rows = pl.read_parquet(_artifact(inputs, shelf, signed, "features.parquet")).sort(DRAW)
    rows = (rows.join(q.select("qid", "truth_key"), on="qid", validate="m:1", maintain_order="left")
            .with_columns(is_true=pl.col("metric_key") == pl.col("truth_key")).drop("truth_key"))
    if len(rows) != signed["rows"] or rows["from_clean_writer"].sum() != signed["added"]:
        raise ValueError("the exact training slate changed")
    return rows, q, weights, baseline


def _fit(stage: Path, inputs: Inputs, rows, queries, weights, baseline) -> dict:
    model = fit_oof_panel(rows, queries, **RECIPE, extra_features=formula_features, threads=min(4, grant()))
    if model["folds_source"] != "archived" or not np.isfinite(model["scores"]).all():
        raise ValueError("formula-centered replay requires every archived held fold")
    scored = rows.select(DRAW_KEY).with_columns(score=model["scores"])
    ranked = _key_scores(scored).sort(KEY)
    archive = _key_scores(pl.read_parquet(baseline, columns=[*KEY, "score"]))
    older = _read(inputs, OLDER_OOF / "manifest.json", OLDER_OOF_SHA)
    query_center = pl.read_parquet(_artifact(inputs, OLDER_OOF, older, "oof-keys.parquet")).sort(KEY)
    if not ranked.select(KEY).equals(query_center.select(KEY)):
        raise ValueError("the paired centering comparison changed the candidate keys")
    controls = {"archive": archive, "query_centered": query_center}
    paired = paired_report(queries, ranked, controls, chemistry_weights=pl.read_parquet(weights),
                           board_class_mix=True, cohort="w1-disj", draws=5000)
    for cls in ("C1", "C2", "C3"):
        subset = queries.filter(cls=cls)
        ids = subset.select("qid")
        paired[cls] = paired_report(subset, ranked.join(ids, on="qid", how="semi"),
                                    {k: v.join(ids, on="qid", how="semi") for k, v in controls.items()},
                                    draws=5000)["plain"]
    ranked.write_parquet(stage / "oof-keys.parquet")
    return {"features": list(model["spec"].names), "fit_folds": FOLD_COUNTS, "paired": paired}


def _export(stage: Path, inputs: Inputs, rows, queries, shelf, fit) -> dict:
    signed = _read(inputs, fit / "manifest.json")
    if (signed["format"] != FORMAT or signed["phase"] != "fit" or signed["recipe"] != RECIPE
            or signed["source"] != receipt.file_digest(Path(__file__))):
        raise ValueError("expected the qualifying W1 formula-centered OOF fit")
    _artifact(inputs, fit, signed, "oof-keys.parquet")
    booster, spec, floors = fit_full_booster(rows, queries, **RECIPE, extra_features=formula_features,
                                            threads=min(4, grant()))
    if list(spec.names) != signed["features"]:
        raise ValueError("external feature geometry differs from the family-held fit")
    export_stage2_bundle(stage, booster, spec, floors, tag="clean-writer-formula-w1-1713-held-only",
                         inputs={"family_oof": fit / "manifest.json", "shelf": shelf / "manifest.json"})
    owner = queries.head(1)
    example = rows.filter(pl.col("qid") == owner["qid"][0]).drop("is_true")
    restored = FormulaPredictor(Stage2V5Ranker(stage))(example, owner)
    matrix, base = build_features(example, owner, floors, arm=spec.arm, include_s1=spec.include_s1,
                                  include_shelf_flag=spec.include_shelf_flag)
    matrix, direct = formula_features(example, matrix, base)
    if direct != spec or not np.array_equal(restored, booster.predict(matrix)):
        raise ValueError("serialization changed the diagnostic predictor")
    return {"features": list(spec.names), "training_queries": len(queries), "release_approved": False}


def run(phase: str, data: Path, shelf: Path, out: Path, fit: Path | None = None) -> dict:
    data, shelf, out = map(check_unsealed, (data, shelf, out))
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        rows, queries, weights, baseline = _training(data, shelf, inputs)
        report = (_fit(stage, inputs, rows, queries, weights, baseline) if phase == "fit" else
                  _export(stage, inputs, rows, queries, shelf, check_unsealed(fit)))
        report.update(format=FORMAT, phase=phase, recipe=RECIPE, outputs=_outputs(stage), usage=scope.report(),
                      source=receipt.file_digest(Path(__file__)), inputs=inputs.digests)
        receipt.write(stage / "manifest.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fit", "export"))
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--shelf", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--fit", type=Path)
    args = cli.parse_args()
    if args.phase == "export" and args.fit is None:
        cli.error("export requires --fit")
    print(run(**vars(args))["usage"], flush=True)
