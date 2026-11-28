"""Measure feature-block sensitivity of the frozen clean Writer NP500 replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from casmi.stage2_v5.clean_writer_features import FEATURE_NAMES, clean_features
from casmi.stage2_v5.features import CURATED_FLAG_COLS, build_features, drop_writer_features
from casmi.stage2_v5.serve import Stage2V5Ranker
from scripts.compset_align.read import _rhos
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.frontier_autopsy.ranking import Layout
from scripts.specworld import clean_writer_guard_preflight as preflight
from scripts.specworld import clean_writer_guard_replay as guard
from scripts.specworld.fit_union_incumbent_plus import RECIPE
from scripts.specworld.read_clean_writer_formula_held import PREFLIGHT_SHA
from scripts.specworld.read_union_incumbent import DRAW, REPORT, _artifact, _read

GUARD_SHA = "743300cf551f114fcb55f198bf8b5e5591778706ff9a34953a5f97b69d0301e8"
PROVENANCE = set(CURATED_FLAG_COLS) | {
    "is_known_db", "is_novel_only", "n_curated_dbs", "n_routes_log", "np_likeness",
    "log_formula_n_cands", "formula_share", "formula_pub_share", "formula_pub_count", "formula_np_count",
}


class Interventions:
    """Evaluate masked columns in the same native feature matrix and model."""

    def __init__(self, booster: Stage2V5Ranker):
        self.booster = booster
        self.scores: dict[str, np.ndarray] = {}
        self.columns: dict[str, list[str]] = {}

    def score_frame(self, rows: pl.DataFrame, queries: pl.DataFrame) -> np.ndarray:
        if not rows.select(DRAW).equals(rows.select(DRAW).sort(DRAW)):
            raise ValueError("guard feature rows must remain in literal draw order")
        model = self.booster
        spec = model.spec
        matrix, base = build_features(rows, queries.sort("qid"), model.floors, arm=spec.arm,
                                      include_s1=spec.include_s1, include_shelf_flag=spec.include_shelf_flag,
                                      swap_clean=spec.swap_clean)
        matrix, built = clean_features(rows, matrix, base)
        if spec != built or model.uses_graph:
            raise ValueError("the attribution requires the exact frozen feature layout")

        predict = model.booster.predict
        self.scores = {"full": predict(matrix)}
        caps = {name for name in spec.names if name.startswith("cap_")}
        all_writer = {name for name in spec.names if name.startswith("writer_")}
        blocks = {
            "no_clean_writer": set(FEATURE_NAMES),
            "no_popularity": caps,
            "no_provenance": caps | PROVENANCE,
            "no_provenance_or_writer": caps | PROVENANCE | all_writer,
        }
        masked_writer = drop_writer_features(matrix, spec)
        self.scores["no_writer"] = predict(masked_writer)
        self.columns = {"no_writer": sorted(all_writer)}
        for name, excluded in blocks.items():
            indices = [i for i, feature in enumerate(spec.names) if feature in excluded]
            modified = masked_writer.copy() if name == "no_provenance_or_writer" else matrix.copy()
            modified[:, [i for i in indices if name != "no_provenance_or_writer" or spec.names[i] not in all_writer]] = np.nan
            self.scores[name] = predict(modified)
            self.columns[name] = [spec.names[i] for i in indices]
        return self.scores["full"]


def run(data: Path, root: Path, out: Path) -> dict:
    data, root, out = map(check_unsealed, (data, root, out))
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        archive = _read(inputs, data / REPORT, preflight.ARCHIVE_SHA)
        existing = _read(inputs, root / "guard-replay/swapguard.json", GUARD_SHA)
        export = root / "guard-preflight"
        fit = _read(inputs, export / "preflight.json", PREFLIGHT_SHA)
        for name in ("ranker/stage2_v5.json", "ranker/model.txt"):
            _artifact(inputs, export, fit, name)
        ranker = Stage2V5Ranker(export / "ranker")
        if fit["recipe"] != RECIPE or list(ranker.spec.names) != fit["features"]:
            raise ValueError("expected the signed 123-feature guard booster")
        model = Interventions(ranker)
        routes, spectra = guard._inputs(data, root, inputs)
        tables, metrics = {}, {}
        for arm, (rows, queries) in zip(guard.ARMS, preflight._fixed_views(data, inputs, archive["provenance"]), strict=True):
            offers = guard._offers(data, root, arm, routes, spectra, queries, inputs)
            scored, _ = guard._score_views(model, rows, queries, offers)
            expected = pl.read_parquet(_artifact(inputs, root / "guard-replay", existing, f"{arm}-scores.parquet"))
            if not scored.equals(expected):
                raise ValueError("the unmasked prediction does not reproduce the signed guard bit for bit")
            labels = scored.join(queries.select("qid", "truth_key"), on="qid", validate="m:1", maintain_order="left")
            layout = Layout.from_rows(labels.with_columns(is_true=pl.col("key") == pl.col("truth_key")), queries)
            tables[arm] = scored.drop("score").with_columns(*(pl.Series(name, score) for name, score in model.scores.items()))
            metrics[arm] = {name: float(layout.rr(score).mean()) for name, score in model.scores.items()}
            tables[arm].write_parquet(stage / f"{arm}.parquet")
        rho = _rhos(tables["right"], tables["perm"], tuple(model.scores), queries)[0]
        report = {"format": "casmi-clean-writer-guard-attribution-v1", "mrr25": metrics, "rho": rho,
                  "masked_features": model.columns, "inputs": inputs.digests, "usage": scope.report(),
                  "source": receipt.file_digest(Path(__file__)),
                  "outputs": {p.name: receipt.file_digest(p) for p in sorted(stage.iterdir())}}
        receipt.write(stage / "report.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    result = run(**vars(cli.parse_args()))
    print(json.dumps({name: result[name] for name in ("mrr25", "rho")}), flush=True)
