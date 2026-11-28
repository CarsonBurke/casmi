"""Price the clean Writer ranker on the frozen NP500 shelf without clean offers."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from casmi.stage2_v5.clean_writer_features import FEATURE_VERSION, RAW_RANK, RAW_SCORES, clean_features
from casmi.stage2_v5.features import ACQ_CONTEXT_COLS, build_features
from casmi.stage2_v5.serve import export_stage2_bundle
from scripts.compset_align.read import _rhos
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.four_engine_regime.inputs import panels
from scripts.frag_physics.roster import Inputs
from scripts.frontier_autopsy.ranking import Layout
from scripts.specworld.fit_clean_writer_incumbent import LAW
from scripts.specworld.fit_union_incumbent_plus import RECIPE, _bound_archive
from scripts.specworld.read_union_incumbent import DRAW, REPORT, ROOT, _artifact, _read
from scripts.specworld.union_native_stock import NP500_ARCHIVE
from scripts.specworld.union_spectrum_views import open_np500_archive
from scripts.stage2_v5.export_bundle import fit_full_booster
from scripts.stage2_v5.panels import (
    CURATED_FLAGS,
    DEFAULT_FWD_DIR,
    DEFAULT_TC_DIR,
    DEFAULT_WRITER_V5_DIR,
    META_COLS,
    STRUCTURES_DB,
    _attach_curated_flags,
    _attach_e2e,
    _attach_forward,
    _attach_treecross,
    _attach_writer_v5,
)

E2E_DIR = Path("tmp/e2e_v10_2_20261127/eval")
CLEAN_ROOT = ROOT / "clean-writer-reach-and-order"
SHELF_SHA = "3ee62c7b4e867f0ea4d314dc027ffba56a247f0c8b1b83b7c02831b80b3d276e"
OOF_SHA = "52afd29680991ffa37bc6117d8d12d1a49394bf702dc925aa02ae44ba0a9c6db"
ARCHIVE_SHA = "a4c7fc6551a4782f6f42add9c56766f306c0c2d7be38dcdf44556512b4782f56"
LANES = ("np500-table", "np500-table_perm")
SCORE_PINS = {
    E2E_DIR / "np500-table-k64.parquet": "180bb232129362a48ef7f6282d234e9b76f8fd81abc77e6288317b0964c0f3a5",
    E2E_DIR / "np500-table_perm-k64.parquet": "c2207ea8cd5aa09cfc07f1c13f42a61136adc9cf305bde03f396e59b3b08d928",
    DEFAULT_FWD_DIR / "np500-table.parquet": "65f735b86df923379ecb14e2a2195998a248e5f0253c16ea0c7523920f80e3cb",
    DEFAULT_FWD_DIR / "np500-table_perm.parquet": "a82231036177ff21096906a1733b424561f7fc5d733c542b06d46b6ee21ccd30",
    DEFAULT_TC_DIR / "gate/np500_table_k64.parquet": "bd2f3f16bdb56cfc0f8172766a2f1df984cfdeec268a0acc8ab25a27da4dcb99",
    DEFAULT_TC_DIR / "gate/np500_table_perm_k64.parquet": "9b772b23586cb5a0d6dfdcc5273d9f4fa2a460f9fd40227cc9c6684d8cb2bec9",
    DEFAULT_WRITER_V5_DIR / "analog_mixed/np500_db.parquet": "fc64f82f3d841f8761a6599d74e48d98b8dbf863d8b0253ad8160deceb3ee613",
}


def _fit(data: Path, inputs: Inputs):
    shelf = data / CLEAN_ROOT / "shelf"
    stamp = _read(inputs, shelf / "manifest.json", SHELF_SHA)
    oof = _read(inputs, data / CLEAN_ROOT / "oof/manifest.json", OOF_SHA)
    queries, _, _, _ = _bound_archive(data, inputs)
    acq = pl.read_parquet(_artifact(inputs, shelf, stamp, "queries.parquet")).sort("qid")
    if stamp["format"] != LAW or oof["format"] != LAW or oof["recipe"] != RECIPE:
        raise ValueError("the preflight must use the clean Writer W1 family-held recipe")
    if not acq.select("qid").equals(queries.select("qid")) or len(queries) != stamp["queries"]:
        raise ValueError("the signed acquisition view no longer covers the W1 fit")
    queries = queries.hstack(acq.select(ACQ_CONTEXT_COLS))
    rows = pl.read_parquet(_artifact(inputs, shelf, stamp, "features.parquet"))
    if len(rows) != stamp["rows"] or rows.select(DRAW).is_duplicated().any():
        raise ValueError("the signed clean Writer W1 shelf changed its literal drawing roster")
    rows = (
        rows.join(queries.select("qid", "truth_key"), on="qid", validate="m:1")
        .with_columns(is_true=pl.col("metric_key") == pl.col("truth_key"))
        .drop("truth_key")
    )
    booster, spec, floors = fit_full_booster(
        rows, queries, **RECIPE, extra_features=clean_features, threads=min(4, grant()),
    )
    if len(spec.names) != 123 or tuple(oof["features"]) != spec.names:
        raise ValueError("the full-data fit needs the exact 123-feature clean Writer contract")
    return booster, spec, floors, stamp


def _fixed_views(data: Path, inputs: Inputs, expected: dict):
    for name, sha in SCORE_PINS.items():
        inputs.bind(check_unsealed(data / name), sha)
    archive = data / NP500_ARCHIVE
    wrong, raw_proof = open_np500_archive(archive)
    right = pl.read_parquet(inputs.bind(archive / "table/queries.parquet", raw_proof["inputs"]["right"]))
    inputs.bind(archive / "table_perm/queries.parquet", raw_proof["inputs"]["wrong"])
    inputs.bind(archive / "perm.parquet", raw_proof["inputs"]["partners"])
    db = check_unsealed(data / STRUCTURES_DB)
    curated = check_unsealed(data / CURATED_FLAGS)
    flag_paths = {name: receipt.raw_file_identity(path) for name, path in (("structures", db), ("curated", curated))}
    props = [col for col in META_COLS if col not in ("in_library", "generated", "n_routes")]
    database = None
    reader = panels(data)
    try:
        for lane, roster in zip(LANES, (right, wrong), strict=True):
            source = next(reader)
            queries = source.queries.sort("qid")
            rows = source.rows
            physical = queries.select("qid", "spectra").cast(roster.schema)
            if (source.name != lane or len(rows) != 24787 or len(queries) != 500
                    or not physical.equals(roster.sort("qid"))
                    or rows.select(DRAW).is_duplicated().any()):
                raise ValueError(f"{lane} differs from the fixed historical NP500 gate")
            if database is None:
                keep = rows.select("ik14").unique().lazy()
                database = (
                    pl.scan_parquet(db).select("ik14", *props).join(keep, on="ik14", how="semi")
                    .collect(engine="streaming").unique("ik14").with_columns(
                        in_library=pl.lit(False), generated=pl.lit(False), n_routes=pl.lit(0),
                    )
                )
            rows, e2e = _attach_e2e(rows, queries, lane, data / E2E_DIR)
            rows, fwd = _attach_forward(rows, lane, data / DEFAULT_FWD_DIR)
            rows, tc = _attach_treecross(rows, queries, lane, data / DEFAULT_TC_DIR)
            rows, writer_v5 = _attach_writer_v5(rows, lane, data / DEFAULT_WRITER_V5_DIR)
            provenance = dict(e2e=e2e, fwd=fwd, tc=tc, writer="built-in (analog_v4_24k)", writer_v5=writer_v5)
            if provenance != expected[lane]:
                raise ValueError(f"{lane} uses a different Stage2-v5.3 source")
            explained = rows.group_by("qid").agg(
                max_forward_explained=pl.when(pl.col("fwd_explained").is_finite()).then("fwd_explained").max(),
            )
            queries = (queries.drop("max_forward_explained")
                       .join(explained, on="qid", how="left", validate="1:1").sort("qid"))
            rows = _attach_curated_flags(rows.join(database, on="ik14", how="left", validate="m:1"), data)
            # Every archived fixed K64 row has native reader admission. The
            # clean-only fields have no evidence on either preflight view.
            rows = rows.with_columns(
                in_k128=pl.lit(1.0),
                **{name: pl.lit(None, pl.Float32) for name in RAW_SCORES},
                **{RAW_RANK: pl.lit(None, pl.UInt16)},
            ).sort(DRAW)
            yield rows, queries
    finally:
        reader.close()
    if flag_paths != {name: receipt.raw_file_identity(path) for name, path in (("structures", db), ("curated", curated))}:
        raise ValueError("the structural metadata stores changed during the fixed NP500 preflight")


def _score(booster, spec, floors, rows: pl.DataFrame, queries: pl.DataFrame):
    matrix, score_spec = build_features(
        rows, queries, floors, arm=spec.arm, include_s1=spec.include_s1,
        include_shelf_flag=spec.include_shelf_flag, swap_clean=spec.swap_clean,
    )
    matrix, score_spec = clean_features(rows, matrix, score_spec)
    if score_spec != spec or not np.isnan(matrix[:, -(len(RAW_SCORES) + 1):]).all():
        raise ValueError("the null clean Writer preflight cannot change the fitted feature contract")
    score = booster.predict(matrix)
    rr = Layout.from_rows(rows, queries).rr(score)
    return rows.select("qid", "ik14", "key").with_columns(score=pl.Series(score)), rr


def run(data: Path, out: Path) -> dict:
    if not os.environ.get("MLQ_JOB_ID"):
        raise ValueError("run the full Fit-and-NP500 preflight through cpujob")
    data, out = map(check_unsealed, (data, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as work:
        archive = _read(inputs, data / REPORT, ARCHIVE_SHA)
        frozen = tuple(_fixed_views(data, inputs, archive["provenance"]))
        if not frozen[0][1]["qid"].equals(frozen[1][1]["qid"]):
            raise ValueError("right and perm must score the same historical NP500 owners")
        booster, spec, floors, fit_stamp = _fit(data, inputs)
        (right, rr_right), (perm, rr_perm) = (_score(booster, spec, floors, *view) for view in frozen)
        rhos, _ = _rhos(right, perm, ("score",), frozen[0][1])
        rho = rhos["score"]["median_rho"]
        perm_mrr = float(rr_perm.mean())
        diagnostic = {
            "right_mrr25": float(rr_right.mean()), "perm_mrr25": perm_mrr, "rho": rhos["score"],
            "diagnostic_thresholds": {
                "perm_mrr_le_0p100": perm_mrr <= .100, "median_rho_le_0p25": rho is not None and rho <= .25,
            },
        }
        shelf = data / CLEAN_ROOT / "shelf"
        export_stage2_bundle(
            work / "ranker", booster, spec, floors, tag="clean-writer-k16-full-w1",
            feature_extension=FEATURE_VERSION, metrics={"fixed_np500_diagnostic": diagnostic},
            inputs={
                "shelf_manifest": shelf / "manifest.json",
                "shelf_rows": shelf / "features.parquet",
                "shelf_acquisitions": shelf / "queries.parquet",
                "oof_manifest": data / CLEAN_ROOT / "oof/manifest.json",
            },
        )
        result = {
            "format": "casmi-clean-writer-fixed-np500-preflight-v1",
            "scope": "123-feature W1 full fit; official Stage2-v5.3 fixed K64 right/perm; no clean offers or scores",
            "release_qualification": False,
            "fit_queries": fit_stamp["queries"], "fit_rows": fit_stamp["rows"], "recipe": RECIPE,
            "queries": len(rr_right), "drawings_per_lane": len(right), "features": list(spec.names),
            **diagnostic,
            "historical_reference": archive["panels"][LANES[0]]["models"]["zs_w1d_capped_prior"]["swap"],
            "inputs": inputs.digests, "source": receipt.file_digest(Path(__file__)), "usage": scope.report(),
            "outputs": {
                name: receipt.file_digest(work / name) for name in ("ranker/model.txt", "ranker/stage2_v5.json")
            },
        }
        receipt.write(work / "preflight.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    result = run(**vars(parser.parse_args()))
    print(json.dumps({key: result[key] for key in ("scope", "right_mrr25", "perm_mrr25", "rho", "usage")}), flush=True)


if __name__ == "__main__":
    main()
