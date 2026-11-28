"""Historical W1 C3 engine candidates for the ceiling-audit distance read."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned import c3_placement, c3_s2_router, c3_v7_placement

DATA = Path(__file__).resolve().parents[2] / "data"
WRITER = Path("tmp/writer_analog_20261124")
REPLAY = WRITER / "s2_router_replay_20261127"
MODELS = REPLAY / "placement_v7_s2router_export/models/k16_3eng/omni_only"
REPLAY_PROOF = Path("tmp/ceiling_audit_20261128/w1-loss-replay.json")
REPLAY_SHA = "0f000dcbaa6e3b0bf0d9ab4da4fdd4ae1511ee4e9f6a508aca5a6259a308816e"
V5_TAPE = WRITER / "w1_c3_rescue_v5_24k/blind_top3_top48.parquet"
V5_SHA = "8ed63ee4ef5e47cb98378ed57a934cf1c8f80733c5bd07dbf84af87c4de2960e"
AUDITED = "c3_s2_native_k16_omni"
V5_BLIND = "writer_v5_blind_top16"
COLUMNS = ("qid", "source", "rank", "admitted", "key", "smiles")
# The loss replay serializes these in group-by iteration order rather than by fold.
FOLD_TAPE_INDEX = {0: 8, 1: 10, 2: 11, 3: 9, 4: 12}


def _bind(inputs: dict[str, Path], role: str, path: Path, sha256: str) -> Path:
    if receipt.file_digest(path)["sha256"] != sha256:
        raise ValueError(f"historical W1 artifact changed: {role}: {path}")
    if role in inputs and inputs[role] != path:
        raise ValueError(f"historical W1 receipt role already bound: {role}")
    inputs[role] = path
    return path


def _order(rows: pl.DataFrame, source: str, score: str, *, tie_break: str = "key") -> pl.DataFrame:
    """Apply the source's score and tie-break independently within each query."""
    if rows.select("qid", "key").is_duplicated().any():
        raise ValueError(f"historical W1 slate repeats a query/key pair: {source}")
    return (
        rows.sort(["qid", score, tie_break], descending=[False, True, False])
        .with_columns(source=pl.lit(source), rank=pl.col("key").cum_count().over("qid").cast(pl.Int64))
        .filter(pl.col("rank") <= 16)
        .select(COLUMNS)
    )


def _db_top(path: Path, column: str, alias: str) -> pl.DataFrame:
    return (
        pl.scan_parquet(path).select(pl.col("qid").cast(pl.Int64), column)
        .filter(pl.col(column).is_finite()).group_by("qid").agg(pl.col(column).max().alias(alias)).collect()
    )


def _rank_audited(rows: pl.DataFrame, requests: pl.DataFrame, models: dict[int, Path]) -> pl.DataFrame:
    if rows.is_empty():
        return _order(rows.with_columns(p=pl.lit(None, dtype=pl.Float64)), AUDITED, "p")
    scored = []
    for (fold,), query in requests.partition_by("fold_family", as_dict=True).items():
        query = query.sort("qid")
        candidates = rows.join(query.select("qid"), on="qid", how="semi").sort("qid", "key")
        model = c3_v7_placement.V7Placement.load(models[fold])
        expected = (16, ("omni",), 1.0, c3_s2_router.ROUTER_NAME)
        if (model.width, model.readers, model.risk, model.router) != expected:
            raise ValueError(f"wrong archived W1 placement configuration for fold {fold}")
        owner = np.searchsorted(query["qid"].to_numpy(), candidates["qid"].to_numpy())
        cx, qx = c3_v7_placement.feature_arrays(candidates, query, model.readers)
        p, _, _ = model.predict(cx, owner, qx)
        if not np.isfinite(p).all():
            raise ValueError(f"nonfinite archived W1 C3 probability in fold {fold}")
        scored.append(candidates.with_columns(p=pl.Series(p)))
    return _order(pl.concat(scored), AUDITED, "p")


def engine_sources(cohort: pl.DataFrame, inputs: dict[str, Path]) -> list[pl.DataFrame]:
    """Bind historical tapes and reconstruct the pre-action rank of each frozen C3 slate.

    The audited source carries the acquisition admission bit. Risk-1 placement can
    issue only a prefix or skip an admitted owner. The standalone blind V5 sensitivity
    has no issuance policy, so its rows carry a false admission bit. No truth fields
    enter any candidate ranking.
    """
    qids = cohort.select(pl.col("qid").cast(pl.Int64))
    if qids["qid"].null_count() or qids["qid"].is_duplicated().any():
        raise ValueError("historical W1 cohort requires unique non-null qids")

    inputs["c3_engine_source_builder"] = Path(__file__).resolve()
    proof = _bind(inputs, "c3_engine_archive_receipt", DATA / REPLAY_PROOF, REPLAY_SHA)
    manifest = json.loads(proof.read_text())
    for module in (c3_placement, c3_s2_router, c3_v7_placement):
        _bind(inputs, module.__name__, Path(module.__file__), manifest["source"][module.__name__])

    tapes = manifest["inputs"]["tapes"]

    def tape(index: int, role: str, path: Path) -> Path:
        return _bind(inputs, role, DATA / path, tapes[index]["sha256"])

    bags = pl.read_parquet(tape(0, "c3_engine_roster", Path("tmp/lead_ideas_20261126/frontier_w1_bags.parquet")),
                          columns=["qid", "guarded", "mass", "fold_family"]).filter("guarded").with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    requests = pl.read_parquet(tape(1, "c3_engine_requests", REPLAY / "s2_router_q549.parquet"),
                               columns=["qid", "admit"]).rename({"admit": "admitted"})
    archived = tape(4, "c3_engine_k16", REPLAY / "scores/s2_router_k16_scored.parquet")
    v5 = _db_top(tape(5, "c3_engine_db_v5", WRITER / "eval/analog_v5_24k/panels/analog_mixed/w1_all_q.parquet"),
                 "q", "db_v5_top")
    v4 = _db_top(tape(6, "c3_engine_db_v4", Path("tmp/lead_ideas_20261126/frontier_w1_rows.parquet")),
                 "writer_analog_mixed", "db_v4_top")
    e2e_path = tape(7, "c3_engine_e2e", Path("tmp/e2e_v10_2_20261127/eval/w1.parquet"))
    e2e = (pl.scan_parquet(e2e_path).select(pl.col("qid").cast(pl.Int64), "p_absent")
           .group_by("qid").agg(pl.col("p_absent").first()).collect())
    priors = (bags.join(e2e, on="qid", how="left", validate="1:1")
              .join(v5, on="qid", how="left", validate="1:1").join(v4, on="qid", how="left", validate="1:1"))
    mass = priors["mass"].to_numpy().clip(min=50.0)
    p_abs = sum(c3_s2_router.pct_rank(values) for values in (
        priors["p_absent"].to_numpy(), -priors["db_v5_top"].to_numpy() / mass, -priors["db_v4_top"].to_numpy() / mass,
    )) / 3.0
    requests = (requests.join(qids, on="qid", how="semi")
                .join(priors.with_columns(p_absent=pl.Series(p_abs)), on="qid", validate="1:1"))
    candidates = (pl.read_parquet(archived)
                  .filter(pl.col("v5_canon").is_finite() & pl.col("v4_canon").is_finite())
                  .join(requests.select("qid", "admitted", "p_absent", "db_v5_top", "db_v4_top"), on="qid", validate="m:1")
                  .with_columns(v5_gap=pl.col("v5_canon") - pl.col("db_v5_top"),
                                v4_gap=pl.col("v4_canon") - pl.col("db_v4_top")))
    models = {fold: tape(index, f"c3_engine_fold_{fold}", MODELS / f"fold-{fold}-risk1.json")
              for fold, index in FOLD_TAPE_INDEX.items()}
    tape(13, "c3_engine_qualification", MODELS.parent.parent.parent / "qualification.json")
    if (not candidates["omni"].is_finite().fill_null(False).all()
            or (candidates.group_by("qid").len()["len"].max() or 0) > 16):
        raise ValueError("archived W1 engine candidates fail the Omni/K16 eligibility contract")

    v5_path = _bind(inputs, "c3_engine_v5_blind", DATA / V5_TAPE, V5_SHA)
    # The rescuer's stable sort breaks equal generation scores by first archive appearance.
    standalone = (pl.read_parquet(v5_path, columns=["qid", "ik14", "smiles", "gen_score"])
                  .with_row_index("archive_row")
                  .rename({"ik14": "key"}).join(qids, on="qid", how="semi")
                  .filter(pl.col("gen_score").is_finite()).with_columns(admitted=pl.lit(False)))
    blind_v5 = _order(standalone, V5_BLIND, "gen_score", tie_break="archive_row")
    return [_rank_audited(candidates, requests, models), blind_v5]
