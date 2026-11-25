"""Bind C3 reach and ranking witnesses to the frozen evaluation populations."""

from __future__ import annotations

from math import isclose
from pathlib import Path

import polars as pl

from casmi import receipt
from scripts.editsearch.c3_evolve import build_slates
from scripts.editsearch.c3_evolve_read import ARMS, _label, _support
from scripts.editsearch.c3_read import _read_arm
from scripts.iso_rag.c1_census import read
from scripts.iso_unified.evaluate import expected_rr

UNIFIED = Path("tmp/iso_unified_20261124")
C3 = Path("tmp/c3_search_20261124/inputs")
EVOLVE = Path("tmp/c3_evolve_20261124")
H1_TRUTH = Path("tmp/lead/h1e2e/truth.parquet")
EXPECTED = {"w1": 1146, "h1": 154, "z_np": 204}
W1_SCORE = "w1_e_m1_noprov_2q"
H1_SCORE = "stage2_score"
IDENTITY = ["qid", "pool", "truth_key", "truth_formula", "truth_smiles"]


class PanelInputs:
    def __init__(self, data: Path):
        self.data = data.resolve()
        self.files: dict[str, dict] = {}

    def bind(self, name: Path, expected: dict | None = None) -> Path:
        path = self.data / name
        if str(name) not in self.files:
            self.files[str(name)] = receipt.file_digest(path)
        if expected is not None and self.files[str(name)] != {k: expected[k] for k in ("bytes", "sha256")}:
            raise ValueError(f"panel audit input changed: {name}")
        return path

    def table(self, directory: Path, manifest: dict, name: str, columns: list[str] | None = None) -> pl.DataFrame:
        return pl.read_parquet(self.bind(directory / name, manifest["outputs"][name]), columns=columns)


def _scope(frame: pl.DataFrame, *, panel: str, nomination: str, ranking: str, cohort: str) -> pl.DataFrame:
    return frame.with_columns(
        qid=pl.col("qid").cast(pl.Int64), panel=pl.lit(panel),
        nomination_scope=pl.lit(nomination), ranking_scope=pl.lit(ranking), cohort=pl.lit(cohort),
    )


def _w1(inputs: PanelInputs) -> pl.DataFrame:
    pair_root = UNIFIED / "w1-pair"
    pair = read(inputs.bind(pair_root / "pair.json"))
    recovery_root = UNIFIED / "w1-recovery"
    recovery = read(inputs.bind(recovery_root / "report.json"))
    witnesses = pl.read_parquet(inputs.bind(recovery_root / "queries.parquet", recovery["output"]))
    witnesses = witnesses.select(
        "qid", "pool", "cls", "truth_key", "truth_formula", "native_hit", "union128_hit", "five128_hit",
        "catalogue_checked", "catalogue_same_formula", "catalogue_drawings", "loss_stage",
        f"union128_{W1_SCORE}", f"five128_{W1_SCORE}",
    )
    if witnesses.height != 2750 or not witnesses["qid"].is_unique().all():
        raise ValueError("the W1 recovery audit must address all 2,750 query IDs")
    views = {}
    for arm, reach, rank in (("four", "union128_hit", f"union128_{W1_SCORE}"),
                             ("five", "five128_hit", f"five128_{W1_SCORE}")):
        role = f"eval/{arm}/eval.json"
        manifest = read(inputs.bind(pair_root / role, pair["outputs"][role]))
        bags = inputs.table(pair_root / "eval" / arm, manifest, "bags.parquet",
                            [*IDENTITY, "cls", "spectra", "variant", "bag_has_truth"]).sort("qid")
        matched = witnesses.select("qid", "pool", "cls", "truth_key", "truth_formula",
                                   bag_has_truth=reach).sort("qid")
        summary = manifest["baseline_rankings"]["primary"]
        if (not bags.select(matched.columns).equals(matched, null_equal=True)
                or not (bags["variant"] == "primary").all()
                or summary["queries"] != 2750
                or summary["truth_reachable"] != bags["bag_has_truth"].sum()
                or summary["scored_truth_queries"][W1_SCORE] != summary["truth_reachable"]
                or not isclose(summary["mrr_at_25_expected_ties"][W1_SCORE], witnesses[rank].mean(), abs_tol=1e-10)):
            raise ValueError(f"frozen W1 {arm} arm and the recorded per-query read disagree")
        views[arm] = bags
    static = [*IDENTITY, "cls", "spectra", "variant"]
    if not views["four"].select(static).equals(views["five"].select(static)):
        raise ValueError("the two W1 views use different truths or acquisitions")
    kept = (witnesses.filter(cls="C3")
            .join(views["four"].select("qid", "truth_smiles"), on="qid", validate="1:1")
            .select(*IDENTITY, "cls", nomination_reached="union128_hit", alternate_nomination_reached="five128_hit",
                    ranking_reached="union128_hit", ranking_truth_scored="union128_hit",
                    ranking_expected_rr25=f"union128_{W1_SCORE}",
                    alternate_ranking_expected_rr25=f"five128_{W1_SCORE}",
                    native_shortlist_reached="native_hit", historical_isomer_checked="catalogue_checked",
                    historical_isomer_same_formula="catalogue_same_formula",
                    historical_isomer_drawings="catalogue_drawings", historical_loss_stage="loss_stage"))
    return _scope(kept, panel="w1", nomination="four-reader union K128",
                  ranking=f"four-reader union K128 / archived family-OOF {W1_SCORE}", cohort="W1 masked C3")


def _h1(inputs: PanelInputs) -> pl.DataFrame:
    directory = UNIFIED / "eval" / "h1-full"
    manifest = read(inputs.bind(directory / "eval.json"))
    bags = inputs.table(directory, manifest, "bags.parquet").filter(variant="primary")
    source = pl.read_parquet(inputs.bind(H1_TRUTH, manifest["inputs"]["truth"]))
    if (not source.sort("molecule_id").equals(
            bags.select("molecule_id", key="truth_key").sort("molecule_id")) or bags.height != 154):
        raise ValueError("the H1 full primary bags do not match the signed 154-standard truth list")
    candidates = inputs.table(directory, manifest, "lists_s3.parquet", ["bag_id", "ik14", "key", "is_true"])
    scores = inputs.table(directory, manifest, "baselines.parquet", ["bag_id", "ik14", H1_SCORE])
    rows = (candidates.join(bags.select("bag_id", "truth_key"), on="bag_id", validate="m:1")
            .join(scores, on=["bag_id", "ik14"], how="left", validate="1:1"))
    if not (rows["is_true"] == (rows["key"] == rows["truth_key"])).all():
        raise ValueError("H1 primary truth flags do not agree with corrected keys")
    scored = (rows.group_by("bag_id").agg(
        ranking_reached=pl.col("is_true").any(),
        ranking_truth_scored=(pl.col("is_true") & pl.col(H1_SCORE).is_finite()).any(),
    ))
    per = (expected_rr(bags, rows, (H1_SCORE,)).join(scored, on="bag_id", how="left", validate="1:1")
           .with_columns(pl.col("ranking_reached", "ranking_truth_scored").fill_null(False)))
    summary = manifest["baseline_rankings"]["primary"]
    if (not per["ranking_reached"].equals(per["bag_has_truth"], check_names=False)
            or summary["truth_reachable"] != per["ranking_reached"].sum()
            or summary["scored_truth_queries"][H1_SCORE] != per["ranking_truth_scored"].sum()
            or not isclose(summary["mrr_at_25_expected_ties"][H1_SCORE], per[H1_SCORE].mean(), abs_tol=1e-10)):
        raise ValueError("the H1 archive did not reproduce its signed primary stage metrics")
    kept = per.with_columns(pool=pl.lit("h1"), cls=pl.lit(None, pl.String)).select(
        *IDENTITY, "cls", "ranking_reached", "ranking_truth_scored", nomination_reached="ranking_reached",
        ranking_expected_rr25=H1_SCORE,
    )
    return _scope(kept, panel="h1", nomination="H1 full primary shortlist",
                  ranking=f"H1 full primary / archived released {H1_SCORE}",
                  cohort="H1 catalogue-selected external standards, exact-reference-free in original read")


def _z_np(inputs: PanelInputs) -> pl.DataFrame:
    panels = read(inputs.bind(C3 / "panels.json"))
    truths = inputs.table(C3, panels, "truths.parquet").filter(panel="clean_z", pool="z_np")
    query_rows = inputs.table(C3, panels, "queries.parquet").filter(panel="clean_z", pool="z_np")
    fields = ["qid", "panel", "pool", "formula"]
    if truths.height != 204 or not truths.select(fields).sort("qid").equals(query_rows.select(fields).sort("qid")):
        raise ValueError("clean-z NP roster, formula and truth identities disagree")
    queries = truths.select("panel", "qid")
    support_dir = EVOLVE / "support_round2_clean_z"
    support = read(inputs.bind(support_dir / "read.json"))
    inputs.bind(C3 / "truths.parquet", support["inputs"]["truths"])
    reference = inputs.bind(EVOLVE / "reference/rows.parquet", support["inputs"]["reference"])
    rounds = [
        inputs.bind(EVOLVE / name, sig) for name, sig in zip(
            ("round1.parquet", "round2_clean_z.parquet"), support["inputs"]["rounds"], strict=True)
    ]
    shortlist = pl.concat([pl.read_parquet(path).join(queries, on=["panel", "qid"], how="semi") for path in rounds])
    ref = pl.read_parquet(reference).join(queries, on=["panel", "qid"], how="semi")
    latest, summary = _support(_label(build_slates(ref, shortlist), truths), truths, [])
    published = next(row for row in support["config"]["exact_support"] if row["pool"] == "z_np")
    if any(summary[0][col] != published[col] for col in ("n", "hits_evolved", "hits_round1", "hits_direct",
                                                        "hits_nominated", "hits_incumbent")):
        raise ValueError("the latest z_np structural slate does not reproduce its signed support")

    ranked = read(inputs.bind(EVOLVE / "read_round1_clean_z/read.json"))
    inputs.bind(C3 / "truths.parquet", ranked["inputs"]["truths"])
    inputs.bind(EVOLVE / "reference/rows.parquet", ranked["inputs"]["reference"])
    scored = pl.read_parquet(inputs.bind(EVOLVE / "scored1_clean_z.parquet", ranked["inputs"]["scored"]))
    scored = _label(scored.join(queries, on=["panel", "qid"], how="semi"), truths)
    ranked_rows = _read_arm(scored.filter(ARMS["round1"]), truths, "round1")
    observed = next(row for row in ranked["config"]["metrics"] if row["pool"] == "z_np" and row["arm"] == "round1")
    if not isclose(observed["mrr25"], ranked_rows["rr"].mean(), abs_tol=1e-10):
        raise ValueError("the latest scored z_np arm does not reproduce its signed MRR@25")
    kept = (truths.join(latest.select("qid", "evolved", "incumbent"), on="qid", validate="1:1")
            .join(ranked_rows.select("qid", "found", "rank", "rr"), on="qid", validate="1:1")
            .with_columns(cls=pl.lit("C3"))
            .select("qid", "pool", "cls", truth_key="mkey", truth_formula="formula", truth_smiles="smiles",
                    nomination_reached="evolved", alternate_nomination_reached="incumbent", ranking_reached="found",
                    ranking_truth_scored=pl.col("rank").is_not_null(), ranking_expected_rr25="rr"))
    return _scope(kept, panel="z_np", nomination="guarded C3 evolve round 2 cumulative unranked exact support",
                  ranking="guarded C3 evolve round 1 scored slate", cohort="guarded novel NP")


def rank_dispositions(frame: pl.DataFrame) -> pl.DataFrame:
    """Use expected-tie credit and keep earlier scored slates separate from latest reach."""
    if (frame["ranking_reached"].null_count() or frame["ranking_truth_scored"].null_count()
            or frame["ranking_expected_rr25"].null_count()
            or frame.filter((pl.col("ranking_truth_scored") & ~pl.col("ranking_reached"))
                            | (pl.col("ranking_expected_rr25") > 0) & ~pl.col("ranking_truth_scored")
                            | ~pl.col("ranking_expected_rr25").is_between(0.0, 1.0)).height):
        raise ValueError("inconsistent filed ranking evidence")
    return frame.with_columns(
        rank_disposition=pl.when(~pl.col("ranking_reached")).then(pl.lit("omitted_from_ranked_slate"))
        .when(~pl.col("ranking_truth_scored")).then(pl.lit("truth_unscored"))
        .when(pl.col("ranking_expected_rr25") <= 0).then(pl.lit("truth_scored_outside_top25"))
        .otherwise(pl.lit("expected_top25_credit")),
    )


def load_panels(data: Path) -> tuple[pl.DataFrame, dict]:
    inputs = PanelInputs(data)
    frame = rank_dispositions(pl.concat([_w1(inputs), _h1(inputs), _z_np(inputs)], how="diagonal"))
    if (dict(frame.group_by("panel").len().iter_rows()) != EXPECTED
            or frame.select("panel", "qid").is_duplicated().any()
            or not frame["truth_key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()):
        raise ValueError("unexpected benchmark populations or invalid corrected truth identities")
    stamp = {"inputs": inputs.files, "panels": EXPECTED}
    return frame.sort("panel", "qid"), stamp
