"""Authenticate the frozen W1 control slate and the 550-request beam score tape."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import read_json, require_digest

LIVE = Path("tmp/c3_w1_live_beam_20261125")
FIT_IMPACT = Path("tmp/iso_rag_20261124/fit-impact")
V2_CLOSURE = Path("tmp/omni_np_v3_20261125/fit")
V2_W1_COPY = (2603, "YXZYFHXWEOAXLF")
QUERY_LABELS = ("qid", "bag_id", "family", "fold_family", "truth_key", "member", "pool", "cls")
DRAWING = ("bag_id", "qid", "ik14")
CANDIDATE = (*DRAWING, "key", "formula", "rank", "ok")


@dataclass(frozen=True)
class BeamInputs:
    queries: pl.DataFrame
    control: pl.DataFrame
    mixed: pl.DataFrame
    sources: dict[str, Path]


def guard_w1(data: Path, queries: pl.DataFrame, backbone: Path) -> tuple[pl.DataFrame, dict[str, Path]]:
    audit = data / FIT_IMPACT
    proof = read_json(audit / "manifest.json")
    flags_path = require_digest(audit / "w1-query-flags.parquet", proof["outputs"]["w1-query-flags.parquet"])
    identity = ["qid", "bag_id", "pool", "cls", "truth_key"]
    flags = pl.read_parquet(flags_path, columns=[*identity, "exclude_from_strict_w1"]).sort("qid")
    if (proof.get("format") != "iso-rag-fit-impact-v1"
            or not flags.select(identity).equals(queries.select(identity).sort("qid"))
            or flags["exclude_from_strict_w1"].null_count()
            or flags.filter("exclude_from_strict_w1")["qid"].to_list()
            != sorted(proof["counts"]["w1_source_copy_qids"])):
        raise ValueError("Stage 3 copy flags do not address the signed W1 query identities")

    fit = data / V2_CLOSURE / "manifest.json"
    closure_path = require_digest(fit.with_name("copy-closure.json"), read_json(fit)["new_acquisition_components"])
    closure = read_json(closure_path)
    result = backbone.with_name("result.json")
    v2 = read_json(result)
    qid, key = V2_W1_COPY
    observed = queries.filter(pl.col("qid") == qid).select("qid", "truth_key").rows()
    # The V2 containment record locates all three active copied scans at this exact signed query.
    if (observed != [(qid, key)] or qid not in closure["counts"]["w1_source_qids"]
            or v2["step"] != 9627 or closure["parent_fit"] != v2["fit_binding"]
            or closure["counts"]["v2"]["w1_scored"]
            != {"eligible": 8, "used": 3, "rank_draws": 0, "solo_likelihood_draws": 12}):
        raise ValueError("V2 scored-copy quarantine changed its signed lineage or target identity")
    guarded = flags.select("qid", guarded=~pl.col("exclude_from_strict_w1") & (pl.col("qid") != qid))
    if guarded["guarded"].sum() != 2740:
        raise ValueError("expected 10 quarantined W1 queries")
    return guarded, {"fit_impact": audit / "manifest.json", "w1_copy_flags": flags_path,
                     "v2_closure": closure_path, "v2_closure_fit": fit, "v2_fit_result": result}


def _absence(stage: Path, paths: dict[str, Path], bags: pl.DataFrame) -> pl.DataFrame:
    from scripts.editsearch.c3_w1_live_score import BUDGET, GATE

    gate = read_json(paths["gate"])
    if (gate["config"]["format"] != GATE or gate["config"]["label_free"] is not True
            or gate["outputs"]["queries.parquet"] != receipt.file_digest(paths["gate_queries"])):
        raise ValueError("expected the independent, signed W1 pre-beam probability tape")
    probability = pl.read_parquet(paths["gate_queries"])
    expected = probability.filter(pl.col("p_absent").is_finite()).sort(
        "p_absent", "qid", descending=[True, False]).head(BUDGET)
    requests = pl.read_parquet(stage / "cost.parquet").sort("gate_rank")
    spectra = expected.select("qid").join(bags.select("qid", "spectra"), on="qid", how="left",
                                           validate="1:1", maintain_order="left")
    if (len(requests) != BUDGET or requests["gate_rank"].to_list() != list(range(1, BUDGET + 1))
            or not requests.select("qid", "p_absent").equals(expected)
            or not requests.select("qid", "spectra").equals(spectra)):
        raise ValueError("the live request roster differs from the frozen acquisition-bound top 550")

    absent = pl.scan_parquet(paths["baseline"]).group_by("qid").agg(
        pl.col("z_absent").first(), pl.col("z_absent").n_unique().alias("n_z"),
        pl.col("p_absent").first().alias("native_p"), pl.col("p_absent").n_unique().alias("n_p"),
    ).collect()
    joined = probability.join(absent, on="qid", how="left", validate="1:1")
    if (len(joined) != len(bags) or
            not joined["qid"].sort().equals(bags["qid"].sort()) or
            not joined["p_absent"].equals(joined["native_p"]) or
            joined.filter(pl.col("p_absent").is_not_null() &
                          ((pl.col("n_z") != 1) | (pl.col("n_p") != 1) | ~pl.col("z_absent").is_finite())).height):
        raise ValueError("native pre-beam absent logits do not bind the frozen bag probabilities")
    return joined.select("qid", "p_absent", "z_absent").join(
        requests.select("qid", "gate_rank", new_count="new"), on="qid", how="left", validate="1:1",
    ).with_columns(requested=pl.col("gate_rank").is_not_null(), changed=pl.col("new_count").fill_null(0) > 0)


def load(data: Path) -> BeamInputs:
    """Open labels only after authenticating all actual live requests and scorer output."""
    from scripts.editsearch.c3_w1_inject_score import admit
    from scripts.editsearch.c3_w1_live_score import FORMAT, K, _control, _score_exact, open_live

    live = data / LIVE
    stage, scores = live / "score-stage", live / "score"
    staged, paths = open_live(stage)
    config = staged["config"]
    score_path = scores / "score.json"
    proof = read_json(score_path)
    score_config = proof["config"]
    if (score_config["format"] != FORMAT or score_config["no_rag"] is not True
            or score_config["cands"] != K or score_config["ctx_k"] != 32
            or score_config["units"] != config["reused_reader_units"]
            or proof["inputs"]["stage"] != receipt.file_digest(stage / "live.json")
            or any(proof["inputs"][k] != staged["inputs"][k] for k in ("checkpoint", "backbone"))
            or admit(paths["checkpoint"], paths["approval"], paths["perm_gate"]) != proof["inputs"]["checkpoint"]):
        raise ValueError("the live score tape does not bind the admitted V2 reader and frozen roster")
    require_digest(scores / "table/edges.npz", proof["outputs"]["table/edges.npz"])
    new_scores = require_digest(scores / "scored.parquet", proof["outputs"]["scored.parquet"])
    issued = pl.read_parquet(stage / "issued.parquet")
    changed = pl.read_parquet(stage / "changed.parquet")
    fresh = _score_exact(pl.read_parquet(stage / "native/lists_s3.parquet"), pl.read_parquet(new_scores),
                         pl.read_parquet(stage / "native/bags.parquet"))
    reused = pl.read_parquet(stage / "reused.parquet")
    mixed_scores = _score_exact(issued, pl.concat([fresh, reused]), changed)
    if (len(changed) != 532 or len(issued) != 532 * K or len(fresh) != config["new_score_rows"]
            or fresh["bag_id"].n_unique() != config["new_score_queries"]
            or reused["bag_id"].n_unique() != config["reused_queries"]):
        raise ValueError("live score support is not exactly the 532 sealed changed contexts")

    stamp, bags, control, labels, control_scores = _control(data, paths)
    label_path = require_digest(Path(stamp["config"]["paths"]["eval_bags"]), stamp["inputs"]["eval_bags"])
    metadata = pl.read_parquet(label_path, columns=list(QUERY_LABELS))
    q = labels.select("qid", "bag_id", "family", "truth_key", "pool", "cls", "in_470")
    if not metadata.select(q.columns[:-1]).equals(q.drop("in_470")):
        raise ValueError("W1 family and member metadata does not bind the signed key labels")
    if metadata.group_by("family").agg(pl.col("fold_family").n_unique()).filter(pl.col("fold_family") != 1).height:
        raise ValueError("the signed W1 family folds split a family")
    absence = _absence(stage, paths, bags)
    changed_expected = bags.join(absence.filter("changed").select("qid"), on="qid", how="semi")
    if not changed_expected.select("bag_id", "spectra").sort("bag_id").equals(changed.sort("bag_id")):
        raise ValueError("live changed bags differ from the label-free request ledger")
    guarded, guard_paths = guard_w1(data, metadata, paths["backbone"])
    queries = (metadata.with_columns(q["in_470"]).join(absence.drop("new_count"), on="qid", validate="1:1")
               .join(guarded, on="qid", validate="1:1").sort("qid"))

    keys = ["qid", "key"]
    original = control.select(*keys, incumbent=pl.lit(True))
    mixed = issued.join(original, on=keys, how="left", validate="1:1").with_columns(
        generated=pl.col("incumbent").is_null())
    retained = mixed.filter(~pl.col("generated")).select(CANDIDATE)
    generated = mixed.filter("generated").group_by("qid").len("new")
    expected_generated = absence.filter("changed").select("qid", new=pl.col("new_count")).sort("qid")
    if (retained.join(control.select(CANDIDATE), on=list(CANDIDATE), how="anti").height
            or not generated.cast({"new": expected_generated.schema["new"]}).sort("qid").equals(expected_generated)):
        raise ValueError("beam provenance or kept incumbent rows differ from the signed key-based issuance")

    control = control.select(CANDIDATE).join(control_scores, on=list(DRAWING), validate="1:1").sort("qid", "rank")
    mixed = (mixed.select(*CANDIDATE, "generated").join(mixed_scores, on=list(DRAWING), validate="1:1")
             .sort("qid", "rank"))
    sources = {"live_stage": stage / "live.json", "live_score": score_path, "control_stage": paths["old_stage"],
               "original_gate": paths["gate"], "original_score": paths["baseline_receipt"],
               "permutation_admission": paths["approval"], "label_bags": label_path, **guard_paths}
    return BeamInputs(queries, control, mixed, sources)
