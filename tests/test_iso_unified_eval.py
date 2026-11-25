from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.iso_unified.evaluate import (
    CANDIDATE_ID,
    PHYSICAL,
    Panel,
    absence_metrics,
    apply_2q,
    build_bags,
    check_masked_twins,
    report,
)
from scripts.iso_unified.score import SCORE_ID, adapt_scores, fit_contract, project_w1

A = "A" * 14
B = "B" * 14
C = "C" * 14
D = "D" * 14
E = "E" * 14


def panel() -> Panel:
    q = pl.DataFrame({"qid": [0, 1, 2], "truth_key": [A, B, A], "truth_formula": ["C2H6", "C2H6", "C2H6"],
                      "spectra": [[11], [22, 23], [33]], "family": [1, 1, 2],
                      "mass": [61., 630., 220.], "pool": ["np", "pub", "np"], "cls": ["C2", "C3", "C3"],
                      "nn_tanimoto": [.84, .91, None], "minor_adduct": [False, True, True]})
    rows = pl.DataFrame({
        "qid": [0, 0, 0, 1, 1, 1], "ik14": [A, D, C, B, A, E], "key": [A, A, C, B, A, E],
        "formula": ["C2H6", "C2H6", "C2H6", "C2H6", "C2H4", "C2H6"],
        "source": ["packed"] * 6, "row": list(range(6)), "ok": [True, True, True, False, True, True],
        "frozen": [1.0, 1.5, 1.2, 0.0, 9.0, 1.0],
    })
    return Panel(q, rows, {}, ("frozen",), {})


def freeze(path, kind="truth_masked"):
    bags, rows = build_bags(panel(), kind)
    candidates = rows.select(*PHYSICAL, "bag_id", "rank", "is_true")
    baseline = rows.select("bag_id", "qid", "ik14", "frozen")
    path.mkdir()
    outputs = {}
    for name, t in (("bags", bags), ("lists_s3", candidates), ("baselines", baseline)):
        file = path / (name + ".parquet")
        t.write_parquet(file)
        outputs[file.name] = receipt.file_digest(file)
    receipt.write(path / "eval.json", {"format": 1, "panel": "test", "outputs": outputs,
                                        "baselines": ["frozen"], "missing_baselines": {}})
    return bags, candidates


def write_arm(path, arm, frozen, evidence, bags, candidates):
    path.mkdir()
    output = (candidates.select(*CANDIDATE_ID).with_columns(score=pl.Series([
        float(row) if ok else None for row, ok in candidates.select("row", "ok").iter_rows()
    ]))).reverse()
    scores = path / "candidates.parquet"
    output.write_parquet(scores)
    probs = path / "bags.parquet"
    bags.select("bag_id", p_absent=pl.when("bag_has_truth").then(.1).otherwise(.8)).write_parquet(probs)
    receipt.write(path / "score.json", {
        "format": 1, "arm": arm, "slate": receipt.file_digest(frozen / "eval.json"),
        "evidence": receipt.file_digest(evidence),
        "model": {"comparative": arm == "comparative", "matched_fit": {"updates": 200}, "checkpoint": arm},
        "outputs": {file.name: receipt.file_digest(file) for file in (scores, probs)},
    })


def test_native_scores_preserve_frozen_ids_and_bag_calibration():
    bags, rows = build_bags(panel(), "truth_masked")
    native = rows.select(*SCORE_ID, score=pl.when("ok").then(0.1).otherwise(float("nan")),
                         p_absent=pl.lit(.2)).reverse()
    scored, probs = adapt_scores(bags, rows, native)
    assert scored.select(CANDIDATE_ID).equals(rows.select(CANDIDATE_ID))
    assert scored.filter(pl.col("ik14") == B)["score"].null_count() == 1
    assert probs["p_absent"].to_list() == [.2, .2, 1., .2, .2]
    changed = native.with_columns(p_absent=pl.when(pl.col("ik14") == D).then(.9).otherwise(pl.col("p_absent")))
    with pytest.raises(ValueError, match=r"single valid P\(ABSENT\)"):
        adapt_scores(bags, rows, changed)
    with pytest.raises(ValueError, match="exactly the readable candidates"):
        adapt_scores(bags, rows, native.with_columns(score=pl.lit(.1)))


def test_counted_w1_projection_keeps_original_row_and_source_as_join_witness():
    _, rows = build_bags(panel(), None)
    counted = rows.select("qid", "ik14", "source", source_row="row", row=pl.col("row") + 100)
    projected = project_w1(rows, counted)
    assert projected["row"].to_list() == [100 + r for r in rows["row"]]
    assert projected.select(CANDIDATE_ID).equals(rows.select(CANDIDATE_ID))
    with pytest.raises(ValueError, match="missing a frozen W1 nomination"):
        project_w1(rows, counted.head(1))


def test_fit_contract_rejects_changed_model_evidence_or_warm_start(tmp_path):
    import torch

    comp, ctrl, base = (tmp_path / name for name in ("comp", "ctrl", "backbone"))
    stage3, replay, rivals = (tmp_path / name for name in ("stage3", "replay", "rivals"))
    for directory in (stage3, replay, rivals):
        directory.mkdir()
    replay_geometry = {}
    for role, physical in (("members", "groups/members.parquet"), ("cands", "groups/cands.parquet"),
                           ("s2", "s2.parquet"), ("spectra_offsets", "groups/spectra/off.npy")):
        source = replay / physical
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(role)
        replay_geometry[role] = receipt.file_digest(source)
    prep = replay / "manifest.json"
    receipt.write(prep, {"zero_exposure": True, "training": replay_geometry})
    prep_binding = receipt.file_digest(prep)
    torch.save({"weights": "ema", "fit_binding": prep_binding}, base)
    donor_lists = rivals / "lists.parquet"
    donor_lists.write_bytes(b"donor lists")
    receipt.write(rivals / "manifest.json", {"outputs": {"lists.parquet": receipt.file_digest(donor_lists)}})
    for name in ("bags.parquet", "lists_s3.parquet", "edges.npz"):
        (stage3 / name).write_text(name)
    roster = stage3 / "manifest.json"
    receipt.write(roster, {"format": "iso-unified-lists-s3-v1",
                           "stats": {"edit_guard": {}, "edge_plan": {"pairs": 1}},
                           "inputs": {"prepared": prep_binding, "rivals": receipt.file_digest(rivals / "manifest.json")},
                           "outputs": {f: receipt.file_digest(stage3 / f) for f in ("bags.parquet", "lists_s3.parquet")}})
    receipt.write(stage3 / "edges.json", {"roster": receipt.file_digest(roster), "keys": 1,
                                        "output": receipt.file_digest(stage3 / "edges.npz")})
    donor_edges = replay / "edges.npz"
    donor_edges.write_bytes(b"donor edges")
    receipt.write(replay / "edges.json", {"output": receipt.file_digest(donor_edges)})

    def checkpoint(path, comparative, *, p_max=160, init_stage2=""):
        torch.save({"step": 10, "backbone_ckpt": str(base),
                    "train_config": {"comparative": comparative, "run_dir": path.name, "init_stage2": init_stage2,
                                     "s3_dir": str(stage3), "groups": str(replay / "groups"),
                                     "lists_s2_path": str(donor_lists), "edges_s2_path": str(donor_edges),
                                     "sel": str(replay)},
                    "model_config": {"comparative": comparative, "cand_struct_bias": comparative,
                                     "use_absent_head": True, "p_max": p_max}}, path)

    checkpoint(comp, True)
    checkpoint(ctrl, False)
    assert fit_contract(comp, ctrl)["step"] == 10
    checkpoint(ctrl, False, p_max=80)
    with pytest.raises(ValueError, match="fit protocol"):
        fit_contract(comp, ctrl)
    checkpoint(ctrl, False, init_stage2="unqualified.pt")
    with pytest.raises(ValueError, match="fresh strict Stage 3"):
        fit_contract(comp, ctrl)
    checkpoint(ctrl, False)
    donor_lists.write_bytes(b"other roster")
    with pytest.raises(ValueError, match="frozen input changed"):
        fit_contract(comp, ctrl)


def test_truth_mask_drops_every_equivalent_drawing_and_detects_rival_change():
    bags, rows = build_bags(panel(), "truth_masked")
    check_masked_twins(bags, rows)
    assert rows.filter(pl.col("bag_id") == 3)["key"].to_list() == [C]
    assert rows.filter(pl.col("bag_id") == 4)["key"].to_list() == [A, E]
    assert set(bags["bag_id"]) == {0, 1, 2, 3, 4}
    changed = rows.with_columns(row=pl.when(pl.col("bag_id") == 3).then(888).otherwise(pl.col("row")))
    with pytest.raises(ValueError, match="changed identities"):
        check_masked_twins(bags, changed)


def test_h1_same_formula_view_recounts_reach_without_dropping_empty_queries():
    bags, rows = build_bags(panel(), "same_formula")
    assert bags.filter(pl.col("variant") == "same_formula")["qid"].to_list() == [0, 1, 2]
    assert rows.filter(pl.col("bag_id") == 4)["key"].to_list() == [B, E]
    assert not rows.filter(pl.col("bag_id") == 5).height


def test_rank_and_absent_bindings_keep_missing_truth_and_uncovered_denom(tmp_path):
    frozen = tmp_path / "frozen"
    evidence = tmp_path / "evidence.json"
    receipt.write(evidence, {"edges": 6})
    bags, candidates = freeze(frozen)
    comp, ctrl = tmp_path / "comp", tmp_path / "ctrl"
    write_arm(comp, "comparative", frozen, evidence, bags, candidates)
    write_arm(ctrl, "independent", frozen, evidence, bags, candidates)
    read = report(frozen, evidence, comp, ctrl, .5)
    rank = read["rankings"]["primary"]["all"]
    assert rank["queries"] == 3
    assert rank["reachable"] == 2
    assert rank["scored_truth_queries"]["comparative"] == 1
    assert rank["comparative_minus"]["independent"]["ci95"] == [0., 0.]
    assert rank["mrr_at_25_expected_ties"]["comparative"] == pytest.approx(1. / 6.)
    calibration = read["absence"]["matched_truth_removal"]["comparative"]
    assert calibration["bags"] == 4 and calibration["auroc"] == 1.
    assert calibration["ece_10"] == pytest.approx(.15)
    assert calibration["paired_prob_increase"] == pytest.approx(.7)
    receipt.write(evidence, {"edges": 99})
    with pytest.raises(ValueError, match="different packed evidence"):
        report(frozen, evidence, comp, ctrl, .5)


def test_model_ablation_and_different_fit_are_not_matched_controls(tmp_path):
    frozen = tmp_path / "frozen"
    evidence = tmp_path / "evidence.json"
    receipt.write(evidence, {"edges": 6})
    bags, candidates = freeze(frozen)
    comp, ctrl = tmp_path / "comp", tmp_path / "ctrl"
    write_arm(comp, "comparative", frozen, evidence, bags, candidates)
    write_arm(ctrl, "independent", frozen, evidence, bags, candidates)
    path = ctrl / "score.json"
    import json
    arm = json.loads(path.read_text())
    arm["model"]["ablation"] = "r_iso"
    receipt.write(path, arm)
    with pytest.raises(ValueError, match="matched trained-model receipt"):
        report(frozen, evidence, comp, ctrl, .5)
    arm["model"]["ablation"] = None
    arm["model"]["matched_fit"]["updates"] = 199
    receipt.write(path, arm)
    with pytest.raises(ValueError, match="fit protocols"):
        report(frozen, evidence, comp, ctrl, .5)


def test_fuse_full_archive_before_projection_and_report_uncovered_absence():
    rows = pl.DataFrame({"qid": [0, 0, 0, 0], "formula": ["C2H6"] * 4, "score": [0., 1., 3., 7.],
                         "writer": [100., 50., 0., 0.]})
    full = apply_2q(rows, "score", "writer", "combined")
    # The third and fourth rows didn't change q, but their scores were reassigned by the full reordering.
    assert sorted(full.to_list()) == sorted(rows["score"].to_list())
    assert full[0] > full[2]
    out = absence_metrics(np.array([True, False]), np.array([.6, np.nan]), .5)
    assert out["status"] == "incomplete score coverage" and out["p_absent_covered"] == 1


def test_capped_nomination_uses_physical_ties_and_never_restores_labels():
    from scripts.iso_unified.evaluate import nominate, primary_reach

    src = panel()
    frozen = nominate(src.rows, "frozen", 1)
    assert frozen.select("qid", "ik14").rows() == [(0, D), (1, A)]
    assert primary_reach(src.queries, src.rows)["truth_reachable"] == 2
    assert primary_reach(src.queries, frozen)["truth_reachable"] == 1
    assert primary_reach(src.queries, frozen)["queries"] == 3


def test_baseline_only_report_uses_full_and_reachable_denominators():
    from scripts.iso_unified.evaluate import baseline_summary

    bags, rows = build_bags(panel(), "same_formula")
    archive = baseline_summary(bags, rows, ("frozen",))
    full, formula = archive["primary"], archive["same_formula"]
    assert full["queries"] == formula["queries"] == 3
    assert full["truth_reachable"] == formula["truth_reachable"] == 2
    assert full["mrr_at_25_expected_ties"]["frozen"] == pytest.approx((1. + 1. / 3.) / 3.)
    assert formula["mrr_at_25_reachable"]["frozen"] == pytest.approx(.75)
