"""The training policy is a label-blind intervention on the same input queries."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.v33.joint_forward_pairformer import JointBagSpec
from scripts.v33 import eval_joint_v33_panel as panel
from scripts.v33.build_joint_bags_from_slates import _bag_shuffle_seed, select_topk_candidates


def _query(qid="q", target=2):
    gen = np.array([0, 0, 1, 0, 0, 0, 0, 0])
    formulas = ["A", "B", "C", "A", "B", "B", "B", "B"]
    ids = np.arange(8)
    keys = [f"key{i}" for i in ids]
    scores = [10, 9, -1, 0, 8, 7, 6, 5]
    bag = JointBagSpec(
        cand_mc_rows=100 + ids,
        formula_ids=np.array([ord(f) for f in formulas]),
        scan_ids=np.array([3, 4]),
        target=target,
        cand_ik14=tuple(f"raw{i}" for i in ids),
        cand_phys_extra=np.tile(ids[:, None], (1, 12)).astype(np.float32),
        ctx_feat=ids[:, None],
        is_gen=gen.astype(bool),
    )
    bag.cand_phys_extra[:, 8] = scores
    meta = {
        "query_id": qid,
        "metric_keys": keys,
        "smiles": [f"draw{i}" for i in ids],
        "formulas": formulas,
        "is_true": ids == target,
        "is_c3": gen,
        "c3_routes": {"ADM": gen},
        "c1_sim_max": ids / 10,
    }
    raw = pl.DataFrame({
        "query_id": [qid] * 8,
        "metric_key": keys,
        "smiles": meta["smiles"],
        "formula": formulas,
        "is_c3": gen,
        "s_ret": scores,
    })
    return bag, meta, raw


def test_policy_matches_training_quota_shuffle_and_metadata(tmp_path):
    bag, meta, raw = _query()
    path = tmp_path / "assembled_candidates.parquet"
    raw.reverse().write_parquet(path)
    bags, metas = panel.training_policy_bags([bag], [meta], path, 4)
    b, m = bags[0], metas[0]
    kept = select_topk_candidates(raw, 4).sort("metric_key")["metric_key"].to_list()
    assert set(kept) == {"key0", "key1", "key2", "key3"}  # low score generated + top formula quotas
    assert m["metric_keys"] == np.random.default_rng(_bag_shuffle_seed("q")).permutation(kept).tolist()
    slots = b.cand_mc_rows - 100
    assert m["metric_keys"] == [f"key{i}" for i in slots]
    assert m["metric_keys"][b.target] == "key2"
    assert m["smiles"] == [f"draw{i}" for i in slots]
    assert b.scan_ids is bag.scan_ids
    assert list(b.cand_ik14) == [f"raw{i}" for i in slots]
    np.testing.assert_array_equal(m["c1_sim_max"], slots / 10)
    np.testing.assert_array_equal(b.ctx_feat[:, 0], slots)
    np.testing.assert_array_equal(b.cand_phys_extra[:, 0], slots)
    np.testing.assert_array_equal(m["c3_routes"]["ADM"], b.is_gen)
    # Changing the label cannot change the selected slots. The miss remains a real query.
    alt, m_alt, _ = _query(target=6)
    b2, m2 = panel.training_policy_bags([alt], [m_alt], path, 4)
    assert m2[0]["metric_keys"] == m["metric_keys"]
    assert b2[0].target == -1 and not m2[0]["is_true"].any()


def test_misaligned_bags_fail_before_scoring(tmp_path):
    bag, meta, raw = _query()
    with pytest.raises(ValueError, match="truncation"):
        panel.validate_panel_bags([bag], [meta], k_cap=3)
    with pytest.raises(ValueError, match="target"):
        panel.validate_panel_bags([replace(bag, target=6)], [meta])
    with pytest.raises(ValueError, match="duplicate source keys"):
        panel.validate_panel_bags([bag], [{**meta, "metric_keys": ["X"] * 8}])
    slate = tmp_path / "bad.parquet"
    raw.with_columns(pl.lit("wrong").alias("smiles")).write_parquet(slate)
    with pytest.raises(ValueError, match="drawings"):
        panel.training_policy_bags([bag], [meta], slate, 4)
    with pytest.raises(ValueError, match="mask"):
        panel.scored_rows([meta], {"cand_valid": np.array([[True, False]])})


def test_canonical_alias_and_padded_batch_binding():
    _, m, _ = _query()
    _, n, _ = _query("r", -1)
    names = ("ll_phys", "delta_ctx", "ll_total", "ll_fwd", "cleared_ll_phys", "cleared_ll_total")
    scores = {k: np.arange(16).reshape(2, 8).astype(float) for k in names}
    scores["cand_valid"] = np.ones((2, 8), dtype=bool)
    data = panel.scored_rows([m, n], scores)
    keys = data.select(pl.col("qid").alias("uid"), "metric_key", "smiles").with_columns(
        pl.when(pl.col("metric_key") == "key7").then(pl.lit("alias")).otherwise("metric_key").alias("mk")
    )
    with pytest.raises(ValueError, match="cover"):
        panel.bind_issued_keys(data, keys.slice(1), {"q": "key2", "r": "alias"})
    replay = panel.bind_issued_keys(data.drop("is_true"), keys.reverse())
    assert "is_true" not in replay.columns
    bound = panel.bind_issued_keys(data, keys.reverse(), {"q": "key2", "r": "alias"})
    assert replay.equals(bound.drop("is_true"))
    assert bound["ll_phys"].to_list() == list(range(16))
    assert bound.filter(pl.col("is_true") == 1)["metric_key"].to_list() == ["key2", "key7"]
    assert panel.compute_query_metrics(bound, "ll_phys", ["q", "r"])["rr"]["r"] == 1


def test_misses_ties_unscored_and_drawing_dedup():
    data = pl.DataFrame({
        "qid": ["a", "a", "a", "b", "b", "c"],
        "formula": ["A"] * 6,
        "issued_key": ["x", "x", "t", "v", "w", "p"],
        "is_true": [0, 0, 1, 1, 0, 0],
        "ll_total": [1.0, 1.000001, 1.0, None, None, 0.0],
    })
    metrics = panel.compute_query_metrics(data, "ll_total", ["a", "b", "c", "d"])
    assert metrics["rr"] == {"a": 0.75, "b": 0.0, "c": 0.0, "d": 0.0}
    assert metrics["h1"]["a"] == 0.5
    assert metrics["sf_win"] == {"a": 0.5}


def test_family_paired_effects_separate_context_competition_and_reach():
    # a loses to an added rival. b is gained. c is absent. d wins on contextual rescoring.
    full = pl.DataFrame({
        "qid": ["a", "a", "a", "b", "b", "c", "d", "d"],
        "metric_key": ["t", "x", "y", "x", "t", "x", "t", "x"],
        "is_true": [1, 0, 0, 0, 1, 0, 1, 0],
        "ll_total": [2, 1, 3, 0, 1, 0, 4, 3],
    }).with_columns(
        pl.col("metric_key").alias("issued_key"),
        pl.col("metric_key").alias("smiles"),
        pl.lit("A").alias("formula"),
        pl.col("ll_total").alias("ll_phys"),
    )
    train = full[[0, 1, 3, 5, 6, 7]].with_columns(pl.Series("ll_total", [2, 1, 0, 0, 2, 3]))
    roster = list("abcd")
    cells = {"all_1012": roster, "v13_C1C2": ["a", "b"], "v13_C3": ["c", "d"], "c3": ["c", "d"]}
    families = {"a": "shared", "b": "b", "c": "c", "d": "shared"}
    metrics = {k: panel.compute_query_metrics(full, k, roster) for k in ("ll_total", "ll_phys")}
    report = panel.compare_training_policy(full, train, cells, families, metrics, n_boot=200, seed=5)
    result = report["ll_total"]["cells"]["all_1012"]
    assert report["coverage"]["all_1012"]["n_full"] == 3
    assert report["coverage"]["all_1012"]["n_retained"] == 2
    assert result["all"]["n"] == 4 and result["all"]["n_fam"] == 3
    assert result["all"]["delta"] == 0.25
    assert result["retained"]["n"] == 2 and result["retained"]["n_fam"] == 1
    assert result["retained"]["delta"] == 0.0
    assert result["retained_context"]["delta"] == 0.25
    assert result["retained_competition"]["delta"] == -0.25
    bad = train.with_columns(pl.lit("bad").alias("smiles"))
    with pytest.raises(ValueError, match="aligned subset"):
        panel.compare_training_policy(full, bad, cells, families, metrics, n_boot=10, seed=5)


def test_rival_bias_uses_checkpoint_union(tmp_path):
    verify = tmp_path / "subset.txt"
    verify.write_text("x\n")
    checkpoint = {"train_truth_ik14s": ["X", "Y"]}
    assert panel.checkpoint_truths(checkpoint, verify) == {"X", "Y"}
    with pytest.raises(ValueError, match="Missing"):
        panel.checkpoint_truths({}, verify)
    verify.write_text("Z\n")
    with pytest.raises(ValueError, match="inconsistent"):
        panel.checkpoint_truths(checkpoint, verify)


def _publication(tmp_path: Path, passed: bool):
    # Use a genuinely ragged batch. Padded scores must never make it into the tape.
    _, a, _ = _query()
    _, b, _ = _query("r", -1)
    for key in ["smiles", "metric_keys", "is_true", "is_c3", "formulas", "c1_sim_max"]:
        b[key] = b[key][:3]
    b["c3_routes"] = {}
    columns = ("ll_phys", "delta_ctx", "ll_total", "ll_fwd", "cleared_ll_phys", "cleared_ll_total")
    scores = {k: i * 100.0 + np.arange(16).reshape(2, 8) for i, k in enumerate(columns)}
    scores["cand_valid"] = np.arange(8)[None, :] < np.array([[8], [3]])
    raw = panel.scored_rows([a, b], scores)
    issued = raw.select(
        pl.col("qid").alias("uid"), "metric_key", "smiles", (pl.lit("mk-") + pl.col("metric_key")).alias("mk")
    )
    rows = panel.bind_issued_keys(raw, issued, {"q": "mk-key2", "r": "absent"})
    inputs = panel.PanelInputs()

    def bind(name):
        path = tmp_path / name
        path.write_text(name)
        return inputs.bind(path)

    bindings = {
        "checkpoint": bind("ema.pt"),
        "packer_meta": bind("meta.json"),
        "issued_keys": bind("issued.parquet"),
        "panel_meta": bind("panel_meta.json"),
        "shards": [bind("a.pt"), bind("b.pt")],
    }
    report = {
        "checkpoint": {"used_ema": True},
        "validation_gates": {"failed_gates": [] if passed else ["swap"], "n_gate_bags": 2},
        "all_gates_passed": passed,
        "n_rows": 11,
        "n_bags": 2,
    }
    return rows, report, tmp_path / "scores.parquet", tmp_path / "report.json", inputs, bindings


@pytest.mark.parametrize("passed", [True, False])
def test_published_tape_and_checksum_receipt(tmp_path, passed):
    args = _publication(tmp_path, passed)
    panel.publish_diagnostics(*args)
    manifest = json.loads((tmp_path / "scores.receipt.json").read_bytes())
    assert manifest["schema"] == "casmi.v33.panel.v1"
    assert manifest["diagnostic_only"] is True and manifest["all_gates_passed"] is passed
    assert manifest["failed_gates"] == ([] if passed else ["swap"])
    assert manifest["n_rows"] == 11 and manifest["n_bags"] == manifest["n_gate_bags"] == 2
    assert manifest["used_ema"] is True
    assert manifest["prior_clear_col_indices"] == list(range(1, 12))
    assert [Path(item["path"]).name for item in manifest["shards"]] == ["a.pt", "b.pt"]
    for entry in [
        *(manifest[k] for k in ("oof", "report", "checkpoint", "packer_meta", "panel_meta", "issued_keys")),
        *manifest["shards"],
    ]:
        path = Path(entry["path"])
        assert path.is_absolute()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    frame = pl.read_parquet(tmp_path / "scores.parquet")
    assert tuple(frame.columns) == panel.OOF_PARQUET_COLUMNS
    assert frame["issued_key"].to_list() == ["mk-" + raw for raw in frame["metric_key"]]
    for key, offset in (("cleared_ll_total", 500), ("cleared_ll_phys", 400)):
        assert frame[key].dtype == pl.Float32
        np.testing.assert_array_equal(frame[key].to_numpy(), offset + np.arange(11))
    assert json.loads((tmp_path / "report.json").read_bytes()) == args[1]


@pytest.mark.parametrize("changed", ["a.pt", "ema.pt", "meta.json", "panel_meta.json", "issued.parquet"])
def test_input_replacement_invalidates_publication(tmp_path, changed):
    args = _publication(tmp_path, True)
    (tmp_path / changed).write_text("replaced while scoring")
    with pytest.raises(ValueError, match="input changed"):
        panel.publish_diagnostics(*args)
    assert not (tmp_path / "scores.receipt.json").exists()


def test_publication_rejects_output_collision(tmp_path):
    rows, report, pq, _, inputs, bindings = _publication(tmp_path, True)
    with pytest.raises(ValueError, match="overlap"):
        panel.publish_diagnostics(rows, report, pq, tmp_path / "ema.pt", inputs, bindings)
    assert (tmp_path / "ema.pt").read_text() == "ema.pt"


def test_anchor_may_reorder_but_cannot_drop_or_replace_candidates(tmp_path):
    frame = pl.DataFrame(
        {"qid": ["q", "q", "r"], "metric_key": ["a", "b", "a"], "smiles": ["A", "B", "A"]}
    )
    anchor = frame.with_columns(score=pl.Series([3., 1., 2.]))
    path = tmp_path / "anchor.parquet"
    anchor.reverse().write_parquet(path)
    joined, _ = panel._load_anchor_scores(path, frame)
    assert joined["anchor_score"].to_list() == [3., 1., 2.]
    for bad in (
        anchor.slice(1),
        anchor.head(2),
        anchor.with_columns(smiles=pl.lit("B")),
        anchor.with_columns(score=pl.Series([None, 1., 2.])),
        anchor.with_columns(score=pl.Series([np.nan, 1., 2.])),
    ):
        bad.write_parquet(path)
        with pytest.raises(ValueError, match="[Aa]nchor"):
            panel._load_anchor_scores(path, frame)


def test_same_width_wrong_acquisition_and_nonfinite_rival():
    bag, meta, _ = _query()
    with pytest.raises(ValueError, match="owner"):
        panel.validate_panel_bags([replace(bag, owner_id="other")], [{**meta, "owner_id": "query"}])
    names = ("ll_phys", "delta_ctx", "ll_total", "ll_fwd", "cleared_ll_phys", "cleared_ll_total")
    scores = {k: np.zeros((1,8)) for k in names}
    scores["cand_valid"] = np.ones((1,8), bool)
    scores["ll_total"][0, 4] = -np.inf
    with pytest.raises(ValueError, match="Nonfinite panel score"):
        panel.scored_rows([meta], scores)


def test_partial_or_conflicting_replay_cannot_shrink_class_denominator(tmp_path):
    frame = pl.DataFrame(
        {"qid": ["q:1", "q:2"], "is_true": [1, 0], "formula": ["C", "N"]}
    )
    query = tmp_path / "queries.parquet"
    replay = tmp_path / "replay.parquet"
    pl.DataFrame(dict(mol_id=[1, 2], cls=["C1", "C3"])).write_parquet(query)
    paths = dict(panel_v1_path=tmp_path / "empty", queries_path=query, v13_path=replay)
    complete = pl.DataFrame(dict(qid=[0, 1], cls=["C1", "C3"]))
    complete.write_parquet(replay)
    assert panel.build_panel_cells(frame, {}, **paths)["v13_C3"] == ["q:2"]
    complete.head(1).write_parquet(replay)
    with pytest.raises(ValueError, match="invalid v13 class"):
        panel.build_panel_cells(frame, {}, **paths)
    pl.concat([complete, complete.tail(1).with_columns(cls=pl.lit("C2"))]).write_parquet(replay)
    with pytest.raises(ValueError, match="Ambiguous"):
        panel.build_panel_cells(frame, {}, **paths)
