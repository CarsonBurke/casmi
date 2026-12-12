"""Attacks on the public-transfer development screen using tiny in-memory inputs."""

import json

import numpy as np
import polars as pl
import pytest

from casmi.eval import screen
from casmi.eval.replay import Judge
from casmi.receipt import file_digest


def test_historical_decision_labels_include_nulls_and_close_families(tmp_path, monkeypatch):
    path = tmp_path / "tmp/historical_exposure_20261211/decision.parquet"
    path.parent.mkdir(parents=True)
    exact = pl.DataFrame(dict(uid=list("abcd"), truth_key=list("ABCD"), masked_c3=[True, False] * 2))
    flags = [True, False, False, False]
    frame = exact.with_columns(
        merged_family=pl.Series([8, 8, 9, 10]),
        slot_target_null=pl.Series(flags),
        slot_target_present=False,
        slot_active=pl.Series(flags),
        arm_positive=pl.Series([False, False, True, False]),
        decision_active=pl.Series([True, False, True, False]),
    )
    frame.write_parquet(path)
    monkeypatch.setattr(screen, "DECISION_SHA", file_digest(path)["sha256"])
    evidence = screen.decision_exposure(tmp_path, exact.reverse())
    assert evidence["slot_positives"] == 0 and evidence["slot_nulls"] == 1
    assert evidence["decision_exposed"] == 2
    assert evidence["unexposed_owners_after_family_exclusion"] == 1
    assert not evidence["selection_eligible"]
    with pytest.raises(ValueError, match="roster"):
        screen.decision_exposure(tmp_path, exact.with_columns(masked_c3=False))
    frame.with_columns(slot_target_null=False).write_parquet(path)
    with pytest.raises(ValueError):
        screen.decision_exposure(tmp_path, exact)
    monkeypatch.setattr(screen, "DECISION_SHA", file_digest(path)["sha256"])
    with pytest.raises(ValueError, match="supervision"):
        screen.decision_exposure(tmp_path, exact)


@pytest.fixture
def gate():
    check = dict(same_formula_n_pairs=7, same_formula_auroc=0.5, per_bag_auroc=0.5, overall_auroc=0.5)
    checks = dict(
        all_gates_passed=True,
        failed_gates=[],
        n_gate_bags=1012,
        train_truth_rival_bias=dict(n_compared_bags=1, mean_bag_bias_nats=-0.02),
        joint_same_formula_swap={"ll_phys": check, "ll_total": check.copy()},
    )
    m = dict(
        schema="casmi.v33.panel.v1",
        diagnostic_only=True,
        n_bags=1012,
        n_rows=572179,
        n_gate_bags=1012,
        used_ema=True,
        prior_clear_col_indices=list(range(1, 12)),
        checkpoint={"path": "/test.pt"},
        all_gates_passed=True,
        failed_gates=[],
    )
    report = dict(
        n_bags=1012,
        n_rows=572179,
        checkpoint=dict(used_ema=True, step=1, ckpt_path="/test.pt"),
        validation_gates=checks,
        all_gates_passed=True,
    )
    screen.check_report(m, report)
    return m, report


def test_fails_relaxed_numeric_gates_even_if_report_claims_success(gate):
    m, report = gate
    report["validation_gates"]["joint_same_formula_swap"]["ll_total"]["per_bag_auroc"] = 0.54
    with pytest.raises(ValueError, match="swap"):
        screen.check_report(m, report)
    report["validation_gates"]["joint_same_formula_swap"]["ll_total"]["per_bag_auroc"] = 0.5
    report["validation_gates"]["train_truth_rival_bias"]["mean_bag_bias_nats"] = -0.16
    with pytest.raises(ValueError, match="bias"):
        screen.check_report(m, report)


@pytest.mark.parametrize(
    ("key", "change"),
    [
        ("n_gate_bags", 200),
        ("n_rows", 572178),
        ("used_ema", False),
        ("all_gates_passed", False),
        ("prior_clear_col_indices", [2, 3, 4, 5]),
    ],
)
def test_reject_partial_or_wrong_arm(gate, key, change):
    m, report = gate
    m[key] = change
    with pytest.raises(ValueError):
        screen.check_report(m, report)


def test_stale_receipt_and_swapped_inputs(tmp_path, monkeypatch, gate):
    def f(name):
        p = tmp_path / name
        p.write_bytes(name.encode())
        return {"path": str(p), **file_digest(p)}

    m, report = gate
    m.update({k: f(k) for k in screen.PINS})
    monkeypatch.setattr(screen, "PINS", {k: m[k]["sha256"] for k in screen.PINS})
    m["shards"] = [f("shard1"), f("shard2")]
    with pytest.raises(ValueError, match="different shards"):
        name = tmp_path / "receipt.json"
        name.write_text(json.dumps(m))
        screen.read_release(name)
    (tmp_path / "issued_keys").write_bytes(b"stale")
    with pytest.raises(ValueError, match="protocol input changed"):
        screen.read_release(name)


def test_reject_hidden_prior_contamination_or_false_alias():
    panel = pl.DataFrame(dict(uid=["a"], truth_key=["real"]))
    census = pl.DataFrame(
        dict(uid=["a", "a"], metric_key=["k1", "k2"], smiles=["B", "C"], mk=["real", "wrong"])
    )
    judge = Judge.build(panel, census)
    census = census.rename({"mk": "issued_key"})
    scores = census.with_columns(
        ll_total=pl.Series([2.0, 1.0]),
        cleared_ll_total=pl.Series([0.0, 1.0]),
        ll_phys=pl.Series([0.0, 1.0]),
        cleared_ll_phys=pl.Series([0.0, 1.0]),
    )
    result = screen.bound_scores(judge, census, scores, "new")
    np.testing.assert_array_equal(result["new"], [1])
    np.testing.assert_array_equal(result["new_clear"], [0.5])
    with pytest.raises(ValueError, match="unregistered"):
        screen.bound_scores(judge, census, scores.with_columns(issued_key=pl.lit("real")), "new")
    with pytest.raises(ValueError, match="physical"):
        screen.bound_scores(judge, census, scores.with_columns(cleared_ll_phys=pl.lit(0.0)), "new")


def test_exposure_follows_aliases_and_distinguishes_negative_from_positive(monkeypatch):
    from scripts.v33 import panel_exposure

    skels = {"fit": 1, "pretrain": 2, "alias": 2, "variant": 1, "rival": 3}

    def resolve(groups):
        return [np.array([skels.get(key.decode(), 0) for key in keys]) for keys in groups]

    monkeypatch.setattr(panel_exposure, "resolve_ik14_to_skel", resolve)
    rows = panel_exposure.exposures(
        {"a": {"alias", "unknown"}, "b": {"variant"}, "c": {"rival"}, "d": {"missing"}, "e": {"fit"}},
        {"fit"},
        {"pretrain"},
        {"fit", "rival"},
    )
    assert rows["a"]["shared_forward_skeleton"] and not rows["a"]["forward_positive"]
    assert not rows["a"]["unresolved_skeleton"]
    assert rows["b"]["shared_ranker_skeleton"] and not rows["b"]["ranker_positive"]
    assert rows["c"]["candidate_only"] and not rows["c"]["shared_positive_skeleton"]
    assert rows["d"]["unresolved_skeleton"] and not rows["d"]["shared_positive_skeleton"]
    assert rows["e"]["ranker_positive"] and not rows["e"]["candidate_only"]


def test_exposure_view_cannot_replace_primary_and_resamples_same_families():
    primary = np.tile([True, True, False, False], 5)
    keep = np.tile([False, True, True, False], 5)
    core = {"v13_C1C2": primary, "c3": ~primary, "v13_C3": ~primary}
    extra = dict(core, arm_a_members=primary & keep, arm_a_masked=~primary & keep)
    families = np.arange(20) // 4
    rr = {"new": np.tile([0.0, 1.0, 0.0, 1.0], 5), "old": np.zeros(20)}
    a, b = [screen.paired(families, cells, rr, [("new", "old")], draws=32) for cells in (core, extra)]
    assert a["contrasts"]["new - old"]["exact"] == b["contrasts"]["new - old"]["exact"]
    assert b["scores"]["exact"]["new"] == 0.5
    assert b["scores"]["arm_a_sensitivity"]["new"] == 0.85


def test_do_not_allow_stale_exposure_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "roster", lambda _: (None, None))
    path = tmp_path / "tmp/blind_replay_20261211/exposure_by_stage.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"masks": {"candidate_only": []}}')
    with pytest.raises(ValueError, match="changed Arm A exposure"):
        screen.development_views(tmp_path)


def test_score_receipt_binds_scoring_implementation_not_just_dispatcher():
    from pathlib import Path

    from scripts.v33.eval_joint_v33_panel import PanelInputs, bind_scoring_code

    evaluator = Path(__file__).resolve().parents[2] / "scripts/v33/eval_joint_v33_panel.py"
    assert file_digest(evaluator)["sha256"] == screen.PINS["evaluator"]
    inputs = PanelInputs()
    code = bind_scoring_code(inputs)
    inputs.verify()
    assert "v33/joint_forward_pairformer.py" in screen.scoring_code(code)
    code.pop("v33/bilateral_packer.py")
    with pytest.raises(ValueError, match="missing scoring code"):
        screen.scoring_code(code)


def test_foreign_import_cannot_claim_local_checkout(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from scripts.v33.eval_joint_v33_panel import PanelInputs, bind_scoring_code

    monkeypatch.setitem(sys.modules, "casmi.any_module", SimpleNamespace(__file__=str(tmp_path / "x.py")))
    with pytest.raises(ValueError, match="Foreign scoring module"):
        bind_scoring_code(PanelInputs())


def test_packed_drawing_ids_require_actual_feature_rows(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.v33.eval_joint_v33_panel import PanelInputs, bind_molecule_rows

    root = tmp_path / "cache"
    (root / "index").mkdir(parents=True)
    part = root / "index/000000000000.parquet"
    pl.DataFrame(dict(smiles=["AA", "BC"], row=[0, 1])).write_parquet(part)
    store = SimpleNamespace(root=root, status=[0, 1])
    inputs = PanelInputs()
    bags = [SimpleNamespace(cand_mc_rows=np.array([1, 0, 1]))]
    metas = [dict(smiles=["BC", "AA", "BC"])]
    binding = bind_molecule_rows(inputs, store, bags, metas)
    assert binding["n_rows"] == 3
    for rows in ([1, 1, 0], [0, 1, 0], [1, 0, 2], [1, 0, -1]):
        bags[0].cand_mc_rows = np.array(rows)
        with pytest.raises(ValueError, match="molecule rows"):
            bind_molecule_rows(inputs, store, bags, metas)

    monkeypatch.setattr(screen, "N_ROWS", 3)
    m = dict(
        molecule_store=binding,
        oof={"path": "scores.parquet"},
        scoring_mode=dict(device="cpu", bf16=False, batch_size=1, swap_permutations=3, swap_seed=17),
        declared_training_exposure=dict(n_missing_identity=0, n_shared_queries=1, shared_queries_sha256="x"),
    )
    report = dict(
        scoring_mode=m["scoring_mode"],
        declared_training_exposure=m["declared_training_exposure"],
        oof_parquet="scores.parquet",
        cell_counts={"v13_C1": 48, "v13_C2": 559, "v13_C3": 405, "c3": 238, "all_1012": 1012},
    )
    assert screen.panel_protocol(m, report)["molecule_generation"] == binding["generation"]
    with pytest.raises(ValueError, match="denominator"):
        screen.panel_protocol(m, dict(report, cell_counts=dict(report["cell_counts"], c3=237)))
    with pytest.raises(ValueError, match="score tape"):
        screen.panel_protocol(m, dict(report, oof_parquet="wrong.parquet"))
    with pytest.raises(ValueError, match="scoring mode"):
        screen.panel_protocol(m, dict(report, scoring_mode=dict(m["scoring_mode"], swap_seed=1)))
    with pytest.raises(ValueError, match="generation"):
        screen.panel_protocol(dict(m, molecule_store=None), report)
    # Appending rows preserves the earlier identities. A rebuild must fail.
    pl.DataFrame(dict(smiles=["CC"], row=[2])).write_parquet(root / "index/000000000002.parquet")
    inputs.verify()
    screen.panel_protocol(m, report)
    part.write_bytes(b"different generation")
    with pytest.raises(ValueError, match="input changed"):
        inputs.bind(part)
    with pytest.raises(ValueError, match="generation"):
        screen.panel_protocol(m, report)


def test_exposure_pools_views_misses_and_only_positive_drawings():
    from types import SimpleNamespace

    from scripts.v33.eval_joint_v33_panel import declared_training_exposure

    panel = {"truth_key_by_uid": {"x": "CANON", "y": "CANON", "z": "OTHER", "u": "NEW"}}
    metas = [{"query_id": k} for k in "xyzu"]
    metas[2]["truth_ik14"] = "rawMiss"
    bags = [SimpleNamespace(target=-1) for _ in metas]
    bags[0] = SimpleNamespace(target=0, cand_ik14=["alternate"])
    frame = pl.DataFrame(
        dict(
            qid=list("xyzu"),
            metric_key=["old", "else", "zz", "old"],
            issued_key=["CANON", "else", "zz", "old"],
            is_true=[1, 0, 0, 0],
        )
    )
    result = declared_training_exposure(frame, panel, bags, metas, {"OLD", "RAWMISS"})
    assert result["n_shared_queries"] == 3 and result["n_missing_identity"] == 0
    assert declared_training_exposure(frame, panel, bags, metas, {"ALTERNATE"})["n_shared_queries"] == 2
    changed = declared_training_exposure(frame, panel, bags, metas, {"CANON", "NEW"})
    assert changed["n_shared_queries"] == 3
    assert changed["shared_queries_sha256"] != result["shared_queries_sha256"]
