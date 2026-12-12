"""The independent judge keeps all proposals and checks signed slot ownership."""

import json
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from casmi.eval.replay import paired
from casmi.metric import grouped_rr
from scripts.v34 import slate_judge as judge
from scripts.v34 import slate_judge_tapes as files


def test_exchange_retains_unsupported_slots_and_orders_exact_ties_by_incumbent():
    owner = np.repeat([0, 1], [5, 3])
    incumbent = np.array([9, 8, 7, 6, 5, 2, 4, 3], float)
    key = np.array(list("EABCDBAC"))
    offer = np.array([2, np.nan, 3, 5, 2, 10, 9, np.nan])
    eligible = np.isfinite(offer)
    all_rows = judge.Slots.build(incumbent, owner, key, eligible)
    actual = all_rows.apply(offer)
    np.testing.assert_array_equal(actual, [6, 8, 7, 9, 5, 4, 2, 3])
    np.testing.assert_array_equal(all_rows.apply(np.zeros(8)), incumbent)
    formula = np.array([1, 1, 2, 1, 3, 1, 2, 1])
    per_formula = judge.Slots.build(incumbent, owner, key, eligible, formula)
    np.testing.assert_array_equal(per_formula.apply(offer), [6, 8, 7, 9, 5, 2, 4, 3])
    none = judge.Slots.build(incumbent, owner, key, ~np.ones(len(owner), bool))
    np.testing.assert_array_equal(none.apply(offer), incumbent)
    with pytest.raises(ValueError, match="missing challenger"):
        all_rows.apply(np.full(8, np.nan))


def test_same_formula_control_ignores_cross_formula_rivals():
    base = np.array([9, 7, 6, 4], float)
    owner = np.zeros(4, int)
    labels = np.arange(4)
    offer = np.arange(4, dtype=float)
    use = np.ones(4, bool)
    permuted = judge.Slots.build(base, owner, labels, use, np.array([1, 2, 1, 3]))
    np.testing.assert_array_equal(permuted.apply(offer), [6, 7, 9, 4])
    np.testing.assert_array_equal(judge.Slots.build(base, owner, labels, use).apply(offer), base[::-1])


def test_exchange_preserves_metric_ties_and_misses_at_cutoff():
    base = np.r_[-np.arange(25), -24, -26, 1, 2].astype(float)
    owners = np.repeat([0, 1], [27, 2])
    target = np.arange(len(base)) == 26
    use = np.ones(len(base), bool)
    plan = judge.Slots.build(base, owners, np.arange(len(base)), use)
    trial = base.copy()
    trial[26] = -23.5
    grades = np.nan_to_num(grouped_rr(np.array([0, 27]), target, plan.apply(trial)))
    np.testing.assert_allclose(grades, [0.5 / 25, 0])


def test_paired_family_resampling_matches_reference_and_retains_all_misses():
    family = np.repeat(np.arange(28), 3)
    mask = np.arange(len(family)) % 3 == 0
    cells = dict(v13_C1C2=~mask, c3=mask, v13_C3=mask, small=family < 2)
    x = np.where(mask, 1, 0)
    y = np.where(family % 2, 1 / 3, 0)
    scores = dict(a=x, b=y, same=x.copy())
    pairs = [("a", "b"), ("a", "same"), ("same", "b"), ("b", "a")]
    grade = judge.intervals(family, cells, scores, pairs, draws=192)
    assert grade["scores"]["exact"]["a"] == 0.15
    assert grade["counts"]["small"] == {"n": 6, "families": 2}
    assert "small" not in grade["contrasts"]["a - b"]
    assert grade["contrasts"]["a - same"]["exact"]["simultaneous95"] == [0, 0]
    assert grade["contrasts"]["a - b"] == grade["contrasts"]["same - b"]
    for key in ("ci95", "simultaneous95"):
        np.testing.assert_allclose(
            grade["contrasts"]["a - b"]["exact"][key],
            -np.array(grade["contrasts"]["b - a"]["exact"][key][::-1]),
        )
    cells.pop("small")
    expected = paired(family, cells, scores, pairs, draws=192)
    for key in (*cells, "exact"):
        for val in ("ci95", "delta"):
            np.testing.assert_allclose(
                grade["contrasts"]["a - b"][key][val], expected["contrasts"]["a - b"][key][val]
            )


def test_gross_debits_and_empirical_alternative_proposal_losses():
    truth_retained = np.array([1, 0, 1, 1], bool)
    a = np.array([1, 0, 0.5, 0.5])
    b = np.array([0, 0.25, 1, 0.5])
    dx = judge.changes(a, b, np.full(4, 0.25), truth_retained)
    assert (dx["wins"], dx["losses"]) == (1, 2)
    assert (dx["top1_rescued"], dx["top1_lost"]) == (1, 1)
    assert dx["gross_loss"] == dx["loss_missing"] + dx["loss_retained"] == 0.1875
    assert dx["net"] == dx["gross_gain"] - dx["gross_loss"] == 0.0625


def test_whole_judge_reports_gain_against_raw_with_misses_still_in_both_classes(monkeypatch):
    # Two owners per merged family, two proposals per owner. The last family has no true proposal.
    family = np.repeat(np.arange(40), 2)
    present = family != 39
    masked = np.arange(80) % 2 == 1
    owner = np.repeat(np.arange(80), 2)
    second = np.arange(160) % 2 == 1
    cells = {
        "v13_C1C2": ~masked,
        "v13_C1": ~masked & (family < 20),
        "v13_C2": ~masked & (family >= 20),
        "c3": masked,
        "enveda-np-examples/c3": masked & (family < 20),
        "enveda-180/c3": masked & (family >= 20),
        "instrument/timstof": np.ones(80, bool),
    }
    census = judge.slate_judge_reference.Census(
        start=np.arange(0, 160, 2),
        owner=owner,
        key=np.arange(160),
        formula=owner,
        generated=second,
        truth=present[owner] & ~second,
        proposed=present,
        available=present,
        score=(~second).astype(float),
        family=family,
        weight=np.where(masked, 0.15, 0.85) / 40,
        cells=cells,
        outcomes={"v32": present.astype(float), "writer": np.zeros(80)},
        slots="fixture",
    )
    data = dict(
        slot_off=np.arange(161), scan_owner=np.arange(80), supported=np.ones(80, bool), formula_id=owner
    )
    masks = dict(condition_owner=data["supported"])
    for role in ("response", "forward"):
        for suffix in ("", "_skeleton" if role == "response" else "_formula"):
            masks[role + "_owner" + suffix] = np.ones(80, bool)
            masks[role + "_endpoint" + suffix] = np.ones(160, bool)
    monkeypatch.setattr(judge, "intervals", partial(judge.intervals, draws=128))
    scores = {"model/raw": second.astype(float), "model/conditional": census.score}
    result = judge.judge(census, data, masks, scores, {})
    contrast = "strict/all/model/conditional - strict/all/model/raw"
    gross = result["paired"]["gross"][contrast]
    assert gross["wins"] == 78 and gross["losses"] == 0
    assert gross["net"] == pytest.approx(39 / 80)
    assert result["summary"]["direct"]["mixed"] == pytest.approx(39 / 40)
    for key in ("v13_C1C2", "c3", "exact"):
        assert result["paired"]["contrasts"][contrast][key]["delta"] == pytest.approx(39 / 80)


def test_support_is_judge_only_whole_family_and_nested():
    c = SimpleNamespace(
        owner=np.repeat(np.arange(4), 2),
        start=np.arange(0, 8, 2),
        family=np.array([0, 1, 1, 2]),
        cells={"v13_C1C2": np.arange(4) < 2, "c3": np.arange(4) >= 2},
        truth=np.arange(8) % 2 == 0,
    )
    d = dict(
        slot_off=np.array([0, 1, 2, 3, 4, 4, 5, 6, 7]), scan_owner=np.arange(4), supported=np.ones(4, bool)
    )
    m = dict(condition_owner=d["supported"])
    for k in ("response", "forward"):
        for suffix in ("", "_skeleton" if k == "response" else "_formula"):
            m[k + "_owner" + suffix] = np.ones(4, bool)
            m[k + "_endpoint" + suffix] = np.ones(8, bool)
    m["response_endpoint"][0] = False
    m["forward_owner_formula"][1:3] = False
    gates, cells, summary = judge.supports(c, d, m)
    assert gates["strict"].sum() == 6 and gates["skeleton"].sum() == 7
    assert cells["strict/complete"].tolist() == [False, True, False, True]
    assert summary["strict"]["fixed_truths"] == 2
    assert summary["unseen_formula"]["eligible_slots"] == 3
    m["response_owner"][1] = False
    with pytest.raises(ValueError, match="split family"):
        judge.supports(c, d, m)


def test_raw_orientation_reconstructs_every_scan_and_empty_slot():
    d = dict(
        scan_ids=np.repeat(np.arange(2), 2),
        owner=np.zeros(3, int),
        slot_off=np.array([0, 2, 2, 4]),
        slot_instance=np.array([0, 3, 1, 2]),
    )
    values = np.array([2, 4, 3, 9], np.float32)
    raw = np.array([1, np.nan, -1], float)
    files.verify_raw(d, values, raw)
    with pytest.raises(AssertionError):
        files.verify_raw(d, values, -raw)


def test_signed_scores_bound_to_exact_slot_support_schema_and_direction(tmp_path):
    path = tmp_path / "receipt.json"
    scores = path.with_name("scores.npz")
    supported = np.array([True, False, True])

    def sign(v, **kw):
        np.savez(scores, trial=v)
        receipt = dict(
            schema=files.SCHEMA,
            direction="higher",
            projection=files.PROJECTION,
            slots="abc",
            allow_promotion=False,
            arms=["trial"],
            predictions=files.slate_inputs.sha(scores),
        )
        path.write_text(json.dumps(receipt | kw))
        return files.read_scores(path, files.slate_inputs.sha(path), "abc", supported)[1]["trial"]

    a = np.array([2, np.nan, 4], float)
    np.testing.assert_array_equal(sign(a), a)
    for data in (
        a[:, None],
        np.arange(3, dtype=float),
        a.astype("f"),
        a[::-1] * np.nan,
        np.array([2, np.nan, np.inf]),
    ):
        with pytest.raises(ValueError):
            sign(data)
    for fields in (dict(arms=["raw"]), dict(slots="x"), dict(direction="lower"), dict(allow_promotion=True)):
        with pytest.raises(ValueError):
            sign(a, **fields)
    sign(a)
    np.savez(scores, trial=-a)
    with pytest.raises(ValueError):
        files.read_scores(path, files.slate_inputs.sha(path), "abc", supported)
    with pytest.raises(ValueError, match="unregistered score menu"):
        files.read_all([("model", str(path), files.slate_inputs.sha(path))], "abc", {})


def test_domain_control_contrasts_do_not_mix_instrument_assignments():
    cases = {
        "combined_domains/pool": ["combined/pool", "model_domains/raw", "model_domains/conditional"],
        "combined_domains/clear_pool": ["combined/clear_pool"],
        "model_domains/raw": ["model/raw"],
        "nomination/nom_selection": [
            "model/raw",
            "model/conditional",
            "nomination/nom_pair",
            "nomination/nom_complete",
            "nomination/nom_independent",
            "nomination/nom_nominee",
        ],
        "nomination_domains/nomd_selection": [
            "nomination/nom_selection",
            "model_domains/raw",
            "model_domains/conditional",
            "nomination_domains/nomd_pair",
            "nomination_domains/nomd_complete",
            "nomination_domains/nomd_independent",
            "nomination_domains/nomd_nominee",
        ],
        "v35_domains/unary": ["model_domains/raw", "model_domains/conditional"],
        "v35_domains/full": [
            "model_domains/raw",
            "model_domains/conditional",
            "v35_domains/unary",
            "nomination_domains/nomd_complete",
        ],
        "hard_domains/hard_stable": [
            "model_domains/raw",
            "model_domains/conditional",
            "hard_domains/hard_uniform",
            "hard_domains/hard_placebo",
        ],
        "hard_domains/hard_uniform": [
            "model_domains/raw",
            "model_domains/conditional",
            "nomination_domains/nomd_complete",
            "v35_domains/full",
        ],
    }
    names = {k for group in cases.values() for k in group} | {"balance_domains/balance"}
    for k, v in cases.items():
        assert list(judge.comparisons(k, names)) == v


def test_neural_controls_require_fit_role_provenance_and_exact_weights(tmp_path, monkeypatch):
    def sign(directory, **meta):
        path = directory / "receipt.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta))
        return files.slate_inputs.sha(path)

    directory = tmp_path / "model"
    directory.mkdir()
    weights = directory / "weights.pt"
    weights.write_bytes(b"fixed")
    grid = dict(
        schema="casmi.v35.uniform-grid.v1",
        parent="6e4de7cba2cfd365bbbc0dfbda08fd6e07ce2ef02b926698a80c49b74dc4b28c",
        training=files.slate_physics.TRAINING,
        forward=files.FORWARD,
        role="fit",
        graph_first=True,
        allow_promotion=False,
    )
    grid_root = tmp_path / "v35_provenance_20261211/fit"
    common = dict(weights=files.slate_inputs.sha(weights), arms=["unary", "pooled", "full", "context"])
    fit = dict(
        **common,
        schema="casmi.v35.fit.v1",
        role="fit",
        allow_promotion=False,
        uniform=True,
        epochs=10,
        scans=27292,
        slots=139808,
        ions=6403104,
        grid_sha=sign(grid_root, **grid),
    )
    issue = dict(
        **common,
        fit=sign(directory, **fit),
        fit_role="fit",
        model=files.FROZEN["model_domains"][1],
        forward=files.FORWARD,
        physics="corrected",
        scans=2053,
        instances=84107,
        peaks=3245385,
        scored=34615,
        empty=0,
    )
    monkeypatch.setattr(files, "NEURAL_GRID", fit["grid_sha"])
    files._neural(directory, issue, "corrected")
    for kw in (dict(fit_role="held"), dict(arms=["full"]), dict(scans=2052), dict(physics="original")):
        with pytest.raises(ValueError, match="unregistered (neural|all-scan)"):
            files._neural(directory, issue | kw, "corrected")
    weights.write_bytes(b"refit")
    with pytest.raises(ValueError, match="protocol input changed"):
        files._neural(directory, issue, "corrected")
    weights.write_bytes(b"fixed")
    fit["grid_sha"] = sign(grid_root, **(grid | dict(role="held")))
    issue["fit"] = sign(directory, **fit)
    with pytest.raises(ValueError, match="unregistered neural fit"):
        files._neural(directory, issue, "corrected")
    monkeypatch.setattr(files, "NEURAL_GRID", fit["grid_sha"])
    with pytest.raises(ValueError, match="changed neural fit grid"):
        files._neural(directory, issue, "corrected")


def test_hard_choice_comparison_binds_all_placebos_to_same_fit(tmp_path):
    path = tmp_path / "fit.json"
    shared = dict(model=files.FROZEN["model_domains"][1], grid_sha=files.NEURAL_GRID, fit_role="fit")
    arms = ["uniform", "gap", "stable", "placebo", "censored"]
    fit = dict(**shared, schema="casmi.v35.hard-nominees.v1", arms=arms, allow_promotion=False)
    path.write_text(json.dumps(fit))
    issue = dict(
        **shared,
        arms=["hard_" + x for x in arms],
        fit=files.slate_inputs.sha(path),
        weights=files.slate_inputs.sha(path),
        physics="corrected",
        forward=files.FORWARD,
        scans=2053,
        instances=84107,
        peaks=3245385,
        scored=34615,
        empty=0,
    )
    files._hard(path, issue, "corrected")
    for kw in (dict(arms=issue["arms"][::-1]), dict(weights="other"), dict(grid_sha="held")):
        with pytest.raises(ValueError, match="unregistered hard-choice"):
            files._hard(path, issue | kw, "corrected")
