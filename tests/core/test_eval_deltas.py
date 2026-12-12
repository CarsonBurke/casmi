"""Paired measurement, abstention and historical leakage tests."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.eval import deltas, screen


@pytest.fixture
def cohort():
    families = np.repeat(np.arange(10), 6)
    role = np.arange(len(families)) % 6
    masks = dict.fromkeys(deltas.SLICES, role < 5)
    masks.update(
        v13_C1=role == 0,
        v13_C2=np.isin(role, [1, 2, 3]),
        v13_C2_np=np.isin(role, [1, 2]),
        v13_C2_nplow=role == 1,
        v13_C2_nonnp=role == 3,
        c3=role >= 4,
    )
    return families, masks


def test_modern_tape_counts_implicit_misses_aliases_and_ties_at_best_drawing():
    panel = pl.DataFrame(dict(uid=["b", "a", "d"], truth_key=["t", "t", "t"]))
    tape = pl.DataFrame(
        dict(
            uid=["a", "a", "a", "a", "b", "c"],
            metric_key=["r", "t", "r", "t", "r", "t"],
            score=[2.0, 1.0, 2.0, 2.0, 3.0, 4.0],
        )
    )
    np.testing.assert_array_equal(deltas.modern_rr(tape, panel), [0, 0.75, 0])
    with pytest.raises(ValueError, match="bad score"):
        deltas.modern_rr(tape.with_columns(score=pl.lit(np.nan)), panel)


def test_missing_intervention_is_distinct_from_observed_reversal(cohort):
    families, masks = cohort
    values = np.tile([0.8, 0.2], (len(families), 1))
    none = deltas.paired_signal(families, masks, values, np.array([np.nan, 0.2]), draws=32)
    flip = deltas.paired_signal(families, masks, values, np.array([0.1, 0.9]), draws=32)
    assert none["call"][0] == 1
    assert deltas.one_pair(none, 0)["prior_free_c2_scenarios"] is None
    assert flip["call"][0] == flip["persistent"][0] == 0
    assert flip["call_full_only"][0] == 1
    assert deltas.one_pair(flip, 0)["prior_free_c2_scenarios"] is not None


def test_issued_and_low_literature_shifts_have_separate_vetoes(cohort):
    families, masks = cohort
    values = np.full((len(families), 2), 0.5)
    values[masks["c3"]] = [1.0, 0.0]
    result = deltas.paired_signal(families, masks, values, np.full(2, np.nan), draws=64)
    np.testing.assert_allclose(result["cells"]["c3_shared"], 0)
    np.testing.assert_allclose(result["cells"]["c3_single_sided"], 1)
    assert result["exact_call"][0] == 1 and result["call"][0] == 0
    values[:] = 0.5
    values[masks["v13_C2_np"]] = [1.0, 0.0]
    values[masks["v13_C2_nplow"]] = [0.4, 0.6]
    result = deltas.paired_signal(families, masks, values, np.full(2, np.nan), draws=64)
    assert result["cells"]["low_lit"][0, 0] < 0
    assert result["exact_call"][0] == 1 and result["call"][0] == 0


def test_draws_cluster_families_and_reverse_under_swapping_arms(cohort):
    families, masks = cohort
    values = np.random.default_rng(2).uniform(size=(len(families), 2))
    knockout = np.array([0.6, 0.4])
    f = deltas.paired_signal(families, masks, values, knockout, draws=128)
    g = deltas.paired_signal(families, masks, values[:, ::-1], knockout[::-1], draws=128)
    for k, x in f["cells"].items():
        np.testing.assert_allclose(x, -g["cells"][k][:, [0, 2, 1]])
    np.testing.assert_allclose(f["paired_range"], -g["paired_range"][:, ::-1])
    np.testing.assert_allclose(f["persistent"], -g["persistent"])
    # Reconstruct every nominal draw by repeating the rows of entire molecular families.
    repeats = np.random.default_rng(20261211).multinomial(10, np.full(10, 0.1), size=128)
    diff = values[:, 0] - values[:, 1]

    def mean(counts, mask):
        return np.repeat(diff[mask], counts[families[mask]]).mean()

    scores = [
        0.85 * (48 * mean(c, masks["v13_C1"]) + 559 * mean(c, masks["v13_C2"])) / 607
        + 0.15 * mean(c, masks["c3"])
        for c in repeats
    ]
    np.testing.assert_allclose(f["cells"]["exact"][0, 1:], np.quantile(scores, [0.025, 0.975]))


def test_slope_calibration_excludes_both_held_lineages_every_time():
    groups = np.repeat(np.arange(5), 3)
    actual = np.linspace(0.1, 0.8, len(groups))
    i, j = np.triu_indices(len(groups), 1)
    deltas_x = (actual[i] - actual[j]) * 0.6
    baseline = deltas.slopes(deltas_x, groups, actual)
    np.testing.assert_allclose(baseline, 1 / 0.6)
    for group in np.unique(groups):
        changed = np.where(groups == group, 1 - actual, actual)
        result = deltas.slopes(deltas_x, groups, changed)
        mask = (groups[i] == group) | (groups[j] == group)
        np.testing.assert_array_equal(baseline[mask], result[mask])
        assert np.any(result[~mask] != baseline[~mask])


def test_abstention_pays_half_the_observed_gap():
    r = deltas.utility(np.array([-0.2, 0.1, 0.3]), np.array([-1, -1, 0]))
    assert (r["called"], r["right"], r["wrong"], r["abstain"]) == (2, 1, 1, 1)
    assert r["regret"] == pytest.approx((0.1 + 0.15) / 3)
    assert r["abstention_regret"] == pytest.approx(0.05)


def test_bound_pair_rejects_checkpoint_alias_and_mixed_stack(monkeypatch, tmp_path):
    panel = pl.DataFrame(dict(uid=["x"], truth_key=["m"]))
    census = pl.DataFrame(dict(uid=["x"], metric_key=["raw"], mk=["m"], smiles=["M"]))
    path = tmp_path / "canon.parquet"
    census.write_parquet(path)
    membership = {"v13_C1C2": np.array([True]), "c3": np.array([False])}
    monkeypatch.setattr(screen, "development_views", lambda _: (panel, membership))
    registered = []

    def record(*args, publications, evaluator):
        assert evaluator == screen.PINS["evaluator"]
        assert [key for key, _ in publications] == ["a", "b"]
        registered.append(args)

    monkeypatch.setattr(screen.cumulative, "record", record)
    monkeypatch.setattr(screen, "checked", lambda *_: path)
    refs = ("v13_oracle", "v13_raw_window", "v32")
    monkeypatch.setattr(screen, "anchors", lambda *_: dict.fromkeys(refs, np.zeros(1)))
    monkeypatch.setattr(screen, "decision_exposure", lambda *_: {"selection_eligible": False})
    monkeypatch.setattr(screen, "N_ROWS", 1)
    rows = census.rename({"mk": "issued_key"}).with_columns(
        ll_total=0.0, ll_phys=0.0, cleared_ll_total=0.0, cleared_ll_phys=0.0
    )
    stack = {
        key: dict(
            checkpoint=key,
            receipt="receipt/" + key,
            versions=1,
            scoring_code="x",
            evaluator=screen.PINS["evaluator"],
            publication=key,
            molecule_generation="origin",
            scoring_mode={"bf16": False},
            policy={"top_k": 4},
            declared_training_exposure={"n_shared_queries": 0},
        )
        for key in ("a", "b")
    }
    monkeypatch.setattr(screen, "read_release", lambda path: (stack[path.name], rows))
    a, b = Path("a"), Path("b")
    _, _, rr, _ = screen.read_pair(tmp_path, a, b)
    assert registered[-1][3:6] == ("panel", "receipt/a", "receipt/b")
    assert set(registered[-1][-1]) == screen.ROW_NAMES.keys() | {"vs_" + ref for ref in refs}
    np.testing.assert_array_equal(rr["trial"], [1.0])
    with pytest.raises(ValueError, match="same checkpoint"):
        screen.read_pair(tmp_path, a, a)
    for key, value, error in (
        ("molecule_generation", "rebuilt", "generation"),
        ("evaluator", "modified", "different evaluator"),
        ("scoring_mode", {"bf16": True}, "scoring_mode"),
        ("policy", {"top_k": 8}, "training policy"),
    ):
        stack["b"][key] = value
        with pytest.raises(ValueError, match=error):
            screen.read_pair(tmp_path, a, b)
        stack["b"][key] = stack["a"][key]
    assert len(registered) == 1
    stack["b"]["declared_training_exposure"] = {"n_shared_queries": 1}
    _, _, unchanged, bindings = screen.read_pair(tmp_path, a, b)
    assert not bindings["trial"]["same_declared_training_exposure"]
    np.testing.assert_array_equal(rr["trial"], unchanged["trial"])
    stack["b"]["scoring_code"] = "changed"
    with pytest.raises(ValueError, match="different scoring code"):
        screen.read_pair(tmp_path, a, b)
    stack["b"]["versions"] = 2
    with pytest.raises(ValueError, match="different evaluation stacks"):
        screen.read_pair(tmp_path, a, b)


def test_compare_uses_screen_verification_and_trial_minus_control(cohort, monkeypatch, tmp_path):
    families, masks = cohort
    panel = pl.DataFrame(dict(family=families))
    rr = {"control": np.full(len(families), 0.1), "trial": np.full(len(families), 0.8)}
    rr.update(trial_clear=rr["trial"], control_clear=rr["control"])

    def load(data, control, trial):
        assert (control, trial) == (Path("base"), Path("new"))
        return panel, masks, rr, {"control": "base", "trial": "new"}

    monkeypatch.setattr(screen, "read_pair", load)
    monkeypatch.setattr(deltas, "exact_roster", lambda p, m: (p, m, np.ones(len(families), bool)))
    result = deltas.compare(tmp_path, Path("base"), Path("new"))
    assert result["active_call"] == 1
    assert result["quarter_delta_stress"] == pytest.approx(0.175)
    assert result["c2_prior_stress"]["q_at_tie"] is None
    assert not result["allow_promotion"]
    rr["trial_clear"], rr["control_clear"] = rr["control"], rr["trial"]
    flipped = deltas.compare(tmp_path, Path("base"), Path("new"))
    assert flipped["active_call"] == 0
    assert flipped["c2_prior_stress"] == pytest.approx(dict(full=0.7, cleared=-0.7, q_at_tie=0.5))
