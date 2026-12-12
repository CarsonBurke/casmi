"""Label-shift adaptation over candidate prior patterns, on synthetic lists drawn from a known model."""

import json

import numpy as np
import polars as pl
import pytest

from casmi.prior_shift import (
    Patterns,
    PriorShift,
    cross_fit,
    fit_calibration,
    fit_shift,
    instances,
    list_arrays,
    manifest,
    pattern_mass,
    query_starts,
)

PATTERNS = Patterns(("origin", "library"))


def candidates(rng, n_queries: int, n_cands: int = 30) -> pl.DataFrame:
    """Candidate attributes: origin (member / PubChem / edit / none) and library membership, random per row."""
    n = n_queries * n_cands
    origin = rng.integers(0, 4, n)
    return pl.DataFrame({
        "qid": np.repeat(np.arange(n_queries), n_cands).astype(np.uint32),
        "ik14": [f"k{i}" for i in range(n)],
        "in_coconut": origin == 0, "in_lotus": np.zeros(n, bool), "in_pubchem": origin <= 1,
        "generated": origin == 2, "in_library": rng.random(n) < 0.3,
    })


MU = 2.5  # the truth's evidence shift; the Bayes posterior logit is MU * evidence + prior


def draw(rng, cands: pl.DataFrame, prior: np.ndarray):
    """Label shift by construction: each query's truth is drawn from the prior over its candidates' patterns,
    then evidence is N(MU, 1) for the truth and N(0, 1) for the others, whatever the prior."""
    codes = PATTERNS.codes(cands)
    starts = query_starts(cands["qid"].to_numpy())
    evidence = rng.normal(0, 1.0, cands.height)
    truth = np.empty(len(starts) - 1, np.int64)
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        p = np.exp(prior[codes[a:b]])
        truth[i] = a + rng.choice(b - a, p=p / p.sum())
    evidence[truth] += MU
    return evidence, codes, starts, truth


# Log prior per pattern (code = origin * 2 + library), additive in the factors: the model is well specified.
SOURCE = PATTERNS.design() @ np.array([-1.4, 0.4, -0.8, 0.6])


def test_pattern_codes_round_trip_and_dummy_coding():
    p = Patterns(("origin", "popularity", "routes", "library"))
    assert p.count == 4 * 4 * 4 * 2 and p.dims == 3 + 3 + 3 + 1
    codes = np.arange(p.count)
    lv = p.levels(codes)
    assert (lv.max(0) == np.array(p.sizes) - 1).all()
    back = np.zeros(p.count, np.int64)
    for j, k in enumerate(p.sizes):
        back = back * k + lv[:, j]
    assert (back == codes).all()
    assert p.design().sum(1).max() == 4 and (p.design()[0] == 0).all()
    rows = pl.DataFrame({"in_coconut": [False, None], "in_lotus": [False, False], "in_pubchem": [True, False],
                         "generated": [False, True], "pc_literature": [1000.0, None], "pc_patents": [10.0, None],
                         "pc_synonyms": [5, None], "n_routes": [0, 3], "guided_routes": [None, 3],
                         "in_library": [True, None]})
    assert p.levels(p.codes(rows)).tolist() == [[1, 3, 0, 1], [2, 0, 3, 0]]
    env = Patterns(("environment",))
    ratios = pl.DataFrame({"env_ratio": [-0.9, -0.5, 0.2, None, float("nan"), 0.5, 1.2]})
    assert env.levels(env.codes(ratios))[:, 0].tolist() == [0, 1, 1, 1, 1, 2, 2]
    assert Patterns(("origin", "popularity", "routes", "library", "environment")).dims == 12


def test_calibration_recovers_temperature_and_source_mass():
    rng = np.random.default_rng(0)
    cands = candidates(rng, 1500)
    evidence, codes, starts, truth = draw(rng, cands, SOURCE)
    # The ranker scores at twice the evidence's scale and omits the prior: calibration must undo both.
    cal = fit_calibration(2.0 * evidence, codes, starts, truth, np.ones(len(truth)), PATTERNS)
    assert cal.scale == pytest.approx(MU / 2, rel=0.08)
    assert cal.bias == pytest.approx([-1.4, 0.4, -0.8, 0.6], abs=0.2)
    empirical = np.bincount(codes[truth], minlength=PATTERNS.count) / len(truth)
    assert cal.source_null < 0.02  # every truth is listed: the null learns to vanish
    # At the likelihood optimum the source mass matches the truths' pattern frequency per factor level.
    lv = PATTERNS.levels(np.arange(PATTERNS.count))
    for j, k in enumerate(PATTERNS.sizes):
        for level in range(k):
            sel = lv[:, j] == level
            assert cal.source_mass[sel].sum() == pytest.approx(empirical[sel].sum(), abs=0.01)


def test_no_shift_estimates_no_tilt_and_label_shift_is_recovered():
    rng = np.random.default_rng(1)
    src = candidates(rng, 3000)
    evidence, codes, starts, truth = draw(rng, src, SOURCE)
    cal = fit_calibration(evidence, codes, starts, truth, np.ones(len(truth)), PATTERNS)

    def estimate(prior, ridge=0.0, n=1500):
        tgt = candidates(rng, n)
        ev, c, st, tr = draw(rng, tgt, prior)
        p, p0, logits = cal.posterior(ev, c, st)
        shift = fit_shift(pattern_mass(p, c, st, PATTERNS.count), p0, cal, ridge)
        true = np.bincount(c[tr], minlength=PATTERNS.count) / len(tr)
        return shift, true, (ev, c, st, tr, logits)

    same, _, _ = estimate(SOURCE)
    assert np.abs(same.theta).max() < 0.15
    shifted_prior = SOURCE + PATTERNS.design() @ np.array([0.0, 1.2, 0.5, -1.0])  # edit/none up, library down
    shifted, true, (ev, c, st, tr, logits) = estimate(shifted_prior)
    assert shifted.theta == pytest.approx([0.0, 1.2, 0.5, -1.0], abs=0.25)
    assert 0.5 * np.abs(shifted.target_mass - true).sum() < 0.05
    # Adapting ranks the truth better than the calibrated source posterior on the shifted lists.
    adapted = logits + (PATTERNS.design() @ shifted.theta)[c]
    seg = np.repeat(np.arange(len(st) - 1), np.diff(st))

    def mean_rank(score):
        return np.mean(np.bincount(seg, score > np.repeat(score[tr], np.diff(st)), len(tr)))

    assert mean_rank(adapted) < mean_rank(logits)
    # The prior shrinks the estimate toward no shift.
    strong = fit_shift(*(lambda p, p0: (pattern_mass(p, c, st, PATTERNS.count), p0))(*cal.posterior(ev, c, st)[:2]),
                       cal, ridge=1e4)
    assert np.abs(strong.theta).max() < 0.05


def test_artifact_round_trip_adapts_any_row_order_within_pattern_order(tmp_path):
    rng = np.random.default_rng(2)
    src = candidates(rng, 400)
    evidence, codes, starts, truth = draw(rng, src, SOURCE)
    cal = fit_calibration(evidence, codes, starts, truth, np.ones(len(truth)), PATTERNS)
    path = tmp_path / "prior_shift.json"
    path.write_text(json.dumps(manifest(cal, 3.0, {"test": True})))
    model = PriorShift.load(tmp_path)
    assert set(model.required_columns) == {"in_coconut", "in_lotus", "in_pubchem", "generated", "in_library"}
    tgt = candidates(rng, 50)
    scores = rng.normal(size=tgt.height)
    perm = rng.permutation(tgt.height)
    a, shift_a = model.adapt(tgt, scores)
    b, _ = model.adapt(tgt[perm], scores[perm])
    assert np.allclose(a[perm], b)
    # Within a query and pattern, the adapted order is the score order.
    df = tgt.with_columns(code=pl.Series(PATTERNS.codes(tgt)), s=pl.Series(scores), a=pl.Series(a))
    assert df.group_by("qid", "code").agg(ok=(pl.col("s").rank() == pl.col("a").rank()).all())["ok"].all()
    assert set(model.describe(shift_a)["target"]) == {"origin", "library", "absent"}
    with pytest.raises(ValueError):
        model.adapt(tgt, np.r_[scores[:-1], np.nan])
    bad = json.loads(path.read_text())
    bad["calibration"]["source_mass"][0] += 0.5
    with pytest.raises(ValueError):
        PriorShift(bad)


def test_instances_clear_member_truths_and_split_weight():
    rows = pl.DataFrame({
        "qid": [1, 1, 2, 2], "ik14": ["a", "b", "c", "d"], "is_true": [True, False, True, False],
        "s": [2.0, 1.0, 0.5, 1.0], "s_c": [1.5, 1.0, 0.5, 1.0],
        "in_pubchem": [True, True, True, False], "in_coconut": [True, False, False, False],
        "in_lotus": [False] * 4, "generated": [True, False, False, True], "n_routes": [3, 0, 0, 1],
        "guided_routes": [0] * 4, "in_library": [False] * 4,
    }).with_columns(pl.col("qid").cast(pl.UInt32))
    queries = pl.DataFrame({"qid": [1, 2], "weight": [1.0, 2.0]}).with_columns(pl.col("qid").cast(pl.UInt32))
    inst = instances(rows, queries, 0.25)
    assert inst["inst"].unique().sort().to_list() == [2, 3, 4]
    cleared = inst.filter(pl.col("inst") == 3)
    truth = cleared.filter("is_true").row(0, named=True)
    assert (truth["in_coconut"], truth["generated"], truth["n_routes"], truth["s"]) == (False, False, 0, 1.5)
    s, codes, starts, tr, w = list_arrays(inst, PATTERNS)
    assert w.tolist() == [0.75, 0.25, 2.0] and (tr >= 0).all()
    assert PATTERNS.levels(codes[tr])[:, 0].tolist() == [0, 1, 1]


def test_failed_or_extreme_fit_serves_the_scores_unchanged(tmp_path):
    rng = np.random.default_rng(3)
    src = candidates(rng, 300)
    evidence, codes, starts, truth = draw(rng, src, SOURCE)
    cal = fit_calibration(evidence, codes, starts, truth, np.ones(len(truth)), PATTERNS)
    made = manifest(cal, 0.0, {}, top=30)
    made["max_tilt"] = 1e-9  # any fitted tilt counts as extreme
    model = PriorShift(made)
    assert model.top == 30
    tgt = candidates(rng, 40)
    scores = rng.normal(size=tgt.height)
    adapted, shift = model.adapt(tgt, scores)
    assert shift.info["fallback"] and np.array_equal(adapted, scores)
    assert shift.info["score_sd_median"] > 0


def test_temperature_only_calibration_keeps_the_score_order():
    rng = np.random.default_rng(4)
    src = candidates(rng, 500)
    evidence, codes, starts, truth = draw(rng, src, SOURCE)
    cal = fit_calibration(evidence, codes, starts, truth, np.ones(len(truth)), PATTERNS, bias=False)
    assert np.all(cal.bias == 0) and cal.scale == pytest.approx(MU, rel=0.1)


def test_cross_fit_scores_each_fold_by_a_calibration_fitted_without_it():
    rng = np.random.default_rng(5)
    src = candidates(rng, 600, n_cands=12)
    evidence, codes, starts, truth = draw(rng, src, SOURCE)
    truth[:50] = -1  # some truths not listed
    weights = rng.uniform(0.5, 2.0, len(truth))
    folds = np.arange(len(truth)) % 3
    cals, logits, mass, null = cross_fit(evidence, codes, starts, truth, weights, folds, PATTERNS)
    assert sorted(cals) == [0, 1, 2]
    held = np.flatnonzero(folds == 1)
    rows = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in held])
    sub_starts = np.r_[0, np.cumsum(np.diff(starts)[held])]
    keep = folds != 1
    fit_rows = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in np.flatnonzero(keep)])
    fit_truth = np.where(truth[keep] >= 0, np.searchsorted(fit_rows, np.maximum(truth[keep], 0)), -1)
    direct = fit_calibration(evidence[fit_rows], codes[fit_rows], np.r_[0, np.cumsum(np.diff(starts)[keep])],
                             fit_truth, weights[keep], PATTERNS)
    assert cals[1].scale == pytest.approx(direct.scale) and cals[1].bias == pytest.approx(direct.bias)
    p, p0, lg = direct.posterior(evidence[rows], codes[rows], sub_starts)
    assert np.allclose(logits[rows], lg) and np.allclose(null[held], p0)
    assert np.allclose(mass[held], pattern_mass(p, codes[rows], sub_starts, PATTERNS.count))
    assert np.allclose(mass.sum(1) + null, 1)


def test_release_fit_stores_the_cross_fitted_source_mass(tmp_path, monkeypatch):
    from casmi import prior_shift

    rng = np.random.default_rng(6)
    cands = candidates(rng, 300, n_cands=10)
    evidence, codes, starts, truth = draw(rng, cands, SOURCE)
    is_true = np.zeros(cands.height, bool)
    is_true[truth] = True
    rows = cands.with_columns(is_true=pl.Series(is_true), s=pl.Series(evidence), s_c=pl.Series(evidence),
                              n_routes=pl.lit(0), guided_routes=pl.lit(0))
    queries = pl.DataFrame({"qid": np.arange(300, dtype=np.uint32), "weight": np.ones(300),
                            "member": np.zeros(300, bool), "fold": (np.arange(300) % 5).astype(np.int8)})
    rows.write_parquet(tmp_path / "rows.parquet")
    queries.write_parquet(tmp_path / "queries.parquet")
    argv = ["fit", "--rows", str(tmp_path / "rows.parquet"), "--queries", str(tmp_path / "queries.parquet"),
            "--factors", "origin", "library", "--ridge", "3", "--out", str(tmp_path / "out")]
    monkeypatch.setattr("sys.argv", ["prior_shift", *argv])
    prior_shift.main()
    model = PriorShift.load(tmp_path / "out")
    assert model.top == 500 and model.ridge == 3 and model.manifest["fit"]["source_mass"].startswith("cross-fitted")
    s, c, st, tr, w = list_arrays(instances(rows.sort("qid"), queries.drop("fold"), 0.22), PATTERNS)
    _, _, mass, null = cross_fit(s, c, st, tr, w, queries["fold"].to_numpy(), PATTERNS)
    assert model.calibration.source_mass == pytest.approx(mass.mean(0))
    queries.drop("fold").write_parquet(tmp_path / "queries.parquet")
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        prior_shift.main()


def test_target_mass_stays_finite_for_a_runaway_tilt():
    from casmi.prior_shift import Calibration

    cal = Calibration(PATTERNS, 1.0, np.zeros(PATTERNS.dims), 0.0, np.full(PATTERNS.count, 0.9 / PATTERNS.count), 0.1)
    # Every query's mass sits on one pattern the source rarely lists: unregularised, its tilt runs off.
    mass = np.zeros((50, PATTERNS.count))
    mass[:, -1] = 1.0
    shift = fit_shift(mass, np.zeros(50), cal, ridge=0.0)
    assert np.isfinite(shift.target_mass).all() and np.isfinite(shift.target_null)
    assert shift.target_mass[-1] > 0.99
