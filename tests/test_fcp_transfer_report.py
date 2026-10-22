"""Weighted subset and paired uncertainty contracts; no neural execution."""
import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest

spec = importlib.util.spec_from_file_location('transfer_report', Path(__file__).parents[1] / 'scripts/fcp/transfer_report.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def population():
    return pl.DataFrame({'qid': list(range(6)), 'pool': ['np'] * 3 + ['pub'] * 3,
                         'cls': ['C2'] * 6, 'metric_key': list('abcdef'),
                         'w': [.1, .15, .25, .2, .05, .25]})


def test_subset_preserves_cell_mass_and_frozen_weight_ratios():
    q = report.subset_weights(population(), pl.DataFrame({'qid': [0, 1, 3, 5]}))
    np.testing.assert_allclose(q['w'], [.2, .3, 2 / 9, 5 / 18])
    assert q.filter(pl.col('pool') == 'np')['w'].sum() == pytest.approx(.5)
    assert q.filter(pl.col('pool') == 'pub')['w'].sum() == pytest.approx(.5)


def test_missing_population_cell_is_not_silently_extrapolated():
    with pytest.raises(ValueError, match='required headline cell'):
        report.subset_weights(population(), pl.DataFrame({'qid': [0, 1]}))


def test_paired_identical_system_has_zero_difference_and_interval():
    q = population()
    rr = np.repeat(np.array([0., 1., .5, 0., .25, 1.])[:, None], len(report.SYSTEMS), axis=1)
    result = report.paired_summary(q, rr, replicates=300)
    for arm, control in report.CONTRASTS:
        prefix = f'{arm}_minus_{control}'
        assert result[prefix + '/delta'] == 0
        assert result[prefix + '/ci90_low'] == 0
        assert result[prefix + '/ci90_high'] == 0
    assert result['w1/headline'] == pytest.approx(q['w'].to_numpy() @ rr[:, 0])


def test_repeated_molecules_require_clustered_protocol():
    q = population().with_columns(pl.lit('same').alias('metric_key'))
    with pytest.raises(ValueError, match='clustered protocol'):
        report.paired_summary(q, np.zeros((6, len(report.SYSTEMS))))


def test_joint_posterior_uses_cleared_world_and_obscurity_not_fixed_mixture():
    q = pl.DataFrame({'qid': list(range(7)), 'pool': ['np', 'pub'] * 3 + ['e180'],
                      'cls': ['C1', 'C1', 'C2', 'C2', 'C3', 'C3', 'C2'], 'metric_key': list('abcdefg')})
    worlds = np.zeros((7, len(report.SYSTEMS), 2))
    worlds[2:4, 2, 1] = 1  # query replacement succeeds only in the cleared C2 world
    posterior = {'components': np.array(['C1', 'C1n', 'C2', 'C2n', 'U', 'C3', 'Z']),
                 'grid_counts': np.array([[0, 0, 0, 20, 0, 0, 0]]), 'denominator': np.array(20),
                 'weights': np.array([[0.], [1.]])}
    weights = np.array([[1.] * 7, [1., 1., 1., 3., 1., 1., 1.]])
    result = report.posterior_summary(q, worlds, posterior, weights, replicates=64)
    assert result['query_replace_minus_w1/delta'] == 1
    assert result['query_replace_minus_w1/ci90_low'] == 1
    assert result['query_replace/predicted_score'] == 1


def test_posterior_U_contribution_is_not_silently_zeroed():
    q = pl.DataFrame({'qid': list(range(7)), 'pool': ['np', 'pub'] * 3 + ['e180'],
                      'cls': ['C1', 'C1', 'C2', 'C2', 'C3', 'C3', 'C2'], 'metric_key': list('abcdefg')})
    worlds = np.zeros((7, len(report.SYSTEMS), 2))
    worlds[-1, 2, 0] = .5
    posterior = {'components': np.array(['C1', 'C1n', 'C2', 'C2n', 'U', 'C3', 'Z']),
                 'grid_counts': np.array([[0, 0, 0, 0, 20, 0, 0]]), 'denominator': np.array(20),
                 'weights': np.array([[1.]])}
    result = report.posterior_summary(q, worlds, posterior, np.ones((1, 7)), replicates=64)
    assert result['query_replace_minus_w1/delta'] == .5


def test_deployment_gate_requires_complete_cost_evidence_and_all_quality_checks():
    post, pub = {}, {}
    for arm in report.SYSTEMS[1:]:
        post[arm + '_minus_w1/delta'] = .01
        post[arm + '_minus_w1/ci90_low'] = .001
        pub[arm + '_minus_w1/delta'] = -.004
    assert not any(v['passes'] for v in report.deployment_gates(post, pub, None).values())
    cost = {'systems': {arm: {'complete': True, 'scoring_ratio_vs_matched_control': 1.2,
                              'training_step_ratio_query_vs_control': 1.18,
                              'evidence_sha256': {'profile.json': 'a' * 64}} for arm in report.SYSTEMS[1:]}}
    gates = report.deployment_gates(post, pub, cost)
    assert all(v['passes'] for v in gates.values())
    post['query_replace_minus_w1/ci90_low'] = 0
    assert not report.deployment_gates(post, pub, cost)['query_replace']['passes']


def test_cost_gate_rejects_opaque_flags_and_excess_addition_cost():
    post, pub = {}, {}
    for arm in report.SYSTEMS[1:]:
        post[arm + '_minus_w1/delta'] = .01
        post[arm + '_minus_w1/ci90_low'] = .001
        pub[arm + '_minus_w1/delta'] = 0
    opaque = {'systems': {'query_add': {'complete': True, 'passes': True}}}
    assert not report.deployment_gates(post, pub, opaque)['query_add']['passes']
    costly = {'systems': {'query_add': {'complete': True, 'scoring_ratio_vs_matched_control': 2.,
                                      'training_step_ratio_query_vs_control': 1.18,
                                      'evidence_sha256': {'profile.json': 'a' * 64}}}}
    gate = report.deployment_gates(post, pub, costly)['query_add']
    assert gate['checks']['cost_evidence_complete']
    assert not gate['checks']['original_matched_scoring_budget_met']
    assert not gate['passes']


def test_nonuniform_joint_obscurity_composition_is_integrated_before_averaging():
    q = pl.DataFrame({'qid': list(range(7)), 'pool': ['np', 'pub'] * 3 + ['e180'],
                      'cls': ['C1', 'C1', 'C2', 'C2', 'C3', 'C3', 'C2'], 'metric_key': list('abcdefg')})
    worlds = np.zeros((7, len(report.SYSTEMS), 2))
    worlds[2, 2, 0] = 1.
    worlds[4:6, 2, 0] = .8
    posterior = {'components': np.array(['C1', 'C1n', 'C2', 'C2n', 'U', 'C3', 'Z']),
                 'grid_counts': np.array([[0, 0, 20, 0, 0, 0, 0], [0, 0, 0, 0, 0, 20, 0]]),
                 'denominator': np.array(20), 'weights': np.array([[.1, .2], [.6, .1]])}
    weights = np.array([[1.] * 7, [1., 1., 1., 3., 1., 1., 1.]])
    result = report.posterior_summary(q, worlds, posterior, weights, replicates=300)
    # C2: .1 * .5 + .6 * .25; C3: (.2 + .1) * .8.
    assert result['query_replace_minus_w1/delta'] == pytest.approx(.44)
    assert result['query_replace_minus_w1/ci90_low'] < result['query_replace_minus_w1/ci90_high']
    with pytest.raises(ValueError, match='component U'):
        report.posterior_summary(q.head(6), worlds[:6], posterior, weights[:, :6], replicates=32)
