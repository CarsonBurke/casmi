import numpy as np
import polars as pl
import pytest

from casmi.denovo.evaluate import (
    PRODUCT_SCHEMA,
    calibrated_conditions,
    metrics,
    ordered_union,
    paired_gate,
    permitted_rows,
    product_table,
    summarize,
)
from casmi.denovo.sample import GeneratedCandidate


def candidate(smiles, key, logp, method='sample'):
    return GeneratedCandidate(smiles, key, logp, 0, method)


def test_union_deduplicates_metric_keys_and_budgets_are_same_prefix():
    sampled = [candidate('CCO', 'a', -3), candidate('CCC', 'b', -5)]
    beam = [candidate('OCC', 'a', -2, 'beam'), candidate('CC', 'c', -4, 'beam')]
    full = ordered_union([sampled, beam])
    assert [(r.key, r.log_probability, r.rank) for r in full] == [('a', -2, 1), ('c', -4, 2), ('b', -5, 3)]
    assert ordered_union([sampled, beam], limit=2) == full[:2]
    assert full[0].method == 'beam'


def test_metrics_include_unsupported_and_no_output_queries():
    q = pl.DataFrame({'qid': [1, 2, 3], 'metric_key': ['a', 'b', 'c'],
                      'eligible': [True, True, False], 'pool': ['np', 'pub', 'pub']})
    products = pl.DataFrame({'qid': [1, 2, 2], 'metric_key': ['a', 'z', 'b'], 'generator_rank': [32, 1, 129]})
    readout = metrics(q, products)
    result = summarize(readout)
    assert result['all']['n'] == 3
    assert result['supported']['n'] == 2
    assert result['all']['recall_32'] == 1 / 3
    assert result['all']['recall_128'] == 1 / 3
    assert result['all']['recall_512'] == 2 / 3
    assert readout['n_products'].to_list() == [1, 2, 0]
    assert readout['truth_rank'].to_list() == [32, 129, None]


def test_empty_pool_retains_all_queries():
    q = pl.DataFrame({'qid': [1], 'metric_key': ['a'], 'eligible': [False]}, schema_overrides={'qid': pl.UInt32})
    readout = metrics(q, pl.DataFrame(schema=PRODUCT_SCHEMA))
    assert readout['recall_512'].to_list() == [False]
    assert summarize(readout)['all']['n'] == 1


def test_bootstrap_uses_calibration_half_with_identity_uniform_draws():
    gm = np.tile(np.array([[1., 0.]], np.float32), (3000, 1))
    residual = np.array([[0., .1], [0., .2], [0., .3], [0., 100.]], np.float32)
    owner = np.array([0, 0, 1, 2])
    condition, rows = calibrated_conditions(gm, residual, owner, np.array([False, False, True]),
                                            np.random.default_rng(123))
    assert not np.any(rows == 3)
    assert .45 < np.mean(owner[rows] == 1) < .55  # identity 0's two acquisitions do not double its weight
    np.testing.assert_allclose(np.linalg.norm(condition, axis=1), 1, atol=1e-6)
    again, same_rows = calibrated_conditions(gm, residual, owner, np.array([False, False, True]),
                                             np.random.default_rng(123))
    np.testing.assert_array_equal(condition, again)
    np.testing.assert_array_equal(rows, same_rows)


def test_retrieval_mask_combines_identity_base_and_strict_query_cap():
    base = np.array([True, False, False, False, False])
    identity = np.array([False, True, False, False, False])
    packed = np.packbits([False, False, True, False, False], bitorder='little')
    np.testing.assert_array_equal(permitted_rows(base, identity, packed), [3, 4])
    np.testing.assert_array_equal(permitted_rows(base, identity), [2, 3, 4])


def test_product_provenance_and_nearest_relative_similarity():
    from casmi.chem import metric_key

    products = product_table(19, 'C2H6O', [candidate('CCO', metric_key('CCO'), -1.3)], ['CCO'])
    assert products['qid'].to_list() == [19]
    assert products['generator_nearest_relative'][0] == 1
    assert products['formula'][0] == 'C2H6O'
    assert products['mono'][0] == pytest.approx(46.0418648)


def test_paired_gate_has_no_arbitrary_absolute_gain_threshold():
    n = 500
    common = {'qid': list(range(n)), 'pool': ['np'] * 100 + ['pub'] * 400}
    learned = pl.DataFrame({**common, 'recall_512': [True] * 4 + [False] * (n - 4)})
    edit = pl.DataFrame({**common, 'recall_512': [False] * n})
    result = paired_gate(learned, edit, draws=3000)
    assert result['gain'] == pytest.approx(.008)
    assert result['ready_for_integration'] is True
    unchanged = paired_gate(edit, edit, draws=100)
    assert unchanged['ready_for_integration'] is False
    assert unchanged['paired_gain_95_ci'] == [0, 0]


def test_paired_gate_rejects_different_frozen_query_sets():
    a = pl.DataFrame({'qid': [1], 'pool': ['np'], 'recall_512': [True]})
    b = pl.DataFrame({'qid': [2], 'pool': ['np'], 'recall_512': [True]})
    with pytest.raises(ValueError, match='identical frozen query'):
        paired_gate(a, b)
