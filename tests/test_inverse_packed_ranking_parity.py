"""Pure comparison checks; no model execution."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch


def comparator():
    directory = Path(__file__).resolve().parents[1]/'scripts/inverse_architecture'
    sys.path.insert(0, str(directory))
    try:
        spec = importlib.util.spec_from_file_location('packed_parity_test_module', directory/'packed_ranking_parity.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.compare
    finally:
        sys.path.remove(str(directory))


def result():
    frame = pl.DataFrame({'qid': [2, 1], 'value': [0., 1.]})
    value = {'bi': torch.tensor([1., 2.]), 'cross': torch.tensor([3., 4.]),
             'aggregate': np.array([4., np.nan]), 'metrics': {'macro_mrr25': .5},
             'queries': frame, 'candidates': frame}
    for name in ('plans', 'units', 'owner', 'cand_row', 'cand_spec', 'specs', 'fp_rows', 'graph_rows'):
        value[name] = np.array([2, 1])
    value['plans'] = [np.array([2, 1]), np.array([0])]
    return value


def test_exact_complete_scores_plans_and_tables_match():
    comparator()(result(), result())


@pytest.mark.parametrize('field', ['bi', 'cross', 'aggregate', 'metrics', 'queries', 'plans', 'graph_rows'])
def test_any_pair_score_metric_table_or_plan_change_rejects(field):
    expected, actual = result(), result()
    if field in ('bi', 'cross', 'aggregate'):
        actual[field][0] += .001
    elif field == 'metrics':
        actual[field]['macro_mrr25'] = .51
    elif field == 'queries':
        actual[field] = actual[field].reverse()
    else:
        actual[field] = actual[field][::-1]
    with pytest.raises((AssertionError, ValueError)):
        comparator()(actual, expected)


def test_different_ragged_tail_and_plan_count_rejects():
    compare = comparator()
    expected, actual = result(), result()
    actual['plans'][-1] = np.array([1])
    with pytest.raises(AssertionError):
        compare(actual, expected)
    actual = result()
    actual['plans'].pop()
    with pytest.raises(ValueError, match='plan count'):
        compare(actual, expected)
