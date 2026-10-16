import importlib.util
import json
from pathlib import Path

import polars as pl
import pytest

SPEC = importlib.util.spec_from_file_location('quick', Path(__file__).parents[1] / 'scripts/fcp/quick_transfer.py')
quick = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(quick)
FROZEN = Path(__file__).parents[1] / 'data/tmp/fcp_transfer_v4/executor/transfer_rank.py'


@pytest.mark.skipif(not FROZEN.exists(), reason='local frozen FCP experiment packet required')
def test_exact_ties_missing_and_unsupported():
    frozen = quick.load(FROZEN, 'quick_metric_test')
    candidates = pl.DataFrame({'qid': [1, 1, 2, 2, 3, 3], 'ik14': ['a', 'b'] * 3,
                               'is_true': [True, False, True, False, False, False],
                               'raw': [1., 1., -float('inf'), -float('inf'), 2., 3.],
                               'head': [2., 1., -float('inf'), -float('inf'), 2., 3.]})
    result = quick.metrics(candidates, pl.DataFrame({'qid': [1, 2, 3, 4]}), frozen)
    assert result['rr_raw'].to_list() == [.75, 0., 0., 0.]
    assert result['rr_head'].to_list() == [1., 0., 0., 0.]
    assert result['top1_raw'].to_list() == [.5, 0., 0., 0.]
    assert result['missing_truth_raw'].to_list() == [False, False, True, True]


def test_full_denominator_paired_rescue_loss():
    q = pl.DataFrame({'qid': [1, 2, 3], 'pool': ['np', 'np', 'pub'], 'cls': ['C1'] * 3, 'w': [.25, .25, .5]})
    values = {'v2_raw': pl.DataFrame({'qid': [1, 2, 3], 'rr': [1., 0., 0.]}),
              'query_head': pl.DataFrame({'qid': [1, 2, 3], 'rr': [0., 1., 0.]})}
    result = quick.summarize(q, values)
    paired = result['all_fold0']['paired']['query_head_minus_v2_raw']
    assert result['all_fold0']['queries'] == 3
    assert result['all_fold0']['rr25']['v2_raw'] == .25
    assert paired['delta'] == 0.
    assert paired['rescued_rr25'] == paired['lost_rr25'] == 1
    assert result['pub']['rr25']['v2_raw'] == 0.


def test_atomic_publication_preserves_existing(tmp_path):
    path = tmp_path / 'result.json'
    quick.publish(path, {'ok': 1})
    with pytest.raises(FileExistsError):
        quick.publish(path, {'ok': 2})
    assert json.loads(path.read_text()) == {'ok': 1}
    assert list(tmp_path.iterdir()) == [path]


def test_no_partial_publication_on_interrupt(tmp_path, monkeypatch):
    path = tmp_path / 'result.json'
    def fail(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(quick.os, 'link', fail)
    with pytest.raises(KeyboardInterrupt):
        quick.publish(path, {'ok': 1})
    assert not path.exists()
    assert not list(tmp_path.iterdir())
