import importlib.util
from pathlib import Path

import polars as pl
import pytest

SPEC = importlib.util.spec_from_file_location('quick_intensity', Path(__file__).parents[1] / 'scripts/experiments/quick_intensity.py')
quick = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(quick)


def fixture():
    keys = pl.DataFrame({'qid': [1, 1, 2], 'ik14': ['a', 'b', 'c']})
    truth = keys.with_columns(pl.Series('is_true', [True, False, True]))
    features = keys.with_columns(pl.Series('p05', [1., 1., None]), pl.Series('p0', [2., 1., None]))
    return keys, truth, features


def test_join_preserves_null_scores_and_truth_binding():
    keys, truth, features = fixture()
    result = quick.join_features(truth, features.reverse(), keys, ['p05', 'p0']).sort('qid', 'ik14')
    assert result['is_true'].to_list() == [True, False, True]
    assert result['raw'].to_list() == [1., 1., None]
    assert result['head'].to_list() == [2., 1., None]


@pytest.mark.parametrize('change', ['duplicate', 'missing', 'foreign'])
def test_reject_incomplete_or_ambiguous_universe(change):
    keys, truth, features = fixture()
    if change == 'duplicate':
        features = pl.concat([features, features.head(1)])
    elif change == 'missing':
        features = features.head(2)
    else:
        features = features.with_columns(pl.when(pl.col('ik14') == 'c').then(pl.lit('z')).otherwise(pl.col('ik14')).alias('ik14'))
    with pytest.raises(ValueError):
        quick.join_features(truth, features, keys, ['p05', 'p0'])


def test_helper_hash_precedes_module_execution(tmp_path):
    path = tmp_path / 'bad.py'
    path.write_text("raise RuntimeError('must not execute')")
    with pytest.raises(ValueError, match='reviewed source changed'):
        quick.load(path, 'bad', '0' * 64)
