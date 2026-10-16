"""Data, fold and feature guards; no training or neural model execution."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

SPEC = importlib.util.spec_from_file_location('increment', Path(__file__).parents[1] / 'scripts/fcp/quick_rank_increment.py')
increment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(increment)


def predictions():
    return pl.DataFrame({'qid': [1, 1, 2], 'ik14': ['a', 'b', 'c'], 'is_true': [True, False, False],
                         'v2_supported': [True, False, False], 'v2_readout': [1., None, None],
                         'control_supported': [False, True, False], 'control_readout': [None, 2., None]})


def test_complete_candidates_allow_different_support_without_intersection():
    frame = predictions()
    increment.ensure_prediction_contract(frame, frame.select(increment.LABEL_KEYS))
    assert len(frame) == 3 and frame['v2_readout'][0] == 1.
    assert frame['control_readout'][0] is None
    assert increment.support_summary(frame)['v2']['supported'] == 1
    assert increment.support_summary(frame)['control']['supported'] == 1


def test_changed_mask_labels_header_or_nonfinite_supported_readout_fails():
    frame = predictions()
    expected = frame.select(increment.LABEL_KEYS)
    for bad in (frame.with_columns(pl.lit(True).alias('control_supported')),
                frame.with_columns(~pl.col('is_true')),
                frame.drop('control_readout'),
                frame.with_columns(pl.lit(float('inf')).alias('v2_readout'))):
        with pytest.raises(ValueError):
            increment.ensure_prediction_contract(bad, expected)
    changed = frame.with_columns(~pl.col('v2_supported'))
    assert increment.support_summary(frame) != increment.support_summary(changed)


def test_only_training_fold4_and_evaluation_fold1_can_enter_ranker():
    mapping = pl.DataFrame({'qid': [1, 2, 3, 4], 'fold': [0, 4, 1, 2]})
    candidates = pl.DataFrame({'qid': [3, 2, 2]})
    assert increment.restrict_training(candidates, mapping).tolist() == [4, 1]
    with pytest.raises(ValueError, match='forbidden folds'):
        increment.restrict_training(pl.DataFrame({'qid': [1, 2, 3]}), mapping)
    with pytest.raises(ValueError, match='both and only'):
        increment.restrict_training(pl.DataFrame({'qid': [2]}), mapping)


class FeatureFixture:
    def __init__(self, corrupt_shared=False):
        self.corrupt_shared = corrupt_shared

    def features(self, frame):
        extra = 'control.fwd_readout' in frame.columns
        names = ['shared'] + (['control.fwd_readout'] if extra else [])
        value = pl.col('signal') + (1 if extra and self.corrupt_shared else 0)
        expressions = [pl.col('qid'), value.alias('shared')]
        if extra:
            expressions.append(pl.col('control.fwd_readout'))
        return frame.select(expressions), names

    def feature_blocks(self, frame, names):
        yield np.arange(len(frame)), frame, self.features(frame)[0].select(names).to_numpy()


def test_feature_diff_and_exact_shared_values_are_checked_before_fit():
    baseline = pl.DataFrame({'qid': [1, 2], 'signal': [1., np.nan]})
    treatment = baseline.with_columns(pl.Series('control.fwd_readout', [None, 1.]))
    result = increment.verify_features(FeatureFixture(), baseline, treatment, ['control.fwd_readout'])
    assert result['added'] == ['control.fwd_readout'] and result['shared_values_exactly_equal']
    with pytest.raises(ValueError, match='existing feature'):
        increment.verify_features(FeatureFixture(True), baseline, treatment, ['control.fwd_readout'])
    with pytest.raises(ValueError, match='header diff'):
        increment.verify_features(FeatureFixture(), baseline, treatment, ['wrong'])
    with pytest.raises(ValueError, match='stage1'):
        increment.verify_features(FeatureFixture(), baseline.with_columns(pl.lit(1.).alias('rank_score')),
                                  treatment, ['control.fwd_readout'])


def test_bound_json_digest_names_exact_parsed_bytes(tmp_path):
    path = tmp_path / 'protocol.json'
    path.write_text('{"frozen": true}\n')
    value, digest = increment.bound_json(path)
    path.write_text('{"frozen": false}\n')
    assert value == {'frozen': True}
    assert digest != increment.hashlib.sha256(path.read_bytes()).hexdigest()


FROZEN = Path(__file__).parents[1] / 'data/tmp/fcp_transfer_v4/executor/transfer_rank.py'
RANK_SOURCE = Path(__file__).parents[1] / 'data/tmp/fcp_transfer_v4/w1_source'


@pytest.mark.skipif(not (RANK_SOURCE / 'src/casmi/rank.py').exists(), reason='local frozen rank source required')
def test_actual_frozen_feature_schema_adds_only_predeclared_seven_transforms():
    code = '''import importlib.util,json,sys
import polars as pl
from casmi import rank
s=importlib.util.spec_from_file_location('increment',sys.argv[1])
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
columns={c:[0.,0.] for c in rank.prior_score().meta.root_names()}
columns.update({c:[False,False] for c in rank.FLAGS})
columns.update(qid=[1,1],formula=['CH4','CH4'],query_mass=[16.,16.],mono=[16.,16.],
               pc_literature=[0.,0.],fwd_ll=[1.,None],fwd_explained=[.5,None],fwd_readout=[1.,None])
baseline=pl.DataFrame(columns)
treatment=baseline.with_columns(pl.Series('control.fwd_readout',[None,2.]))
expected=['control.fwd_readout','control.fwd_readout_gap','control.fwd_readout_pct',
          'control.fwd_readout_fgap','control.fwd_readout_fmax_gap','control.fwd_readout_fmean','ens_fwd_readout_pct']
result=m.verify_features(rank,baseline,treatment,expected)
print(json.dumps({'added':result['added'],'common_equal':result['shared_values_exactly_equal']}))
'''
    result = subprocess.run([sys.executable, '-B', '-c', code, str(Path(increment.__file__).resolve())],
                            env={'PYTHONPATH': str(RANK_SOURCE / 'src'), 'POLARS_MAX_THREADS': '2'},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    evidence = json.loads(result.stdout)
    assert len(evidence['added']) == 7 and evidence['common_equal']


@pytest.mark.skipif(not FROZEN.exists(), reason='local frozen scientific packet required')
def test_ranker_keeps_inherited_evidence_for_unsupported_head_truth_and_absent_query_zero():
    quick = increment.helper(Path(__file__).parents[1] / 'scripts/fcp/quick_transfer.py')
    metric = quick.load(FROZEN, 'increment_metric_test')
    # Forward support is absent for the truth; the inherited ranker ranks it first.
    ranked = pl.DataFrame({'qid': [1, 1, 2, 2], 'ik14': ['a', 'b', 'c', 'd'],
                           'is_true': [True, False, False, False],
                           'control.fwd_readout': [None, 1., 2., 1.],
                           'rank_score': [2., 1., 2., 1.], 'rank_score_non_np': [1., 2., 2., 1.]})
    result = increment.query_readout(metric, ranked, pl.DataFrame({'qid': [1, 2, 3]}))
    assert result['rr'].to_list() == [.78 + .22 / 2, 0., 0.]
    assert result['top1'].to_list() == [.78, 0., 0.]
