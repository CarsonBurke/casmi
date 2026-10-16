"""Fusion selection/support contracts; no neural model executes."""
import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest

SPEC = importlib.util.spec_from_file_location('fusion', Path(__file__).parents[1] / 'scripts/fcp/quick_fusion.py')
fusion = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fusion)


def candidates(scores, supported=None):
    return pl.DataFrame({'qid': [1] * len(scores), 'ik14': [str(i) for i in range(len(scores))],
                         'is_true': [i == 0 for i in range(len(scores))],
                         'supported': supported if supported is not None else [True] * len(scores),
                         'head': scores})


def test_rank_percentiles_preserve_ties_and_ignore_raw_scale():
    left = candidates([100., 100., -100., -np.inf], [True, True, True, False])
    right = candidates([-.1, -.2, -.2, -np.inf], [True, True, True, False])
    ranked = fusion.rank_candidates(left, right)
    assert ranked['v2_percentile'].to_list() == [.75, .75, 0., None]
    assert ranked['control_percentile'].to_list() == [1., .25, .25, None]
    assert fusion.blend_candidates(ranked, .5)['head'].to_list() == [.875, .5, .125, -np.inf]
    shifted = fusion.rank_candidates(left.with_columns((pl.col('head') * 3 + 7).alias('head')), right)
    assert fusion.blend_candidates(ranked, .5).equals(fusion.blend_candidates(shifted, .5))


def test_different_support_is_a_failure_without_dropping_baseline_candidate():
    left = candidates([1., 0.])
    right = candidates([1., -np.inf], [True, False])
    with pytest.raises(ValueError, match='v2_only=1, control_only=0'):
        fusion.rank_candidates(left, right)
    assert len(left) == 2 and left['supported'].all()


def test_complete_unsupported_and_single_supported_query():
    unsupported = candidates([-np.inf, -np.inf], [False, False])
    ranked = fusion.rank_candidates(unsupported, unsupported)
    assert fusion.blend_candidates(ranked, 0.)['head'].to_list() == [-np.inf, -np.inf]
    single = candidates([1., -np.inf], [True, False])
    ranked = fusion.rank_candidates(single, single)
    assert fusion.blend_candidates(ranked, 1.)['head'].to_list() == [0., -np.inf]


def test_candidate_or_truth_changes_and_nonfinite_supported_scores_fail():
    left = candidates([1., 2.])
    for changed in (left.head(1), left.with_columns(~pl.col('is_true')),
                    left.with_columns(pl.lit('same').alias('ik14'))):
        with pytest.raises(ValueError, match='identical unique'):
            fusion.rank_candidates(left, changed)
    with pytest.raises(ValueError, match='nonfinite'):
        fusion.rank_candidates(left, candidates([np.nan, 2.]))


def test_alpha_selection_uses_calibration_weights_and_ignores_evaluation_labels():
    calibration = pl.DataFrame({'qid': [1, 2, 3], 'pool': ['np', 'pub', 'e180'], 'w': [.25, .75, 0.]})
    grid = {a: pl.DataFrame({'qid': [1, 2, 3, 99], 'rr': [1 - a, a, 1., 1 - a]}) for a in fusion.ALPHAS}
    selected, scores = fusion.choose_alpha(calibration, grid)
    assert selected == 1. and scores[0.] == .25 and scores[1.] == .75
    grid = {a: frame.with_columns(pl.when(pl.col('qid') == 99).then(a).otherwise(pl.col('rr')).alias('rr'))
            for a, frame in grid.items()}
    assert fusion.choose_alpha(calibration, grid)[0] == 1.
    tied = {a: pl.DataFrame({'qid': [1, 2], 'rr': [.5, .5]}) for a in fusion.ALPHAS}
    assert fusion.choose_alpha(calibration, tied)[0] == 0.


def test_missing_calibration_query_fails_instead_of_renormalizing():
    population = pl.DataFrame({'qid': [1, 2], 'pool': ['np', 'pub'], 'w': [.5, .5]})
    with pytest.raises(ValueError, match='complete finite'):
        fusion.weighted_rr(population, pl.DataFrame({'qid': [1], 'rr': [1.]}))


FROZEN = Path(__file__).parents[1] / 'data/tmp/fcp_transfer_v4/executor/transfer_rank.py'


@pytest.mark.skipif(not FROZEN.exists(), reason='local frozen metric packet required')
def test_frozen_exact_rr_ties_and_zero_absent_or_unsupported_truth():
    quick = fusion.load_helper(Path(__file__).parents[1] / 'scripts/fcp/quick_transfer.py')
    metric = quick.load(FROZEN, 'fusion_metric_test')
    one = candidates([1., 1.])
    two = candidates([-np.inf, -np.inf], [False, False]).with_columns(pl.lit(2, dtype=pl.Int64).alias('qid'))
    three = candidates([2., 1.]).with_columns(pl.lit(3, dtype=pl.Int64).alias('qid'), pl.lit(False).alias('is_true'))
    arm = pl.concat([one, two, three])
    population = pl.DataFrame({'qid': [1, 2, 3, 4]})
    ranked = fusion.rank_candidates(arm, arm)
    direct = quick.metrics(arm.with_columns(pl.col('head').alias('raw')), population, metric)
    for alpha in fusion.ALPHAS:
        values = quick.metrics(fusion.blend_candidates(ranked, alpha), population, metric)
        assert values['rr_head'].to_list() == [.75, 0., 0., 0.]
        assert values['top1_head'].to_list() == [.5, 0., 0., 0.]
        assert values.select('qid', 'rr_head', 'top1_head').equals(direct.select('qid', 'rr_head', 'top1_head'))
