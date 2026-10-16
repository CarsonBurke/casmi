"""CPU analysis contracts; never execute a model or initialize CUDA."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    'fcp_export_numerics', Path(__file__).parents[1] / 'scripts/fcp/diagnose_export_numerics.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_nonfinite_support_is_not_hidden_by_finite_error():
    result = module.errors(np.array([1., -np.inf]), np.array([1., 0.]))
    assert result['max_abs'] == 0
    assert not result['support_identical']
    assert module.envelope_decision([], [result]).startswith('invalid_support')


def test_same_infinity_supported_but_nan_never_accepted():
    result = module.errors(np.array([1., -np.inf]), np.array([1., -np.inf]))
    assert result['original_tolerance_mismatches'] == 0
    assert result['bitwise_equal']
    nan = module.errors(np.array([np.nan]), np.array([np.nan]))
    assert module.envelope_decision([], [nan]).startswith('invalid_support')


def test_numeric_classification_does_not_relax_original_tolerance():
    within = module.errors(np.array([1.]), np.array([1.002]))
    cross = module.errors(np.array([1.]), np.array([1.001]))
    assert cross['original_tolerance_mismatches'] == 1
    assert module.envelope_decision([within], [cross]).startswith('within_sampled')
    assert module.envelope_decision([cross], [within]).startswith('wrapper_difference_exceeds')


def test_partial_candidates_and_cross_query_pairs_are_excluded():
    # Owner 2 has two expected acquisitions but only one exposed. Query 8 remains singleton.
    result = module.order_sensitivity([2., 1., 20., 5.], [1., 2., -20., 5.],
                                      [0, 1, 2, 3], [7, 7, 7, 8], [1, 1, 2, 1])
    assert result['complete_candidates'] == 3
    assert result['pairs'] == 1
    assert result['top1_changes'] == 1
    assert result['pair_order_changes_including_ties'] == 1


def test_acquisition_sums_and_ties():
    result = module.order_sensitivity([1., 2., 3.], [1., 2., 4.],
                                      [0, 0, 1], [1, 1], [2, 1])
    assert result['pairs'] == 1
    assert result['pair_order_changes_including_ties'] == 1


def test_wrapper_contract_rejects_arithmetic(tmp_path):
    path = tmp_path / 'worker.py'
    path.write_text("""class PeakExport:
    def forward(self, batch):
        out = self.model(batch)
        return {'spec_ll': out['spec_ll'] + 1, 'explained': out['explained'],
                'peak_dens': gate_free_density(out, batch, self.model)}
""")
    with pytest.raises(ValueError, match='passthrough'):
        module.passthrough_contract(path)


def test_actual_frozen_wrapper_contract():
    worker = Path(__file__).parents[1] / 'data/tmp/fcp_transfer_v3/executor/peak_export.py'
    if not worker.exists():
        pytest.skip('local frozen artifact absent')
    assert module.passthrough_contract(worker)['single_model_call']
