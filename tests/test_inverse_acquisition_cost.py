"""Pure data-contract checks; model execution stays queued on CUDA."""
import copy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('cost_contract', Path(__file__).resolve().parents[1] / 'scripts/inverse_architecture/acquisition_cost.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def evidence():
    protocol = {'scope': 'end_to_end', 'train_shape': [512, 4, 294], 'evaluation_shape': [500, 7, 294],
                'train_batches': 20, 'evaluation_queries': 32, 'windows': 2,
                'arm_orders': [['set', 'independent', 'scalar'], ['scalar', 'independent', 'set']],
                'gate': {'train': 1.5, 'evaluation': 1.5}, 'warmup_method': 'full_window'}
    profiles = {}
    for phase in ('train', 'evaluation'):
        units = protocol['train_batches'] if phase == 'train' else protocol['evaluation_queries']
        profiles[phase] = {'complete': True, 'scope': 'end_to_end', 'profile_phase': phase,
                           'binding': {'source': 'frozen'}, 'prepared_sha256': 'inputs',
                           'window_orders': protocol['arm_orders'], 'startup_seconds': 1.,
                           'warmup_method': 'full_window',
                           'fresh_input_warmup': {arm: {'units': units, 'seconds': .1} for arm in module.ARMS},
                           'arms': {}, 'set_vs_independent_wall_ratio': 1.2}
        for arm, seconds in [('set', 1.2), ('independent', 1.), ('scalar', .5)]:
            profiles[phase]['arms'][arm] = {'shape': protocol[phase + '_shape'],
                'wall_seconds_per_unit': seconds / units,
                'windows': [{'window': i, 'units': units, 'seconds': seconds, 'order_index': order.index(arm)}
                            for i, order in enumerate(protocol['arm_orders'])]}
    return protocol, profiles


def test_complete_windows_gate_and_missing_window_rejected():
    protocol, profiles = evidence()
    merged = module.merge_profiles(profiles, protocol, {'source': 'frozen'}, 'inputs')
    assert merged['set_vs_independent_wall_ratio'] == {'train': 1.2, 'evaluation': 1.2}
    profiles['evaluation']['arms']['scalar']['windows'].pop()
    with pytest.raises(ValueError, match='window count'):
        module.merge_profiles(profiles, protocol, {'source': 'frozen'}, 'inputs')


@pytest.mark.parametrize('fault', ['source', 'nonfinite', 'unit_count', 'ordering', 'reported_ratio', 'over_gate', 'warmup_missing', 'warmup_units', 'prepared'])
def test_cost_evidence_rejects_malformed_or_failed_gate(fault):
    protocol, profiles = evidence()
    profiles = copy.deepcopy(profiles)
    train = profiles['train']
    if fault == 'source':
        train['binding'] = {'source': 'different'}
    elif fault == 'nonfinite':
        train['arms']['set']['windows'][0]['seconds'] = float('nan')
    elif fault == 'unit_count':
        train['arms']['independent']['windows'][0]['units'] = 19
    elif fault == 'ordering':
        train['arms']['set']['windows'][0]['order_index'] = 2
    elif fault == 'reported_ratio':
        train['set_vs_independent_wall_ratio'] = 1.
    elif fault == 'warmup_missing':
        train['fresh_input_warmup'].pop('set')
    elif fault == 'warmup_units':
        train['fresh_input_warmup']['set']['units'] = 1
    elif fault == 'prepared':
        train['prepared_sha256'] = 'different'
    else:
        for window in train['arms']['set']['windows']:
            window['seconds'] = 2.
        train['arms']['set']['wall_seconds_per_unit'] = .1
        train['set_vs_independent_wall_ratio'] = 2.
    with pytest.raises(ValueError):
        module.merge_profiles(profiles, protocol, {'source': 'frozen'}, 'inputs')
