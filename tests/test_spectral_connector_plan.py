"""Small pure-CPU selection, peak arithmetic, ownership and contract controls."""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[1] / 'scripts/v13/prepare_spectral_connector.py'
spec = importlib.util.spec_from_file_location('connector_planner', SCRIPT)
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)
COUNTS = dict.fromkeys(panel.COUNTS, 2)


def graph(identity):
    key = identity['metric_key']
    spellings = [key + str(i) for i in range(4)]
    return {'metric_key': key, 'formula': identity['formula'], 'canonical': spellings[0],
        'spellings': spellings, 'sequences': [{'spelling': s, 'sequence': {
            'tokens': [1, i + 3, 2], 'tokens_sha256': panel.digest([1, i + 3, 2]), 'active_predictions': 2, 'contract_sha256': 'f' * 64}}
            for i, s in enumerate(spellings)], 'heavy': [1] * 15, 'hydrogen': 2, 'mass': 100.}


@pytest.fixture
def inputs():
    identities, acquisitions = [], []
    for role in COUNTS:
        for n in range(2):
            j = 0
            while True:
                key = f'{role}-{n}-{j}'
                if panel.role_for(key, role == 'evaluation') == role:
                    break
                j += 1
            identities.append({'metric_key': key, 'mol_id': len(identities),
                'original_prepared_owner': 1000 + len(identities), 'original_development': role == 'evaluation',
                'formula': 'C6H12', 'smiles': 'C1CCCCC1'})
            acquisitions.append({'spectrum_id': len(acquisitions), 'metric_key': key, 'mol_id': len(identities) - 1,
                'lib': 'massbank', 'adduct': '[M+H]+', 'mode': '+', 'domain': 'np', 'high_res': True,
                'ce_class': [20., None, None, None, None, None], 'actual_peak_count': 128})
    return identities, acquisitions, set(), set(), set()


def build(inputs):
    return panel.build_plan(*inputs, graph, {'source': {'path': 'exact', 'sha256': 'a' * 64}}, COUNTS)


def reseal(plan):
    plan['plan_sha256'] = panel.digest({k: v for k, v in plan.items() if k != 'plan_sha256'})


def test_all_roles_disjoint_original_development_reserved_and_donors_mutual(inputs):
    plan = build(inputs)
    assert {role: len(qids) for role, qids in plan['roles'].items()} == COUNTS
    for row in plan['queries']:
        assert row['original_development'] == (row['role'] == 'evaluation')
        if row['role'] == 'train':
            assert sorted(row['training_spelling_indices']) == [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3
        else:
            donor = plan['queries'][row['donor_qid']]
            assert donor['donor_qid'] == row['qid'] and donor['metric_key'] != row['metric_key']
            assert donor['role'] == row['role']
    assert len(plan['evaluation_cases']) == plan['coverage']['held_strings']
    assert plan['coverage']['held_full_scores'] == 5 * len(plan['evaluation_cases'])


def test_selection_is_independent_of_input_order(inputs):
    plan = build(inputs)
    changed = copy.deepcopy(inputs)
    changed[0].reverse()
    changed[1].reverse()
    assert build(changed) == plan


@pytest.mark.parametrize('kind', ['exposure', 'inspected', 'validation', 'metadata', 'formula', 'CE', 'peaks'])
def test_exact_population_gates_fail_without_downsize(inputs, kind):
    identities, acquisitions, forbidden, validation, inspected = copy.deepcopy(inputs)
    target = next(i for i in identities if panel.role_for(i['metric_key'], i['original_development']) == 'evaluation')
    acq = next(a for a in acquisitions if a['metric_key'] == target['metric_key'])
    if kind == 'exposure':
        forbidden.add(target['metric_key'])
    elif kind == 'inspected':
        inspected.add(target['metric_key'])
    elif kind == 'validation':
        validation.add(target['metric_key'])
    elif kind == 'metadata':
        acq['lib'] = 'gnps'
    elif kind == 'formula':
        target['formula'] = 'C7H14'
    elif kind == 'CE':
        acq['ce_class'][0] += 1
    else:
        acq['actual_peak_count'] -= 1
    with pytest.raises(ValueError, match='CPU population blocker'):
        panel.build_plan(identities, acquisitions, forbidden, validation, inspected, graph, {}, COUNTS)


def test_original_prepared_owner_is_not_compacted_index(inputs):
    plan = build(inputs)
    assert min(row['original_prepared_owner'] for row in plan['queries']) >= 1000
    bad = copy.deepcopy(inputs)
    bad[1][0]['mol_id'] = 999
    with pytest.raises(ValueError, match='mol_id mismatch'):
        build(bad)


def test_duplicate_acquisitions_and_identities_rejected(inputs):
    for index in (0, 1):
        bad = copy.deepcopy(inputs)
        bad[index].append(copy.deepcopy(bad[index][0]))
        with pytest.raises(ValueError):
            build(bad)


@pytest.mark.parametrize('kind', ['donor', 'role', 'graph', 'duplicate_identity', 'weight', 'token_alias', 'grid', 'schedule', 'coverage'])
def test_coherent_resealed_plan_substitutions_rejected(inputs, kind):
    plan = build(inputs)
    row = next(q for q in plan['queries'] if q['role'] == 'evaluation')
    if kind == 'donor':
        row['donor_qid'] = row['qid']
    elif kind == 'role':
        row['original_development'] = False
    elif kind == 'graph':
        row['identities'][1]['graph']['formula'] = 'CH4'
    elif kind == 'duplicate_identity':
        row['identities'].append(copy.deepcopy(row['identities'][0]))
    elif kind == 'weight':
        row['identities'][0]['weight'] = 2
    elif kind == 'token_alias':
        row['identities'][1]['graph']['sequences'][1] = copy.deepcopy(row['identities'][1]['graph']['sequences'][0])
    elif kind == 'grid':
        plan['evaluation_cases'].pop()
    elif kind == 'schedule':
        plan['queries'][0]['training_spelling_indices'][0] = 99
    else:
        plan['coverage']['held_full_scores'] += 1
    reseal(plan)
    with pytest.raises(ValueError):
        panel.validate_plan(plan, *inputs[2:], COUNTS)


@pytest.mark.parametrize('source', ['maintained', 'frozen'])
def test_actual_peak_rule_matches_source_function_without_neural_import(source):
    # Extract only the pure function AST, avoiding inverse.data's torch import.
    import ast
    root = SCRIPT.parents[2]
    path = root / ('src/casmi/inverse/data.py' if source == 'maintained'
                   else panel.RUNTIME + '/src/casmi/inverse/data.py')
    if source == 'frozen' and not path.exists():
        pytest.skip('optional local frozen runtime unavailable')
    parsed = ast.parse(path.read_text())
    function = next(node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == 'spectrum_peaks')
    namespace = {'np': np, 'SpectrumStore': object}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    class Store:
        def peaks(self, _):
            return masses, intensities
    masses = np.arange(200, dtype=np.float64)
    intensities = np.arange(200, dtype=np.float32) + 1
    expected = namespace['spectrum_peaks'](Store(), 0, 128)
    actual = panel.retained_peaks(masses, intensities)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    assert len(actual[0]) == 128
    assert actual[0][0] == 72


def test_CE_retains_order_missingness_and_exact_finite_values():
    a = panel.collision_energy_class([20, np.nan, 30, np.nan, np.nan, np.nan])
    assert a == [20., None, 30., None, None, None]
    assert a != panel.collision_energy_class([30, np.nan, 20, np.nan, np.nan, np.nan])
    for bad in ([np.nan] * 6, [np.inf] * 6, [20.]):
        with pytest.raises(ValueError):
            panel.collision_energy_class(bad)


def expanded_inputs(inputs):
    identities, acquisitions, *sets = copy.deepcopy(inputs)
    for role in COUNTS:
        for n in (2, 3):
            j = 0
            while True:
                key = f'{role}-{n}-{j}'
                if panel.role_for(key, role == 'evaluation') == role:
                    break
                j += 1
            identity = {'metric_key': key, 'mol_id': len(identities), 'original_prepared_owner': 1000 + len(identities),
                'original_development': role == 'evaluation', 'formula': 'C6H12', 'smiles': 'C1CCCCC1'}
            acq = copy.deepcopy(acquisitions[0])
            acq.update(spectrum_id=len(acquisitions), metric_key=key, mol_id=identity['mol_id'])
            identities.append(identity)
            acquisitions.append(acq)
    return identities, acquisitions, *sets


def test_lazy_graph_eligibility_precedes_targets_pairs_and_rival_selection(inputs):
    values = expanded_inputs(inputs)
    identities = values[0]
    invalid = set()
    for role in COUNTS:
        invalid.add(min(i['metric_key'] for i in identities if panel.role_for(i['metric_key'], i['original_development']) == role))
    calls = {}
    def encoder(identity):
        key = identity['metric_key']
        calls[key] = calls.get(key, 0) + 1
        if key in invalid:
            raise ValueError('four legal spellings unavailable')
        return graph(identity)
    plan = panel.build_plan(*values, encoder, {}, COUNTS)
    for row in plan['queries']:
        assert row['metric_key'] not in invalid
        assert all(i['metric_key'] not in invalid for i in row['identities'])
        if row['role'] != 'train':
            peers = sorted(i['metric_key'] for i in identities if i['metric_key'] not in invalid and
                i['metric_key'] not in (row['metric_key'], row['donor_metric_key']))[:7]
            assert [i['metric_key'] for i in row['identities']][2:] == peers
    assert max(calls.values()) == 1
    assert plan['graph_qualification']['rejected_unique_keys'] == len(invalid & set(calls))
    assert all(n == 1 for n in plan['graph_qualification']['mutual_pairs_by_held_role'].values())


def test_validation900_keys_excluded_from_all_roles_and_rivals(inputs):
    values = list(expanded_inputs(inputs))
    excluded = next(i['metric_key'] for i in values[0] if panel.role_for(i['metric_key'], i['original_development']) == 'train')
    values[3] = {excluded}
    plan = panel.build_plan(*values, graph, {}, COUNTS)
    assert all(excluded not in [i['metric_key'] for i in r['identities']] for r in plan['queries'])


def test_no_full_pool_graph_qualification(inputs):
    values = expanded_inputs(inputs)
    for n in range(1000):
        values[0].append({'metric_key': f'unused-{n}', 'mol_id': 9000 + n, 'original_prepared_owner': 99000 + n,
            'original_development': False, 'formula': 'C99H200', 'smiles': 'unused'})
    calls = []
    def encoder(identity):
        calls.append(identity['metric_key'])
        return graph(identity)
    panel.build_plan(*values, encoder, {}, COUNTS)
    assert len(calls) < 100
    assert not any(k.startswith('unused-') for k in calls)


def test_first_selected_training_graph_rejected_before_target_selection(inputs):
    values = expanded_inputs(inputs)
    baseline = panel.build_plan(*values, graph, {}, COUNTS)
    first = baseline['queries'][0]['metric_key']
    def encoder(identity):
        if identity['metric_key'] == first:
            raise ValueError('unsupported graphK4')
        return graph(identity)
    plan = panel.build_plan(*values, encoder, {}, COUNTS)
    assert first not in [r['metric_key'] for r in plan['queries']]
    assert len(plan['roles']['train']) == 2
    assert plan['graph_qualification']['rejection_reason_counts']['unsupported graphK4'] == 1


def test_exact_exposure_accounting_sums_real_alias_widths(inputs):
    plan = build(inputs)
    a = plan['execution_accounting']
    assert a['training_sequences_per_arm'] == 24
    assert a['training_sequences_both_arms'] == 48
    assert a['training_updates_per_arm'] == 12
    assert a['training_active_predictions_per_arm'] == 48
    assert a['training_padded_predictions_per_arm'] == 48
    assert a['selection_sequences_per_arm'] == 96
    assert a['selection_active_predictions_per_arm'] == 192
    assert a['inverse_export_unique_acquisitions'] == 8
    assert a['inverse_export_batches64'] == 1
    rows = copy.deepcopy(plan['queries'])
    train = [r for r in rows if r['role'] == 'train']
    for sequence in train[0]['graph']['sequences']:
        sequence['sequence']['active_predictions'] = 10
    measured = panel.execution_accounting(rows)
    assert measured['training_active_predictions_per_arm'] == (10 + 2) * 12
    assert measured['training_padded_predictions_per_arm'] == 2 * 10 * 12
    plan['execution_accounting']['training_sequences_per_arm'] += 1
    reseal(plan)
    with pytest.raises(ValueError, match='execution accounting'):
        panel.validate_plan(plan, *inputs[2:], COUNTS)


@pytest.fixture(params=['maintained', 'frozen'])
def sequence_helper(request):
    root = SCRIPT.parents[2]
    if request.param == 'maintained':
        path = root / 'src/casmi/denovo/likelihood_diagnostic.py'
    else:
        path = root / 'data/tmp/alignment_likelihood_spelling_controls_20261016_v1/source/likelihood_diagnostic.py'
        if not path.exists():
            pytest.skip('optional preserved frozen tensor-free helper unavailable')
        assert panel.sha(path) == '1011ceeb430a75ca67241d3916f6edaa1aa6b1ae6db1790737fccc8d594c15f5'
    spec = importlib.util.spec_from_file_location('_test_connector_sequence_helper', path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def test_compact_sequence_roundtrip_exact_first_EOS_heavy_contract(sequence_helper):
    import json
    helper = sequence_helper
    vocabulary = {'tokens': ['pad', 'bos', 'eos', 'C'], 'pad': 0, 'bos': 1, 'eos': 2,
                  'atoms': [[0], [0], [0], [1]]}
    full = helper.sequence_contract([1, 3, 2], vocabulary, [1], max_len=162)
    compact = panel.compact_sequence(full, helper)
    g = {'heavy': [1], 'sequences': [{'sequence': compact}]}
    assert panel.expand_sequence(g, 0, vocabulary, helper) == full
    assert len(json.dumps(compact)) < len(json.dumps(full)) / 3
    assert set(compact) == {'tokens', 'tokens_sha256', 'active_predictions', 'contract_sha256'}
    for field, replacement in [('tokens_sha256', 'a' * 64), ('active_predictions', 1), ('contract_sha256', 'b' * 64)]:
        bad = copy.deepcopy(g)
        bad['sequences'][0]['sequence'][field] = replacement
        with pytest.raises(ValueError, match='compact sequence differs'):
            panel.expand_sequence(bad, 0, vocabulary, helper)
    bad = copy.deepcopy(g)
    bad['heavy'] = [2]
    with pytest.raises(ValueError, match='EOS'):
        panel.expand_sequence(bad, 0, vocabulary, helper)
    bad = copy.deepcopy(g)
    bad['sequences'][0]['sequence']['score_mask'] = full['score_mask']
    with pytest.raises(ValueError, match='compact sequence fields'):
        panel.expand_sequence(bad, 0, vocabulary, helper)
