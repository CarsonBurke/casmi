"""Small chemistry/token fixtures; never execute a model."""
import importlib.util
from pathlib import Path

import pytest

from casmi.denovo.tokens import Vocab, heavy_counts

PATH = Path(__file__).resolve().parents[1] / 'scripts/experiments/audit_generation_formula_failures.py'
SPEC = importlib.util.spec_from_file_location('formula_audit', PATH)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def fixture(smiles, formula, status='formula_mismatch'):
    vocab = Vocab.build(set(['C', '=', '[NH4+]']))
    binding = {'tokens': list(vocab.tokens), 'atoms': vocab.atoms().astype(int).tolist(),
               'bos': vocab.bos, 'eos': vocab.eos, 'pad': vocab.pad}
    row = {'method': 'sample', 'ordinal': 0, 'tokens': vocab.encode(smiles).astype(int).tolist(),
           'smiles': smiles, 'terminated': True, 'status': status}
    return row, binding, heavy_counts(formula).astype(int).tolist()


def inspect(smiles, formula, status='formula_mismatch'):
    row, vocab, heavy = fixture(smiles, formula, status)
    return audit.inspect_row(row, formula, vocab, heavy, 20)


def test_heavy_correct_hydrogen_wrong_is_feasible_not_valid():
    result = inspect('C=C', 'C2H6')
    assert result['taxonomy'] == 'hydrogen_only_mismatch'
    assert result['hydrogen_delta'] == -2
    assert result['heavy_atom_delta'] == {}
    assert result['heavy_mask_feasible']


def test_heavy_violation_is_visible_and_not_reclassified_as_hydrogen():
    result = inspect('CC', 'CH4')
    assert result['taxonomy'] == 'heavy_atom_mismatch'
    assert result['heavy_atom_delta'] == {'C': 1}
    assert not result['heavy_mask_feasible']


def test_charge_suffix_ignored_like_producer_but_charge_reported():
    result = inspect('[NH4+]', 'H4N', 'valid')
    assert result['actual_rdkit_formula'] == 'H4N+'
    assert result['formal_charge'] == 1
    assert result['taxonomy'] == 'full_formula_match'


def test_repeated_eos_and_padding_do_not_change_roundtrip_or_active_length():
    row, vocab, heavy = fixture('CC', 'C2H6', 'valid')
    row['tokens'] += [vocab['eos'], vocab['pad']]
    result = audit.inspect_row(row, 'C2H6', vocab, heavy, 20)
    assert result['token_roundtrip'] and result['heavy_mask_feasible']
    assert result['active_predictions'] == 3


@pytest.mark.parametrize('status', ['valid', 'formula_mismatch'])
def test_formula_status_contradictions_fail(status):
    smiles, formula = ('C=C', 'C2H6') if status == 'valid' else ('CC', 'C2H6')
    with pytest.raises(ValueError, match='formula status contradicts'):
        inspect(smiles, formula, status)


def test_wrong_spelling_and_source_binding_fail(tmp_path):
    row, vocab, heavy = fixture('CC', 'C2H6', 'valid')
    row['smiles'] = 'C'
    with pytest.raises(ValueError, match='roundtrip'):
        audit.inspect_row(row, 'C2H6', vocab, heavy, 20)
    path = tmp_path / 'raw'
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='source binding'):
        audit.checked_bytes(path, '0' * 64)


def test_coherently_replaced_shard_cannot_rebind_frozen_request(tmp_path):
    path = tmp_path / 'raw.parquet'
    path.write_bytes(b'original')
    original = audit.sha(path.read_bytes())
    request = {'sources': {'freshly_verified': {'raw.parquet': original}}}
    path.write_bytes(b'replacement')
    replacement = audit.sha(path.read_bytes())
    with pytest.raises(ValueError, match='frozen request'):
        audit.original_binding(request, tmp_path, path, replacement)
    with pytest.raises(ValueError, match='source binding'):
        audit.checked_bytes(path, audit.original_binding(request, tmp_path, path, original))


def test_incomplete_status_cannot_have_eos():
    row, vocab, heavy = fixture('CC', 'C2H6', 'incomplete')
    with pytest.raises(ValueError, match='incomplete status'):
        audit.inspect_row(row, 'C2H6', vocab, heavy, 20)


def test_publication_is_exclusive_and_complete(tmp_path):
    path = tmp_path / 'report.json'
    audit.publish(path, {'complete': True})
    with pytest.raises(FileExistsError):
        audit.publish(path, {'complete': False})
    assert path.read_text() == '{"complete": true}\n'


def test_legal_unfinished_prefix_is_not_a_heavy_atom_violation():
    row, vocab, heavy = fixture('CC', 'C2H6', 'incomplete')
    row['tokens'] = row['tokens'][:-2]
    row['smiles'], row['terminated'] = None, False
    result = audit.inspect_row(row, 'C2H6', vocab, heavy, 20)
    assert result['prefix_heavy_mask_feasible']
    assert result['heavy_mask_feasible'] is None
    assert not result['completed_sequence_contract_valid']


def test_unfinished_remaining_heavy_and_token_limit_are_descriptive():
    row, vocab, heavy = fixture('CC', 'C2H6', 'incomplete')
    row['tokens'] = row['tokens'][:-2]  # BOS,C: one carbon still unplaced.
    row['smiles'], row['terminated'] = None, False
    result = audit.inspect_row(row, 'C2H6', vocab, heavy, len(row['tokens']))
    assert result['remaining_heavy_counts']['C'] == 1
    assert all(n >= 0 for n in result['remaining_heavy_counts'].values())
    assert result['remaining_heavy_total'] == 1
    assert not result['eos_allowed_by_heavy_mask']
    assert result['at_decoder_token_limit']
    assert result['prefix_heavy_mask_feasible']
    assert not audit.inspect_row(row, 'C2H6', vocab, heavy, 20)['at_decoder_token_limit']


def test_heavy_complete_unfinished_prefix_allows_eos_without_claiming_closure():
    row, vocab, heavy = fixture('CC', 'C2H6', 'incomplete')
    row['tokens'] = row['tokens'][:-1]  # BOS,C,C, no EOS.
    row['smiles'], row['terminated'] = None, False
    result = audit.inspect_row(row, 'C2H6', vocab, heavy, 20)
    assert result['remaining_heavy_total'] == 0
    assert result['eos_allowed_by_heavy_mask']
    assert not result['completed_sequence_contract_valid']


def test_v2_projection_is_token_only_and_bound_to_request(tmp_path, monkeypatch):
    import json
    row, vocab, heavy = fixture('CC', 'C2H6', 'incomplete')
    request_path, saved_path = tmp_path / 'request.json', tmp_path / 'v1.json'
    request_path.write_text(json.dumps({'queries': [{'qid': 18, 'pool': 'np', 'formula': 'C2H6', 'heavy': heavy}],
                                        'vocabulary': vocab, 'max_len': 3}))
    tokens = row['tokens'][:-1]
    saved = {'schema': 'saved-generation-formula-taxonomy-v1', 'producer_source': 'old source',
             'sources': {str(request_path): audit.sha(request_path.read_bytes()), 'old.py': audit.sha(b'old source')},
             'rows': [{'qid': 18, 'pool': 'np', 'expected_formula': 'C2H6', 'status': 'incomplete',
                       'arm': 'U', 'method': 'sample', 'ordinal': 0, 'source_raw': 'raw.parquet',
                       'raw_tokens': tokens, 'raw_tokens_sha256': audit.contract.digest(tokens), 'terminated': False}]}
    saved_path.write_text(json.dumps(saved))
    monkeypatch.setattr(audit.contract, 'validate_request', lambda request: None)
    monkeypatch.setattr(audit.Chem, 'MolFromSmiles', lambda *_: pytest.fail('projection must not parse chemistry'))
    result = audit.project_progress(saved_path, request_path)
    assert result['totals'] == {'incomplete_rows': 1, 'at_decoder_token_limit': 1,
                                'remaining_heavy_positive': 0, 'eos_allowed_by_heavy_mask': 1}
    assert result['fresh_chemistry_calls'] == 0
    request_path.write_text(request_path.read_text() + ' ')
    with pytest.raises(ValueError, match='request differs'):
        audit.project_progress(saved_path, request_path)
