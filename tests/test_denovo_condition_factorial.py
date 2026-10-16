"""CPU chemistry/provenance checks; no model is executed on CPU."""
import math

import polars as pl
import pytest

from casmi.chem import metric_key
from casmi.denovo.condition_factorial import (
    RAW_SCHEMA,
    account,
    commit_outputs,
    proposal_readout,
    selected,
    verify_outputs,
)
from casmi.denovo.sample import DecodeResult, validate_candidates
from casmi.denovo.tokens import SPECIALS, Vocab


def vocab():
    return Vocab((*SPECIALS, 'C', 'O', '(', ')', '='))


def decoded(strings, scores, method='sample'):
    v = vocab()
    return DecodeResult(tuple(tuple(v.encode(s)) for s in strings), tuple(scores), method)


def test_multiplicity_distinct_mass_and_legacy_tie_order():
    v = vocab()
    result = decoded(['CCO', 'OCC', 'CCO', 'COC'], [-3., -4., -3., -3.])
    raw = account(result, v, 'C2H6O')
    assert selected(raw, 'sample', 512) == validate_candidates(result.sequences, result.log_probabilities, v, 'C2H6O', 'sample', 512)
    products, read = proposal_readout(raw, metric_key('CCO'), retained=1)
    ethanol = products.filter(pl.col('metric_key') == metric_key('CCO')).row(0, named=True)
    assert ethanol['sample_count'] == 3
    assert ethanol['sample_frequency'] == .75
    assert ethanol['sample_distinct_strings'] == 2
    assert ethanol['sample_observed_string_log_mass'] == pytest.approx(math.log(math.exp(-3) + math.exp(-4)))
    assert read['truth_union_rank'] == 1


def test_support_survives_before_selection_and_beam_not_frequency():
    v = vocab()
    raw = pl.concat([account(decoded(['CCO', 'COC'], [-5., -1.]), v, 'C2H6O'),
                     account(decoded(['OCC'], [-4.], 'beam'), v, 'C2H6O')])
    products, read = proposal_readout(raw, metric_key('CCO'), retained=1)
    assert read['truth_valid_support'] and read['truth_sample_support'] and read['truth_beam_support']
    assert read['truth_sample_rank'] is None
    assert read['truth_beam_rank'] == 1
    assert read['truth_union_rank'] is None
    ethanol = products.filter(pl.col('metric_key') == metric_key('CCO')).row(0, named=True)
    assert ethanol['sample_frequency'] == .5


def test_incomplete_formula_and_invalid_are_in_draw_denominator():
    v = vocab()
    ids = (tuple(v.encode('CCO')), (v.bos, 3), tuple(v.encode('CC')), tuple(v.encode('C(')))
    raw = account(DecodeResult(ids, (-1., -2., -3., -4.), 'sample'), v, 'C2H6O')
    assert raw['status'].to_list() == ['valid', 'incomplete', 'formula_mismatch', 'invalid']
    products, read = proposal_readout(raw, metric_key('CCO'))
    assert products['sample_frequency'][0] == .25
    assert read['raw_sample_draws'] == 4
    with pytest.raises(FloatingPointError):
        account(DecodeResult((ids[0],), (float('nan'),), 'sample'), v, 'C2H6O')


def test_unsupported_empty_and_resume_integrity(tmp_path):
    products, read = proposal_readout(pl.DataFrame(schema=RAW_SCHEMA), 'truth')
    assert not read['truth_valid_support'] and products.is_empty()
    commit_outputs(tmp_path, 'binding', {'raw.parquet': pl.DataFrame(schema=RAW_SCHEMA)})
    assert verify_outputs(tmp_path, 'binding', {'raw.parquet'})
    with pytest.raises(ValueError, match='binding'):
        verify_outputs(tmp_path, 'other', {'raw.parquet'})
    (tmp_path / 'raw.parquet').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        verify_outputs(tmp_path, 'binding', {'raw.parquet'})


def test_decoded_alignment_rejects_missing_score():
    with pytest.raises(ValueError, match='length'):
        DecodeResult(((1, 2),), (), 'sample')


def test_all_query_manifest_retains_unsupported_with_exact_acquisition(tmp_path):
    import numpy as np

    from casmi.denovo.condition_factorial import all_queries
    pl.DataFrame({'smiles': ['CCO', 'N'], 'formula': ['C2H6O', 'H3N']}).write_parquet(tmp_path / 'validation.parquet')
    np.save(tmp_path / 'development.npy', np.array([True, True]))
    np.savez(tmp_path / 'calibration.npz', owner=np.array([0, 0, 1]), spectra=np.array([9, 10, 11]),
             spectrum=np.array([[1., 0.], [0., 1.], [1., 0.]], dtype=np.float32),
             molecule=np.array([[1., 0.], [1., 0.]], dtype=np.float32))
    queries, records, coverage = all_queries(tmp_path, vocab(), 162, 2)
    assert queries['spectrum_id'].to_list() == [9, 11]
    assert queries['supported'].to_list() == [True, False]
    assert coverage == {'identities': 2, 'supported': 1, 'unsupported': 1}
    assert len(records) == 1
    with pytest.raises(ValueError, match='denominator'):
        all_queries(tmp_path, vocab(), 162, 3)


def test_legacy_wrappers_delegate_raw_without_altering_selection(monkeypatch):
    import casmi.denovo.sample as module
    result = decoded(['CCO', 'COC'], [-3., -2.])
    monkeypatch.setattr(module, 'sample_decode', lambda *a, **k: result)
    assert module.sample(None, vocab(), None, 'C2H6O', n=1) == result.select(vocab(), 'C2H6O', 1)
    with pytest.raises(ValueError, match='limit'):
        module.sample(None, vocab(), None, 'C2H6O', n=0)


def test_certificate_requires_bound_raw_and_context_evidence(tmp_path):
    from casmi.denovo.condition_factorial import verify_certificate
    from casmi.denovo.dev_generation import atomic_json, object_digest
    binding = {'budget': {'draws': 4096, 'beam_width': 512}, 'cells': ['measured_fixed', 'clean_fixed']}
    value = {'status': 'complete', 'binding_sha256': object_digest(binding), 'budget': binding['budget'],
             'cells': binding['cells'], 'raw_selection_parity': True, 'native_bf16_caches': True, 'qid': 0}
    atomic_json(tmp_path / 'certificate.json', value)
    with pytest.raises(ValueError, match='incomplete'):
        verify_certificate(tmp_path, binding)
    for cell in binding['cells']:
        commit_outputs(tmp_path / 'shards/000000' / cell, object_digest(binding),
                       {n: pl.DataFrame({'x': [1]}) for n in ('raw.parquet', 'products.parquet', 'readout.parquet')})
    commit_outputs(tmp_path / 'shards/000000/context', object_digest(binding),
                   {'relatives.parquet': pl.DataFrame({'x': [1]})})
    assert verify_certificate(tmp_path, binding) == value
    value['binding_sha256'] = 'other'
    atomic_json(tmp_path / 'certificate.json', value)
    with pytest.raises(ValueError, match='bind'):
        verify_certificate(tmp_path, binding)


def test_allocator_configuration_precedes_cuda_capability_initialization(monkeypatch):
    from casmi import cuda_graph
    from casmi.denovo import condition_factorial as module

    calls = []
    monkeypatch.setattr(cuda_graph, 'use_expandable_segments', lambda: calls.append('allocator'))
    monkeypatch.setattr(module.torch.cuda, 'is_available', lambda: calls.append('available') or True)
    monkeypatch.setattr(module.torch.cuda, 'is_bf16_supported',
                        lambda **kwargs: calls.append('bf16') or True)
    monkeypatch.setattr(module.torch, 'set_float32_matmul_precision', lambda value: calls.append(value))
    module.initialize_cuda()
    assert calls == ['allocator', 'available', 'bf16', 'high']
