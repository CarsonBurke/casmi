import numpy as np
import polars as pl
import pytest

from casmi.denovo.alignment_context import (
    BUDGET,
    aggregate_conditions,
    freeze_context,
    load_common_context,
    retrieval_universe,
    validate_production_evidence,
    write_common_context,
)
from casmi.denovo.alignment_selection import SelectionContract, file_digest


def contract():
    rows = [dict(metric_key='gate', eligible_acquisition_count=4, first3_calibration_npz_rows=[0, 1, 2]),
            dict(metric_key='missing', eligible_acquisition_count=0, first3_calibration_npz_rows=[])]
    return SelectionContract(dict(gate=rows, calibration_selection=[]), 'a' * 64)


def test_aggregate_first3_outputs_and_missing():
    p = np.array([[1., 0], [0, 1], [1, 0], [-1, 0]])
    result = aggregate_conditions(contract(), p)
    np.testing.assert_allclose(result['gate'], [2 / np.sqrt(5), 1 / np.sqrt(5)])
    assert set(result) == {'gate'}
    with pytest.raises(ValueError):
        aggregate_conditions(contract(), p[:3])


def test_full_universe_no_caps_or_identity_truncation():
    np.testing.assert_array_equal(retrieval_universe(
        np.array(['a', 'b', '', 'c', 'd']), np.array([0, 0, 0, 1, 0], bool),
        np.array(['b', 'longer-key'])), [0, 4])
    with pytest.raises(ValueError):
        retrieval_universe(['a'], np.array([False]), [''])


def context():
    return freeze_context(metric_key='gate', unadapted=[1., 0], rows=np.array([1, 0]),
                          scores=np.array([1., 0]), keys=np.array(['x', 'y']),
                          tokens=np.array([[1, 2], [3, 4]]), embeddings=np.array([[0., 1], [1, 0]]),
                          heavy=np.array([[1], [2]]), permitted=np.array([0, 1]), relative_count=2)


def test_relative_payload_and_common_binding(tmp_path):
    p = dict(unadapted_outputs=np.array([[1., 0]] * 4), keys=np.array(['x', 'y']),
             excluded=np.array([False, False]), tokens=np.array([[1, 2], [3, 4]]),
             embeddings=np.array([[0., 1], [1, 0]]), heavy=np.array([[1], [2]]))
    c = context()
    assert c['tokens'] == [[3, 4], [1, 2]]
    np.savez(tmp_path / 'calibration.npz', spectrum=p['unadapted_outputs'])
    pl.DataFrame({'excluded': p['excluded']}).write_parquet(tmp_path / 'corpus.parquet')
    for name in ('keys', 'tokens', 'embeddings'):
        np.save(tmp_path / (name + '.npy'), p[name])
    np.save(tmp_path / 'counts.npy', np.c_[p['heavy'], [0, 0]])
    names = {'calibration': 'calibration.npz', 'corpus': 'corpus.parquet',
             **{n: n + '.npy' for n in ('keys', 'tokens', 'embeddings', 'counts')}}
    bindings = {n: {'path': f, 'sha256': file_digest(tmp_path / f)} for n, f in names.items()}
    bound = contract()
    bound.document['source_files'] = {'calibration.npz': bindings['calibration']['sha256']}
    path = tmp_path / 'common.json'
    sha = write_common_context(path, packet_sha256='b' * 64, contract=bound, source_root=tmp_path,
                               source_bindings=bindings, contexts=[c], relative_count=2)
    kwargs = dict(expected_sha256=sha, packet_sha256='b' * 64, contract=bound,
                  source_root=tmp_path, expected_sources=bindings, relative_count=2)
    loaded = load_common_context(path, **kwargs)
    assert loaded['arms'] == ['U', 'A', 'F']
    with pytest.raises(ValueError):
        load_common_context(path, **{**kwargs, 'packet_sha256': 'c' * 64})
    with pytest.raises(ValueError):
        write_common_context(path, packet_sha256='b' * 64, contract=bound, source_root=tmp_path,
                             source_bindings=bindings, contexts=[c], relative_count=2)
    # Same source manifest cannot bless a payload from the wrong U aggregate.
    np.savez(tmp_path / 'calibration.npz', spectrum=np.array([[0., 1]] * 4))
    with pytest.raises(ValueError):
        load_common_context(path, **kwargs)


def test_old_first_acquisition_certificate_rejected():
    with pytest.raises(ValueError):
        validate_production_evidence(dict(status='complete', native_bf16_caches=True),
                                     packet_sha256='a' * 64, context_sha256='b' * 64,
                                     selection_sha256='c' * 64, relative_count=64, max_len=256)
    cell = dict(sample_draws=4096, beam_width=512, max_len=256, relative_count=64,
                raw_selection_parity=True, cache_dtype='bfloat16',
                outputs={n: 'd' * 64 for n in ('raw', 'products', 'readout')})
    evidence = dict(packet_sha256='a' * 64, common_context_sha256='b' * 64, selection_sha256='c' * 64,
                    budget=BUDGET, runtime='compiled-native-bf16-cuda', arms={n: cell.copy() for n in ('U', 'A', 'F')})
    assert len(validate_production_evidence(evidence, packet_sha256='a' * 64, context_sha256='b' * 64,
                                           selection_sha256='c' * 64, relative_count=64, max_len=256)) == 64
    evidence['arms']['F']['sample_draws'] = 256
    with pytest.raises(ValueError):
        validate_production_evidence(evidence, packet_sha256='a' * 64, context_sha256='b' * 64,
                                     selection_sha256='c' * 64, relative_count=64, max_len=256)


def test_quantized_bank_scoring_preserves_original_decoder_payload():
    bank = np.array([[.707, .707], [0, 1]], dtype=np.float16)
    score = float((bank[0].astype(np.float32) / np.linalg.norm(bank[0].astype(np.float32)))[0])
    result = freeze_context(metric_key='gate', unadapted=[1., 0], rows=np.array([0, 1]),
                            scores=np.array([score, 0]), keys=np.array(['x', 'y']),
                            tokens=np.array([[1], [2]]), embeddings=bank, heavy=np.array([[1], [2]]),
                            permitted=np.array([0, 1]), relative_count=2)
    np.testing.assert_array_equal(result['embeddings'], bank.astype(np.float32))
