"""Scientific pruning/integrity checks, synthetic fingerprints only; no models."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.denovo.alignment_selection import file_digest
from casmi.denovo.alignment_spelling import CandidateIndex

PATH = Path(__file__).resolve().parents[1] / 'scripts/v13/prune_alignment_spellings.py'
SPEC = importlib.util.spec_from_file_location('alignment_pruning', PATH)
pruning = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pruning)


def fingerprint(bits):
    a = np.zeros(32, np.uint64)
    a[0] = bits
    return a


def test_variable_caps_equality_and_exact_witnesses():
    fps = np.stack([fingerprint(3), fingerprint(1), fingerprint(7)])
    index = CandidateIndex(['A', 'B'], fps[:2])
    refs = pl.DataFrame({'metric_key': ['R', 'S'], 'reference_row': [0, 1],
                         'threshold': [.5, 1.], 'variant_ids': [[1], [0]]})
    results = list(pruning.stream_references(index, refs, fps, np.array([1, 0]), expanded=False))
    assert results[0][3].tolist() == [True, True]  # equality at .5 excludes A
    assert results[1][3].tolist() == [True, False]  # per-reference cap is retained
    assert results[0][4].tolist() == [0, 1]
    assert results[0][5].tolist() == [1, 1]


def test_candidate_then_reference_expansion_additions_and_witnesses():
    # A's original 0011 versus R's original 0101 is 1/3; alternative A 0111 is 2/3.
    # B's 1000 cannot match either until alternative R 1000 is considered.
    fps = np.stack([fingerprint(3), fingerprint(7), fingerprint(8), fingerprint(5), fingerprint(8)])
    baseline = CandidateIndex(['A', 'B'], fps[[0, 2]])
    expanded = CandidateIndex(['A', 'A', 'B'], fps[[0, 1, 2]])
    assert (baseline.maximum(fps[[3]])[1] >= .6).tolist() == [False, False]
    keys, score, cw, rw = expanded.maximum(fps[[3]])
    assert keys.tolist() == ['A', 'B']
    assert (score >= .6).tolist() == [True, False]
    assert cw[0] == 1 and rw[0] == 0
    _, score, cw, rw = expanded.maximum(fps[[3, 4]])
    assert (score >= .6).tolist() == [True, True]
    assert cw[1] == 2 and rw[1] == 1


def test_baseline_parity_failure_blocks_stronger_claim():
    with pytest.raises(ValueError, match='no strengthened claim'):
        pruning.parity_gate(np.array([True]), np.array([.7]), np.array([False]), np.array([.7]))
    with pytest.raises(ValueError, match='parity failed'):
        pruning.parity_gate(np.array([False]), np.array([np.nextafter(.7, 1)]), np.array([False]), np.array([.7]))
    pruning.parity_gate(np.array([False]), np.array([.7]), np.array([False]), np.array([.7]))


def test_exact_spelling_lookup_does_not_fall_back_to_identity():
    variants = pl.DataFrame({'variant_id': [0, 1], 'metric_key': ['A', 'A'], 'smiles': ['a', 'b']})
    table = pl.DataFrame({'key': ['A', 'A'], 'smiles': ['b', 'a']})
    assert pruning.exact_variants(table, variants, 'key').tolist() == [1, 0]
    with pytest.raises(ValueError, match='absent'):
        pruning.exact_variants(pl.DataFrame({'key': ['A'], 'smiles': ['c']}), variants, 'key')


def write_json(path, obj):
    path.write_text(json.dumps(obj))
    return file_digest(path)


@pytest.fixture
def complete(tmp_path):
    variants = pl.DataFrame({'variant_id': pl.Series([0, 1], dtype=pl.UInt32),
                             'metric_key': ['A', 'B'], 'smiles': ['a', 'b']})
    variants.write_parquet(tmp_path / 'variants.parquet')
    chemistry = {'fixture': 'synthetic'}
    discovery = {'counts': {'variants': 2}, 'chemistry': chemistry,
                 'outputs_sha256': {'variants.parquet': file_digest(tmp_path / 'variants.parquet')}}
    dd = write_json(tmp_path / 'discovery.json', discovery)
    folder = tmp_path / 'validated'
    folder.mkdir()
    shard = variants.with_columns(fingerprint=pl.Series([fingerprint(1).tolist(), fingerprint(2).tolist()], dtype=pl.List(pl.UInt64)))
    shard.write_parquet(folder / '000000000.parquet')
    proof = {'start': 0, 'count': 2, 'sha256': file_digest(folder / '000000000.parquet'),
             'variants_sha256': discovery['outputs_sha256']['variants.parquet'], 'chemistry': chemistry}
    write_json(folder / '000000000.json', proof)
    receipt = {'status': 'all_declared_spellings_validated', 'discovery_sha256': dd,
               'validated_variants': 2, 'total_variants': 2,
               'shards_sha256': {p.name: file_digest(p) for p in folder.iterdir()}}
    vd = write_json(tmp_path / 'validation.json', receipt)
    return tmp_path, dd, vd


def test_complete_validation_is_required_and_exact_rows_verified(complete):
    folder, dd, vd = complete
    _, _, rows, fps = pruning.validated_universe(folder, dd, vd, expected_count=2)
    assert len(rows) == 2 and fps.shape == (2, 32)
    receipt = json.loads((folder / 'validation.json').read_text())
    receipt['status'] = 'bounded_validation_incomplete'
    vd = write_json(folder / 'validation.json', receipt)
    with pytest.raises(ValueError, match='complete exact'):
        pruning.validated_universe(folder, dd, vd, expected_count=2)


def test_tampered_receipt_or_shard_fails_closed(complete):
    folder, dd, vd = complete
    (folder / 'validation.json').write_text('{}')
    with pytest.raises(ValueError, match='receipt digest'):
        pruning.validated_universe(folder, dd, vd, expected_count=2)


def test_tampered_shard_fails_hash_check(complete):
    folder, dd, vd = complete
    with (folder / 'validated/000000000.parquet').open('ab') as f:
        f.write(b'tampered')
    with pytest.raises(ValueError, match='source digest'):
        pruning.validated_universe(folder, dd, vd, expected_count=2)


def test_rebound_bad_fingerprint_width_still_rejected(complete):
    folder, dd, _ = complete
    path = folder / 'validated/000000000.parquet'
    frame = pl.read_parquet(path).with_columns(fingerprint=pl.Series([[1], [2]], dtype=pl.List(pl.UInt64)))
    frame.write_parquet(path)
    proof_path = path.with_suffix('.json')
    proof = json.loads(proof_path.read_text())
    proof['sha256'] = file_digest(path)
    write_json(proof_path, proof)
    receipt_path = folder / 'validation.json'
    receipt = json.loads(receipt_path.read_text())
    receipt['shards_sha256'] = {p.name: file_digest(p) for p in path.parent.iterdir()}
    vd = write_json(receipt_path, receipt)
    with pytest.raises(ValueError, match='rows/width'):
        pruning.validated_universe(folder, dd, vd, expected_count=2)


def test_ownership_counts_retains_acquisitions_and_split():
    # Corpus spectra counts intentionally exceed eligible bound ownership.
    s = pl.DataFrame({'development': [False, True, False], 'n_spectra': [200, 10, 20]})
    counts = pruning.ownership_counts(s, np.array([0, 0, 1, 2]), np.array([True, False, False]))
    assert counts == {'retained_identities': 2, 'retained_training_identities': 1,
                      'retained_development_identities': 1, 'retained_acquisitions': 2,
                      'retained_training_acquisitions': 1, 'retained_development_acquisitions': 1}


@pytest.mark.parametrize('defect', ['zero', 'wrong_row'])
def test_rebound_shard_rows_and_nonzero_fingerprints_required(complete, defect):
    folder, dd, _ = complete
    path = folder / 'validated/000000000.parquet'
    frame = pl.read_parquet(path)
    if defect == 'zero':
        frame = frame.with_columns(fingerprint=pl.Series([np.zeros(32, dtype=np.uint64).tolist(), fingerprint(2).tolist()], dtype=pl.List(pl.UInt64)))
    else:
        frame = frame.with_columns(smiles=pl.Series(['different', 'b']))
    frame.write_parquet(path)
    proof_path = path.with_suffix('.json')
    proof = json.loads(proof_path.read_text())
    proof['sha256'] = file_digest(path)
    write_json(proof_path, proof)
    receipt_path = folder / 'validation.json'
    receipt = json.loads(receipt_path.read_text())
    receipt['shards_sha256'] = {p.name: file_digest(p) for p in path.parent.iterdir()}
    vd = write_json(receipt_path, receipt)
    with pytest.raises(ValueError, match='nonzero|rows/width'):
        pruning.validated_universe(folder, dd, vd, expected_count=2)
