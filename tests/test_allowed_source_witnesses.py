import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

spec = importlib.util.spec_from_file_location('allowed_witness', Path(__file__).parents[1]
                                           / 'scripts/experiments/recover_allowed_source_witnesses.py')
witness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(witness)


def fixture(tmp_path, canonical_allowed=False):
    source, targets = tmp_path / 'source.parquet', tmp_path / 'targets.parquet'
    table = pa.table({'smiles': ['OCC', 'unrelated', 'CCO', 'null-flags', 'unknown', 'b', 'c', 'd'],
                      'mono': [46.041864812] * 4 + [58.07825032] * 4,
                      'in_pubchem': [False, True, False, None, True, False, False, False],
                      'in_coconut': [False, False, True, None, False, False, False, False],
                      'in_lotus': [canonical_allowed, False, False, None, False, False, False, False]})
    pq.write_table(table, source, row_group_size=4)
    pl.DataFrame({'selected_row_id': [1, 2, 3], 'query_id': ['train:1', 'train:2', 'train:3'],
                  'original_smiles': ['CCO', 'null-flags', 'unknown'],
                  'canonical_smiles': ['OCC', 'null-flags', 'unknown'],
                  'canonical_metric_key': ['A', 'B', 'C'],
                  'canonical_formula': ['C2H6O', 'C2H6O', 'C4H10']}).write_parquet(targets)
    return source, targets, tmp_path / 'out'


def test_physical_row_exact_spelling_and_flags_are_not_mixed(tmp_path):
    source, targets, out = fixture(tmp_path)
    result = witness.recover(source, targets, out, max_groups=1, batch_size=2)
    assert result['rows_streamed'] == 4 and result['batches_streamed'] == 2
    rows = json.loads((out / 'witness_rows.json').read_text())
    canonical = next(r for r in rows if r['smiles'] == 'OCC')
    original = next(r for r in rows if r['smiles'] == 'CCO')
    assert canonical['physical_row_id'] == 0 and not canonical['canonical_membership_witness']
    assert original['physical_row_id'] == 2 and original['allowed_by_flags']
    assert original['match_role'] == 'EXACT_ORIGINAL' and not original['canonical_membership_witness']
    assert not next(r for r in rows if r['smiles'] == 'null-flags')['allowed_by_flags']
    ready = pl.read_parquet(out / 'readiness.parquet')
    assert ready['exact_canonical_allowed_witness'].to_list() == [False, False, False]
    assert ready['exact_original_or_canonical_allowed_witness'].to_list() == [True, False, False]
    assert ready['mass_window_scheduled'].to_list() == [True, True, False]
    assert not ready['trainable'].any()
    assert result['whole_source_hash_verified'] is False
    for group in result['plan']['selected']:
        for chunk in group['chunks']:
            with source.open('rb') as stream:
                stream.seek(chunk['offset'])
                assert hashlib.sha256(stream.read(chunk['length'])).hexdigest() == chunk['sha256']
    assert hashlib.sha256((out / 'source-footer.bin').read_bytes()).hexdigest() == result['source_footer_sha256']


def test_true_allowed_flag_on_exact_canonical_row_is_a_witness(tmp_path):
    source, targets, out = fixture(tmp_path, canonical_allowed=True)
    result = witness.recover(source, targets, out, max_groups=1)
    assert result['exact_canonical_allowed_target_rows'] == 1
    ready = pl.read_parquet(out / 'readiness.parquet')
    assert ready['exact_canonical_allowed_witness'].to_list() == [True, False, False]
    assert not ready['trainable'].any()
    with pytest.raises(FileExistsError):
        witness.recover(source, targets, out)


def test_insufficient_byte_budget_does_not_fall_back_to_a_scan(tmp_path):
    source, targets, out = fixture(tmp_path)
    result = witness.recover(source, targets, out, max_bytes=1)
    assert result['rows_streamed'] == 0 and result['plan']['selected'] == []
    assert result['exact_canonical_allowed_target_rows'] == 0
    assert 'unresolved' in ' '.join(result['limitations'])


def test_elapsed_budget_retains_partial_read_counts_without_false_completeness(tmp_path, monkeypatch):
    source, targets, out = fixture(tmp_path)
    clock = itertools.count()
    monkeypatch.setattr(witness.time, 'monotonic', lambda: next(clock))
    result = witness.recover(source, targets, out, batch_size=2, max_seconds=.1)
    assert result['time_budget_exhausted'] and result['rows_streamed'] == 2
    assert result['consumed'] == [{'row_group': 0, 'rows_read': 2, 'complete_group': False}]
    assert result['status'] == 'PARTIAL_NONTRAINABLE'


def test_nonboolean_source_flags_cannot_certify_membership(tmp_path):
    source, targets, out = fixture(tmp_path)
    table = pq.read_table(source).set_column(2, 'in_pubchem', pa.array([1] * 8))
    pq.write_table(table, source, row_group_size=4)
    with pytest.raises(ValueError, match='Boolean'):
        witness.recover(source, targets, out)
    assert not out.exists()


def test_source_replacement_during_selected_chunk_verification_prevents_publication(tmp_path, monkeypatch):
    source, targets, out = fixture(tmp_path)
    actual = witness.chunk_hash
    calls = 0

    def replace_after_stream(path, start, length):
        nonlocal calls
        calls += 1
        result = actual(path, start, length)
        if calls == 5:  # Four pre-read selected chunks, then first post-read check.
            replacement = tmp_path / 'replacement.parquet'
            replacement.write_bytes(source.read_bytes())
            replacement.replace(source)
        return result

    monkeypatch.setattr(witness, 'chunk_hash', replace_after_stream)
    with pytest.raises(ValueError, match='changed during witness recovery'):
        witness.recover(source, targets, out, max_groups=1)
    assert not out.exists()


@pytest.mark.parametrize(('offset', 'length'), [(-1, 10), (4, -1), (4, 0), (4, 10000)])
def test_malformed_metadata_range_rejects_before_payload_reads(tmp_path, monkeypatch, offset, length):
    source, targets, out = fixture(tmp_path)
    actual = pq.ParquetFile(source)
    original_group = actual.metadata.row_group(0)

    def column(index):
        if index != 0:
            return original_group.column(index)
        return SimpleNamespace(dictionary_page_offset=offset, data_page_offset=offset,
                               total_compressed_size=length, total_uncompressed_size=100)

    group = SimpleNamespace(column=column, num_rows=4)
    fake = SimpleNamespace(schema_arrow=actual.schema_arrow,
                           metadata=SimpleNamespace(num_row_groups=1, row_group=lambda _: group))
    monkeypatch.setattr(witness.pq, 'ParquetFile', lambda *a, **k: fake)
    monkeypatch.setattr(witness, 'chunk_hash', lambda *a, **k: pytest.fail('must not read payload'))
    with pytest.raises(ValueError, match='chunk metadata range'):
        witness.recover(source, targets, out)
    assert not out.exists()


def test_direct_chunk_hash_rejects_negative_length_before_open(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.write_bytes(b'12345678')
    monkeypatch.setattr(Path, 'open', lambda *a, **k: pytest.fail('must not open payload'))
    with pytest.raises(ValueError, match='chunk range'):
        witness.chunk_hash(source, 4, -1)
