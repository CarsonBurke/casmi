"""CPU bookkeeping tests; model execution belongs to queued CUDA jobs."""
import json

import numpy as np
import polars as pl
import pytest

from casmi.denovo.dev_generation import (
    atomic_json,
    atomic_parquet,
    object_digest,
    query_digest,
    readouts,
    sampling_seed,
    shard_readout,
    validate_records,
    verify_shard,
)
from casmi.denovo.evaluate import PRODUCT_SCHEMA
from casmi.denovo.prepare_hash import digest
from casmi.denovo.tokens import HEAVY


def record():
    return {'key': 'identity', 'embedding': np.array([1., 0.], dtype=np.float32),
            'clean': np.array([0., 1.], dtype=np.float32), 'heavy': np.zeros(len(HEAVY)),
            'mass': 18., 'hydrogen': 2, 'formula': 'H2O', 'tokens': np.array([1, 2])}


def test_development_guards_and_query_binding():
    row = record()
    coverage = {'identities': 2, 'supported': 1, 'unsupported': 1}
    validate_records([row], coverage, 2)
    before = query_digest([row], coverage)
    row['embedding'][1] = .1
    assert query_digest([row], coverage) != before
    row['embedding'][0] = np.nan
    with pytest.raises(ValueError, match='embedding'):
        validate_records([row], coverage, 2)
    with pytest.raises(ValueError, match='denominators'):
        validate_records([record()], {**coverage, 'unsupported': 0}, 2)
    with pytest.raises(ValueError, match='metric unique'):
        validate_records([record(), record()], {'identities': 2, 'supported': 2, 'unsupported': 0}, 2)


def test_unsupported_counts_as_failures_and_zero_products():
    empty = pl.DataFrame(schema=PRODUCT_SCHEMA)
    missed = shard_readout(0, 'measured', 'truth', empty)
    product = pl.DataFrame([{'qid': 1, 'metric_key': 'truth', 'generator_rank': 32}],
                           schema={'qid': pl.UInt32, 'metric_key': pl.String, 'generator_rank': pl.UInt32})
    hit = shard_readout(1, 'measured', 'truth', product, 1, 1)
    values = readouts(pl.concat([missed, hit]), 3)
    assert values['recall_1'] == 0
    assert values['recall_32'] == values['recall_128'] == 1 / 3
    assert values['mean_output_count'] == 1 / 3
    assert values['mean_sample_unique'] == 1 / 3
    with pytest.raises(ValueError, match='denominator'):
        readouts(pl.concat([missed, hit]), 1)


def test_shard_resume_requires_same_binding_and_complete_payload(tmp_path):
    assert not verify_shard(tmp_path, 'binding')
    atomic_parquet(tmp_path / 'products.parquet', pl.DataFrame(schema=PRODUCT_SCHEMA))
    atomic_parquet(tmp_path / 'readout.parquet', shard_readout(0, 'clean', 'truth', pl.DataFrame(schema=PRODUCT_SCHEMA)))
    atomic_json(tmp_path / 'complete.json', {'binding_sha256': 'binding',
                'outputs': {n: digest(tmp_path / n) for n in ('products.parquet', 'readout.parquet')}})
    assert verify_shard(tmp_path, 'binding')
    with pytest.raises(ValueError, match='another frozen'):
        verify_shard(tmp_path, 'different')
    (tmp_path / 'readout.parquet').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        verify_shard(tmp_path, 'binding')
    assert json.loads((tmp_path / 'complete.json').read_text())['binding_sha256'] == 'binding'


def test_seed_independent_of_order_and_json_nonfinite_rejected():
    assert sampling_seed('A') == sampling_seed('A') != sampling_seed('B')
    assert object_digest({'a': 1, 'b': 2}) == object_digest({'b': 2, 'a': 1})
    with pytest.raises(ValueError):
        object_digest({'metric': float('nan')})
