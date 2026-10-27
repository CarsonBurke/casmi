"""Adversarial source/exclusion fixtures over real row-recovery publications."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casmi.chem import metric_key
from casmi.studies.negative_witness import VerifiedWitnesses, audit, load_witness_packet

spec = importlib.util.spec_from_file_location('negative_recover', Path(__file__).parents[1]
                                           / 'scripts/experiments/recover_allowed_source_witnesses.py')
recover = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recover)


@pytest.fixture
def publication(tmp_path):
    source = tmp_path / 'source.parquet'
    pq.write_table(pa.table({'smiles': ['OCC', 'CCO', 'COC'], 'mono': [46.041864812] * 3,
        'in_pubchem': [True, True, False], 'in_coconut': [False] * 3, 'in_lotus': [False] * 3}), source)
    targets = tmp_path / 'targets.parquet'
    key = metric_key('OCC')
    pl.DataFrame({'selected_row_id': [1], 'query_id': ['train:7'], 'original_smiles': ['OCC'],
        'canonical_smiles': ['CCO'], 'canonical_metric_key': [key], 'canonical_formula': ['C2H6O']}).write_parquet(targets)
    packet = tmp_path / 'recovery'
    recover.recover(source, targets, packet, max_groups=1)
    seal = hashlib.sha256((packet / 'manifest.json').read_bytes()).hexdigest()
    verified = load_witness_packet(packet, seal, source)
    row = {'owner_id': 7, 'spelling': 'OCC', 'metric_key': key, 'formula': 'C2H6O',
        'selected_row_id': 1, 'physical_row_id': 0}
    return row, verified, packet, seal, source


def test_original_row_flags_and_reproduced_identity_admit_only_fixture(publication):
    row, witnesses, *_ = publication
    report = audit([row], witnesses, owner_graphs={7: 'COC'}, forbidden_metric_keys=set())
    assert report['rows'] == 1 and report['source_and_exclusion_checks_passed']
    assert report['trainable'] is False


@pytest.mark.parametrize('mutation', ['spelling', 'physical_row', 'owner', 'metric', 'formula', 'weight'])
def test_forged_binding_or_identity_weight_is_rejected(publication, mutation):
    row, witnesses, *_ = publication
    row = copy.deepcopy(row)
    if mutation == 'spelling':
        row['spelling'] = 'CCO'  # Same identity, but not this physical row's original spelling.
    elif mutation == 'physical_row':
        row['physical_row_id'] = 2
    elif mutation == 'owner':
        row['owner_id'] = 8
    elif mutation == 'metric':
        row['metric_key'] = 'invented'
    elif mutation == 'formula':
        row['formula'] = 'C3H8O'
    else:
        row['weight'] = 2
    with pytest.raises(ValueError):
        audit([row], witnesses, owner_graphs={7: 'COC', 8: 'COC'}, forbidden_metric_keys=set())


def test_equivalent_truth_exclusions_and_duplicate_alias_weights(publication):
    row, witnesses, *_ = publication
    with pytest.raises(ValueError, match='equivalent owner'):
        audit([row], witnesses, owner_graphs={7: 'CCO'}, forbidden_metric_keys=set())
    with pytest.raises(ValueError, match='excluded evaluation'):
        audit([row], witnesses, owner_graphs={7: 'COC'}, forbidden_metric_keys={metric_key('CCO')})
    alias = {**row, 'spelling': 'CCO', 'physical_row_id': 1}
    with pytest.raises(ValueError, match='duplicate negative'):
        audit([row, alias], witnesses, owner_graphs={7: 'COC'}, forbidden_metric_keys=set())


def test_parent_permission_and_unverified_rows_never_substitute(publication):
    row, witnesses, *_ = publication
    with pytest.raises(ValueError, match='sealed witness'):
        audit([row], {**witnesses.rows, 'parent_allowed': True}, owner_graphs={7: 'COC'}, forbidden_metric_keys=set())
    with pytest.raises(ValueError, match='caller-asserted'):
        VerifiedWitnesses(witnesses.rows, 'pretend-seal')
    with pytest.raises(TypeError):
        witnesses.rows[1, 0]['in_pubchem'] = False
    with pytest.raises(TypeError, match='immutable'):
        witnesses.rows = {}


def test_excluded_owner_cannot_pass_merely_because_negative_is_allowed(publication):
    row, witnesses, *_ = publication
    with pytest.raises(ValueError, match='owner identity'):
        audit([row], witnesses, owner_graphs={7: 'COC'}, forbidden_metric_keys={metric_key('COC')})


def test_changed_witness_or_original_source_fails_seal(publication):
    _, _, packet, seal, source = publication
    original = (packet / 'witness_rows.json').read_bytes()
    (packet / 'witness_rows.json').write_text(json.dumps([]))
    with pytest.raises(ValueError, match='publication output'):
        load_witness_packet(packet, seal, source)
    (packet / 'witness_rows.json').write_bytes(original)
    contents = bytearray(source.read_bytes())
    manifest = json.loads((packet / 'manifest.json').read_bytes())
    contents[manifest['plan']['selected'][0]['chunks'][0]['offset'] + 8] ^= 1
    source.write_bytes(contents)
    with pytest.raises(ValueError, match='source'):
        load_witness_packet(packet, seal, source)


def test_allowed_original_cannot_authorize_disallowed_canonical_alias(publication):
    row, _, packet, _, source = publication
    data = pq.read_table(source).to_pydict()
    data['in_pubchem'][1] = False  # CCO is metric-equivalent to allowed original OCC.
    pq.write_table(pa.table(data), source)
    fresh = packet.with_name('alias-recovery')
    recover.recover(source, packet / 'targets.parquet', fresh, max_groups=1)
    seal = hashlib.sha256((fresh / 'manifest.json').read_bytes()).hexdigest()
    verified = load_witness_packet(fresh, seal, source)
    audit([row], verified, owner_graphs={7: 'COC'}, forbidden_metric_keys=set())
    alias = {**row, 'spelling': 'CCO', 'physical_row_id': 1}
    with pytest.raises(ValueError, match='source-row flags'):
        audit([alias], verified, owner_graphs={7: 'COC'}, forbidden_metric_keys=set())


def test_changed_source_footer_rejected(publication):
    _, _, packet, seal, source = publication
    contents = bytearray(source.read_bytes())
    contents[-9] ^= 1
    source.write_bytes(contents)
    with pytest.raises(ValueError, match='source footer'):
        load_witness_packet(packet, seal, source)
