"""Scientific operator checks; no model execution, fitting or GPU access."""
import json
from pathlib import Path

import numpy as np
import pytest

from casmi.denovo.alignment_selection import (
    canonical_digest,
    file_digest,
    load_contract,
    paired_intervals,
)

CONTRACT = Path(__file__).resolve().parents[1] / 'docs/history/measured-alignment-contract-2026-10-14/selection.json'


@pytest.fixture
def bound(tmp_path):
    doc = json.loads(CONTRACT.read_text())
    source = tmp_path / 'cache.bin'
    source.write_bytes(b'explicit synthetic test provenance, no scientific cache')
    doc['source_files'] = {'cache.bin': file_digest(source)}
    path = tmp_path / 'selection.json'
    path.write_text(json.dumps(doc))
    contract = load_contract(path, expected_sha256=file_digest(path), source_root=tmp_path)
    return contract, path, tmp_path


def arrays(contract):
    rows = contract.gate + contract.calibration
    n = sum(r['eligible_acquisition_count'] for r in rows)
    p = np.tile([1., 0.], (n, 1))
    g = np.tile([1., 0.], (len(rows), 1))
    return p, g


def test_bound_rows_validate_against_cache_and_reject_store_id_confusion(bound):
    contract, _, _ = bound
    p, g = arrays(contract)
    owner = np.empty(len(p), dtype=int)
    spectra = np.empty(len(p), dtype=int)
    keys = np.empty(len(g), dtype=object)
    molecules = np.empty(len(g), dtype=int)
    dev = np.empty(len(g), dtype=bool)
    for r in contract.gate + contract.calibration:
        i = r['validation_row']
        ids = r['eligible_calibration_npz_rows']
        owner[ids] = i
        spectra[ids] = r['eligible_store_spectrum_indices']
        keys[i], molecules[i], dev[i] = r['metric_key'], r['mol_id'], r['split'] == 'gate'
    data = dict(owner=owner, spectra=spectra, metric_keys=keys, mol_ids=molecules, development=dev)
    contract.validate_cache(**data)
    data['spectra'] = np.arange(len(p))
    with pytest.raises(ValueError, match='identity/row/order'):
        contract.validate_cache(**data)


def test_source_and_contract_bytes_fail_closed(bound):
    _, path, root = bound
    digest = file_digest(path)
    (root / 'cache.bin').write_bytes(b'changed')
    with pytest.raises(ValueError, match='source digest'):
        load_contract(path, expected_sha256=digest, source_root=root)
    with pytest.raises(ValueError, match='contract digest'):
        load_contract(path, expected_sha256='0' * 64, source_root=root)


def test_modified_bound_table_cannot_pass_digest(bound):
    _, path, root = bound
    doc = json.loads(path.read_text())
    doc['gate'][0]['first3_calibration_npz_rows'].reverse()
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='table digest'):
        load_contract(path, expected_sha256=file_digest(path), source_root=root)


def test_rebound_digest_still_rejects_changed_acquisition_order(bound):
    _, path, root = bound
    doc = json.loads(path.read_text())
    doc['gate'][0]['first3_calibration_npz_rows'].reverse()
    doc['digests']['gate_with_strata_canonical_json_sha256'] = canonical_digest(doc['gate'])
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='ordering'):
        load_contract(path, expected_sha256=file_digest(path), source_root=root)


def test_calibration_uses_all_acquisitions_equal_identity_weight_not_gate(bound):
    contract, _, _ = bound
    p, g = arrays(contract)
    row = next(r for r in contract.calibration if r['eligible_acquisition_count'] > 3)
    ids = row['eligible_calibration_npz_rows']
    p[ids[-1]] = [-1, 0]
    # One final acquisition affects its identity mean, even beyond first-three.
    expected = 2 / len(ids) / 458
    assert contract.calibration_loss(p, g) == pytest.approx(expected)
    for r in contract.gate:
        p[r['eligible_calibration_npz_rows']] = [-1, 0]
    assert contract.calibration_loss(p, g) == pytest.approx(expected)
    assert expected != pytest.approx(2 / 10322)


def test_ema_checkpoint_selection_earliest_exact_tie_and_order(bound):
    contract, _, _ = bound
    p, g = arrays(contract)
    worse = -p
    assert contract.select_checkpoint([(1, True, worse), (2, True, p), (3, True, p)], g, expected_epochs=3) == (2, 0)
    with pytest.raises(ValueError, match='ordered'):
        contract.select_checkpoint([(1, True, p)], g, expected_epochs=2)
    with pytest.raises(ValueError, match='EMA'):
        contract.select_checkpoint([(1, False, p)], g, expected_epochs=1)
    with pytest.raises(ValueError, match='ordered'):
        contract.select_checkpoint([(2, True, p)], g, expected_epochs=2)


def test_latent_mean_of_adapted_outputs_differs_from_mean_angular(bound):
    contract, _, _ = bound
    p, g = arrays(contract)
    row = next(r for r in contract.gate if r['eligible_acquisition_count'] >= 4)
    ids = row['first3_calibration_npz_rows']
    p[ids] = [[1, 0], [0, 1], [0, 1]]
    # The fourth and later acquisitions do not enter this operator.
    p[row['eligible_calibration_npz_rows'][3:]] = [-1, 0]
    rows, errors = contract.latent_errors(p, g)
    i = [r['metric_key'] for r in rows].index(row['metric_key'])
    assert len(rows) == 428
    assert errors[i] == pytest.approx(1 - 1 / np.sqrt(5))
    assert errors[i] != pytest.approx(2 / 3)
    with pytest.raises(ValueError, match='complete bound'):
        contract.latent_errors(p[:-1], g)


def outcomes(contract):
    return {r['qid']: {'status': 'ok' if r['eligible_acquisition_count'] else 'unsupported',
                      'truth_key': r['metric_key'], 'retained128_keys': [], 'retained512_keys': []}
            for r in contract.gate}


def test_decoded_all_identity_denominator_and_failed_misses(bound):
    contract, _, _ = bound
    data = outcomes(contract)
    row = next(r for r in contract.gate if r['eligible_acquisition_count'])
    data[row['qid']]['retained128_keys'] = [row['metric_key']]
    data[row['qid']]['retained512_keys'] = [row['metric_key']]
    reach = contract.decoded_reach(data)
    assert reach.shape == (436, 2)
    assert reach.mean(axis=0) == pytest.approx([1 / 436, 1 / 436])
    data[row['qid']]['status'] = 'failed'
    with pytest.raises(ValueError, match='explicit misses'):
        contract.decoded_reach(data)
    data[row['qid']]['retained128_keys'] = []
    data[row['qid']]['retained512_keys'] = []
    assert not contract.decoded_reach(data).any()
    del data[row['qid']]
    with pytest.raises(ValueError, match='complete fixed'):
        contract.decoded_reach(data)


def test_futility_uses_only_exact_fixed150_and_stops_at_tie(bound):
    contract, _, _ = bound
    screen = contract.document['prospective_futility']['ordered']
    ids = {r['qid'] for r in screen}
    u = {qid: out for qid, out in outcomes(contract).items() if qid in ids}
    a = {qid: dict(out) for qid, out in u.items()}
    supported = [r for r in screen if u[r['qid']]['status'] == 'ok']
    first, second = supported[:2]
    a[first['qid']]['retained512_keys'] = [first['metric_key']]
    a[first['qid']]['retained128_keys'] = [first['metric_key']]
    assert len(a) == len(u) == 150
    assert contract.futility(u, a) == dict(rescues=1, losses=0, net=1, stop=False, denominator=150)
    u[second['qid']]['retained128_keys'] = [second['metric_key']]
    u[second['qid']]['retained512_keys'] = [second['metric_key']]
    assert contract.futility(u, a)['stop']
    assert contract.futility(u, a)['net'] == 0
    missing = dict(a)
    missing.pop(first['qid'])
    with pytest.raises(ValueError, match='complete fixed population'):
        contract.futility(u, missing)
    with pytest.raises(ValueError, match='complete fixed population'):
        contract.futility(outcomes(contract), a)
    wrong = {qid: dict(out) for qid, out in a.items()}
    wrong[first['qid']]['truth_key'] = 'another truth'
    with pytest.raises(ValueError, match='invalid bound'):
        contract.futility(u, wrong)


def test_bootstrap_exact_draw_order_shared_columns_and_stratum_counts():
    rows = [dict(validation_row=i, metric_key=str(i), reporting_stratum=s)
            for i, s in enumerate(['other', 'e180-containing', 'other'])]
    values = np.array([[0., 0.], [10., 20.], [2., 4.]])
    result = paired_intervals(rows, values)
    rng = np.random.Generator(np.random.PCG64(0))
    samples = []
    for _ in range(10000):
        # Lexicographic strata: singleton e180 must consume a draw too.
        e = np.array([1])[rng.integers(0, 1, size=1)]
        o = np.array([0, 2])[rng.integers(0, 2, size=2)]
        samples.append(values[np.r_[e, o]].mean(axis=0))
    expected = np.quantile(samples, [.025, .975], axis=0, method='linear')
    assert np.array_equal(result['lower'], expected[0])
    assert np.array_equal(result['upper'], expected[1])
    assert result['lower'][1] == 2 * result['lower'][0]
    assert result['pass']
    assert not paired_intervals(rows, np.zeros((3, 1)))['pass']


def test_full_decoded_gate_rejects_unsupported_success_and_requires_both_budgets(bound):
    contract, _, _ = bound
    u = np.zeros((436, 2))
    a = np.ones((436, 2))
    unsupported = [i for i, r in enumerate(contract.gate) if not r['eligible_acquisition_count']]
    with pytest.raises(ValueError, match='unsupported'):
        contract.decoded_gate(u, a, u)
    a[unsupported] = 0
    a[:, 0] = 0  # Big-budget success alone cannot pass.
    assert not contract.decoded_gate(u, a, u)['pass']


@pytest.fixture
def registry_fixture(tmp_path):
    from casmi.denovo.alignment_selection import verify_source_registry
    specs = [('measured_alignment_preparation', 100, None), ('g2_proof', 108, 'sources'),
             ('condition_original', 136, 'hashes'), ('old_decoder_diagnostic', 138, 'hashes')]
    packets = []
    for name, count, key in specs:
        folder = tmp_path / name
        folder.mkdir()
        hashes = {}
        for i in range(count):
            source = folder / f'{i}.py'
            source.write_text(f'# test source {name} {i}\n')
            hashes[source.name] = file_digest(source)
        manifest = tmp_path / (name + '.json')
        manifest.write_text(json.dumps(hashes if key is None else {key: hashes}))
        packets.append(dict(name=name, source_count=count, source_root=name,
                            source_manifest=dict(path=manifest.name, actual_sha256=file_digest(manifest)),
                            verified_source_sha256=hashes, source_mismatches=[],
                            all_recorded_source_bytes_match=True))
    path = tmp_path / 'registry.json'
    path.write_text(json.dumps({'source_packets': packets}))
    return path, tmp_path, verify_source_registry


def test_registry_rehashes_all482_not_stale_booleans(registry_fixture):
    path, root, verify = registry_fixture
    digest = file_digest(path)
    result = verify(path, expected_sha256=digest, source_root=root)
    assert result['verified_source_count'] == 482
    assert len(result['packets']) == 4
    (root / 'g2_proof/0.py').write_text('# tampered\n')
    with pytest.raises(ValueError, match='source digest differs'):
        verify(path, expected_sha256=digest, source_root=root)


def test_registry_missing_source_and_wrong_registry_digest(registry_fixture):
    path, root, verify = registry_fixture
    digest = file_digest(path)
    (root / 'condition_original/0.py').unlink()
    with pytest.raises(ValueError, match='source digest differs'):
        verify(path, expected_sha256=digest, source_root=root)
    with pytest.raises(ValueError, match='registry digest'):
        verify(path, expected_sha256='0' * 64, source_root=root)


def test_registry_rejects_map_mismatch_even_when_registry_rebound(registry_fixture):
    path, root, verify = registry_fixture
    doc = json.loads(path.read_text())
    doc['source_packets'][0]['verified_source_sha256']['0.py'] = '0' * 64
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='hash map differs'):
        verify(path, expected_sha256=file_digest(path), source_root=root)


def test_registry_rejects_copy_symlink_escape(registry_fixture, tmp_path_factory):
    path, root, verify = registry_fixture
    copy = root / 'g2_proof/0.py'
    outside = tmp_path_factory.mktemp('outside') / '0.py'
    outside.write_bytes(copy.read_bytes())
    copy.unlink()
    copy.symlink_to(outside)
    with pytest.raises(ValueError, match='invalid source binding'):
        verify(path, expected_sha256=file_digest(path), source_root=root)
