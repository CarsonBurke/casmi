"""Model-free numerical operators for the 2026-10-14 alignment contract.

This does not wire the trainer, certify training provenance, or authorize execution.
Call ``load_contract`` with an independently bound digest before using cached data.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode()).hexdigest()


def verify_sources(root: Path, bindings: dict[str, str]) -> None:
    """Verify every supplied binding; missing files and incomplete hashes fail closed."""
    if not bindings:
        raise ValueError('source bindings required')
    root = root.resolve()
    for name, expected in bindings.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or len(expected) != 64:
            raise ValueError('invalid source binding')
        if not path.is_file() or file_digest(path) != expected:
            raise ValueError(f'source digest differs: {name}')


def verify_source_registry(path: Path, *, expected_sha256: str, source_root: Path) -> dict:
    """Rehash the four recovered packets, not runtime imports or predictions.

    The independently bound registry digest and every manifest/copy are required.
    Recorded audit booleans are checked but never substitute for current bytes.
    """
    if len(expected_sha256) != 64 or not path.is_file() or file_digest(path) != expected_sha256:
        raise ValueError('source registry digest differs')
    registry = json.loads(path.read_text())
    packets = registry['source_packets']
    expected = {'measured_alignment_preparation': (100, None),
                'g2_proof': (108, 'sources'),
                'condition_original': (136, 'hashes'),
                'old_decoder_diagnostic': (138, 'hashes')}
    if len(packets) != 4 or {p['name'] for p in packets} != set(expected):
        raise ValueError('exact four historical source packets required')
    root = source_root.resolve()
    summary = {}
    for packet in packets:
        name = packet['name']
        count, map_key = expected[name]
        if (packet['source_count'] != count or
                packet['all_recorded_source_bytes_match'] is not True or packet['source_mismatches'] != []):
            raise ValueError('source packet audit/count differs')
        manifest = packet['source_manifest']
        verify_sources(root, {manifest['path']: manifest['actual_sha256']})
        content = json.loads((root / manifest['path']).read_text())
        hashes = content if map_key is None else content[map_key]
        if len(hashes) != count or hashes != packet['verified_source_sha256']:
            raise ValueError('source manifest hash map differs')
        packet_root = (root / packet['source_root']).resolve()
        if not packet_root.is_relative_to(root) or not packet_root.is_dir():
            raise ValueError('source packet root escapes or is missing')
        verify_sources(packet_root, hashes)
        summary[name] = {'source_count': count,
                         'source_manifest_sha256': manifest['actual_sha256'],
                         'source_map_sha256': canonical_digest(hashes)}
    return {'registry_sha256': expected_sha256, 'verified_source_count': 482,
            'packets': summary}


def _indices(values):
    a = np.asarray(values)
    if a.ndim != 1 or (len(a) and (a.dtype.kind not in 'iu' or np.any(a < 0))):
        raise ValueError('nonnegative integer row indices required')
    return a.astype(np.int64)


def _unit(array):
    a = np.asarray(array, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all() or not np.allclose(
            np.linalg.norm(a, axis=1), 1, atol=1e-5, rtol=1e-5):
        raise ValueError('finite unit vectors required')
    return a


def _validate_rows(rows, split):
    if not rows:
        raise ValueError('nonempty bound population required')
    for field in ('metric_key', 'validation_row', 'mol_id'):
        values = [r[field] for r in rows]
        if len(set(values)) != len(values):
            raise ValueError(f'duplicate {field}')
    if [r['validation_row'] for r in rows] != sorted(r['validation_row'] for r in rows):
        raise ValueError('population must retain ascending validation row order')
    seen = set()
    for r in rows:
        ids = _indices(r['eligible_calibration_npz_rows'])
        spectra = _indices(r['eligible_store_spectrum_indices'])
        if (r['split'] != split or not r['metric_key'] or
                r['reporting_stratum'] not in ('e180-containing', 'other') or
                len(ids) != r['eligible_acquisition_count'] or len(spectra) != len(ids) or
                (len(ids) > 1 and (np.any(np.diff(ids) <= 0) or np.any(np.diff(spectra) <= 0))) or
                r['first3_calibration_npz_rows'] != ids[:3].tolist() or
                r['first3_store_spectrum_indices'] != spectra[:3].tolist() or
                seen.intersection(ids.tolist())):
            raise ValueError('bound identity/acquisition ordering differs')
        seen.update(ids.tolist())


@dataclass(frozen=True)
class SelectionContract:
    document: dict
    sha256: str

    @property
    def gate(self):
        return self.document['gate']

    @property
    def calibration(self):
        return self.document['calibration_selection']

    def validate_cache(self, *, owner, spectra, metric_keys, mol_ids, development):
        """Check original row ownership/order against bound validation metadata.

        Inputs must come from the source files verified by ``load_contract``;
        this check does not certify arbitrary replacement arrays' provenance.
        """
        owner, spectra = _indices(owner), _indices(spectra)
        keys, molecules, dev = map(np.asarray, (metric_keys, mol_ids, development))
        rows = self.gate + self.calibration
        if (len(owner) != len(spectra) or keys.ndim != 1 or molecules.shape != keys.shape or
                dev.shape != keys.shape or dev.dtype.kind != 'b' or
                len(keys) != len(rows) or sorted(r['validation_row'] for r in rows) != list(range(len(rows))) or
                len(owner) != sum(r['eligible_acquisition_count'] for r in rows) or
                (len(owner) and owner.max() >= len(keys))):
            raise ValueError('cache population differs')
        for r in rows:
            i = r['validation_row']
            found = np.flatnonzero(owner == i)
            if (keys[i] != r['metric_key'] or molecules[i] != r['mol_id'] or
                    bool(dev[i]) != (r['split'] == 'gate') or
                    found.tolist() != r['eligible_calibration_npz_rows'] or
                    spectra[found].tolist() != r['eligible_store_spectrum_indices']):
                raise ValueError('cache identity/row/order differs')

    def _vectors(self, predictions, targets):
        p, g = _unit(predictions), _unit(targets)
        rows = self.gate + self.calibration
        if (len(p) != sum(r['eligible_acquisition_count'] for r in rows) or
                len(g) != len(rows) or p.shape[1] != g.shape[1]):
            raise ValueError('complete bound prediction/target shapes required')
        return p, g

    def calibration_loss(self, predictions, targets):
        """Per-acquisition angular, then equal-identity mean; unsupported undefined."""
        p, g = self._vectors(predictions, targets)
        values = []
        for r in self.calibration:
            ids = r['eligible_calibration_npz_rows']
            if ids:
                values.append(np.mean(1 - p[ids] @ g[r['validation_row']]))
        if not values:
            raise ValueError('no eligible calibration identities')
        return float(np.mean(values))

    def select_checkpoint(self, checkpoints, targets, *, expected_epochs: int):
        """Return (epoch, loss) from complete per-epoch EMA outputs, earliest tie.

        Each item is (positive epoch, is_ema, per-acquisition unit outputs).
        A missing/reordered epoch is rejected rather than silently selecting a prefix.
        """
        records = list(checkpoints)
        if (type(expected_epochs) is not int or expected_epochs < 1 or
                [x[0] for x in records] != list(range(1, expected_epochs + 1))):
            raise ValueError('complete ordered per-epoch checkpoint sequence required')
        best = None
        for epoch, is_ema, predictions in records:
            if is_ema is not True:
                raise ValueError('checkpoint selection requires EMA outputs')
            score = self.calibration_loss(predictions, targets)
            if best is None or score < best[1]:
                best = (epoch, score)
        return best

    def latent_errors(self, predictions, targets):
        """Fixed supported gate rows: normalize mean of adapted first-three outputs."""
        p, g = self._vectors(predictions, targets)
        rows, errors = [], []
        for r in self.gate:
            ids = r['first3_calibration_npz_rows']
            if not ids:
                continue
            mean = p[ids].mean(axis=0)
            norm = np.linalg.norm(mean)
            if not norm > 0:
                raise ValueError('undefined normalized acquisition mean')
            rows.append(r)
            errors.append(1 - (mean / norm) @ g[r['validation_row']])
        return rows, np.asarray(errors, dtype=np.float64)

    def decoded_reach(self, outcomes):
        """All gate rows, both budgets, explicit statuses; failed/unsupported are misses.

        Outcomes map qid to {status, truth_key, retained128_keys, retained512_keys}.
        Truth-key checks prevent accidental evaluation against another manifest.
        """
        return self._decoded_reach(self.gate, outcomes)

    @staticmethod
    def _decoded_reach(rows, outcomes):
        if set(outcomes) != {r['qid'] for r in rows}:
            raise ValueError('complete fixed population outcomes required')
        result = []
        for r in rows:
            out = outcomes[r['qid']]
            status = out['status']
            small, large = out['retained128_keys'], out['retained512_keys']
            if (status not in ('ok', 'failed', 'unsupported') or out['truth_key'] != r['metric_key'] or
                    len(small) > 128 or len(large) > 512 or len(set(small)) != len(small) or
                    len(set(large)) != len(large) or small != large[:128] or
                    any(not isinstance(k, str) or not k for k in large)):
                raise ValueError('invalid bound decoded outcome')
            if (not r['eligible_acquisition_count'] and status != 'unsupported') or (status != 'ok' and large):
                raise ValueError('unsupported/failed cases must be explicit misses')
            result.append([status == 'ok' and r['metric_key'] in keys for keys in (small, large)])
        return np.asarray(result, dtype=np.float64)

    def latent_gate(self, unadapted, adapted, formula, targets):
        rows, u = self.latent_errors(unadapted, targets)
        _, a = self.latent_errors(adapted, targets)
        _, f = self.latent_errors(formula, targets)
        return paired_intervals(rows, np.column_stack((u - a, f - a)))

    def decoded_gate(self, unadapted, adapted, formula):
        u, a, f = [_reach(x, len(self.gate)) for x in (unadapted, adapted, formula)]
        unsupported = [i for i, r in enumerate(self.gate) if not r['eligible_acquisition_count']]
        if any(np.any(x[unsupported]) for x in (u, a, f)):
            raise ValueError('fixed unsupported identities must remain misses')
        return paired_intervals(self.gate, np.column_stack((a - u, a - f)))

    def futility(self, unadapted_outcomes, adapted_outcomes):
        """Evaluate only the exact frozen150, with no outcomes for the other286.

        Both inputs use the decoded outcome schema and must contain exactly the
        screen's qids, including its unsupported identity as an explicit miss.
        """
        by_key = {r['metric_key']: r for r in self.gate}
        rows = [by_key[r['metric_key']] for r in self.document['prospective_futility']['ordered']]
        u = self._decoded_reach(rows, unadapted_outcomes)
        a = self._decoded_reach(rows, adapted_outcomes)
        delta = a[:, 1] - u[:, 1]
        rescues, losses = int(np.sum(delta > 0)), int(np.sum(delta < 0))
        return {'rescues': rescues, 'losses': losses, 'net': rescues - losses,
                'stop': rescues <= losses, 'denominator': len(rows)}


def _reach(array, count):
    a = np.asarray(array, dtype=np.float64)
    if a.shape != (count, 2) or not np.isin(a, [0, 1]).all() or np.any(a[:, 0] > a[:, 1]):
        raise ValueError('fixed identity by retained128/512 binary reach required')
    return a


def load_contract(path: Path, *, expected_sha256: str, source_root: Path) -> SelectionContract:
    """Verify selection bytes, table digests, fixed ordering and every source file.

    The expected selection digest must be bound by the caller's recipe. This
    verifies historical inputs, not the missing future execution packet.
    """
    if len(expected_sha256) != 64 or file_digest(path) != expected_sha256:
        raise ValueError('selection contract digest differs')
    doc = json.loads(path.read_text())
    for name, digest_name in (
            ('gate', 'gate_with_strata_canonical_json_sha256'),
            ('calibration_selection', 'calibration_selection_with_strata_canonical_json_sha256'),
            ('prospective_futility', 'prospective_futility_canonical_json_sha256')):
        if canonical_digest(doc[name]) != doc['digests'][digest_name]:
            raise ValueError(f'contract table digest differs: {name}')
    gate, calibration = doc['gate'], doc['calibration_selection']
    _validate_rows(gate, 'gate')
    _validate_rows(calibration, 'calibration_selection')
    for field in ('metric_key', 'validation_row', 'mol_id'):
        if {r[field] for r in gate}.intersection(r[field] for r in calibration):
            raise ValueError('selection/gate identities overlap')
    if [r['qid'] for r in gate] != list(range(len(gate))):
        raise ValueError('gate qid order differs')
    for name, rows in (('gate', gate), ('calibration_selection', calibration)):
        actual = {'all': len(rows), 'eligible': sum(bool(r['eligible_acquisition_count']) for r in rows),
                  'missing': sum(not r['eligible_acquisition_count'] for r in rows),
                  'acquisitions': sum(r['eligible_acquisition_count'] for r in rows),
                  'first3_acquisitions': sum(len(r['first3_calibration_npz_rows']) for r in rows)}
        if actual != doc['counts'][name]:
            raise ValueError('declared population counts differ')
    all_rows = gate + calibration
    all_acquisitions = [i for r in all_rows for i in r['eligible_calibration_npz_rows']]
    if (sorted(r['validation_row'] for r in all_rows) != list(range(len(all_rows))) or
            sorted(all_acquisitions) != list(range(len(all_acquisitions)))):
        raise ValueError('complete disjoint bound cache rows required')
    if (doc['counts']['gate']['all'] != 436 or doc['counts']['gate']['eligible'] != 428 or
            doc['counts']['calibration_selection']['all'] != 464 or
            doc['counts']['calibration_selection']['eligible'] != 458):
        raise ValueError('historical contract populations differ')
    futility = doc['prospective_futility']
    order = sorted(gate, key=lambda r: (hashlib.sha256(
        ('casmi-measured-alignment-futility-v1\n' + r['metric_key']).encode()).hexdigest(), r['metric_key']))
    if len(futility['ordered']) != 150 or [r['metric_key'] for r in futility['ordered']] != [r['metric_key'] for r in order[:150]]:
        raise ValueError('fixed150 ordering differs')
    for item in futility['ordered']:
        bound = next(r for r in gate if r['metric_key'] == item['metric_key'])
        if any(item[k] != bound[k] for k in ('qid', 'validation_row', 'mol_id')):
            raise ValueError('futility identity differs')
    selected = {r['metric_key'] for r in futility['ordered']}
    remaining = [{k: r[k] for k in ('qid', 'validation_row', 'mol_id', 'metric_key')}
                 for r in gate if r['metric_key'] not in selected]
    eligible = sum(bool(r['eligible_acquisition_count']) for r in gate if r['metric_key'] in selected)
    if (futility['remaining_gate_in_original_order'] != remaining or
            futility['final_denominator'] != 436 or
            doc['counts']['prospective_futility'] != {'all': 150, 'eligible': eligible, 'missing': 150 - eligible}):
        raise ValueError('futility remainder/counts differ')
    if doc['bootstrap_design']['replicates'] != 10000:
        raise ValueError('unsupported bootstrap design')
    verify_sources(source_root, doc['source_files'])
    return SelectionContract(doc, expected_sha256)


def paired_intervals(rows, differences):
    """Exact shared PCG64(0) stratified 10k paired bootstrap for one population.

    Columns hold every contrast/budget; positive differences denote improvement.
    Returns means, percentile limits and a joint all-lower-bounds-positive gate.
    Population rows must be in ascending validation_row order.
    """
    values = np.asarray(differences, dtype=np.float64)
    if (values.ndim != 2 or values.shape[0] != len(rows) or not len(rows) or
            not values.shape[1] or not np.isfinite(values).all() or
            [r['validation_row'] for r in rows] != sorted(r['validation_row'] for r in rows) or
            len({r['metric_key'] for r in rows}) != len(rows) or
            len({r['validation_row'] for r in rows}) != len(rows)):
        raise ValueError('aligned finite identity differences required')
    labels = np.asarray([r['reporting_stratum'] for r in rows])
    if not set(labels).issubset({'e180-containing', 'other'}):
        raise ValueError('unknown reporting stratum')
    groups = [np.flatnonzero(labels == s) for s in sorted(set(labels))]
    rng = np.random.Generator(np.random.PCG64(0))
    samples = np.empty((10000, values.shape[1]), dtype=np.float64)
    for i in range(10000):
        ids = np.concatenate([g[rng.integers(0, len(g), size=len(g))] for g in groups])
        samples[i] = values[ids].mean(axis=0)
    interval = np.quantile(samples, [.025, .975], axis=0, method='linear')
    return {'mean': values.mean(axis=0), 'lower': interval[0], 'upper': interval[1],
            'pass': bool(np.all(interval[0] > 0))}
