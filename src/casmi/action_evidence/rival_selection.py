"""Source-bound training-only rival views from already measured forward scalars.

No chemistry generation, neural imports, scoring, or evaluation selection occurs.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

IDENTITY = ['query_id', 'metric_key', 'smiles', 'acquisition_index', 'spectrum_position']
_PRODUCER_PATH = Path(__file__).resolve()
_PRODUCER_BYTES = _PRODUCER_PATH.read_bytes()
_PRODUCER_SHA256 = hashlib.sha256(_PRODUCER_BYTES).hexdigest()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def scalar_mean(values, support):
    """CPU FP32 <=4-occurrence windows, FP64 cross-window count weighting."""
    total, count = 0., 0
    for start in range(0, len(values), 4):
        valid = support[start:start + 4]
        n = int(valid.sum())
        if n:
            ll = np.where(valid, values[start:start + 4], 0).astype(np.float32)
            score = np.sum(ll * (valid.astype(np.float32) / np.float32(n)), dtype=np.float32)
            total += float(score) * n
            count += n
    return total / count if count else None


def select(queries, candidates, predictions, requested_rivals, policy='score-hard', require_full_count=True):
    if requested_rivals < 1 or policy not in {'score-hard', 'original'}:
        raise ValueError('positive rival count and declared policy required')
    qmap = {q['query_id']: q for q in queries}
    if len(qmap) != len(queries):
        raise ValueError('duplicate query identity')
    groups = {qid: [] for qid in qmap}
    expected = set()
    for row in candidates:
        if row['query_id'] not in qmap or row['metric_key'] is None:
            raise ValueError('candidate has missing query/metric identity')
        groups[row['query_id']].append(row)
        for i, spec in enumerate(qmap[row['query_id']]['spectra']):
            key = (row['query_id'], row['metric_key'], row['smiles'], i, spec)
            if key in expected:
                raise ValueError('duplicate exact candidate/acquisition identity')
            expected.add(key)
    measured = {}
    for row in predictions:
        key = tuple(row[k] for k in IDENTITY)
        if key in measured:
            raise ValueError('duplicate scalar occurrence')
        ll = row['spec_ll']
        if (row['supported'] and (ll is None or not np.isfinite(ll))
                or not row['supported'] and ll is not None and not np.isnan(ll)):
            raise ValueError('scalar finite/support contract differs')
        if row['supported'] and abs(ll) > np.finfo(np.float32).max:
            raise ValueError('native scalar is not representable in FP32')
        measured[key] = row
    if set(measured) != expected:
        raise ValueError('scalar candidate/acquisition coverage differs')
    eval_keys = {q['truth_key'] for q in queries if q['split'] != 'train'}
    selected, diagnostics, expansion = [], [], []
    ready, reordered, set_changes = True, 0, 0
    for query in queries:
        if query['split'] != 'train':
            continue
        distinct = {}
        for row in groups[query['query_id']]:
            if row['metric_key'] in eval_keys:
                raise ValueError('training candidate overlaps an evaluation truth identity')
            distinct.setdefault(row['metric_key'], row)
        truth = distinct.get(query['truth_key'])
        if truth is None:
            raise ValueError('existing supervised truth is missing; insertion is forbidden')
        scores, supported_counts = {}, {}
        for key, row in distinct.items():
            occurrences = [measured[(query['query_id'], key, row['smiles'], i, spec)]
                           for i, spec in enumerate(query['spectra'])]
            support = np.array([r['supported'] for r in occurrences], bool)
            scores[key] = scalar_mean(np.array([r['spec_ll'] if r['supported'] else 0
                                               for r in occurrences], np.float32), support)
            supported_counts[key] = int(support.sum())
        rivals = [k for k in distinct if k != query['truth_key']]
        unsupported = [k for k in distinct if scores[k] is None]
        ordered = (sorted(rivals, key=lambda k: (scores[k] is None, -(scores[k] or 0.), k))
                   if policy == 'score-hard' else rivals)
        # An unrankable scalar is retained for diagnosis, never silently removed.
        chosen = ordered[:requested_rivals] if not unsupported else ordered
        shortage = max(0, requested_rivals - len(rivals))
        blocked = bool(unsupported or (require_full_count and shortage))
        ready &= not blocked
        reordered += chosen != rivals[:len(chosen)]
        set_changes += set(chosen) != set(rivals)
        selected.extend([truth, *(distinct[k] for k in chosen)])
        true_score = scores[query['truth_key']]
        ahead = (sum(scores[k] is not None and (-scores[k], k) < (-true_score, query['truth_key'])
                     for k in rivals) if true_score is not None else None)
        diagnostics.append({'query_id': query['query_id'], 'available_distinct_rivals': len(rivals),
            'selected_rivals': len(chosen), 'requested_rivals': requested_rivals, 'shortage': shortage,
            'unsupported_metric_keys': unsupported, 'truth_score': true_score,
            'rivals_ranked_ahead_of_truth': ahead,
            'best_rival_minus_truth': (max(scores[k] for k in rivals if scores[k] is not None) - true_score
                if true_score is not None and any(scores[k] is not None for k in rivals) else None),
            'candidate_support_occurrences': supported_counts,
            'ordered_selected_metric_keys': [query['truth_key'], *chosen], 'ready': not blocked})
        if blocked:
            expansion.append({'query_id': query['query_id'], 'needed_distinct_eligible_rivals': requested_rivals,
                'available_distinct_rivals': len(rivals), 'additional_distinct_rivals_needed': shortage,
                'unsupported_metric_keys': unsupported})
    return selected, diagnostics, expansion, {'ready': ready, 'training_queries': len(diagnostics),
        'reorder_only': set_changes == 0, 'candidate_set_changed_queries': set_changes,
        'ordering_changed_queries': reordered, 'queries_short_of_requested_count': sum(d['shortage'] > 0 for d in diagnostics),
        'queries_with_rivals_ahead_of_truth': sum((d['rivals_ranked_ahead_of_truth'] or 0) > 0 for d in diagnostics)}


def _atomic_json(path, value):
    pending = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.pending')
    try:
        with pending.open('x') as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def prepare(packet, baseline, out, requested_rivals=8, policy='score-hard', require_full_count=True):
    packet, baseline, out = (Path(p).resolve() for p in (packet, baseline, out))
    if out.exists() or out.is_relative_to(packet) or out.is_relative_to(baseline):
        raise ValueError('new external training-view directory required')
    files = [packet / 'manifest.json', baseline / 'complete.json', baseline / 'per_acquisition.parquet', Path(__file__)]
    packet_bytes, baseline_bytes = files[0].read_bytes(), files[1].read_bytes()
    manifest, marker = json.loads(packet_bytes), json.loads(baseline_bytes)
    files.extend(packet / name for name in manifest['outputs'])
    sources = {str(p.resolve()): digest(p) for p in files}
    if (sources[str(files[0])] != hashlib.sha256(packet_bytes).hexdigest()
            or sources[str(files[1])] != hashlib.sha256(baseline_bytes).hexdigest()
            or sources[str(_PRODUCER_PATH)] != _PRODUCER_SHA256):
        raise ValueError('packet/scalar marker changed while loading')
    if (marker.get('schema') != 'action-full-fragment-baseline-v1'
            or marker['packet_sha256'] != sources[str(packet / 'manifest.json')]
            or marker['outputs'] != {'per_acquisition.parquet': sources[str(baseline / 'per_acquisition.parquet')]}
            or marker.get('fragment_scope') != 'all raw MolStore fragments; no action 128-fragment cap'
            or not isinstance(marker.get('checkpoint_sha256'), str) or len(marker['checkpoint_sha256']) != 64):
        raise ValueError('scalar prediction provenance differs')
    int(marker['checkpoint_sha256'], 16)
    for name, expected in manifest['outputs'].items():
        if sources[str(packet / name)] != expected:
            raise ValueError('parent packet payload differs')
    if not require_full_count and requested_rivals != manifest['negative_count']:
        raise ValueError('existing-budget mode must equal the original declared rival cap')
    queries = pl.read_parquet(packet / 'queries.parquet').to_dicts()
    predictions = pl.read_parquet(baseline / 'per_acquisition.parquet').to_dicts()
    molecules = pl.read_parquet(packet / 'molecules.parquet')['smiles'].to_list()
    if len(set(molecules)) != len(molecules) or any(
            not 0 <= p['molecule_index'] < len(molecules) or molecules[p['molecule_index']] != p['smiles']
            for p in predictions):
        raise ValueError('scalar molecule index/exact spelling differs')
    rows, diagnostics, expansion, stats = select(queries,
        pl.read_parquet(packet / 'candidates.parquet').to_dicts(),
        predictions,
        requested_rivals, policy, require_full_count)
    stage = out.with_name(out.name + f'.pending-{uuid.uuid4().hex}')
    stage.mkdir(parents=True, exist_ok=False)
    (stage / 'source').mkdir()
    (stage / 'source/rival_selection.py').write_bytes(_PRODUCER_BYTES)
    if digest(stage / 'source/rival_selection.py') != _PRODUCER_SHA256:
        raise ValueError('retained producer bytes differ from executing source snapshot')
    pl.DataFrame(rows).write_parquet(stage / 'training_candidates.parquet')
    _atomic_json(stage / 'diagnostics.json', diagnostics)
    _atomic_json(stage / 'expansion_requests.json', expansion)
    retained_sources = {p: h for p, h in sources.items() if p != str(_PRODUCER_PATH)}
    retained_sources[str(out / 'source/rival_selection.py')] = _PRODUCER_SHA256
    view = {'schema': 'action-training-rival-view-v1', 'ready': stats['ready'], 'stats': stats,
        'training_execution_authorized': False, 'model_execution_authorized': False,
        'policy': policy, 'requested_rivals': requested_rivals, 'require_full_count': require_full_count,
        'count_semantics': 'exact requested count required' if require_full_count else 'up-to-original-budget; shortages retained',
        'parent_packet': str(packet), 'parent_manifest_sha256': sources[str(packet / 'manifest.json')],
        'baseline': str(baseline), 'baseline_complete_sha256': sources[str(baseline / 'complete.json')],
        'scalar_checkpoint_sha256': marker['checkpoint_sha256'], 'upstream_prediction_provenance': marker,
        'evaluation_population': 'unchanged parent queries/candidates; this view contains training rows only',
        'expansion_contract': 'Distinct normalized same-formula allowed-source rivals, excluding every evaluation '
            'truth/equivalent, with complete exact(query,metric_key,SMILES,ordered acquisition index,spectrum position) '
            'native LL/support predictions from the declared frozen checkpoint; duplicates/truth aliases do not fill shortages.',
        'numeric_scope': 'CPU FP32 four-occurrence means and FP64 cross-window counts; no CPU neural model; '
            'near-tie ordering may differ from another reduction implementation; metric-key ties ascending',
        'quality_scope': 'readiness only; retaining all rivals merely permutes a softmax listwise objective and cannot establish uplift',
        'source_verification_scope': 'directly consumed files rehashed pre/post; upstream scalar dependency hashes '
            'are preserved transitively in the complete marker, not all re-read',
        'parent_eligibility_scope': 'no new corpus admission; inherits approved parent formula/source/exclusion '
            'provenance. Expanded pools require their own allowed-source and normalized-identity validation.',
        'producer_snapshot': {'path': str(out / 'source/rival_selection.py'), 'sha256': _PRODUCER_SHA256,
            'executing_original_path': str(_PRODUCER_PATH), 'original_bytes_checked_pre_and_post': True},
        'sources': retained_sources, 'outputs': {p.relative_to(stage).as_posix(): digest(p)
                                                for p in stage.rglob('*') if p.is_file()}}
    if any(digest(p) != expected for p, expected in sources.items()):
        raise ValueError('view source changed before publication')
    _atomic_json(stage / 'manifest.json', view)
    out.mkdir(exist_ok=False)
    for file in stage.rglob('*'):
        if file.is_file() and file != stage / 'manifest.json':
            target = out / file.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(file, target)
    os.link(stage / 'manifest.json', out / 'manifest.json')  # Complete marker last.
    for file in stage.rglob('*'):
        if file.is_file():
            file.unlink()
    (stage / 'source').rmdir()
    stage.rmdir()
    return view


@dataclass(frozen=True)
class TrainingView:
    groups: dict
    stats: dict
    ready: bool
    _binding: dict

    @property
    def binding(self):
        return json.loads(json.dumps(self._binding))

    def verify(self):
        verify_training_view_binding(self._binding)

    @classmethod
    def load(cls, view_path, packet, baseline=None):
        folder = Path(view_path).resolve()
        marker = folder / 'manifest.json' if folder.is_dir() else folder
        marker_bytes = marker.read_bytes()
        value = json.loads(marker_bytes)
        if (value['schema'] != 'action-training-rival-view-v1' or not value['ready']
                or value['parent_packet'] != str(Path(packet).resolve())
                or baseline is not None and value['baseline'] != str(Path(baseline).resolve())):
            raise ValueError('view is incomplete or belongs to a different packet/baseline')
        binding = {'path': str(marker), 'manifest_sha256': hashlib.sha256(marker_bytes).hexdigest(),
            'packet_path': value['parent_packet'], 'baseline_path': value['baseline'],
            'policy': value['policy'], 'requested_rivals': value['requested_rivals']}
        verify_training_view_binding(binding)
        queries = pl.read_parquet(Path(packet) / 'queries.parquet').to_dicts()
        parent = json.loads((Path(packet) / 'manifest.json').read_text())
        if not value['require_full_count'] and value['requested_rivals'] != parent['negative_count']:
            raise ValueError('existing-budget view differs from parent cap')
        expected, _, _, stats = select(queries,
            pl.read_parquet(Path(packet) / 'candidates.parquet').to_dicts(),
            pl.read_parquet(Path(value['baseline']) / 'per_acquisition.parquet').to_dicts(),
            value['requested_rivals'], value['policy'], value['require_full_count'])
        actual = pl.read_parquet(marker.parent / 'training_candidates.parquet')
        if not stats['ready'] or stats != value['stats'] or not actual.equals(pl.DataFrame(expected)):
            raise ValueError('training view does not reproduce the declared frozen selection policy')
        groups = {q['query_id']: [] for q in queries if q['split'] == 'train'}
        for row in actual.to_dicts():
            if row['query_id'] not in groups:
                raise ValueError('view attempts to change evaluation or unknown queries')
            groups[row['query_id']].append(row)
        for query in queries:
            if query['split'] == 'train':
                keys = [r['metric_key'] for r in groups[query['query_id']]]
                if keys.count(query['truth_key']) != 1 or len(keys) != len(set(keys)):
                    raise ValueError('view truth/identity preservation differs')
                if len(keys) > parent['negative_count'] + 1:
                    raise ValueError('view exceeds parent candidate padding capacity')
        verify_training_view_binding(binding)
        return cls(groups, value['stats'], True, binding)


def verify_training_view_binding(binding):
    marker = Path(binding['path'])
    if digest(marker) != binding['manifest_sha256']:
        raise ValueError('training view manifest changed')
    value = json.loads(marker.read_text())
    if (not value['ready'] or value['parent_packet'] != binding['packet_path']
            or value['baseline'] != binding['baseline_path'] or value['policy'] != binding['policy']
            or value['requested_rivals'] != binding['requested_rivals']):
        raise ValueError('training view binding differs or is incomplete')
    files = {**value['sources'], **{str(marker.parent / name): h for name, h in value['outputs'].items()}}
    if any(digest(p) != h for p, h in files.items()) or digest(marker) != binding['manifest_sha256']:
        raise ValueError('training view source/output changed')
