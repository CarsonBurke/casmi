"""Freeze a small complete hard-rival mechanism task, without cache selection.

The parent population remains immutable. Chemistry misses are built only for this
intentional population. All candidate/acquisition support is shared by treatments.
Run preparation through the shared CPU queue.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import polars as pl

from casmi.action_evidence.data import sha256, write_json
from casmi.chem import parse_formula


def order(identity: str) -> str:
    return hashlib.sha256(('action-mechanism-v1:' + identity).encode()).hexdigest()


def select(queries: pl.DataFrame, candidates: pl.DataFrame, libraries: list[str],
           train_budget: int = 1024, heldout_per_cell: int = 16) -> tuple[pl.DataFrame, dict]:
    if train_budget < 1 or heldout_per_cell < 2 or heldout_per_cell % 2:
        raise ValueError('positive training budget and even heldout cell budget >=2 required')
    counts = candidates.filter(pl.col('metric_key').is_not_null()).group_by('query_id').agg(
        pl.col('metric_key').n_unique().alias('k'))
    positive = set(candidates.filter(pl.col('origin') == 'supervised_training_positive')['query_id'])
    train = queries.filter(pl.col('split') == 'train').join(counts, on='query_id')
    train = train.filter((pl.col('k') >= 2) & pl.col('query_id').is_in(sorted(positive)))
    strata = defaultdict(list)
    for row in train.iter_rows(named=True):
        spectra = row['spectra']
        if not spectra or any(i < 0 or i >= len(libraries) for i in spectra):
            raise ValueError('training acquisition positions invalid')
        source_counts = Counter(libraries[i] for i in spectra)
        dominant = sorted(source_counts, key=lambda source: (-source_counts[source], source))[0]
        acquisitions = '1-4' if len(spectra) <= 4 else '5-8' if len(spectra) <= 8 else '9+'
        heavy = sum(n for element, n in parse_formula(row['formula']).items() if element != 'H')
        size = '<20' if heavy < 20 else '20-39' if heavy < 40 else '40+'
        rivals = '1-3' if row['k'] <= 4 else '4-8'
        stratum = '|'.join((dominant, acquisitions, size, rivals))
        strata[stratum].append((order(row['truth_key']), row['query_id']))
    if sum(map(len, strata.values())) < train_budget:
        raise ValueError('insufficient eligible identities for complete declared training task')
    # Deliberately balance source/acquisition/size/rival strata, then hash within
    # each stratum. This is an engineered mechanism task, not corpus weighting.
    queues = {s: sorted(rows) for s, rows in strata.items()}
    chosen, cursor = [], 0
    while len(chosen) < train_budget:
        for stratum in sorted(queues):
            if cursor < len(queues[stratum]) and len(chosen) < train_budget:
                chosen.append((queues[stratum][cursor][1], stratum))
        cursor += 1
    selected = {qid: {'selection_stratum': s, 'evaluation_role': 'train'} for qid, s in chosen}
    heldout = queries.filter(pl.col('split') != 'train')
    for cell in sorted(heldout['cell'].unique()):
        rows = heldout.filter(pl.col('cell') == cell).to_dicts()
        if len(rows) < heldout_per_cell:
            raise ValueError('insufficient heldout queries in cell ' + cell)
        rows.sort(key=lambda row: (order(row['query_id']), row['query_id']))
        for index, row in enumerate(rows[:heldout_per_cell]):
            selected[row['query_id']] = {'selection_stratum': cell,
                'evaluation_role': 'dev' if index < heldout_per_cell // 2 else 'test'}
    metadata = pl.DataFrame([{'query_id': qid, **fields} for qid, fields in selected.items()])
    result = queries.join(metadata, on='query_id', validate='1:1').sort('query_id')
    kept, omitted = [], []
    for row in result.iter_rows(named=True):
        spectra = row['spectra']
        positions = (set(sorted(spectra, key=lambda i: (order(f"{row['query_id']}:spectrum:{i}"), i))[:4])
                  if row['split'] == 'train' else set(spectra))
        kept.append([i for i in spectra if i in positions])
        omitted.append([i for i in spectra if i not in positions])
    result = result.with_columns(pl.col('spectra').alias('parent_spectra'),
        pl.Series('spectra', kept, dtype=pl.List(pl.Int64)),
        pl.Series('omitted_spectra', omitted, dtype=pl.List(pl.Int64)))
    return result, {'eligible_training_identities': train.height,
                    'training_strata_eligible': {s: len(rows) for s, rows in sorted(strata.items())},
                    'training_strata_selected': dict(Counter(s for _, s in chosen)),
                    'heldout_selection': 'qid hash within each cell, independent of truth presence/cache coverage',
                    'training_selection': 'balanced source/acquisition/heavy-atom/rival-count strata; metric-key hash within stratum'}


def prepare(parent: Path, meta: Path, out: Path, train_budget: int = 1024,
            heldout_per_cell: int = 16) -> dict:
    parent, meta, out = (p.resolve() for p in (parent, meta, out))
    if out.exists() or out.parent != parent.parent:
        raise ValueError('new sibling task destination required')
    manifest_path = parent / 'manifest.json'
    manifest_bytes = manifest_path.read_bytes()
    upstream = json.loads(manifest_bytes)
    paths = [manifest_path, meta, Path(__file__).resolve(),
             *(parent / name for name in upstream['outputs'])]
    sources = {str(p): sha256(p) for p in paths}
    if sources[str(manifest_path)] != hashlib.sha256(manifest_bytes).hexdigest():
        raise ValueError('parent changed while loading')
    if sources[str(meta)] != upstream['sources'].get(str(meta)):
        raise ValueError('acquisition metadata differs from parent binding')
    for name, expected in upstream['outputs'].items():
        if sources[str(parent / name)] != expected:
            raise ValueError('parent payload differs: ' + name)
    queries = pl.read_parquet(parent / 'queries.parquet')
    candidates = pl.read_parquet(parent / 'candidates.parquet')
    selected, selection = select(queries, candidates, pl.read_parquet(meta, columns=['lib'])['lib'].to_list(),
                                 train_budget, heldout_per_cell)
    support = candidates.join(selected.select('query_id'), on='query_id', how='semi')
    stage = out.with_name(out.name + f'.pending-{os.getpid()}')
    stage.mkdir(parents=False, exist_ok=False)
    selected.write_parquet(stage / 'queries.parquet')
    support.write_parquet(stage / 'candidates.parquet')
    molecules = pl.DataFrame({'smiles': sorted(set(support['smiles']))})
    molecules.write_parquet(stage / 'molecules.parquet')
    train = selected.filter(pl.col('split') == 'train')
    report = {**upstream, **selection, 'schema': 'action-evidence-population-v1',
        'parent_manifest': str(manifest_path), 'parent_manifest_sha256': sources[str(manifest_path)],
        'sources': {**upstream['sources'], **sources}, 'train_queries': train.height,
        'training_identity_budget': train_budget, 'evaluation_queries': selected.height - train.height,
        'parent_eligible_training_identities': upstream.get('eligible_training_identities'),
        'parent_training_queries': upstream['train_queries'],
        'training_population': 'intentional balanced source/acquisition/size/rival-count subset '
            'of the frozen parent training identities; metric-key hash within strata; '
            'at most4 preselected acquisitions per identity; matched fixed8-epoch recipe',
        'candidate_rows': support.height, 'molecules': molecules.height,
        'selected_training_acquisitions': sum(len(s) for s in train['spectra']),
        'training_acquisition_windows': sum((len(s) + 3) // 4 for s in train['spectra']),
        'selection': 'intentional-small-complete-mechanism-task',
        'all_selected_query_candidates_retained': True,
        'all_evaluation_acquisitions_retained': True,
        'training_acquisition_recipe': 'at most4 positions per identity selected by fixed '
            'query-id/spectrum-position SHA256 order before outcomes; all parent and omitted positions recorded',
        'selected_training_parent_acquisitions': sum(len(s) for s in train['parent_spectra']),
        'selected_training_omitted_acquisitions': sum(len(s) for s in train['omitted_spectra']),
        'cache_coverage_used_for_selection': False, 'evaluation_truth_inserted': False,
        'evaluation_roles': selected.filter(pl.col('split') != 'train').group_by(
            ['cell', 'evaluation_role']).len().sort(['cell', 'evaluation_role']).to_dicts(),
        'matched_arms': ['relational', 'no-pairwise-bias', 'correspondence-broken'],
        'claim_scope': 'small stratified same-formula fixed-list mechanism discrimination with '
                       'at most4 frozen training acquisitions per identity and full evaluation acquisitions; '
                       'parent encoder/exposure conditions retained; not full-corpus or leaderboard evidence',
        'outputs': {name: sha256(stage / name) for name in upstream['outputs']}}
    if 'pre_normalization_training_candidate_keys' in report:
        report['parent_pre_normalization_training_candidate_keys'] = report.pop(
            'pre_normalization_training_candidate_keys')
    report['training_candidate_metric_keys'] = support.filter(
        pl.col('query_id').str.starts_with('train:'))['metric_key'].drop_nulls().n_unique()
    report['normalization_role'] = 'already normalized immutable parent payload; no new normalization pass'
    if any(sha256(Path(path)) != expected for path, expected in sources.items()):
        raise ValueError('task source changed before publication')
    write_json(stage / 'manifest.json', report)
    stage.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'meta', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--train-identities', type=int, default=1024)
    parser.add_argument('--heldout-per-cell', type=int, default=16)
    args = parser.parse_args()
    report = prepare(args.parent, args.meta, args.out, args.train_identities, args.heldout_per_cell)
    print(json.dumps({key: report[key] for key in ('train_queries', 'evaluation_queries',
        'candidate_rows', 'molecules', 'training_acquisition_windows', 'claim_scope')}, indent=2))


if __name__ == '__main__':
    main()
