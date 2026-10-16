"""Freeze a complete oracle-formula hard-rival task from existing W1 retrieval.

Selection uses the original stage-1 score and declared formula, never truth keys or
truth presence. All original queries remain in the manifest. This is conditional
discrimination at a fixed candidate budget, not deployment or full-chain MRR.
Run data preparation through mlq.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

from casmi.chem import parse_formula
from casmi.queries import read_queries


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def formula_key(formula):
    return json.dumps(sorted(parse_formula(formula).items()), separators=(',', ':'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shortlist', 'ranked', 'queries', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--budget', type=int, default=32)
    args = parser.parse_args()
    if args.budget < 1 or args.out.exists():
        raise ValueError('positive fixed budget and new immutable destination required')
    sources = {str(p.resolve()): digest(p) for p in
               (args.shortlist, args.ranked, args.queries, Path(__file__))}
    queries = read_queries(args.queries).select('qid', 'formula')
    known = queries.with_columns(pl.col('formula').map_elements(
        formula_key, return_dtype=pl.String).alias('formula_key')).select('qid', 'formula_key')
    shortlist = pl.read_parquet(args.shortlist)
    if shortlist.select(pl.struct('qid', 'ik14').n_unique()).item() != len(shortlist):
        raise ValueError('original shortlist has duplicate candidate identities')
    scores = pl.scan_parquet(args.ranked).select('qid', 'ik14', 'rank_score').collect()
    selected = (shortlist.with_columns(pl.col('formula').map_elements(
        formula_key, return_dtype=pl.String).alias('formula_key'))
        .join(known, on=['qid', 'formula_key'], how='inner')
        .join(scores, on=['qid', 'ik14'], how='left', validate='1:1'))
    if selected['rank_score'].null_count() or not selected['rank_score'].is_finite().all():
        raise ValueError('eligible candidates lack finite frozen stage-1 scores')
    selected = (selected.sort(['qid', 'rank_score', 'ik14'], descending=[False, True, False])
                .group_by('qid', maintain_order=True).head(args.budget)
                .select(shortlist.columns))
    counts = queries.select('qid').join(selected.group_by('qid').len(), on='qid', how='left').fill_null(0)
    manifest = {'scope': f'oracle-formula W1 stage-1 top{args.budget} conditional discrimination',
                'budget': args.budget, 'score': 'rank_score', 'ties': 'ik14 ascending',
                'query_count': len(queries), 'candidate_rows': len(selected),
                'unique_smiles': selected['smiles'].n_unique(),
                'queries_with_no_candidates': counts.filter(pl.col('len') == 0)['qid'].to_list(),
                'all_query_ids': queries['qid'].to_list(), 'truth_used_for_selection': False,
                'evaluation_truth_inserted': False, 'sources': sources}
    for path, expected in sources.items():
        if digest(path) != expected:
            raise ValueError('source changed during preparation: ' + path)
    args.out.mkdir(parents=True, exist_ok=False)
    selected.write_parquet(args.out / 'candidates.parquet')
    counts.write_parquet(args.out / 'query_counts.parquet')
    manifest['outputs'] = {p.name: digest(p) for p in args.out.glob('*.parquet')}
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: v for k, v in manifest.items() if k not in ('all_query_ids', 'sources')}, indent=2))


if __name__ == '__main__':
    main()
