"""Matched-budget readouts for DiffMS / v13 / edit proposals on the two panels (project venv, CPU).

    python scripts/denovo_compare/evaluate.py proposals   # -> proposals.parquet (all methods, ranked, keyed)
    python scripts/denovo_compare/evaluate.py report      # -> results.json, per_query.parquet, results.md

Identity = competition metric_key. Oracle formula for every method: DiffMS/v13 are given the truth formula
(heavy atoms fixed); edit rows are restricted to it. Native orders:
  diffms_<bundle>@K  first K draws -> valid connected -> exact formula -> full-InChI frequency (pinned
                     DiffMS K_ACC rule; ties by earliest draw) -> metric keys
  v13@K              top K of the 4096-draw + width-512 beam union, by sequence log probability
  edit_gen@K         top K generated/guided rows by production stage-1 rank_score
  edit_chim@K        top min(K, 299) chimera one-site rows by (seed rank, ik14)
Unsupported / failed queries remain in every denominator as misses with no proposals.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/tmp/denovo_compare_20261108'
BUDGETS = (100, 1000)


def chem_row(smiles: str):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi.chem import metric_key
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return smiles, False, None, None, None
    connected = len(Chem.GetMolFrags(mol)) == 1
    try:
        inchi = Chem.MolToInchi(mol) if connected else None
    except Exception:
        inchi = None
    return smiles, connected, CalcMolFormula(mol), metric_key(smiles) if connected else None, inchi


def chem_table(smiles: list[str], workers: int) -> dict[str, tuple]:
    uniq = sorted({s for s in smiles if s})
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(chem_row, uniq, chunksize=256))
    return {r[0]: r[1:] for r in rows}


def load_diffms(bundle: str, panel: pl.DataFrame, chem: dict | None, workers: int):
    d = OUT / 'diffms' / bundle / 'samples'
    acq = {a['qid']: a['status'] for a in json.loads((OUT / 'diffms/acquisitions.json').read_text())}
    recs = {}
    for qid in panel['qid'].to_list():
        f = d / f'{qid}.json'
        if f.exists():
            recs[qid] = json.loads(f.read_text())
        else:
            recs[qid] = {'status': 'unsupported_acquisition' if acq.get(str(qid)) != 'ok' else 'missing', 'smiles': []}
    return recs


def proposals(a):
    from casmi.chem import parse_formula
    panel = pl.read_parquet(OUT / 'panel.parquet')
    formula = dict(zip(panel['qid'].to_list(), panel['formula'].to_list()))
    rows, outcomes = [], []
    # DiffMS
    for bundle in a.bundles:
        recs = load_diffms(bundle, panel, None, a.workers)
        chem = chem_table([s for r in recs.values() for s in r.get('smiles', [])], a.workers)
        for qid, r in recs.items():
            outcomes.append({'qid': qid, 'method': f'diffms_{bundle}', 'status': r['status'],
                             'seconds_first': r.get('seconds_first'), 'seconds': r.get('seconds'),
                             'draws': len(r.get('smiles', []))})
            draws = r.get('smiles', [])
            for k in BUDGETS:
                if len(draws) < k:
                    continue
                sub = draws[:k]
                valid = [s for s in sub if s and chem[s][0]]
                exact = [s for s in valid if chem[s][2] and parse_formula(chem[s][1]) == parse_formula(formula[qid])]
                counts = Counter(chem[s][3] for s in exact)
                first = {}
                for s in exact:
                    first.setdefault(chem[s][3], s)
                order = sorted(first, key=lambda i: -counts[i])          # stable: earliest draw breaks ties
                seen = set()
                rank = 0
                for inchi in order:
                    s = first[inchi]
                    key = chem[s][2]
                    if key in seen:
                        continue
                    seen.add(key); rank += 1
                    rows.append({'qid': qid, 'method': f'diffms_{bundle}', 'budget': k, 'rank': rank, 'smiles': s,
                                 'metric_key': key, 'count': counts[inchi]})
                outcomes.append({'qid': qid, 'method': f'diffms_{bundle}', 'budget': k, 'status': r['status'],
                                 'valid_connected': len(valid) / k, 'valid_exact_formula': len(exact) / k,
                                 'draws': k})
    # v13
    v13 = OUT / 'v13'
    for qid in panel['qid'].to_list():
        f = v13 / f'{qid}.parquet'
        if not f.exists():
            outcomes.append({'qid': qid, 'method': 'v13', 'status': 'missing'}); continue
        rec = json.loads((v13 / f'{qid}.json').read_text())
        st = rec.get('stats', {}).get('sample', {})
        outcomes.append({'qid': qid, 'method': 'v13', 'status': 'ok' if rec['eligible'] else 'unsupported',
                         'seconds': rec['seconds'], 'draws': st.get('decoded', 0),
                         'valid_exact_formula': st['valid_formula'] / st['decoded'] if st.get('decoded') else None,
                         'complete': st['complete'] / st['decoded'] if st.get('decoded') else None})
        t = pl.read_parquet(f)
        for k in BUDGETS:
            for r in t.filter(pl.col('generator_rank') <= k).iter_rows(named=True):
                rows.append({'qid': qid, 'method': 'v13', 'budget': k, 'rank': r['generator_rank'], 'smiles': r['smiles'],
                             'metric_key': r['metric_key'], 'count': None})
    # edits
    gen = pl.read_parquet(OUT / 'edit_gen_proposals.parquet')
    gen_keys = chem_table(gen['smiles'].to_list(), a.workers)
    chim = pl.read_parquet(OUT / 'edit_chim_proposals.parquet')
    for name, t in (('edit_gen', gen), ('edit_chim', chim)):
        for k in BUDGETS:
            for r in t.filter(pl.col('rank') <= k).iter_rows(named=True):
                key = r.get('metric_key') if name == 'edit_chim' and r.get('metric_key') else gen_keys.get(r['smiles'], (None,) * 4)[2]
                if name == 'edit_chim' and key is None:
                    key = chem_row(r['smiles'])[3]
                rows.append({'qid': r['qid'], 'method': name, 'budget': k, 'rank': r['rank'], 'smiles': r['smiles'],
                             'metric_key': key, 'count': None,
                             **({'is_true_label': r['is_true']} if name == 'edit_gen' else {})})
        for qid in panel['qid'].to_list():
            outcomes.append({'qid': qid, 'method': name, 'status': 'ok', 'valid_exact_formula': 1.0})
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(OUT / 'proposals.parquet')
    pl.DataFrame(outcomes, infer_schema_length=None).write_parquet(OUT / 'outcomes.parquet')
    print('proposals', len(rows), 'outcomes', len(outcomes))


def report(a):
    from casmi.chem import morgan_fingerprints, tanimoto
    panel = pl.read_parquet(OUT / 'panel.parquet')
    props = pl.read_parquet(OUT / 'proposals.parquet')
    outc = pl.read_parquet(OUT / 'outcomes.parquet')
    truth = dict(zip(panel['qid'].to_list(), panel['truth_key'].to_list()))
    tfp = dict(zip(panel['qid'].to_list(), morgan_fingerprints(panel['truth_smiles'].to_list())))
    uniq = props['smiles'].unique().to_list()
    fp = dict(zip(uniq, morgan_fingerprints(uniq, workers=a.workers)))
    methods = props['method'].unique().sort().to_list()
    per_query = []
    for (method, k), g in props.group_by('method', 'budget'):
        by_q = {q: grp for (q,), grp in g.group_by('qid')}
        for qid in panel['qid'].to_list():
            grp = by_q.get(qid)
            if grp is None:
                per_query.append({'qid': qid, 'method': method, 'budget': k, 'n': 0, 'hit': False, 'truth_rank': None,
                                  'best_tani': 0.0})
                continue
            keys = grp['metric_key'].to_list()
            hit_ranks = [r for r, key in zip(grp['rank'].to_list(), keys) if key == truth[qid]]
            sims = tanimoto(tfp[qid][None], np.stack([fp[s] for s in grp['smiles'].to_list()]))[0]
            per_query.append({'qid': qid, 'method': method, 'budget': k, 'n': grp.height, 'hit': bool(hit_ranks),
                              'truth_rank': min(hit_ranks) if hit_ranks else None,
                              # a metric-key hit counts as 1.0 even if a tautomer drawing has another fp
                              'best_tani': 1.0 if hit_ranks else float(sims.max())})
    pq_ = pl.DataFrame(per_query).join(panel.select('qid', 'pool', 'in_a', 'in_b', 'wh', 'nearest_sim'), on='qid')
    pq_.write_parquet(OUT / 'per_query.parquet')
    # cost per method (GPU seconds per query, ok queries)
    results = {'panels': {}, 'cost': {}}
    for m in outc['method'].unique().to_list():
        o = outc.filter(pl.col('method') == m, pl.col('budget').is_null() if 'budget' in outc.columns else True)
        results['cost'][m] = {'mean_seconds': o['seconds'].drop_nulls().mean() if 'seconds' in o.columns else None,
                              'mean_seconds_first': o['seconds_first'].drop_nulls().mean() if 'seconds_first' in o.columns else None,
                              'status': dict(o.group_by('status').len().iter_rows())}
    for pname, col in (('A_novel', 'in_a'), ('B_standard', 'in_b')):
        sub = pq_.filter(pl.col(col))
        res = {}
        for (m, k), g in sub.group_by('method', 'budget'):
            bt = g['best_tani'].to_numpy()
            v = outc.filter(pl.col('method') == m, pl.col('qid').is_in(g['qid']))
            if 'budget' in v.columns and m.startswith('diffms'):
                v = v.filter(pl.col('budget') == k)
            res[f'{m}@{k}'] = {'n': g.height, 'hits': int(g['hit'].sum()), 'reach': float(g['hit'].mean()),
                               'hits_by_pool': dict(g.filter(pl.col('hit')).group_by('pool').len().iter_rows()),
                               'mean_unique_proposals': float(g['n'].mean()),
                               'best_tani_mean': float(bt.mean()), 'best_tani_median': float(np.median(bt)),
                               'best_tani_q25_q75': [float(np.quantile(bt, .25)), float(np.quantile(bt, .75))],
                               'share_ge_0.7': float((bt >= .7).mean()), 'share_ge_0.8': float((bt >= .8).mean()),
                               'valid_exact_formula': float(v['valid_exact_formula'].drop_nulls().mean())
                               if 'valid_exact_formula' in v.columns and v['valid_exact_formula'].drop_nulls().len() else None}
        results['panels'][pname] = dict(sorted(res.items()))
        # complementarity at the largest common budget
        hits = {m: set(sub.filter(pl.col('method') == m, pl.col('budget') == 1000, pl.col('hit'))['qid'].to_list())
                for m in methods}
        edit = hits.get('edit_gen', set()) | hits.get('edit_chim', set())
        results['panels'][pname]['_new_to_edit@1000'] = {m: sorted(h - edit) for m, h in hits.items() if not m.startswith('edit')}
    (OUT / 'results.json').write_text(json.dumps(results, indent=1, default=float) + '\n')
    print(json.dumps(results, indent=1, default=float))


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('proposals')
    s.add_argument('--bundles', nargs='+', default=['msg'])
    s.add_argument('--workers', type=int, default=8)
    r = sp.add_parser('report')
    r.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    {'proposals': proposals, 'report': report}[a.cmd](a)


if __name__ == '__main__':
    main()
