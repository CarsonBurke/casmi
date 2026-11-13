"""Paired readouts on shared queries (CPU, seconds): per arm n, hits, best-Tanimoto, and paired deltas
with query-bootstrap 90% intervals. DiffMS arms use only queries that ran with status ok; unsupported
acquisitions or elements are reported separately as protocol misses; cancelled queries are excluded.

    python scripts/denovo_compare/paired.py   # -> paired.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

OUT = Path(__file__).resolve().parents[2] / 'data/tmp/denovo_compare_20261108'
RNG = np.random.default_rng(0)


def boot(x: np.ndarray, n: int = 10000) -> list[float]:
    if len(x) == 0:
        return [float('nan')] * 3
    m = x[RNG.integers(len(x), size=(n, len(x)))].mean(1)
    return [float(x.mean()), float(np.quantile(m, .05)), float(np.quantile(m, .95))]


def main():
    pq = pl.read_parquet(OUT / 'per_query.parquet')
    outc = pl.read_parquet(OUT / 'outcomes.parquet')
    ran = {}
    for m in ('diffms_msg', 'diffms_canopus'):
        o = outc.filter(pl.col('method') == m, pl.col('budget').is_null())
        ran[m] = set(o.filter(pl.col('status') == 'ok')['qid'].to_list())
        ran[m + '_1000'] = set(o.filter(pl.col('draws') >= 1000)['qid'].to_list())
    wide = {}
    for (m, k), g in pq.group_by('method', 'budget'):
        wide[f'{m}@{k}'] = {r['qid']: (r['hit'], r['best_tani']) for r in g.iter_rows(named=True)}
    res = {'arms': {}, 'paired': {}}

    def arm(name, qids):
        d = wide[name]
        h = np.array([d[q][0] for q in qids], float)
        t = np.array([d[q][1] for q in qids], float)
        return {'n': len(qids), 'hits': int(h.sum()), 'best_tani_mean': float(t.mean()) if len(t) else None,
                'best_tani_median': float(np.median(t)) if len(t) else None,
                'share_ge_0.7': float((t >= .7).mean()) if len(t) else None,
                'share_ge_0.8': float((t >= .8).mean()) if len(t) else None}

    def pair(a, b, qids, label):
        qa = sorted(qids)
        ha = np.array([wide[a][q][0] for q in qa], float); hb = np.array([wide[b][q][0] for q in qa], float)
        ta = np.array([wide[a][q][1] for q in qa]); tb = np.array([wide[b][q][1] for q in qa])
        res['paired'][label] = {'n': len(qa), 'hits_a': int(ha.sum()), 'hits_b': int(hb.sum()),
                                'only_a': int(((ha == 1) & (hb == 0)).sum()), 'only_b': int(((hb == 1) & (ha == 0)).sum()),
                                'best_tani_delta_b_minus_a_mean_90ci': boot(tb - ta)}

    panel = pl.read_parquet(OUT / 'panel.parquet')
    for pname, col in (('A', 'in_a'), ('B', 'in_b')):
        all_q = panel.filter(pl.col(col))['qid'].to_list()
        for name in sorted(w for w in wide if not w.startswith('diffms')):
            res['arms'][f'{pname}:{name}'] = arm(name, all_q)
        pair('v13@100', 'edit_gen@100', all_q, f'{pname}: v13@100 vs edit_gen@100')
        pair('v13@1000', 'edit_gen@1000', all_q, f'{pname}: v13@1000 vs edit_gen@1000')
        pair('v13@100', 'v13@1000', all_q, f'{pname}: v13@100 vs v13@1000')
        for m in ('diffms_msg', 'diffms_canopus'):
            qd = [q for q in all_q if q in ran[m]]
            if not qd:
                continue
            res['arms'][f'{pname}:{m}@100 (ran)'] = arm(f'{m}@100', qd)
            for other in ('v13@100', 'edit_gen@100', 'edit_chim@100'):
                pair(f'{m}@100', other, qd, f'{pname}: {m}@100 vs {other} (DiffMS-run queries)')
            q1 = [q for q in all_q if q in ran[m + '_1000']]
            if q1:
                res['arms'][f'{pname}:{m}@1000 (ran)'] = arm(f'{m}@1000', q1)
                pair(f'{m}@100', f'{m}@1000', q1, f'{pname}: {m}@100 vs @1000 (1000-draw subset)')
                pair(f'{m}@1000', 'v13@1000', q1, f'{pname}: {m}@1000 vs v13@1000 (1000-draw subset)')
    # all DiffMS-run queries pooled across panels (unique)
    for m in ('diffms_msg', 'diffms_canopus'):
        qd = sorted(ran[m] & set(panel['qid'].to_list()))
        res['arms'][f'pooled:{m}@100 (ran)'] = arm(f'{m}@100', qd)
        for other in ('v13@100', 'edit_gen@100', 'edit_chim@100', 'v13@1000', 'edit_gen@1000'):
            pair(f'{m}@100', other, qd, f'pooled: {m}@100 vs {other}')
        q1 = sorted(ran[m + '_1000'] & set(panel['qid'].to_list()))
        if q1:
            res['arms'][f'pooled:{m}@1000 (ran)'] = arm(f'{m}@1000', q1)
            pair(f'{m}@100', f'{m}@1000', q1, f'pooled: {m}@100 vs @1000')
            pair(f'{m}@1000', 'v13@1000', q1, f'pooled: {m}@1000 vs v13@1000')
            pair(f'{m}@1000', 'edit_gen@1000', q1, f'pooled: {m}@1000 vs edit_gen@1000')
    # validity and cost
    val = {}
    for m in ('diffms_msg', 'diffms_canopus', 'v13'):
        o = outc.filter(pl.col('method') == m)
        val[m] = {'valid_exact_formula_by_budget': {str(k): float(g['valid_exact_formula'].drop_nulls().mean())
                                                    for (k,), g in o.group_by('budget') if g['valid_exact_formula'].drop_nulls().len()},
                  'seconds_mean': float(o['seconds'].drop_nulls().mean()) if o['seconds'].drop_nulls().len() else None,
                  'seconds_first_mean': float(o['seconds_first'].drop_nulls().mean()) if 'seconds_first' in o.columns and o['seconds_first'].drop_nulls().len() else None,
                  'status': dict(o.filter(pl.col('budget').is_null()).group_by('status').len().iter_rows())}
    res['validity_cost'] = val
    (OUT / 'paired.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
