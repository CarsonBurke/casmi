"""Freeze the two comparison panels and every method's inputs (project venv, CPU, seconds).

Universe: all C3 eval queries (np, pub, e180); np has no truth below the threshold.
  A (novelty-capped): nearest allowed-DB structure (nearest_db.py; truth metric-key equivalents
    excluded) has Morgan r2/2048 Tanimoto < 0.6. If more than --max-a qualify, a salted-hash prefix.
  B (standard): salted-hash prefix of all np+pub C3 queries, same size as A (overlap with A allowed).
Order key: sha256('denovo-compare-20261108:' + truth metric key). Labels choose panel membership only.

Writes OUT/panel.parquet, OUT/v13_qids.json, OUT/diffms/{screen_inputs,acquisitions,runtime_inputs}.json.
DiffMS acquisition follows the frozen label-blind rule (qualify/acquisition_rule.json: lowest eligible
[M+H]+ positive high-res corpus row); queries without one stay in the denominator as unsupported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/tmp/denovo_compare_20261108'
PACKET = ROOT / 'data/tmp/diffms_compare_20261024'
SALT = 'denovo-compare-20261108:'


def order(key: str) -> str:
    return hashlib.sha256((SALT + key).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--max-a', type=int, default=100)
    p.add_argument('--threshold', type=float, default=0.65)
    a = p.parse_args()
    q = (pl.read_parquet(ROOT / 'data/splits/queries.parquet').with_row_index('qid')
         .with_columns(pl.col('qid').cast(pl.Int64)).filter(pl.col('cls') == 'C3'))
    near = pl.read_parquet(OUT / 'nearest/nearest.parquet').select('qid', 'nearest_sim', 'nearest_smiles', 'saturated')
    w = pl.read_parquet(ROOT / 'data/tmp/novelty_inverse_20261025/truth_novelty.parquet').select(
        pl.col('qid').cast(pl.Int64), 'wh', 'maxsim_train')
    b1 = pl.read_parquet(ROOT / 'data/tmp/v13/execution_root_v4/bench/b1.parquet').select(
        pl.col('qid').cast(pl.Int64), pl.col('eligible').alias('v13_eligible'), 'unsupported_reason')
    q = (q.join(near, on='qid', how='left').join(w, on='qid', how='left').join(b1, on='qid', how='left')
         .with_columns(order=pl.col('key').map_elements(order, return_dtype=pl.String)).sort('order'))
    if q['nearest_sim'].null_count():
        raise SystemExit('nearest similarity missing for some queries')
    novel = q.filter(pl.col('nearest_sim') < a.threshold)
    n_novel = novel.height
    panel_a = novel.head(a.max_a)
    # B: standard C3, pool-matched to A (same per-pool counts), salted-hash order within pool.
    counts = dict(panel_a.group_by('pool').len().iter_rows())
    panel_b = pl.concat([q.filter(pl.col('pool') == pool).head(n) for pool, n in counts.items()])
    panel = (q.filter(pl.col('qid').is_in(panel_a['qid'].implode()) | pl.col('qid').is_in(panel_b['qid'].implode()))
             .with_columns(in_a=pl.col('qid').is_in(panel_a['qid'].implode()), in_b=pl.col('qid').is_in(panel_b['qid'].implode()),
                           strict_06=pl.col('nearest_sim') < 0.6)
             .drop('order', 'spectra').rename({'key': 'truth_key', 'smiles': 'truth_smiles'}))
    spectra = q.select('qid', 'spectra', 'mass', 'formula')
    panel.write_parquet(OUT / 'panel.parquet')
    (OUT / 'v13_qids.json').write_text(json.dumps(sorted(panel['qid'].to_list())) + '\n')
    d = OUT / 'diffms'
    d.mkdir(exist_ok=True)
    screen = [{'qid': str(r['qid']), 'formula': r['formula'], 'spectrum_ids': sorted(r['spectra']),
               'acquisition_rule': 'lowest_eligible_corpus_row', 'molecular_mass': r['mass']}
              for r in spectra.filter(pl.col('qid').is_in(panel['qid'].implode())).sort('qid').iter_rows(named=True)]
    (d / 'screen_inputs.json').write_text(json.dumps(screen, indent=1) + '\n')
    subprocess.run([sys.executable, '-I', str(PACKET / 'qualify/select_acquisitions.py'),
                    '--inputs', str(d / 'screen_inputs.json'), '--rule', str(PACKET / 'qualify/acquisition_rule.json'),
                    '--corpus', str(ROOT / 'data/corpus/spectra.parquet'), '--output', str(d / 'acquisitions.json')],
                   check=True)
    acq = json.loads((d / 'acquisitions.json').read_text())
    runtime = [{'qid': x['qid'], 'formula': x['formula'], 'selected': x['selected']} for x in acq if x['status'] == 'ok']
    (d / 'runtime_inputs.json').write_text(json.dumps(runtime, indent=1) + '\n')
    summary = {'universe_np_pub_c3': q.height, 'novel_below_threshold': n_novel,
               'novel_by_pool': {k: int(v) for k, v in novel.group_by('pool').len().iter_rows()},
               'panel_a': panel_a.height, 'panel_b': panel_b.height, 'overlap': int((panel['in_a'] & panel['in_b']).sum()),
               'union': panel.height, 'diffms_acquisition_ok': len(runtime),
               'a_by_pool': {k: int(v) for k, v in panel_a.group_by('pool').len().iter_rows()},
               'b_by_pool': {k: int(v) for k, v in panel_b.group_by('pool').len().iter_rows()},
               'a_median_nearest': float(panel_a['nearest_sim'].median()),
               'b_median_nearest': float(panel_b['nearest_sim'].median()),
               'a_strict_below_0.6': int(panel_a.filter(pl.col('nearest_sim') < 0.6).height),
               'in_b1_bench': int(panel['v13_eligible'].is_not_null().sum())}
    (OUT / 'panel_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
