"""Does adding v13@1000 proposals to the served C3 pool raise MRR@25 under the production A3 stage-1 ranker?

Panel and proposals: `data/tmp/denovo_compare_20261108/` (REPORT.md). Work: `data/tmp/v13pool_20261108/`.
Every step runs under the frozen W1 tree (`PYTHONPATH=data/tmp/fcp_transfer_v3/w1_source/src`), the tree A3's
stage-1 fits, inverse scoring and analog features ran in (`data/tmp/w2_p1_20261022/common.sh`).

    v13pool.py formulas    # production (truth-free) conditioning formula per panel query
    v13pool.py rows        # v13@1000 rows, deduplicated against the pool -> new_rows.parquet     (CPU)
    (GPU) casmi.inverse.score --ckpt runs/inverse/v3_mined8x/best.pt --candidates new_rows.parquet
    v13pool.py analogs     # analog features of the new rows (casmi.analogs --reuse-analogs recipe) (CPU)
    v13pool.py stage1      # both arms through the A3 guided stage-1 boosters, query's own OOF fold (CPU)
    v13pool.py report      # MRR@25 etc. with paired query-bootstrap CIs                          (CPU)
  Stage 2 (A3 LightGBM ranker_mined8x_g_s2_env over each arm's own top-500 stage-1 shortlist):
    v13pool.py s2prep      # shortlists; rows lacking forward evidence; env prior of new rows      (CPU)
    (GPU) casmi.forward.score v2 --peaks on the missing rows, then `v13pool.py readout` (fold readouts, OOF)
    v13pool.py stage2      # A3 stage-2 boosters, query's OOF fold, shortlist lifted above the rest (CPU)
    v13pool.py report --stage stage2

Serving design measured (declared before any readout):
  unguided A3 stage 1 (ranker_mined8x_hn_nosid; on the eval, its stored OOF table) -> the formula of its
  top-ranked candidate conditions v13 (4096 draws + beam512, top 1000 by log probability) -> the products join
  the guided pool as new rows -> the guided A3 stage-1 ranker (ranker_mined8x_hn_nosid_g) ranks the union.
GPU budget rule (coordinator, 2026-11-08): the saved oracle-formula proposals are reused, never regenerated.
They equal the production proposals exactly where the production formula is the truth's (generation reads the
formula and qid-seeded draws only). Where the production formula is wrong, production v13 cannot reach the
truth (another formula is another mass); those queries get no v13 rows here, so their v13 truth gain is
correctly 0 but the displacement their wrong-formula rows would cause is not measured. Queries the oracle run
refused from truth-structure length/vocabulary (production cannot) also have no rows.

New rows get evidence as the guided chain gave its new rows: inverse v3_mined8x (GPU), analogs from the reused
query analog table, library evidence null (no new row is a library member), database flags false, priors 0.

Generator-kind encoding. The guided booster has never seen a row that is neither known, NP-generated nor guided
(0 such rows among the panel's 2.26M pool rows). Primary encoding `guided`: v13 rows enter as spectrum-guided
novel products (guided=1, generated=0, n_routes=0, NP/edit fields null, priors 0), the closest honest
category: both condition on database structures chosen through the query's spectrum. Guided-only fields get
truth-free analogs: guided_sim = max Morgan Tanimoto of the proposal to the query's top-5 unguided stage-1
candidates (a guided product's seed is chosen by that similarity and sits one edit from the product),
guided_routes = 1, guided_seed_literature = 0, guided_kind null (no edit happened; every real guided row has a
kind, so this one field stays out of joint support). Sensitivities: guided_kind in {attach, redox, move};
`none` (all generation flags 0, the literal encoding, out of joint support).

Truth: a v13 row is true when its metric key (W1 `casmi.chem.metric_key`) equals the truth's; pool rows keep
their stored is_true. Readout: per query, candidates deduplicated by metric key in score order (as a
submission), expected RR@25 over ties (`casmi.metric.expected_rr` definition). Queries without the truth score
0. Every panel query stays in its panel's denominator.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
CMP = ROOT / 'data/tmp/denovo_compare_20261108'
OUT = ROOT / 'data/tmp/v13pool_20261108'
E = ROOT / 'data/eval_v2g'
U = ROOT / 'data/eval_v2'
P1 = ROOT / 'data/tmp/w2_p1_20261022'
A3 = ROOT / 'data/tmp/a3_artifact_20261025'
U_STAGE1 = A3 / 'ranked_mined8x_hn_nosid.parquet'
G_STAGE1 = P1 / 'ranked_mined8x_hn_nosid_g.parquet'
G_RANKER = P1 / 'models/ranker_mined8x_hn_nosid_g'
INV_G = P1 / 'scores/inv_v3_mined8x_g.parquet'
LIB = U / 'scores/library_k.parquet'
ANA = E / 'scores/analogs_k.parquet'
NEW_INV = OUT / 'scores/new_inv_v3_mined8x.parquet'
NEW_ANA = OUT / 'scores/new_analogs_k.parquet'
S2_RANKER = A3 / 'models/ranker_mined8x_g_s2_env'
S2_STORED = A3 / 'ranked_mined8x_g_s2_env_fit.parquet'
A_SHORT = P1 / 'shortlist_mined8x_nosid_f.parquet'
FWD_U = P1 / 'scores/fwd_v2_pk_union.parquet'
PEAKS_U = P1 / 'peaks/fwd_v2_union'
READOUT = P1 / 'scores/fwd_v2_readout_mined8x.parquet'
READOUT_MODEL = P1 / 'models/readout_fwd_v2_mined8x_g.pt'
ENV_U = P1 / 'scores/envprior_union.parquet'
ENV_COUNTS = ROOT / 'data/tmp/v10_iso/envprior.npz'
FWD_MISS = OUT / 'scores/fwd_v2_pk_missing.parquet'
PEAKS_MISS = OUT / 'peaks/fwd_v2_missing'
TOP = 500
BUDGET = 1000
MAX_RANK = 25
ENCODINGS = ('guided', 'guided_attach', 'guided_redox', 'guided_move', 'none')
POOL_UNREAD = {'smiles', 'coconut_id', 'np_superclass', 'np_class', 'edit_name', 'lib_mol_id'}


def panel() -> pl.DataFrame:
    return pl.read_parquet(CMP / 'panel.parquet').with_columns(pl.col('qid').cast(pl.UInt32))


def top_rows(ranked: Path, pool: Path, qids: list[int], k: int) -> pl.DataFrame:
    r = pl.scan_parquet(ranked).filter(pl.col('qid').is_in(qids)).select('qid', 'ik14', 'rank_score')
    f = pl.scan_parquet(pool).filter(pl.col('qid').is_in(qids)).select('qid', 'ik14', 'formula', 'smiles')
    return (r.join(f, on=['qid', 'ik14']).collect()
            .sort(['qid', 'rank_score', 'ik14'], descending=[False, True, False]).group_by('qid', maintain_order=True).head(k))


# ---------------------------------------------------------------------------------------------------- formulas
def formulas(_):
    OUT.mkdir(parents=True, exist_ok=True)
    pn = panel()
    top = top_rows(U_STAGE1, U / 'pool.parquet', pn['qid'].to_list(), 1).select('qid', pl.col('formula').alias('prod_formula'))
    t = pn.select('qid', 'formula', 'pool', 'in_a', 'in_b').join(top, on='qid', how='left')
    assert t['prod_formula'].null_count() == 0
    recs = {q: json.loads((CMP / f'v13/{q}.json').read_text()) for q in t['qid'].to_list()}
    t = t.with_columns(oracle_eligible=pl.Series([recs[q]['eligible'] for q in t['qid'].to_list()]),
                       oracle_reason=pl.Series([recs[q].get('unsupported_reason') for q in t['qid'].to_list()], dtype=pl.String),
                       v13_seconds=pl.Series([recs[q]['seconds'] for q in t['qid'].to_list()]))
    t = t.with_columns(formula_ok=pl.col('formula') == pl.col('prod_formula'))
    t = t.with_columns(v13_used=pl.col('formula_ok') & pl.col('oracle_eligible'))
    t.write_parquet(OUT / 'formulas.parquet')
    print(f'production formula correct {int(t["formula_ok"].sum())}/{t.height}; v13 rows used for {int(t["v13_used"].sum())}')
    print(t.filter(~pl.col('v13_used')))


# ---------------------------------------------------------------------------------------------------- rows
def rows(a):
    from casmi.chem import metric_key, morgan_fingerprints, tanimoto
    from concurrent.futures import ProcessPoolExecutor
    pn = panel()
    f = pl.read_parquet(OUT / 'formulas.parquet')
    use = f.filter('v13_used')['qid'].to_list()
    v13 = pl.concat([pl.read_parquet(CMP / f'v13/{q}.parquet').filter(pl.col('generator_rank') <= BUDGET) for q in use])
    with ProcessPoolExecutor(a.workers) as ex:
        keys = list(ex.map(metric_key, v13['smiles'].to_list(), chunksize=256))
    v13 = v13.with_columns(key_w1=pl.Series(keys, dtype=pl.String))
    key_mismatch = int((v13['key_w1'] != v13['metric_key']).sum())
    truth = pn.select('qid', 'truth_key')
    v13 = v13.join(truth, on='qid').with_columns(is_true=pl.col('key_w1') == pl.col('truth_key'))
    qmass = pl.scan_parquet(E / 'pool.parquet').filter(pl.col('qid').is_in(use)).group_by('qid').agg(
        pl.col('query_mass').first()).collect()
    v13 = v13.join(qmass, on='qid').with_columns(ppm=(pl.col('mono') - pl.col('query_mass')) / pl.col('query_mass') * 1e6)
    n_all = v13.height
    v13 = v13.filter(pl.col('ppm').abs() <= 10)
    n_window = v13.height
    v13 = v13.sort('qid', 'generator_rank').unique(['qid', 'ik14'], keep='first', maintain_order=True)
    pool_keys = pl.scan_parquet(E / 'pool.parquet').filter(pl.col('qid').is_in(use)).select('qid', 'ik14', 'is_true').collect()
    overlap = v13.join(pool_keys, on=['qid', 'ik14'], how='inner', suffix='_pool')
    new = v13.join(pool_keys, on=['qid', 'ik14'], how='anti').sort('qid', 'ik14')
    # guided_sim analog: max Tanimoto to the query's top-5 unguided stage-1 candidates (guided.reference_smiles)
    refs = top_rows(U_STAGE1, U / 'pool.parquet', use, 5).select('qid', 'smiles')
    fp_new = morgan_fingerprints(new['smiles'].to_list(), a.workers)
    fp_ref = morgan_fingerprints(refs['smiles'].to_list())
    rq, nq = refs['qid'].to_numpy(), new['qid'].to_numpy()
    sim = np.zeros(new.height, np.float32)
    for q in np.unique(nq):
        m = nq == q
        sim[m] = tanimoto(fp_new[m], fp_ref[rq == q]).max(1)
    schema = pl.read_parquet_schema(E / 'pool.parquet')
    fill = {'in_pubchem': False, 'in_coconut': False, 'in_lotus': False, 'in_library': False, 'pc_n_cids': 0,
            'pc_literature': 0.0, 'pc_patents': 0.0, 'pc_synonyms': 0, 'pc_sids': 0, 'n_routes': 0,
            'generated': False, 'guided': True, 'guided_seed_literature': 0.0, 'guided_routes': 1}
    out = new.select('qid', 'ik14', 'smiles', 'formula', 'mono', 'is_true', 'query_mass').with_columns(
        guided_sim=pl.Series(sim))
    out = out.with_columns(
        *(pl.lit(fill.get(c), dtype=dt).alias(c) for c, dt in schema.items() if c not in out.columns),
    ).select([pl.col(c).cast(dt) for c, dt in schema.items()])
    out.write_parquet(OUT / 'new_rows.parquet')
    new.select('qid', 'ik14', 'metric_key', 'key_w1', 'generator_rank', 'generator_logp', 'generator_nearest_relative',
               'is_true').write_parquet(OUT / 'new_rows_meta.parquet')
    overlap.select('qid', 'ik14', 'generator_rank', 'is_true', 'is_true_pool').write_parquet(OUT / 'v13_in_pool.parquet')
    summary = {'queries_with_v13': len(use), 'proposals': n_all, 'key_mismatch_vs_saved': key_mismatch,
               'outside_10ppm': n_all - n_window, 'already_in_pool': overlap.height,
               'already_in_pool_true': int(overlap['is_true_pool'].sum()), 'new_rows': out.height,
               'new_true_rows': int(out['is_true'].sum()), 'new_true_queries': int(out.filter('is_true')['qid'].n_unique()),
               'label_disagreement_on_overlap': int((overlap['is_true'] != overlap['is_true_pool']).sum()),
               'guided_sim_quantiles': [float(np.quantile(sim, x)) for x in (.05, .25, .5, .75, .95)]}
    (OUT / 'rows.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


# ---------------------------------------------------------------------------------------------------- analogs
def analogs(a):
    import casmi.analogs as an
    from casmi.cache import FingerprintCache
    from casmi.chem import MORGAN_BITS, MORGAN_RADIUS, _morgan_bits_chunk
    cache = OUT / 'cache' / f'morgan{MORGAN_RADIUS}-{MORGAN_BITS}'
    an.morgan_cache = lambda: FingerprintCache(cache, _morgan_bits_chunk, val_dtype=None)  # private, not shared
    mol_smiles = pl.read_parquet(ROOT / 'data/corpus/structures.parquet', columns=['mol_id', 'smiles']).cast({'mol_id': pl.Int64})
    table = pl.read_parquet(U / 'analogs_k.parquet')
    if a.parity:  # recompute stored analog features for a sample of existing panel pool rows
        qids = panel()['qid'].to_list()[:12]
        cands = (pl.scan_parquet(E / 'pool.parquet').filter(pl.col('qid').is_in(qids)).select('qid', 'ik14', 'smiles')
                 .collect().sort('qid', 'ik14'))
        got = an.analog_features(cands, table, mol_smiles, a.workers)
        ref = pl.scan_parquet(ANA).filter(pl.col('qid').is_in(qids)).collect()
        j = got.join(ref, on=['qid', 'ik14'], suffix='_ref')
        d = {c: float((j[c] - j[f'{c}_ref']).abs().max() or 0.0) for c in an.FEATURES}
        nulls = {c: int((j[c].is_null() != j[f'{c}_ref'].is_null()).sum()) for c in an.FEATURES}
        print(json.dumps({'rows': j.height, 'max_abs_diff': d, 'null_mismatch': nulls}))
        return
    new = pl.read_parquet(OUT / 'new_rows.parquet', columns=['qid', 'ik14', 'smiles'])
    feats = an.analog_features(new, table, mol_smiles, a.workers)
    NEW_ANA.parent.mkdir(parents=True, exist_ok=True)
    feats.write_parquet(NEW_ANA)
    print(f'analog features: {feats.height}')


# ---------------------------------------------------------------------------------------------------- stage 1
def fold_map() -> dict[int, int]:
    from casmi.rank import query_folds
    uq = pl.scan_parquet(E / 'pool.parquet').select(pl.col('qid').unique()).collect()['qid'].sort().to_numpy()
    return dict(zip(uq.tolist(), query_folds(len(uq), 5, 0).tolist()))


def control_cands(qids: list[int]) -> pl.DataFrame:
    cols = [c for c in pl.read_parquet_schema(E / 'pool.parquet') if c not in POOL_UNREAD]
    c = pl.scan_parquet(E / 'pool.parquet').filter(pl.col('qid').is_in(qids)).select(cols)
    for t in (INV_G, LIB, ANA):
        c = c.join(pl.scan_parquet(t).filter(pl.col('qid').is_in(qids)), on=['qid', 'ik14'], how='left')
    return c.collect().with_columns(source=pl.lit('pool'))


def encode(new: pl.DataFrame, encoding: str) -> pl.DataFrame:
    if encoding == 'guided':
        return new
    if encoding.startswith('guided_'):
        return new.with_columns(guided_kind=pl.lit(encoding.split('_', 1)[1]))
    assert encoding == 'none'  # as a non-guided pool row: guided_sim/seed literature null, routes 0
    return new.with_columns(guided=pl.lit(False), guided_sim=pl.lit(None, pl.Float32),
                            guided_seed_literature=pl.lit(None, pl.Float64), guided_routes=pl.lit(0, pl.UInt32))


def score_oof(cands: pl.DataFrame, boosters, names: list[str], folds: dict[int, int]) -> np.ndarray:
    from casmi.rank import features
    x = features(cands)[0].select(names).to_numpy()
    f = np.array([folds[q] for q in cands['qid'].to_list()])
    out = np.empty(len(cands))
    for k, b in enumerate(boosters):
        m = f == k
        if m.any():
            out[m] = b.predict(x[m], num_threads=8)
    return out


def stage1(a):
    import lightgbm as lgb
    t0 = time.perf_counter()
    pn = panel()
    qids = pn['qid'].to_list()
    folds = fold_map()
    boosters = [lgb.Booster(model_file=str(G_RANKER / f'fold{i}.txt')) for i in range(5)]
    names = boosters[0].feature_name()
    ctrl = control_cands(qids).sort('qid', 'ik14')
    s = score_oof(ctrl, boosters, names, folds)
    ref = (pl.scan_parquet(G_STAGE1).filter(pl.col('qid').is_in(qids)).select('qid', 'ik14', 'rank_score').collect())
    j = ctrl.select('qid', 'ik14').with_columns(s=pl.Series(s)).join(ref, on=['qid', 'ik14'], how='left')
    parity = {'rows': j.height, 'missing_ref': int(j['rank_score'].null_count()),
              'max_abs_diff': float((j['s'] - j['rank_score']).abs().max())}
    print('control parity vs stored OOF', parity, flush=True)
    assert parity['missing_ref'] == 0 and parity['max_abs_diff'] < 1e-9, parity
    arms = {'control': ctrl.select('qid', 'ik14', 'is_true', 'source').with_columns(score=pl.Series(s))}
    new = pl.read_parquet(OUT / 'new_rows.parquet').drop([c for c in POOL_UNREAD if c != 'smiles']).drop('smiles')
    new = (new.join(pl.read_parquet(NEW_INV), on=['qid', 'ik14'], how='left')
           .join(pl.read_parquet(NEW_ANA), on=['qid', 'ik14'], how='left')
           .with_columns(source=pl.lit('v13')))
    assert new['joint_mean'].null_count() == 0, 'new rows without inverse scores'
    for enc in ENCODINGS:
        cands = pl.concat([ctrl, encode(new, enc)], how='diagonal_relaxed').sort('qid', 'ik14')
        cands = cands.select([*ctrl.columns])
        arms[enc] = cands.select('qid', 'ik14', 'is_true', 'source').with_columns(
            score=pl.Series(score_oof(cands, boosters, names, folds)))
        print(enc, f'{time.perf_counter() - t0:.0f}s', flush=True)
    (OUT / 'stage1').mkdir(exist_ok=True)
    for k, v in arms.items():
        v.write_parquet(OUT / f'stage1/{k}.parquet')
    (OUT / 'stage1/parity.json').write_text(json.dumps(parity) + '\n')


# ---------------------------------------------------------------------------------------------------- report
H = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, MAX_RANK + 1))])


def expected_rr(better: int, tied: int) -> float:
    lo, hi = min(better, MAX_RANK), min(better + tied + 1, MAX_RANK)
    return (H[hi] - H[lo]) / (tied + 1)


class Keys:
    """Metric keys of (qid, ik14) rows, computed on demand (pool rows: their stored SMILES)."""

    def __init__(self, workers: int):
        from casmi.chem import metric_key
        self.metric_key = metric_key
        self.workers = workers
        self.cache: dict[tuple[int, str], str | None] = {}
        self.smiles: dict[tuple[int, str], str] = {}

    def load_smiles(self, frame: pl.DataFrame):
        self.smiles.update({(q, k): s for q, k, s in frame.select('qid', 'ik14', 'smiles').iter_rows()})

    def get(self, pairs: list[tuple[int, str]]) -> list[str | None]:
        from concurrent.futures import ProcessPoolExecutor
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        if todo:
            with ProcessPoolExecutor(self.workers) as ex:
                for p, k in zip(todo, ex.map(self.metric_key, [self.smiles[p] for p in todo], chunksize=64)):
                    self.cache[p] = k
        return [self.cache[p] for p in pairs]


def query_rr(g: pl.DataFrame, keys: Keys, truth_key: str) -> dict:
    """Expected RR@25 of one query's scored rows, deduplicated by metric key; row and key ranks of the truth."""
    t = g.filter('is_true')
    if t.height == 0:
        return {'present': False, 'rr': 0.0, 'row_rank': None, 'key_rank': None, 'better': None, 'truth_src': None}
    s_true = float(t['score'].max())
    src = t.sort('score', descending=True)['source'][0]
    above = g.filter(~pl.col('is_true') & (pl.col('score') >= s_true)).sort('score', descending=True)
    row_rank = 1 + int((above['score'] > s_true).sum())
    if above.height > 400:  # > 25 distinct keys strictly above in practice; checked below
        head = above.head(400)
        k = keys.get(list(zip(head['qid'].to_list(), head['ik14'].to_list())))
        distinct = {x for x, sc in zip(k, head['score'].to_list()) if x is not None and x != truth_key and sc > s_true}
        assert len(distinct) >= MAX_RANK
        return {'present': True, 'rr': 0.0, 'row_rank': row_rank, 'key_rank': None, 'better': len(distinct),
                'truth_src': src}
    k = keys.get(list(zip(above['qid'].to_list(), above['ik14'].to_list())))
    best: dict[str, float] = {}
    for x, sc in zip(k, above['score'].to_list()):
        if x is None or x == truth_key:
            continue
        best[x] = max(best.get(x, -np.inf), sc)
    better = sum(v > s_true for v in best.values())
    tied = sum(v == s_true for v in best.values())
    return {'present': True, 'rr': expected_rr(better, tied), 'row_rank': row_rank, 'key_rank': better + 1,
            'better': better, 'tied': tied, 'truth_src': src}


def boot(diff: np.ndarray, strata: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    tot = np.zeros(n)
    for ix in idx:
        tot += diff[ix][rng.integers(0, len(ix), (n, len(ix)))].sum(1)
    m = tot / len(diff)
    return float(np.quantile(m, .05)), float(np.quantile(m, .95))


def report(a):
    pn = panel()
    truth = dict(zip(pn['qid'].to_list(), pn['truth_key'].to_list()))
    keys = Keys(a.workers)
    keys.load_smiles(pl.scan_parquet(E / 'pool.parquet').filter(pl.col('qid').is_in(pn['qid'].to_list()))
                     .select('qid', 'ik14', 'smiles').collect())
    keys.load_smiles(pl.read_parquet(OUT / 'new_rows.parquet', columns=['qid', 'ik14', 'smiles']))
    arms = [p.stem for p in sorted((OUT / a.stage).glob('*.parquet'))]
    per = []
    for arm in arms:
        t = pl.read_parquet(OUT / a.stage / f'{arm}.parquet')
        for (q,), g in t.group_by('qid'):
            per.append({'arm': arm, 'qid': q, **query_rr(g, keys, truth[q])})
    per = pl.DataFrame(per, infer_schema_length=None).join(
        pn.select('qid', 'pool', 'in_a', 'in_b'), on='qid')
    per.write_parquet(OUT / f'{a.stage}_per_query.parquet')
    ctrl = per.filter(pl.col('arm') == 'control').select('qid', 'pool', 'in_a', 'in_b', pl.col('rr').alias('rr0'),
                                                        pl.col('present').alias('p0'), pl.col('row_rank').alias('rank0'),
                                                        pl.col('key_rank').alias('krank0'))
    res = {}
    for arm in arms:
        if arm == 'control':
            continue
        t = per.filter(pl.col('arm') == arm).join(ctrl, on=['qid', 'pool', 'in_a', 'in_b'])
        res[arm] = {}
        cells = [('A_novel', pl.col('in_a')), ('B_standard', pl.col('in_b')), ('A_or_B_union', pl.lit(True))]
        cells += [(f'union_{p}', pl.col('pool') == p) for p in sorted(t['pool'].unique().to_list())]
        for name, sel in cells:
            s = t.filter(sel)
            d = (s['rr'] - s['rr0']).to_numpy()
            only = s.filter(~pl.col('p0') & pl.col('present'))
            shared = s.filter(pl.col('p0'))
            res[arm][name] = {
                'n': s.height, 'mrr_control': float(s['rr0'].mean()), 'mrr_treatment': float(s['rr'].mean()),
                'delta': float(d.mean()), 'delta_ci90': boot(d, s['pool'].to_numpy()),
                'truth_present_control': int(s['p0'].sum()), 'truth_present_treatment': int(s['present'].sum()),
                'v13_only_truths': only.height, 'v13_only_top25': int((only['rr'] > 0).sum()),
                'v13_only_rank1': int((only['better'] == 0).sum()),
                'v13_only_rr_sum': float(only['rr'].sum()),
                'v13_only': only.select('qid', 'row_rank', 'key_rank', 'rr').sort('qid').to_dicts(),
                'shared_truths': shared.height,
                'shared_rr_change_sum': float((shared['rr'] - shared['rr0']).sum()),
                'shared_worse': int((shared['rr'] < shared['rr0'] - 1e-12).sum()),
                'shared_better': int((shared['rr'] > shared['rr0'] + 1e-12).sum()),
                'shared_fell_out_top25': int(((shared['rr0'] > 0) & (shared['rr'] == 0)).sum()),
                'shared_truth_now_from_v13': int((shared['truth_src'] == 'v13').sum()),
                'median_row_rank_control': float(shared['rank0'].median()) if shared.height else None,
                'median_row_rank_treatment': float(shared['row_rank'].median()) if shared.height else None,
                'median_row_rank_shift': float((shared['row_rank'] - shared['rank0']).median()) if shared.height else None,
            }
    (OUT / f'{a.stage}_report.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: {p: {m: v for m, v in r.items() if m != 'v13_only'} for p, r in x.items()} for k, x in res.items()},
                     indent=1))


# ---------------------------------------------------------------------------------------------------- stage 2
def shortlist(arm: str) -> pl.DataFrame:
    """(qid, ik14, source) of an arm's top-500 per query by its stage-1 score (`casmi.rank.shortlist`: ordinal
    rank over the (qid, ik14)-sorted table)."""
    t = pl.read_parquet(OUT / f'stage1/{arm}.parquet').sort('qid', 'ik14')
    return t.filter(pl.col('score').rank('ordinal', descending=True).over('qid') <= TOP).select('qid', 'ik14', 'source')


def s2prep(a):
    from casmi.envprior import EnvCounts, env_scores
    arms = [p.stem for p in sorted((OUT / 'stage1').glob('*.parquet'))]
    qids = panel()['qid'].to_list()
    shorts = {arm: shortlist(arm) for arm in arms}
    ref = pl.scan_parquet(A_SHORT).filter(pl.col('qid').is_in(qids)).select('qid', 'ik14').collect().sort('qid', 'ik14')
    parity = {'control_shortlist_equals_A3': shorts['control'].select('qid', 'ik14').sort('qid', 'ik14').equals(ref)}
    assert parity['control_shortlist_equals_A3'], 'control shortlist differs from A3 shortlist'
    union = pl.concat([v.select('qid', 'ik14') for v in shorts.values()]).unique()
    have = pl.scan_parquet(FWD_U).filter(pl.col('qid').is_in(qids)).select('qid', 'ik14').collect()
    miss = union.join(have, on=['qid', 'ik14'], how='anti')
    new = pl.read_parquet(OUT / 'new_rows.parquet', columns=['qid', 'ik14', 'smiles', 'formula'])
    pool = (pl.scan_parquet(E / 'pool.parquet').filter(pl.col('qid').is_in(qids)).select('qid', 'ik14', 'smiles', 'formula')
            .collect())
    smiles = pl.concat([pool, new])
    miss = miss.join(smiles, on=['qid', 'ik14'], how='left').sort('qid', 'ik14')
    assert miss['smiles'].null_count() == 0
    miss.write_parquet(OUT / 'fwd_missing_candidates.parquet')
    # env prior: new rows not in A3's union table, each from its own SMILES (env_scores' first-SMILES rule
    # over these rows only)
    env_have = pl.scan_parquet(ENV_U).filter(pl.col('qid').is_in(qids)).select('qid', 'ik14').collect()
    env_miss = miss.join(env_have, on=['qid', 'ik14'], how='anti')
    env = env_scores(env_miss.select('qid', 'ik14', 'smiles'), EnvCounts.load(ENV_COUNTS), a.workers)
    env.write_parquet(OUT / 'scores/envprior_missing.parquet')
    parity.update({'arms': arms, 'shortlist_union_rows': union.height, 'fwd_missing_rows': miss.height,
                   'fwd_missing_v13_rows': int(miss.join(new.select('qid', 'ik14'), on=['qid', 'ik14'], how='semi').height),
                   'env_missing_rows': env.height,
                   'v13_rows_in_shortlist': {k: int((v['source'] == 'v13').sum()) for k, v in shorts.items()}})
    (OUT / 's2prep.json').write_text(json.dumps(parity, indent=1) + '\n')
    print(json.dumps(parity, indent=1))


def readout(_):
    """GPU: OOF fold readouts (`casmi.forward.readout`) over each arm's shortlist, peaks from A3's union dump
    plus this run's missing-row dump. Control is checked against A3's stored OOF readout."""
    import torch
    from casmi.forward import readout as ro
    device = torch.device('cuda')
    qids = panel()['qid'].to_list()
    folds = fold_map()
    # one peak table: A3 union rows of the panel + missing rows (query layouts must agree, as union.py merge)
    uq_layout = pl.read_parquet(PEAKS_U / 'queries.parquet')
    mq = pl.read_parquet(PEAKS_MISS / 'queries.parquet')
    udesc, uw = np.load(PEAKS_U / 'desc.npy'), np.load(PEAKS_U / 'w.npy')
    mdesc, mw = np.load(PEAKS_MISS / 'desc.npy'), np.load(PEAKS_MISS / 'w.npy')
    j = mq.join(uq_layout, on='qid', suffix='_u', how='left')
    assert j['peak_off_u'].null_count() == 0 and (j['n_peaks'] == j['n_peaks_u']).all()
    for o, ou, n in zip(j['peak_off'].to_list(), j['peak_off_u'].to_list(), j['n_peaks'].to_list()):
        assert np.array_equal(mdesc[o:o + n], udesc[ou:ou + n]) and np.array_equal(mw[o:o + n], uw[ou:ou + n])
    ud = np.load(PEAKS_U / 'dens.npy', mmap_mode='r')
    md = np.load(PEAKS_MISS / 'dens.npy', mmap_mode='r')
    uc = pl.read_parquet(PEAKS_U / 'cands.parquet').filter(pl.col('qid').is_in(qids))
    mc = pl.read_parquet(PEAKS_MISS / 'cands.parquet')
    parts, cands, off = [], [], 0
    for c, d in ((uc, ud), (mc, md)):  # rows the forward model could not score have no peaks
        for q, k, o, n in c.drop_nulls(['peak_off', 'n_peaks']).select('qid', 'ik14', 'peak_off', 'n_peaks').iter_rows():
            parts.append(np.asarray(d[o:o + n]))
            cands.append((q, k, off, n))
            off += n
    tmp = OUT / 'peaks/panel_union'
    tmp.mkdir(parents=True, exist_ok=True)
    np.save(tmp / 'dens.npy', np.concatenate(parts))
    np.save(tmp / 'desc.npy', udesc)
    np.save(tmp / 'w.npy', uw)
    uq_layout.write_parquet(tmp / 'queries.parquet')
    layout = pl.DataFrame(cands, schema={'qid': pl.UInt32, 'ik14': pl.String, 'peak_off': pl.Int64, 'n_peaks': pl.Int64},
                          orient='row')
    assert layout.select('qid', 'ik14').is_unique().all()
    layout.write_parquet(tmp / 'cands.parquet')
    fwd = pl.concat([pl.scan_parquet(FWD_U).filter(pl.col('qid').is_in(qids)).collect(),
                     pl.read_parquet(FWD_MISS).select('qid', 'ik14', 'fwd_ll', 'fwd_explained')
                     .cast({'fwd_ll': pl.Float64, 'fwd_explained': pl.Float64})])
    models = ro.load_readouts(READOUT_MODEL, device)
    res = {}
    for p in sorted((OUT / 'stage1').glob('*.parquet')):
        arm = p.stem
        sh = shortlist(arm).select('qid', 'ik14').with_columns(is_true=pl.lit(False))
        uq = sh['qid'].unique().sort()
        sh = sh.join(pl.DataFrame({'qid': uq, 'q': np.arange(len(uq))}), on='qid')
        c, scored = ro.peak_rows(sh, fwd, tmp)
        table = ro.PeakTable(tmp, scored, len(uq), device)
        out = torch.full((len(scored),), torch.nan, device=device)
        fq = np.array([folds[q] for q in uq.to_list()])
        for f, m in enumerate(models):
            ro.predict([m], table, np.flatnonzero(fq == f), out)
        score = out.cpu().numpy()
        assert not np.isnan(score).any()
        r = c.select('qid', 'ik14').join(scored.select('qid', 'ik14', pl.Series('fwd_readout', score)),
                                         on=['qid', 'ik14'], how='left')
        (OUT / 'readout').mkdir(exist_ok=True)
        r.write_parquet(OUT / f'readout/{arm}.parquet')
        if arm == 'control':
            ref = pl.scan_parquet(READOUT).filter(pl.col('qid').is_in(qids)).collect()
            jj = r.join(ref, on=['qid', 'ik14'], suffix='_ref', how='full', coalesce=True)
            res['control_parity'] = {'rows': jj.height, 'max_abs_diff': float((jj['fwd_readout'] - jj['fwd_readout_ref']).abs().max()),
                                     'null_mismatch': int((jj['fwd_readout'].is_null() != jj['fwd_readout_ref'].is_null()).sum())}
            print(res, flush=True)
            assert res['control_parity']['null_mismatch'] == 0 and res['control_parity']['max_abs_diff'] < 1e-3, res
    (OUT / 'readout/parity.json').write_text(json.dumps(res) + '\n')


def stage2(_):
    import lightgbm as lgb
    from casmi.rank import above_shortlist
    pn = panel()
    qids = pn['qid'].to_list()
    folds = fold_map()
    boosters = [lgb.Booster(model_file=str(S2_RANKER / f'fold{i}.txt')) for i in range(5)]
    names = boosters[0].feature_name()
    cols = [c for c in pl.read_parquet_schema(E / 'pool.parquet') if c not in POOL_UNREAD]
    pool = pl.scan_parquet(E / 'pool.parquet').filter(pl.col('qid').is_in(qids)).select(cols).collect()
    new = pl.read_parquet(OUT / 'new_rows.parquet').select(cols)
    inv = pl.concat([pl.scan_parquet(INV_G).filter(pl.col('qid').is_in(qids)).collect(), pl.read_parquet(NEW_INV)])
    ana = pl.concat([pl.scan_parquet(ANA).filter(pl.col('qid').is_in(qids)).collect(), pl.read_parquet(NEW_ANA)])
    lib = pl.scan_parquet(LIB).filter(pl.col('qid').is_in(qids)).collect()
    fwd = pl.concat([pl.scan_parquet(FWD_U).filter(pl.col('qid').is_in(qids)).collect(),
                     pl.read_parquet(FWD_MISS).select('qid', 'ik14', 'fwd_ll', 'fwd_explained')
                     .cast({'fwd_ll': pl.Float64, 'fwd_explained': pl.Float64})])
    env = pl.concat([pl.scan_parquet(ENV_U).filter(pl.col('qid').is_in(qids)).collect(),
                     pl.read_parquet(OUT / 'scores/envprior_missing.parquet')], how='vertical_relaxed')
    stored = pl.scan_parquet(S2_STORED).filter(pl.col('qid').is_in(qids)).select('qid', 'ik14', 'rank_score').collect()
    # A row's fold readout depends on that row alone, but the GPU recompute differs from A3's stored one by up to
    # 5e-5 (s2diag: enough to flip query-relative percentiles in one query). Rows A3 scored keep its stored readout,
    # so the arms differ only by their rows; this run's readout fills only the rows A3 never scored.
    ro_a3 = pl.scan_parquet(READOUT).filter(pl.col('qid').is_in(qids)).collect()
    (OUT / 'stage2').mkdir(exist_ok=True)
    res = {}
    for p in sorted((OUT / 'stage1').glob('*.parquet')):
        arm = p.stem
        s1 = pl.read_parquet(p).sort('qid', 'ik14')
        enc = 'guided' if arm == 'control' else arm
        rows_ = pl.concat([pool, encode(new, enc).select(cols)]) if arm != 'control' else pool
        short = shortlist(arm).select('qid', 'ik14')
        c = short.join(rows_, on=['qid', 'ik14'], how='left')
        ro_arm = pl.read_parquet(OUT / f'readout/{arm}.parquet')
        ro_new = ro_arm.join(ro_a3, on=['qid', 'ik14'], how='anti')
        res[f'{arm}_readout_rows_recomputed'] = ro_new.height
        for t in (inv, lib, ana, fwd, pl.concat([ro_a3, ro_new]), env):
            c = c.join(t, on=['qid', 'ik14'], how='left')
        c = c.sort('qid', 'ik14')
        assert c['joint_mean'].null_count() == 0 and c.height == short.height
        s2 = score_oof(c, boosters, names, folds)
        m = s1.join(c.select('qid', 'ik14').with_columns(s2=pl.Series(s2), short=pl.lit(True)), on=['qid', 'ik14'],
                    how='left').with_columns(pl.col('short').fill_null(False))
        final = above_shortlist(m['score'].to_numpy(), m['short'].to_numpy(), m.filter('short')['s2'].to_numpy())
        out = m.select('qid', 'ik14', 'is_true', 'source').with_columns(score=pl.Series(final))
        out.write_parquet(OUT / f'stage2/{arm}.parquet')
        if arm == 'control':
            j = m.filter('short').select('qid', 'ik14', 's2').join(stored, on=['qid', 'ik14'], how='left')
            # stored is above_shortlist-lifted: compare within-query order via differences to the query max
            d = j.with_columns(a=pl.col('s2') - pl.col('s2').max().over('qid'),
                               b=pl.col('rank_score') - pl.col('rank_score').max().over('qid'))
            res['control_parity_max_abs_diff_rel'] = float((d['a'] - d['b']).abs().max())
            print(res, flush=True)
            assert res['control_parity_max_abs_diff_rel'] < 1e-3, res
    (OUT / 'stage2/parity.json').write_text(json.dumps(res) + '\n')


def s2diag(_):
    """Why the control stage-2 scores miss A3's stored OOF: control features from this run's tables against those
    from A3's own score list (stored readout), feature by feature, and each set's parity to the stored scores."""
    import lightgbm as lgb
    from casmi.rank import features
    qids = panel()['qid'].to_list()
    folds = fold_map()
    boosters = [lgb.Booster(model_file=str(S2_RANKER / f'fold{i}.txt')) for i in range(5)]
    names = boosters[0].feature_name()
    cols = [c for c in pl.read_parquet_schema(E / 'pool.parquet') if c not in POOL_UNREAD]
    pool = pl.scan_parquet(E / 'pool.parquet').filter(pl.col('qid').is_in(qids)).select(cols).collect()
    short = shortlist('control').select('qid', 'ik14')
    stored = pl.scan_parquet(S2_STORED).filter(pl.col('qid').is_in(qids)).select('qid', 'ik14', 'rank_score').collect()

    def scan(t):
        return pl.scan_parquet(t).filter(pl.col('qid').is_in(qids)).collect()

    def build(tables):
        c = short.join(pool, on=['qid', 'ik14'], how='left')
        for t in tables:
            c = c.join(t, on=['qid', 'ik14'], how='left')
        return c.sort('qid', 'ik14')

    a3 = build([scan(t) for t in (INV_G, LIB, ANA, FWD_U, READOUT, ENV_U)])
    mine = build([scan(INV_G), scan(LIB), scan(ANA), scan(FWD_U), pl.read_parquet(OUT / 'readout/control.parquet'),
                  scan(ENV_U)])
    res = {'rows': {'short': short.height, 'a3': a3.height, 'mine': mine.height},
           'columns_only_a3': sorted(set(a3.columns) - set(mine.columns)),
           'columns_only_mine': sorted(set(mine.columns) - set(a3.columns)),
           'missing_features': {}}
    for nm, c in (('a3', a3), ('mine', mine)):
        f = features(c)[0]
        res['missing_features'][nm] = sorted(set(names) - set(f.columns))
        x = f.select([n for n in names if n in f.columns]).to_numpy() if res['missing_features'][nm] else f.select(names).to_numpy()
        fq = np.array([folds[q] for q in c['qid'].to_list()])
        s = np.empty(len(c))
        for k, b in enumerate(boosters):
            if not res['missing_features'][nm]:
                s[fq == k] = b.predict(x[fq == k], num_threads=8)
        j = c.select('qid', 'ik14').with_columns(s=pl.Series(s)).join(stored, on=['qid', 'ik14'], how='left')
        d = j.with_columns(a=pl.col('s') - pl.col('s').max().over('qid'),
                           b=pl.col('rank_score') - pl.col('rank_score').max().over('qid'),
                           off=pl.col('s') - pl.col('rank_score'))
        d = d.with_columns(e=(pl.col('a') - pl.col('b')).abs())
        res[f'{nm}_parity_rel_max'] = float(d['e'].max())
        res[f'{nm}_parity_rel_q99'] = float(d['e'].quantile(0.99))
        res[f'{nm}_offset_per_query_sd_max'] = float(d.group_by('qid').agg(pl.col('off').std())['off'].max())
        res[f'{nm}_worst'] = d.sort('e', descending=True).head(5).select('qid', 'ik14', 'a', 'b').to_dicts()
        res[f'{nm}_frac_rows_rel_gt_1e-3'] = float((d['e'] > 1e-3).mean())
        res[f'_{nm}_x'] = f
    fa, fm = res.pop('_a3_x'), res.pop('_mine_x')
    diffs = {}
    for n in names:
        if n in fa.columns and n in fm.columns:
            a, m = fa[n].to_numpy().astype(np.float64), fm[n].to_numpy().astype(np.float64)
            nn = np.isnan(a) != np.isnan(m)
            dd = np.nan_to_num(np.abs(a - m), nan=0.0)
            if nn.any() or dd.max() > 0:
                diffs[n] = {'null_mismatch': int(nn.sum()), 'max_abs': float(dd.max()), 'n_diff': int((dd > 0).sum())}
    res['feature_diffs_a3_vs_mine'] = diffs
    (OUT / 'stage2').mkdir(exist_ok=True)
    (OUT / 'stage2/diag.json').write_text(json.dumps(res, indent=1, default=str) + '\n')
    print(json.dumps(res, indent=1, default=str), flush=True)


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest='cmd', required=True)
    sp.add_parser('formulas')
    for name in ('rows', 'analogs', 'stage1', 'report', 's2prep', 'readout', 'stage2', 's2diag'):
        s = sp.add_parser(name)
        s.add_argument('--workers', type=int, default=12)
        if name == 'analogs':
            s.add_argument('--parity', action='store_true')
        if name == 'report':
            s.add_argument('--stage', default='stage1')
    a = p.parse_args()
    {'formulas': formulas, 'rows': rows, 'analogs': analogs, 'stage1': stage1, 'report': report, 's2prep': s2prep,
     'readout': readout, 'stage2': stage2, 's2diag': s2diag}[a.cmd](a)


if __name__ == '__main__':
    main()
