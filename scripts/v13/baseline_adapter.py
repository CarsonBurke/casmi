"""v13 full-stack worker adapters. Every substantial invocation belongs in mlq.

Run pool/rank/report/judge with the frozen W1 source; formula generation with the
explicitly certified generator source. Shared modules are never modified on disk.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq


def digest(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def queue_json(command):
    import subprocess
    while True:
        try:
            return json.loads(subprocess.check_output(command, text=True, stderr=subprocess.PIPE, timeout=30))
        except subprocess.TimeoutExpired:
            reason = 'queue command timed out'
        except subprocess.CalledProcessError as error:
            if not any(marker in (error.stderr or '') for marker in ('cannot reach mlqd', 'daemon closed',
                       'Connection refused', 'Connection reset')):
                raise
            reason = error.stderr or ''
        print(json.dumps({'queue_transport_retry': command[:3], 'reason': reason[:1000]}), flush=True)
        time.sleep(5)


def verify_checkpoint_proof_log(text, expected_checkpoint):
    records = [ast.literal_eval(record) for record in
               re.findall(r"\{[^\n]*['\"]production_checkpoint_sha256['\"][^\n]*\}", text)]
    if not records or any(record['production_checkpoint_sha256'] != expected_checkpoint for record in records):
        raise ValueError('numerical proof did not execute the selected production checkpoint')
    if not any(record['relative_count'] == 0 for record in records) or not any(record['relative_count'] > 0 for record in records):
        raise ValueError('numerical proof requires empty and full relative-context records')
    if any(record['positions'] != 161 or any(record[name] != 'torch.bfloat16'
                                           for name in ('key_dtype', 'value_dtype', 'cross_key_dtype'))
           for record in records):
        raise ValueError('numerical proof must cover all 161 positions with BF16 self/cross caches')
    return records


def verify_certificate(certificate_path, checkpoint, source):
    cert = json.loads(Path(certificate_path).read_text())
    if cert['checkpoint_sha256'] != digest(checkpoint):
        raise ValueError('inference certificate is for another checkpoint')
    required = [f'src/casmi/denovo/{name}.py' for name in ('model', 'tokens', 'sample', 'fast_decode', 'data', 'chemistry', 'evaluate')]
    required += ['src/casmi/transformer.py', 'src/casmi/chem.py', 'src/casmi/batchbuf.py']
    for relative in required:
        if digest(Path(source) / relative) != cert['source_files'].get(relative):
            raise ValueError(f'inference source certificate mismatch: {relative}')
    if not cert['proof_jobs']:
        raise ValueError('queued numerical correctness proof required')
    numerical = production = False
    production_relatives = None
    evidence = []
    for job in cert['proof_jobs']:
        detail = queue_json(['mlq', 'show', str(job), '--json'])
        if detail['state'] != 'succeeded':
            raise ValueError(f'inference proof job {job} has not succeeded')
        if '-m' in detail['args'] and 'pytest' in detail['args']:
            tests = {f'tests/test_denovo_{name}.py' for name in ('model', 'evaluate', 'chemistry', 'checkpoint_decode')}
            if not tests <= set(detail['args']) or '-k' in detail['args']:
                raise ValueError('numerical proof requires complete decoder/evaluator test files')
            proof = Path(detail['cwd'])
            for relative in required:
                if digest(proof / relative) != cert['source_files'][relative]:
                    raise ValueError(f'loaded decoder differs from queued proof {job}: {relative}')
            log = Path(detail['attempts'][-1]['logDir']) / 'stdout.log'
            text = log.read_text()
            if not re.search(r'\d+ passed', text) or re.search(r'\d+ skipped', text):
                raise ValueError('numerical GPU proof must pass without skipped CUDA tests')
            records = verify_checkpoint_proof_log(text, cert['checkpoint_sha256'])
            evidence.append({'job': job, 'stdout_sha256': digest(log), 'checkpoint_decode_records': records})
            numerical = True
        else:
            artifacts = [p for p in cert['proof_artifacts'] if p['job'] == job]
            if len(artifacts) != 1:
                raise ValueError('production proof must bind exactly one completed preparation artifact')
            artifact = artifacts[0]
            if digest(artifact['path']) != artifact['sha256']:
                raise ValueError('production proof artifact changed')
            report = json.loads(Path(artifact['path']).read_text())
            if report['status'] != 'complete' or report['budgets']['draws'] != 4096 or report['budgets']['beam_width'] != 512:
                raise ValueError('production preparation must finish the full declared decoder budgets')
            if report['model_config']['d'] != 512:
                raise ValueError('production preparation must execute the full-width generator')
            if not report.get('context_scope', '').startswith('measured B1 spectrum; exact permitted corpus') or not report.get('relative_rows'):
                raise ValueError('production preparation must execute actual B1 permitted relative context')
            production_relatives = report['model_config']['relatives']
            if len(report['relative_rows']) != production_relatives:
                raise ValueError('production preparation must execute the full configured relative context')
            workspaces = report.get('workspaces', [])
            if not workspaces or any(tensor['dtype'] != 'torch.bfloat16'
                                     for state in workspaces
                                     for tensor in [*state['self_keys'], *state['self_values'],
                                                    *[t for cross in state['cross'] for t in cross.values()]]):
                raise ValueError('production preparation must certify BF16 self/cross decode caches')
            if digest(checkpoint) not in report['inputs'].values():
                raise ValueError('production preparation did not load the selected checkpoint')
            for relative in required:
                matches = [h for p, h in report['inputs'].items() if p.endswith('/' + relative)]
                if matches != [cert['source_files'][relative]]:
                    raise ValueError(f'production preparation loaded another implementation: {relative}')
            if not any('prepare_generation.py' in arg for arg in detail['args']):
                raise ValueError('production proof job must run the declared compilation preparation')
            evidence.append(artifact)
            production = True
    if not numerical or not production:
        raise ValueError('both queued numerical correctness and production-budget preparation are required')
    context_sizes = {record['relative_count'] for item in evidence
                     for record in item.get('checkpoint_decode_records', [])}
    if context_sizes != {0, production_relatives}:
        raise ValueError('numerical proof must cover the full production relative-context count')
    return {**cert, 'verified_evidence': evidence}


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def augment(base, products, truth, learned=False, guided=False):
    """Keep database annotations for collisions; label only naturally proposed rows."""
    if not len(products):
        return base
    schema = base.schema
    products = products.filter((pl.col('mono') - truth['query_mass']).abs() <= truth['query_mass'] * 10e-6)
    if not len(products):
        return base
    if not learned and not guided:
        products = (products.sort('seed_organisms', 'seed_literature', descending=True)
                    .group_by('qid', 'ik14', maintain_order=True).agg(
                        *[pl.col(c).first() for c in products.columns if c not in ('qid', 'ik14', 'n_routes')],
                        pl.col('n_routes').sum()))
    g = products.unique(['qid', 'ik14'], keep='first').with_columns(
        (pl.col('metric_key') == truth['key']).alias('is_true'),
        query_mass=pl.lit(truth['query_mass']), learned_generated=pl.lit(learned))
    if guided:
        g = g.rename({'seed_sim': 'guided_sim', 'seed_literature': 'guided_seed_literature', 'n_routes': 'guided_routes'})
        g = g.with_columns(guided=pl.lit(True), guided_kind=pl.col('edit_name').str.split(':').list.first())
    elif not learned:
        g = g.with_columns(generated=pl.lit(True),
                          edit_kind=pl.col('edit_name').str.split(':').list.first())
    bools = ['in_pubchem', 'in_coconut', 'in_lotus', 'in_library', 'generated', 'guided', 'learned_generated', 'is_true']
    zeros = ['pc_n_cids', 'pc_literature', 'pc_patents', 'pc_synonyms', 'pc_sids', 'n_routes', 'guided_routes']
    existing = base.select('qid', 'ik14')
    new = g.join(existing, on=['qid', 'ik14'], how='anti')
    for name, dtype in schema.items():
        if name not in new.columns:
            new = new.with_columns(pl.lit(False if name in bools else 0 if name in zeros else None, dtype).alias(name))
    new = new.select(pl.col(name).cast(dtype) for name, dtype in schema.items())
    # Apply provenance on collisions without replacing chemistry or prior annotations.
    fields = (['guided', 'guided_kind', 'guided_sim', 'guided_seed_literature', 'guided_routes'] if guided else
              ['learned_generated', 'generator_logp', 'generator_rank', 'generator_beam_rank',
               'generator_sample_rank', 'generator_method', 'generator_nearest_relative'] if learned else
              ['generated', 'edit_kind', 'edit_name', 'seed_np_likeness', 'seed_organisms', 'seed_literature', 'n_routes'])
    fields = [name for name in fields if name in g.columns and name in schema]
    old = base.join(g.select('qid', 'ik14', 'is_true', *fields), on=['qid', 'ik14'], how='left', suffix='_added')
    old = old.with_columns((pl.col('is_true') | pl.col('is_true_added').fill_null(False)).alias('is_true')).drop('is_true_added')
    old = old.with_columns(pl.coalesce(pl.col(f'{name}_added'), pl.col(name)).cast(schema[name]).alias(name)
                           for name in fields).drop([f'{name}_added' for name in fields])
    return pl.concat([old, new]).sort('qid', 'ik14')


def pools(args):
    from casmi.chem import morgan_cache, morgan_fingerprints, pack_morgan, tanimoto
    from casmi.queries import read_queries

    masses = pl.scan_parquet(args.w1_pool).group_by('qid').agg(pl.col('query_mass').first()).collect()
    q = read_queries(args.queries).join(masses, on='qid', how='left', validate='1:1')
    if q['query_mass'].null_count():
        raise ValueError('frozen W1 masses must cover every query; no oracle mass fallback')
    hard = pl.read_parquet(args.bench / 'b1.parquet')
    lookup = {r['qid']: r for r in hard.iter_rows(named=True)}
    edits = pl.read_parquet(args.edits)
    learned = pl.read_parquet(args.products) if args.products else None
    guidance = pl.read_parquet(args.guided) if args.guided else None
    args.out.mkdir(parents=True, exist_ok=True)
    writers = {}
    counters = []
    cache = morgan_cache()
    try:
        for truth in q.iter_rows(named=True):
            base = pl.scan_parquet(args.w1_pool).filter(pl.col('qid') == truth['qid']).collect()
            before = len(base)
            if truth['qid'] in lookup:
                # Original edit/guided routes have unpruned seeds: rebuild them from the pruned baseline.
                known = pl.any_horizontal([pl.col(c) for c in ['in_pubchem', 'in_coconut', 'in_lotus', 'in_library']])
                base = base.filter(known & ~pl.col('is_true'))
                fp_rows = cache.rows(base['smiles'], workers=args.workers)
                idx, _, off = cache.arrays()
                fp = morgan_fingerprints([truth['smiles']])
                keep = np.empty(len(base), bool)
                for start in range(0, len(base), 32768):
                    keep[start:start + 32768] = tanimoto(fp, pack_morgan(idx, off, fp_rows[start:start + 32768]))[0] < lookup[truth['qid']]['cap']
                base = base.filter(pl.Series(keep))
                empty = {'generated': False, 'guided': False, 'n_routes': 0, 'guided_routes': 0}
                clear = ['edit_kind', 'edit_name', 'seed_np_likeness', 'seed_organisms', 'seed_literature',
                         'guided_kind', 'guided_sim', 'guided_seed_literature']
                base = base.with_columns(pl.lit(empty.get(c), base.schema[c]).alias(c)
                                         for c in [*empty, *clear] if c in base.columns)
            base = base.with_columns(learned_generated=pl.lit(False), generator_logp=pl.lit(None, pl.Float64),
                generator_rank=pl.lit(None, pl.UInt32), generator_beam_rank=pl.lit(None, pl.UInt32),
                generator_sample_rank=pl.lit(None, pl.UInt32), generator_method=pl.lit(None, pl.String),
                generator_nearest_relative=pl.lit(None, pl.Float64))
            if truth['qid'] in lookup:
                base = augment(base, edits.filter(pl.col('qid') == truth['qid']), truth)
            if guidance is not None and truth['qid'] in lookup:
                base = augment(base, guidance.filter(pl.col('qid') == truth['qid']), truth, guided=True)
            arms = {'control': base}
            if learned is not None:
                arms['treatment'] = augment(base, learned.filter(pl.col('qid') == truth['qid']), truth, learned=True)
            for name, frame in arms.items():
                table = frame.to_arrow()
                if name not in writers:
                    writers[name] = pq.ParquetWriter(args.out / f'{name}_pool.parquet', table.schema, compression='zstd')
                writers[name].write_table(table)
            counters.append({'qid': truth['qid'], 'original_rows': before, 'control_rows': len(base),
                             'treatment_rows': len(arms.get('treatment', base)), 'hard_c3': truth['qid'] in lookup})
    finally:
        for writer in writers.values():
            writer.close()
    pl.DataFrame(counters).write_parquet(args.out / 'pool_counts.parquet')
    # Exact reuse demands identical chemistry as well as the identity key.
    combined = pl.scan_parquet(args.out / ('treatment_pool.parquet' if learned is not None else 'control_pool.parquet'))
    old = pl.scan_parquet(args.w1_pool).select('qid', 'ik14', 'smiles')
    (combined.join(old, on=['qid', 'ik14', 'smiles'], how='anti').sort('qid', 'ik14').collect()
     .write_parquet(args.out / 'new_rows.parquet'))


def measured_edits(args):
    from casmi.chem import morgan_cache, morgan_fingerprints, pack_morgan, tanimoto
    from casmi.eval.candidates import metric_keys
    from casmi.generate import pipeline
    hard = pl.read_parquet(args.bench / 'b1.parquet')
    masses = (pl.scan_parquet(args.w1_pool).filter(pl.col('qid').is_in(hard['qid'].to_list()))
              .group_by('qid').agg(pl.col('query_mass').first()).collect())
    if set(masses['qid']) != set(hard['qid']):
        raise ValueError('W1 measured masses do not cover hard-C3 queries')
    recent = pl.read_parquet(args.bench / 'b2.parquet')
    recent_keys = set(recent['metric_key']) | set(hard['metric_key'])
    original = pipeline.find_seeds

    def pruned(m, ppm, threads=16):
        seeds = original(m, ppm, threads)
        unique = seeds.select('seed_smiles').unique()
        keys = metric_keys(unique['seed_smiles'].to_list(), args.workers).rename({'smiles': 'seed_smiles', 'key': 'seed_metric'})
        seeds = seeds.join(keys, on='seed_smiles').filter(~pl.col('seed_metric').is_in(recent_keys))
        cache = morgan_cache()
        cache.rows(seeds['seed_smiles'].unique(), args.workers)
        parts = []
        for truth in hard.iter_rows(named=True):
            sub = seeds.filter(pl.col('qid') == truth['qid'])
            rows = cache.rows(sub['seed_smiles'], args.workers)
            idx, _, off = cache.arrays()
            fp = morgan_fingerprints([truth['smiles']])
            sims = np.empty(len(sub))
            for start in range(0, len(sub), 32768):
                sims[start:start + 32768] = tanimoto(fp, pack_morgan(idx, off, rows[start:start + 32768]))[0]
            parts.append(sub.filter(pl.Series(sims < truth['cap'])).drop('seed_metric'))
        return pl.concat(parts)

    pipeline.find_seeds = pruned
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = pipeline.generate(masses, 10.0, args.workers, hard.select('qid', 'key', 'smiles'))
    finally:
        pipeline.find_seeds = original
    result = result.join(masses, on='qid').filter(
        (pl.col('mono') - pl.col('query_mass')).abs() <= pl.col('query_mass') * 10e-6).drop('query_mass')
    keys = metric_keys(result['smiles'].unique().to_list(), args.workers).rename({'key': 'metric_key'})
    result.join(keys, on='smiles').write_parquet(args.out)


def reguided(args):
    import duckdb

    from casmi.chem import morgan_cache, morgan_fingerprints, pack_morgan, parse_formula, tanimoto
    from casmi.eval.candidates import BUCKET, metric_keys, window_buckets
    from casmi.generate import guided as module
    from casmi.generate import pipeline
    hard = pl.read_parquet(args.bench / 'b1.parquet')
    recent = pl.read_parquet(args.bench / 'b2.parquet')
    hold = pl.concat([hard, recent], how='diagonal_relaxed')
    forbidden_keys = set(hold['metric_key'])
    forbidden_standard = set(hold['ik14'])
    def signature(formula):
        return tuple(sorted((e, n) for e, n in parse_formula(formula).items() if e != 'H'))
    forbidden_formulas = {signature(f) for f in hold['formula']}
    truth_at = {row['qid']: row for row in hard.iter_rows(named=True)}
    masses = pl.scan_parquet(args.pool).filter(pl.col('qid').is_in(hard['qid'].to_list())).group_by('qid').agg(pl.col('query_mass').first()).collect()
    refs = module.reference_smiles(pl.scan_parquet(args.pool), pl.scan_parquet(args.ranked), 5).filter(pl.col('qid').is_in(hard['qid'].to_list()))
    cache = morgan_cache()
    original = module.window_seeds
    def permitted(windows, threads):
        con = duckdb.connect()
        con.execute(f'SET threads={int(threads)}')
        con.register('w', window_buckets(windows).to_arrow())
        con.read_parquet(str(pipeline.DB)).create_view('structures')
        seeds = con.execute(f"""
            SELECT w.qid, w.edit, d.ik14 AS seed_ik14, first(d.smiles) AS seed_smiles,
                   first(d.formula) AS seed_formula, max(coalesce(d.pc_literature, 0)) AS seed_literature
            FROM structures d JOIN w ON CAST(floor(d.mono * {BUCKET}) AS BIGINT) = w.bucket
            WHERE d.mono BETWEEN w.lo AND w.hi GROUP BY w.qid,w.edit,d.ik14
        """).pl().filter(~pl.col('seed_ik14').is_in(forbidden_standard))
        con.close()
        parts = []
        for qid, sub in seeds.partition_by('qid', as_dict=True).items():
            truth = truth_at[qid[0]]
            rows = cache.rows(sub['seed_smiles'], args.workers)
            idx, _, off = cache.arrays()
            fp = morgan_fingerprints([truth['smiles']])
            keep = np.empty(len(sub), bool)
            for start in range(0, len(sub), 32768):
                keep[start:start + 32768] = tanimoto(fp, pack_morgan(idx, off, rows[start:start + 32768]))[0] < truth['cap']
            parts.append(sub.filter(pl.Series(keep)))
        allowed = pl.concat(parts) if parts else seeds
        formulas = {f for f in allowed['seed_formula'].unique() if signature(f) in forbidden_formulas}
        possible = allowed.filter(pl.col('seed_formula').is_in(formulas))
        keyed = metric_keys(possible['seed_smiles'].unique().to_list(), args.workers)
        forbidden = keyed.filter(pl.col('key').is_in(forbidden_keys))['smiles']
        return allowed.filter(~pl.col('seed_smiles').is_in(forbidden.to_list())).drop('seed_formula')
    module.window_seeds = permitted
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            products = module.guided(masses, refs, 20, 10.0, args.workers, hard.select('qid', 'key', 'smiles'))
    finally:
        module.window_seeds = original
    products = products.join(masses, on='qid').filter((pl.col('mono') - pl.col('query_mass')).abs() <= pl.col('query_mass') * 10e-6).drop('query_mass')
    keys = metric_keys(products['smiles'].unique().to_list(), args.workers).rename({'key': 'metric_key'})
    products.join(keys, on='smiles').write_parquet(args.out)


def prune_analogs(args):
    from casmi.chem import morgan_fingerprints, tanimoto
    hard = pl.read_parquet(args.bench / 'b1.parquet')
    refs = pl.read_parquet(args.old)
    structures = pl.read_parquet(args.root / 'data/corpus/structures.parquet', columns=['mol_id', 'smiles'])
    matched = refs.join(structures, on='mol_id', how='left')
    chunks, counts = [], []
    for qid, table in matched.partition_by('qid', as_dict=True).items():
        truth = hard.filter(pl.col('qid') == qid[0])
        original_count = len(table)
        if len(truth):
            sims = tanimoto(morgan_fingerprints(truth['smiles'].to_list()),
                            morgan_fingerprints(table['smiles'].to_list()))[0]
            table = table.filter(pl.Series(sims < truth['cap'][0]))
        counts.append({'qid': qid[0], 'n_frozen_references': original_count,
                       'n_retained_references': len(table), 'cap_applied': bool(len(truth))})
        chunks.append(table.drop('smiles'))
    pl.concat(chunks).sort('qid').write_parquet(args.out)
    pl.DataFrame(counts).sort('qid').write_parquet(args.out.with_suffix('.counts.parquet'))


def frozen_fold_subset(universe, actual, folds, seed=0):
    universe, actual = np.asarray(universe), np.asarray(actual)
    positions = np.searchsorted(universe, actual)
    if len(actual) and (positions.max() >= len(universe) or not np.array_equal(universe[positions], actual)):
        raise ValueError('candidate folds contain queries outside the frozen universe')
    return (np.random.default_rng(seed).permutation(len(universe)) % folds)[positions]


def install_rank_folds(module, queries):
    from casmi.queries import read_queries
    universe = read_queries(queries)['qid'].sort().to_numpy()
    original = module.fit_oof
    original_folds = module.query_folds
    def fit(candidates, query_table, *args, **kwargs):
        actual = candidates['qid'].unique().sort().to_numpy()
        module.query_folds = lambda n, folds, seed=0: frozen_fold_subset(universe, actual, folds, seed)
        try:
            return original(candidates, query_table, *args, **kwargs)
        finally:
            module.query_folds = original_folds
    module.fit_oof = fit


def invoke_module(args):
    import importlib
    module = importlib.import_module(args.module)
    sys.argv = [args.module, *args.arguments]
    if args.module == 'casmi.forward.readout':
        from casmi.queries import read_queries
        at = args.arguments.index('--rerank')
        actual = pl.scan_parquet(args.arguments[at + 1]).select('qid').unique().sort('qid').collect()['qid'].to_numpy()
        universe = read_queries(args.queries)['qid'].sort().to_numpy()
        module.query_folds = lambda n, folds, seed=0: frozen_fold_subset(universe, actual, folds, seed)
    with contextlib.redirect_stdout(io.StringIO()):
        module.main()


def s2(args):
    from casmi import rank as module
    from casmi.studies import s2_sensitivity
    module.FLAGS += ('learned_generated',)
    module.SCORES += ('generator_logp', 'generator_nearest_relative')
    install_rank_folds(module, args.queries)
    s2_sensitivity.fit_oof = module.fit_oof
    sys.argv = ['s2', *args.arguments]
    with contextlib.redirect_stdout(io.StringIO()):
        s2_sensitivity.main()


def inverse_new(args):
    if not pq.ParquetFile(args.pool).metadata.num_rows:
        pl.DataFrame(schema=pl.read_parquet_schema(args.old)).write_parquet(args.out)
        return
    from casmi.inverse.score import load_inverse, score_candidates
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore
    model, cfg = load_inverse(args.checkpoint, 'cuda')
    candidates = pl.read_parquet(args.pool).sort('qid', 'ik14')
    result = score_candidates(model, cfg, candidates, read_queries(args.queries), SpectrumStore(), 'cuda', workers=args.workers)
    result.write_parquet(args.out)


def extend(args):
    old, new = pl.scan_parquet(args.old), pl.scan_parquet(args.new)
    keys = new.select('qid', 'ik14')
    pl.concat([old.join(keys, on=['qid', 'ik14'], how='anti'), new], how='diagonal_relaxed').collect().write_parquet(args.out)


def formulas(args):
    ranked = pl.scan_parquet(args.ranked).select('qid', 'ik14', 'rank_score')
    pool = pl.scan_parquet(args.pool).select('qid', 'ik14', 'formula')
    out = (ranked.join(pool, on=['qid', 'ik14']).group_by('qid', 'formula').agg(pl.col('rank_score').max())
           .sort(['qid', 'rank_score', 'formula'], descending=[False, True, False])
           .group_by('qid', maintain_order=True).head(1).collect())
    out.write_parquet(args.out)
    atomic_json(args.out.with_suffix('.json'), {'selection_arm': 'control', 'pool': str(args.pool.resolve()), 'pool_sha256': digest(args.pool),
        'ranked': str(args.ranked.resolve()), 'ranked_sha256': digest(args.ranked), 'formulas_sha256': digest(args.out)})


def generate_all(args):
    import torch
    import torch.nn.functional as F

    from casmi.chem import formula_mass, parse_formula
    from casmi.denovo.bench import verify
    from casmi.denovo.data import Arrays, retrieve
    from casmi.denovo.evaluate import (
        checked_manifest,
        load_generator,
        ordered_union,
        permitted_rows,
        product_table,
        relative_context,
    )
    from casmi.denovo.sample import GeneratorCondition, beam_search, sample
    from casmi.denovo.tokens import heavy_counts
    from casmi.queries import read_queries

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('queued native BF16 CUDA required')
    began = time.monotonic()
    import casmi.denovo.sample as sampler
    source = Path(sampler.__file__).resolve().parents[3]
    verify_certificate(args.certificate, args.checkpoint, source)
    benchmark = verify(args.bench)
    checked_manifest(args.conditions)
    checked_manifest(args.arrays)
    for filename in ('corpus.parquet', 'vocab.json'):
        path = args.corpus / filename
        if benchmark['inputs'].get(str(path.resolve())) != digest(path):
            raise ValueError('generator corpus differs from frozen benchmark')
    model, vocab, bound_config = load_generator(args.checkpoint, args.corpus)
    arrays = Arrays(args.arrays)
    if arrays.keys is None:
        raise ValueError('full metric identity keys required')
    emb = np.load(args.corpus / 'embed/emb.f16.npy', mmap_mode='r')
    base = pl.read_parquet(args.corpus / 'corpus.parquet', columns=['excluded'])['excluded'].to_numpy()
    if len(emb) != benchmark['n_corpus'] or len(arrays.tokens) != len(emb):
        raise ValueError('generation arrays/embeddings/corpus are not row-aligned')
    for path in (args.conditions / 'manifest.json', args.arrays / 'manifest.json', args.arrays / 'keys.npy',
                 args.corpus / 'embed/emb.f16.npy', args.bench / 'manifest.json'):
        if bound_config['inputs'].get(str(path.resolve())) != digest(path):
            raise ValueError(f'generation data differs from trained condition binding: {path}')
    truth_keys = pl.concat([pl.read_parquet(args.bench / f'{name}.parquet').select('metric_key')
                           for name in ('b1', 'b2')])['metric_key'].to_numpy().astype('S14')
    identity = np.load(args.bench / 'identity_excluded.npy') | (arrays.keys == b'') | np.isin(arrays.keys, truth_keys)
    hard = pl.read_parquet(args.bench / 'b1.parquet')
    hard_index = {int(qid): i for i, qid in enumerate(hard['qid'])}
    masks = np.load(args.bench / 'b1_excluded.packbits.npy', mmap_mode='r')
    conditions = np.load(args.conditions / 'queries.npz')
    index = {int(qid): i for i, qid in enumerate(conditions['qid'])}
    formula_meta = json.loads(args.formulas.with_suffix('.json').read_text())
    if digest(formula_meta['pool']) != formula_meta['pool_sha256'] or digest(formula_meta['ranked']) != formula_meta['ranked_sha256']:
        raise ValueError('OOF control formula-selection inputs changed')
    if formula_meta['selection_arm'] != 'control' or formula_meta['formulas_sha256'] != digest(args.formulas):
        raise ValueError('formulas require frozen OOF control selection')
    targets = read_queries(args.queries).select('qid').join(pl.read_parquet(args.formulas), on='qid', how='left', validate='1:1')
    if set(targets['qid']) != set(conditions['qid']):
        raise ValueError('measured conditions do not cover every frozen query exactly once')
    args.out.mkdir(parents=True, exist_ok=True)
    bound = {'checkpoint': digest(args.checkpoint), 'formulas': digest(args.formulas),
             'bench': digest(args.bench / 'manifest.json'), 'conditions': digest(args.conditions / 'manifest.json'),
             'arrays': digest(args.arrays / 'manifest.json'), 'embeddings': digest(args.corpus / 'embed/emb.f16.npy'),
             'corpus': digest(args.corpus / 'manifest.json'),
             'draws': 4096, 'sample_batch': args.sample_batch, 'beam_width': 512, 'unique_budget': 512, 'formula_selection': 'control stage1 top formula',
             'source_certificate': digest(args.certificate)}
    if (args.out / 'recipe.json').exists() and json.loads((args.out / 'recipe.json').read_text()) != bound:
        raise ValueError('generation recipe changed')
    atomic_json(args.out / 'recipe.json', bound)
    for row in targets.iter_rows(named=True):
        qid = int(row['qid'])
        path, record_path = args.out / f'{qid}.parquet', args.out / f'{qid}.json'
        if path.exists() and record_path.exists():
            if json.loads(record_path.read_text())['products_sha256'] != digest(path):
                raise ValueError('generation shard changed')
            continue
        candidates, relatives, sampled, beamed = [], [], [], []
        query_began = time.monotonic()
        formula = row['formula']
        failure = None
        if formula:
            try:
                heavy = heavy_counts(formula)
            except KeyError:
                failure = 'unsupported_formula'
            if failure is None:
                condition = F.normalize(torch.as_tensor(conditions['condition'][index[qid]:index[qid] + 1],
                                                        dtype=torch.float32, device='cuda'), dim=-1)
                rows = permitted_rows(base, identity, masks[hard_index[qid]] if qid in hard_index else None)
                ids, scores = retrieve(condition, emb, rows, model.config.relatives)
                relatives = [arrays.smiles(int(r)) for r in ids[0]]
                context = relative_context(ids[0], scores[0], arrays, emb) if len(ids[0]) else {}
                counts = parse_formula(formula)
                c = GeneratorCondition(condition, torch.as_tensor(heavy[None], device='cuda'),
                    torch.tensor([counts.get('H', 0)], device='cuda'), torch.tensor([formula_mass(counts)], device='cuda'), **context)
                sampled = sample(model, vocab, c, formula, n=512, draws=4096, batch_size=args.sample_batch,
                                 rng=torch.Generator(device='cuda').manual_seed(20261011 + qid))
                beamed = beam_search(model, vocab, c, formula, n=512, width=512)
                candidates = ordered_union([sampled, beamed])
        else:
            failure = 'no_proposed_formula'
        tmp = path.with_suffix('.tmp.parquet')
        product_table(qid, formula or '', candidates, relatives,
                      {r.key: r.rank for r in beamed}, {r.key: r.rank for r in sampled}).write_parquet(tmp)
        atomic_json(record_path, {'qid': qid, 'products_sha256': digest(tmp), 'failure': failure,
                                 'n_sample_unique': len(sampled), 'n_beam_unique': len(beamed),
                                 'n_products': len(candidates), 'n_relatives': len(relatives),
                                 'sample_draws': 4096 if failure is None else 0,
                                 'beam_width': 512 if failure is None else 0,
                                 'seconds': time.monotonic() - query_began})
        tmp.replace(path)
        if time.monotonic() - began > 25 * 60:
            return
    out = pl.concat([pl.read_parquet(args.out / f'{int(qid)}.parquet') for qid in targets['qid']])
    out.write_parquet(args.out / 'products.parquet')
    atomic_json(args.out / 'complete.json', {'recipe_sha256': digest(args.out / 'recipe.json'),
                                           'products_sha256': digest(args.out / 'products.parquet')})


def rank(args):
    from casmi import rank as module
    module.FLAGS += ('learned_generated',)
    module.SCORES += ('generator_logp', 'generator_nearest_relative')
    install_rank_folds(module, args.queries)
    sys.argv = ['rank', *args.arguments]
    with contextlib.redirect_stdout(io.StringIO()):
        module.main()


def report(args):
    from casmi.studies.arm_rr import arm_rr
    from torch.utils.tensorboard import SummaryWriter

    from casmi.eval.report import NON_NP_SHARE, query_weights
    from casmi.queries import read_queries
    queries = read_queries(args.queries)
    if queries['qid'].n_unique() != len(queries):
        raise ValueError('frozen query IDs must be unique')
    base = pl.read_parquet(args.root / 'data/eval_v2/studies/query_rr.parquet')
    rr = queries.select('qid', 'pool', 'cls').join(base.select('qid', 'truth_pop'), on='qid', how='left')
    for spec in args.arms:
        name, path = spec.split('=', 1)
        arm = arm_rr(Path(path), name)
        if arm['qid'].n_unique() != len(arm) or not set(arm['qid']) <= set(queries['qid']):
            raise ValueError('ranked arm must contain only unique frozen query IDs')
        rr = rr.join(arm, on='qid', how='left', validate='1:1')
    names = [spec.split('=', 1)[0] for spec in args.arms]
    rr = rr.sort('qid').with_columns(pl.col([name for n in names for name in (n, f'{n}_clr')]).fill_null(0).fill_nan(0))
    rr = rr.with_columns([(pl.col(name) - pl.col(names[0])).alias(f'{name}_rr_delta') for name in names[1:]])
    rr.write_parquet(args.out / 'query_rr.parquet')
    writer = SummaryWriter(str(args.out / 'tb'))
    w = query_weights(queries, rr.select('qid', 'truth_pop'), 1.0)
    weighted = rr.join(w, on='qid', how='left')
    for name in names:
        for cell in rr.select('pool', 'cls').unique().sort('pool', 'cls').iter_rows():
            x = rr.filter((pl.col('pool') == cell[0]) & (pl.col('cls') == cell[1]))
            writer.add_scalar(f'{args.scope}/{name}/{cell[0]}_{cell[1]}/mrr25', x[name].mean(), 0)
            writer.add_scalar(f'{args.scope}/{name}/{cell[0]}_{cell[1]}/rr_delta', (x[name] - x[names[0]]).mean(), 0)
            if name != names[0]:
                writer.add_scalar(f'{args.scope}/{name}/{cell[0]}_{cell[1]}/n_queries_improved',
                                  int((x[name] > x[names[0]]).sum()), 0)
                writer.add_scalar(f'{args.scope}/{name}/{cell[0]}_{cell[1]}/n_queries_displaced',
                                  int((x[name] < x[names[0]]).sum()), 0)
        writer.add_scalar(f'{args.scope}/{name}/headline_rr',
                          float(((weighted[name] * (1 - NON_NP_SHARE) + weighted[f'{name}_clr'] * NON_NP_SHARE)
                                 * weighted['w'].fill_null(0)).sum()), 0)
    # Paired molecule resamples within the declared pool/class cells; no common-supported restriction.
    rng = np.random.default_rng(20261011)
    for name in names[1:]:
        draws = np.zeros(10000)
        for pool, cls in rr.select('pool', 'cls').unique().sort('pool', 'cls').iter_rows():
            x = rr.filter((pl.col('pool') == pool) & (pl.col('cls') == cls))
            delta = (x[name] - x[names[0]]).to_numpy()
            for start in range(0, len(draws), 256):
                n = min(256, len(draws) - start)
                draws[start:start + n] += delta[rng.integers(len(delta), size=(n, len(delta)))].sum(1) / len(rr)
        for key, value in zip(('paired_all_mrr_delta', 'paired_all_ci95_lo', 'paired_all_ci95_hi'),
                              [(rr[name] - rr[names[0]]).mean(), *np.quantile(draws, [.025, .975])], strict=True):
            writer.add_scalar(f'{args.scope}/{name}/{key}', float(value), 0)
    for name in names[1:]:
        estimates = np.zeros(10000)
        selected = weighted.filter(pl.col('w').is_not_null())
        point = 0.0
        for pool, cls in selected.select('pool', 'cls').unique().sort('pool', 'cls').iter_rows():
            x = selected.filter((pl.col('pool') == pool) & (pl.col('cls') == cls))
            delta = ((x[name] - x[names[0]]) * (1 - NON_NP_SHARE)
                     + (x[f'{name}_clr'] - x[f'{names[0]}_clr']) * NON_NP_SHARE).to_numpy()
            weights = x['w'].to_numpy()
            point += float(weights @ delta)
            for start in range(0, len(estimates), 256):
                n = min(256, len(estimates) - start)
                ids = rng.integers(len(x), size=(n, len(x)))
                sampled_weights = weights[ids]
                estimates[start:start + n] += ((sampled_weights * delta[ids]).sum(1)
                                               / sampled_weights.sum(1) * weights.sum())
        for tag, value in zip(('paired_headline_delta', 'paired_headline_ci95_lo', 'paired_headline_ci95_hi'),
                              [point, *np.quantile(estimates, [.025, .975])], strict=True):
            writer.add_scalar(f'{args.scope}/{name}/{tag}', float(value), 0)
    writer.close()


def judge(args):
    from torch.utils.tensorboard import SummaryWriter

    from casmi.studies import lb_calibration
    # Execute the exact historical 14-score likelihood, never present it as a recalibrated hard-C3 forecast.
    lb = ['prior=.119', 'np_prior=.169', 'np_last=.01', 'e7=.325', 'v2base=.318', 'k_np22=.346',
          'e7fix_k=.351', 'joint_x2_hn=.38', 'v3_frag_s2=.466', 'v3_jepa_s2=.45',
          's2_readout=.458', 'npv_s2=.442', 'pnov=.074', 'g_bag8=.484']
    extras = [args.root / p for p in ['data/eval_v2/studies/e7_clr.parquet', 'data/eval_v2/studies/v2base_clr.parquet',
              'data/tmp/v10_eval/query_rr_npv.parquet', 'data/tmp/v10_redteam/probe_rr.parquet']]
    names = [s.split('=', 1)[0] for s in args.arms]
    sys.argv = ['judge', '--rr', str(args.root / 'data/eval_v2/studies/query_rr.parquet'), '--extra',
                *map(str, extras), str(args.out / 'query_rr.parquet'), '--queries', str(args.queries),
                '--lb', *lb, '--predict', *names, '--reference', names[0], '--boot', '2000']
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        lb_calibration.main()
    writer = SummaryWriter(str(args.out / 'tb'))
    section = 'metadata'
    for line in output.getvalue().splitlines():
        if line.startswith('predicted public-LB'):
            section = 'score'
        elif line.startswith('paired difference'):
            section = 'paired_query' if 'query sampling' in line else 'paired_composition'
        match = re.match(r'\s+(\w+):\s+([+-]?[0-9.]+)\s+([+-]?[0-9.]+) / ([+-]?[0-9.]+) / ([+-]?[0-9.]+)', line)
        if match and match[1] in names:
            for tag, value in zip(('mean', 'q05', 'median', 'q95'), match.groups()[1:], strict=True):
                writer.add_scalar(f'exploratory_unrecalibrated_posterior/{section}/{match[1]}/{tag}', float(value), 0)
    writer.close()
    atomic_json(args.out / 'posterior_scope.json', {'calibration': 'historical14score',
        'hard_c3_recalibrated': False, 'prediction_is_observed_leaderboard_uplift': False,
        'limitation': 'Known-formula diagnostic and shifted C3 reach do not recalibrate C3/Z or establish hidden score.'})


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('command', choices=['pools', 'extend', 'formulas', 'generate-all', 'rank', 's2', 'module', 'measured-edits', 'reguided', 'inverse-new', 'prune-analogs', 'report', 'judge'])
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--queries', type=Path)
    ap.add_argument('--bench', type=Path)
    ap.add_argument('--w1-pool', type=Path)
    ap.add_argument('--products', type=Path)
    ap.add_argument('--edits', type=Path)
    ap.add_argument('--guided', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--old', type=Path)
    ap.add_argument('--new', type=Path)
    ap.add_argument('--ranked', type=Path)
    ap.add_argument('--module')
    ap.add_argument('--pool', type=Path)
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--arrays', type=Path)
    ap.add_argument('--corpus', type=Path)
    ap.add_argument('--conditions', type=Path)
    ap.add_argument('--certificate', type=Path)
    ap.add_argument('--formulas', type=Path)
    ap.add_argument('--arms', nargs='*')
    ap.add_argument('--sample-batch', type=int, default=256)
    ap.add_argument('--scope', default='hard_c3_full_stack')
    ap.add_argument('--workers', type=int, default=20)
    args, unknown = ap.parse_known_args()
    args.arguments = unknown[1:] if unknown and unknown[0] == '--' else unknown
    if args.queries is None:
        args.queries = args.root / 'data/splits/queries.parquet'
    {'pools': pools, 'extend': extend, 'formulas': formulas, 'generate-all': generate_all,
     'rank': rank, 's2': s2, 'module': invoke_module, 'measured-edits': measured_edits, 'reguided': reguided, 'inverse-new': inverse_new, 'prune-analogs': prune_analogs, 'report': report, 'judge': judge}[args.command](args)


if __name__ == '__main__':
    main()
