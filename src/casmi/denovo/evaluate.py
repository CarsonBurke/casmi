"""Frozen v13 true-formula reach evaluation; run GPU work only through mlq.

B1 uses measured spectrum conditions. B2 uses a molecule embedding plus a
calibration-half identity-uniform empirical residual. Clean diagnostics use the
clean molecule condition and no relatives. Unsupported frozen queries remain in
all-query denominators. A fixed sample+beam pool is deduplicated by metric key,
sorted by sequence log probability, and truncated once to 512; budget readouts
are prefixes of that same list, never separate favorable draws.

``generate`` writes resumable per-query products and readouts. ``rescore`` uses
the frozen inverse checkpoint on B1 spectra to rank the true-formula edit pool
and the generator pool independently, allowing a same-output-budget comparison.
This diagnostic does not run the end-to-end posterior judge.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from casmi.chem import formula_mass, morgan_fingerprints, parse_formula, tanimoto
from casmi.denovo.bench import sha256, verify, verify_baseline
from casmi.denovo.data import Arrays, retrieve
from casmi.denovo.model import Generator, GeneratorConfig
from casmi.denovo.sample import GeneratedCandidate, GeneratorCondition, beam_search, sample
from casmi.denovo.tokens import Vocab, heavy_counts

ROOT = Path(__file__).resolve().parents[3]
BUDGETS = (32, 128, 512)
PRODUCT_SCHEMA = {'qid': pl.UInt32, 'ik14': pl.String, 'metric_key': pl.String, 'smiles': pl.String,
                  'formula': pl.String, 'mono': pl.Float64, 'generator_logp': pl.Float64,
                  'generator_rank': pl.UInt32, 'generator_beam_rank': pl.UInt32, 'generator_sample_rank': pl.UInt32,
                  'generator_method': pl.String,
                  'generator_nearest_relative': pl.Float64}


def ordered_union(parts: list[list[GeneratedCandidate]], limit: int = 512) -> list[GeneratedCandidate]:
    """Deduplicate without truth access; ties have a stable chemistry-string order."""
    best = {}
    for rows in parts:
        for row in rows:
            previous = best.get(row.key)
            if previous is None or (row.log_probability, row.smiles, row.method) > (
                    previous.log_probability, previous.smiles, previous.method):
                best[row.key] = row
    ordered = sorted(best.values(), key=lambda r: (-r.log_probability, r.key, r.smiles))[:limit]
    return [replace(row, rank=i + 1) for i, row in enumerate(ordered)]


def metrics(queries: pl.DataFrame, products: pl.DataFrame, rank_column: str = 'generator_rank') -> pl.DataFrame:
    """Left join to every frozen query, including zero-output and unsupported cases."""
    truth = queries.select('qid', 'metric_key', 'eligible', *(['pool'] if 'pool' in queries.columns else []))
    hit = (products.join(truth.select('qid', 'metric_key'), on=['qid', 'metric_key'])
           .group_by('qid').agg(pl.col(rank_column).min().alias('truth_rank')))
    counts = products.group_by('qid').agg(pl.len().alias('n_products'))
    out = truth.join(hit, on='qid', how='left', maintain_order='left').join(counts, on='qid', how='left', maintain_order='left')
    return out.with_columns(pl.col('n_products').fill_null(0),
                            *[(pl.col('truth_rank') <= k).fill_null(False).alias(f'recall_{k}') for k in BUDGETS])


def summarize(readout: pl.DataFrame) -> dict:
    result = {}
    groups = [('all', readout), ('supported', readout.filter(pl.col('eligible')))]
    if 'pool' in readout.columns:
        groups += [(pool, readout.filter(pl.col('pool') == pool)) for pool in sorted(readout['pool'].unique())]
    for name, rows in groups:
        result[name] = {'n': len(rows), 'n_products': int(rows['n_products'].sum()),
                        **{f'recall_{k}': float(rows[f'recall_{k}'].mean()) if len(rows) else None for k in BUDGETS}}
    return result


def calibrated_conditions(gm: np.ndarray, residual: np.ndarray, owner: np.ndarray,
                          development: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Uniform calibration identities, then uniform acquisitions within each identity."""
    identities = np.flatnonzero(~development.astype(bool))
    groups = {i: np.flatnonzero(owner == i) for i in identities}
    identities = np.array([i for i in identities if len(groups[i])], dtype=np.int64)
    if not len(identities):
        raise ValueError('no residuals from calibration-half identities')
    chosen = rng.choice(identities, len(gm))
    rows = np.array([rng.choice(groups[i]) for i in chosen], dtype=np.int64)
    condition = gm.astype(np.float32) + residual[rows]
    condition /= np.maximum(np.linalg.norm(condition, axis=1, keepdims=True), 1e-12)
    return condition, rows


def permitted_rows(base_excluded: np.ndarray, identity_excluded: np.ndarray,
                   packed_query: np.ndarray | None = None) -> np.ndarray:
    excluded = np.asarray(base_excluded, bool) | np.asarray(identity_excluded, bool)
    if packed_query is not None:
        excluded |= np.unpackbits(packed_query, bitorder='little')[:len(excluded)].astype(bool)
    return np.flatnonzero(~excluded)


def relative_context(rows: np.ndarray, scores: np.ndarray, arrays: Arrays,
                     embeddings: np.ndarray, device: str = 'cuda') -> dict:
    return {'relative_tokens': torch.as_tensor(np.array(arrays.tokens[rows], dtype=np.int64)[None], device=device),
            'relative_embeddings': torch.as_tensor(np.array(embeddings[rows], dtype=np.float32)[None], device=device),
            'relative_scores': torch.as_tensor(scores[None], dtype=torch.float32, device=device),
            'relative_heavy': torch.as_tensor(np.array(arrays.counts[rows, :-1], dtype=np.float32)[None], device=device)}


def product_table(qid: int, formula: str, rows: list[GeneratedCandidate], relatives: list[str],
                  beam_ranks: dict[str, int] | None = None, sample_ranks: dict[str, int] | None = None) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=PRODUCT_SCHEMA)
    nearest = np.zeros(len(rows))
    if relatives:
        nearest = tanimoto(morgan_fingerprints([r.smiles for r in rows]), morgan_fingerprints(relatives)).max(1)
    data = []
    for row, sim in zip(rows, nearest, strict=True):
        mol = Chem.MolFromSmiles(row.smiles)
        data.append(dict(qid=qid, ik14=Chem.MolToInchiKey(mol)[:14], metric_key=row.key, smiles=row.smiles,
                         formula=formula, mono=float(ExactMolWt(mol)), generator_logp=row.log_probability,
                         generator_rank=row.rank, generator_beam_rank=(beam_ranks or {}).get(row.key),
                         generator_sample_rank=(sample_ranks or {}).get(row.key),
                         generator_method=row.method, generator_nearest_relative=float(sim)))
    return pl.DataFrame(data, schema=PRODUCT_SCHEMA)


def checked_manifest(path: Path) -> dict:
    manifest = json.loads((path / 'manifest.json').read_text())
    for name, digest in manifest.get('outputs', {}).items():
        if sha256(path / name) != digest:
            raise ValueError(f'artifact changed: {path / name}')
    return manifest


def load_generator(checkpoint: Path, corpus: Path) -> tuple[Generator, Vocab, dict]:
    state = torch.load(checkpoint, map_location='cuda', weights_only=False)
    config = state['binding']
    vocab = Vocab(tuple(json.loads((corpus / 'vocab.json').read_text())['tokens']))
    if 'vocab' in state:
        stored = state['vocab']
        tokens = stored['tokens'] if isinstance(stored, dict) else stored
        if tuple(tokens) != vocab.tokens:
            raise ValueError('checkpoint vocabulary differs from evaluation corpus')
    cfg = GeneratorConfig(**state['model_config'])
    if cfg.vocab != len(vocab.tokens) or cfg.pad != vocab.pad:
        raise ValueError('generator configuration and vocabulary differ')
    model = Generator(cfg).to('cuda')
    model.load_state_dict(state['model'])
    return model.eval(), vocab, config


def write_scalars(writer, prefix: str, values: dict, step: int = 0) -> None:
    """Scalar experiment readouts live in TensorBoard; raw observations stay parquet."""
    for name, value in values.items():
        tag = f'{prefix}/{name}'
        if isinstance(value, dict):
            write_scalars(writer, tag, value, step)
        elif isinstance(value, (int, float, bool)):
            writer.add_scalar(tag, value, step)
        elif isinstance(value, list) and all(isinstance(v, (int, float)) for v in value):
            for index, item in enumerate(value):
                writer.add_scalar(f'{tag}/{index}', item, step)


def generate(args) -> None:
    from torch.utils.tensorboard import SummaryWriter

    with SummaryWriter(str(args.out / 'tb'), flush_secs=30) as writer:
        _generate(args, writer)


def _generate(args, writer) -> None:
    session_started = time.monotonic()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('native BF16 CUDA is required; submit evaluation through mlq')
    bench_manifest = verify(args.bench)
    condition_manifest = checked_manifest(args.conditions)
    checked_manifest(args.arrays)
    inputs = {str(p.resolve()): sha256(p) for p in
              [args.checkpoint, args.bench / 'manifest.json', args.conditions / 'manifest.json',
               args.arrays / 'manifest.json', args.arrays / 'keys.npy', args.embeddings,
               args.corpus / 'corpus.parquet', args.corpus / 'vocab.json', Path(__file__),
               Path(__file__).with_name('sample.py'), Path(__file__).with_name('fast_decode.py'),
               Path(__file__).with_name('chemistry.py'),
               Path(__file__).with_name('model.py'),
               Path(__file__).with_name('tokens.py'), Path(__file__).with_name('data.py')]}
    for path in (args.corpus / 'corpus.parquet', args.corpus / 'vocab.json'):
        if bench_manifest['inputs'].get(str(path.resolve())) != inputs[str(path.resolve())]:
            raise ValueError(f'corpus differs from frozen benchmark: {path}')
    model, vocab, config = load_generator(args.checkpoint, args.corpus)
    arrays = Arrays(args.arrays)
    if arrays.keys is None:
        raise ValueError('full corpus metric keys required for retrieval identity exclusion')
    for path, digest in config['inputs'].items():
        if path in inputs and inputs[path] != digest:
            raise ValueError(f'evaluation inputs differ from trained checkpoint binding: {path}')
    embeddings = np.load(args.embeddings, mmap_mode='r')
    if len(embeddings) != bench_manifest['n_corpus'] or len(arrays.tokens) != len(embeddings):
        raise ValueError('corpus, arrays, embedding rows differ')
    base = pl.read_parquet(args.corpus / 'corpus.parquet', columns=['excluded'])['excluded'].to_numpy()
    identity = np.load(args.bench / 'identity_excluded.npy')
    truth_keys = pl.concat([pl.read_parquet(args.bench / f'{b}.parquet').select('metric_key')
                           for b in ('b1', 'b2')])['metric_key'].to_numpy().astype('S14')
    identity = identity | np.isin(arrays.keys, truth_keys) | (arrays.keys == b'')
    masks = np.load(args.bench / 'b1_excluded.packbits.npy', mmap_mode='r')
    queries = np.load(args.conditions / 'queries.npz')
    query_index = {int(q): i for i, q in enumerate(queries['qid'])}
    gm_recent = np.load(args.conditions / 'recent_molecule.npy')
    calibration = np.load(args.conditions / 'calibration.npz')
    dev = np.load(args.conditions / 'development.npy')
    args.out.mkdir(parents=True, exist_ok=True)
    recipe = {'inputs': inputs, 'conditioning_sources': condition_manifest['inputs'], 'checkpoint_config': config, 'draws': args.draws, 'beam_width': args.beam,
              'sample_batch': args.sample_batch, 'temperature': args.temperature, 'budgets': list(BUDGETS),
              'selection': 'sample top512 + beam top512; union metric keys; logp order; truncate512',
              'formula': 'truth formula known; proposal diagnostic, not predicted-formula or full-chain score',
              'b1': 'measured mean-spectrum embedding; query-cap mask + base/identity exclusions for retrieval',
              'b2': 'calibration-half identity-uniform residual bootstrap; base/identity exclusions for retrieval',
              'clean': 'clean molecule embedding, empty relative context; generation without teacher forcing',
              'retrieval': 'exact streamed full per-query permitted corpus; global B1 training union not applied',
              'deterministic_draw_id': 20261011,
              'gate': {'paired_bootstrap_draws': 10000, 'confidence': .95,
                       'decision': 'paired stratified 95% lower gain >0; ready for integration, not adoption'}}
    recipe_path = args.out / 'recipe.json'
    if recipe_path.exists() and json.loads(recipe_path.read_text()) != recipe:
        raise ValueError('output directory already binds another evaluation recipe')
    recipe_path.write_text(json.dumps(recipe, indent=2) + '\n')
    for mode in args.modes:
        table = pl.read_parquet(args.bench / ('b1.parquet' if mode.endswith('b1') else 'b2.parquet'))
        clean = mode.startswith('clean_')
        b1 = mode.endswith('b1')
        if b1:
            indices = np.array([query_index[int(q)] for q in table['qid']], dtype=np.int64)
            condition = queries['molecule' if clean else 'condition'][indices]
            gm = queries['molecule'][indices]
            residual_rows = np.full(len(table), -1)
        else:
            recent_order = pl.read_parquet(args.conditions / 'recent.parquet')['smiles'].to_list()
            if table['smiles'].to_list() != recent_order or len(gm_recent) != len(table):
                raise ValueError('B2 condition rows differ from frozen recent order')
            gm = gm_recent
            condition, residual_rows = ((gm, np.full(len(table), -1)) if clean else calibrated_conditions(
                gm, calibration['residual'], calibration['owner'], dev, np.random.default_rng(20261011)))
        mode_started = time.monotonic()
        folder = args.out / mode
        folder.mkdir(exist_ok=True)
        np.savez(folder / 'conditions.npz', condition=condition, residual_row=residual_rows, qid=table['qid'].to_numpy())
        # Shared-universe B2 retrieval is batched, avoiding a corpus copy for every query.
        common_rows = permitted_rows(base, identity) if not b1 and not clean else None
        for start in range(0, len(table), args.retrieval_batch):
            end = min(start + args.retrieval_batch, len(table))
            batch_rows = batch_scores = None
            if all((folder / f'{int(qid)}.parquet').exists() and
                   (folder / f'{int(qid)}.json').exists() for qid in table['qid'][start:end]):
                for qid in table['qid'][start:end]:
                    record_path = folder / f'{int(qid)}.json'
                    target = folder / f'{int(qid)}.parquet'
                    if json.loads(record_path.read_text()).get('products_sha256') != sha256(target):
                        raise ValueError(f'evaluation shard changed: {target}')
                continue
            batch_retrieval_seconds = 0.0
            pending = [i for i in range(start, end) if not ((folder / f'{int(table["qid"][i])}.parquet').exists()
                and (folder / f'{int(table["qid"][i])}.json').exists())]
            if not clean and not b1 and any(table['eligible'][i] for i in pending):
                e = F.normalize(torch.as_tensor(condition[start:end], dtype=torch.float32, device='cuda'), dim=-1)
                retrieved_at = time.monotonic()
                batch_rows, batch_scores = retrieve(e, embeddings, common_rows, model.config.relatives)
                batch_retrieval_seconds = time.monotonic() - retrieved_at
            for i in range(start, end):
                truth = table.row(i, named=True)
                target = folder / f'{int(truth["qid"])}.parquet'
                record_path = folder / f'{int(truth["qid"])}.json'
                if target.exists() and record_path.exists():
                    record = json.loads(record_path.read_text())
                    if record.get('products_sha256') != sha256(target):
                        raise ValueError(f'evaluation shard changed: {target}')
                    continue
                begun = time.monotonic()
                rows, scores = np.empty(0, np.int64), np.empty(0, np.float32)
                found, sampled, beamed, nsample, nbeam = [], [], [], 0, 0
                if truth['eligible']:
                    e = F.normalize(torch.as_tensor(condition[i:i+1], dtype=torch.float32, device='cuda'), dim=-1)
                    if not clean:
                        if b1:
                            permitted = permitted_rows(base, identity, masks[i])
                            r, s = retrieve(e, embeddings, permitted, model.config.relatives)
                            rows, scores = r[0], s[0]
                        else:
                            rows, scores = batch_rows[i - start], batch_scores[i - start]
                    relative = relative_context(rows, scores, arrays, embeddings) if len(rows) else {}
                    counts = parse_formula(truth['formula'])
                    c = GeneratorCondition(e, torch.as_tensor(heavy_counts(truth['formula'])[None], device='cuda'),
                                           torch.tensor([counts.get('H', 0)], device='cuda'),
                                           torch.tensor([formula_mass(counts)], device='cuda'),
                                           **relative)
                    rng = torch.Generator(device='cuda').manual_seed(20261011 + int(truth['qid']))
                    sampled = sample(model, vocab, c, truth['formula'], n=512, draws=args.draws,
                                     batch_size=args.sample_batch, temperature=args.temperature, rng=rng)
                    beamed = beam_search(model, vocab, c, truth['formula'], n=512, width=args.beam)
                    nsample, nbeam = len(sampled), len(beamed)
                    found = ordered_union([sampled, beamed])
                temporary = target.with_suffix('.tmp.parquet')
                product_table(int(truth['qid']), truth['formula'], found,
                              [arrays.smiles(int(row)) for row in rows],
                              {r.key: r.rank for r in beamed}, {r.key: r.rank for r in sampled}).write_parquet(temporary)
                record = {'qid': int(truth['qid']), 'eligible': truth['eligible'], 'n_sample_unique': nsample,
                          'n_beam_unique': nbeam, 'n_products': len(found), 'n_relatives': len(rows),
                          'sample_draws': args.draws if truth['eligible'] else 0,
                          'beam_width': args.beam if truth['eligible'] else 0,
                          'residual_row': int(residual_rows[i]), 'seconds': time.monotonic() - begun,
                          'products_sha256': sha256(temporary),
                          'batch_retrieval_seconds': batch_retrieval_seconds if i == pending[0] else 0.0}
                temporary_record = record_path.with_suffix('.tmp.json')
                temporary_record.write_text(json.dumps(record) + '\n')
                temporary_record.replace(record_path)
                temporary.replace(target)
                write_scalars(writer, f'identity/{mode}', {
                    name: record[name] for name in ('n_sample_unique', 'n_beam_unique', 'n_products',
                                                   'n_relatives', 'seconds', 'batch_retrieval_seconds')}, i + 1)
                writer.add_scalar(f'progress/{mode}/completed_queries', i + 1, i + 1)
                writer.flush()
                print(f'{mode} query {i + 1}/{len(table)} committed', flush=True)
                if args.session_minutes and time.monotonic() - session_started >= args.session_minutes * 60:
                    print(json.dumps({'generation_session_complete': True, 'pending_mode': mode}), flush=True)
                    return
        products = pl.concat([pl.read_parquet(folder / f'{int(qid)}.parquet') for qid in table['qid']])
        products.sort('qid', 'generator_rank').write_parquet(args.out / f'{mode}_products.parquet')
        readout = metrics(table, products)
        readout.write_parquet(args.out / f'{mode}_reach.parquet')
        summary = summarize(readout)
        summary['recipe_sha256'] = sha256(recipe_path)
        summary['scope'] = recipe['formula']
        records = [json.loads((folder / f'{int(qid)}.json').read_text()) for qid in table['qid']]
        summary['mode'] = mode
        summary['sampling_seconds'] = sum(r['seconds'] for r in records)
        summary['batch_retrieval_seconds'] = sum(r.get('batch_retrieval_seconds', 0.0) for r in records)
        summary['session_wall_seconds'] = time.monotonic() - mode_started
        summary['products_sha256'] = sha256(args.out / f'{mode}_products.parquet')
        summary['reach_sha256'] = sha256(args.out / f'{mode}_reach.parquet')
        summary['actual_sample_draws'] = sum(r['sample_draws'] for r in records)
        summary['actual_products'] = len(products)
        write_scalars(writer, f'generation/{mode}', summary)
        writer.flush()
        completion = {name: summary[name] for name in ('recipe_sha256', 'scope', 'mode',
                                                       'products_sha256', 'reach_sha256')}
        completion['all'] = {'n': len(table)}
        (args.out / f'{mode}.json').write_text(json.dumps(completion, indent=2) + '\n')
        (args.out / 'gate.json').write_text(json.dumps({'status': 'pending_inverse_comparator',
            'ready_for_integration': None, 'required_command': 'rescore measured B1 products and pruned edit baseline'}, indent=2) + '\n')
        print(f'{mode} complete; scalar readouts in TensorBoard', flush=True)


def paired_gate(generated: pl.DataFrame, baseline: pl.DataFrame, draws: int = 10000) -> dict:
    """Paired query bootstrap within declared np/pub cells, frozen before results."""
    if (set(generated['qid']) != set(baseline['qid']) or generated['qid'].n_unique() != len(generated)
            or baseline['qid'].n_unique() != len(baseline)):
        raise ValueError('paired comparator must contain each identical frozen query exactly once')
    joined = (generated.select('qid', 'pool', pl.col('recall_512').cast(pl.Float64).alias('learned'))
              .join(baseline.select('qid', pl.col('recall_512').cast(pl.Float64).alias('edit')), on='qid'))
    delta = joined['learned'].to_numpy() - joined['edit'].to_numpy()
    rng = np.random.default_rng(20261011)
    estimates = np.zeros(draws)
    for pool in sorted(joined['pool'].unique()):
        d = joined.filter(pl.col('pool') == pool).select((pl.col('learned') - pl.col('edit')).alias('delta'))['delta'].to_numpy()
        for start in range(0, draws, 256):
            count = min(256, draws - start)
            estimates[start:start + count] += d[rng.integers(len(d), size=(count, len(d)))].sum(1) / len(joined)
    low, high = np.quantile(estimates, [.025, .975])
    return {'n_queries': len(joined), 'learned_recall_512': float(joined['learned'].mean()),
            'edit_recall_512': float(joined['edit'].mean()), 'gain': float(delta.mean()),
            'paired_gain_95_ci': [float(low), float(high)], 'bootstrap_draws': draws,
            'ready_for_integration': bool(low > 0),
            'decision_rule': 'paired query bootstrap stratified np/pub: 95% lower improvement >0',
            'n_rescues': int((delta > 0).sum()), 'n_losses': int((delta < 0).sum())}


def inverse_rank(products: pl.DataFrame, queries: pl.DataFrame, model, cfg: dict, spectra,
                 workers: int) -> pl.DataFrame:
    from casmi.inverse.score import score_candidates

    # Standard identity dedup before scorer join; metric identity dedup after ranking.
    unique = products.unique(['qid', 'ik14'], keep='first').sort('qid')
    if not len(unique):
        return unique.with_columns(inverse_rank=pl.Series([], dtype=pl.UInt32), inv_mean=pl.Series([], dtype=pl.Float32))
    scored = score_candidates(model, cfg, unique, queries, spectra, 'cuda', workers=workers)
    ranked = (unique.join(scored, on=['qid', 'ik14'])
              .sort(['qid', 'inv_mean', 'metric_key', 'smiles'], descending=[False, True, False, False])
              .unique(['qid', 'metric_key'], keep='first', maintain_order=True))
    return ranked.with_columns(pl.int_range(1, pl.len() + 1).over('qid').cast(pl.UInt32).alias('inverse_rank'))


def rescore(args) -> None:
    from torch.utils.tensorboard import SummaryWriter

    with SummaryWriter(str(args.out / 'tb'), flush_secs=30) as writer:
        _rescore(args, writer)


def _rescore(args, writer) -> None:
    from casmi.inverse.score import load_inverse
    from casmi.spectra import SpectrumStore

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('native BF16 CUDA is required; submit rescoring through mlq')
    verify(args.bench)
    if args.products.name != 'b1_products.parquet':
        raise ValueError('integration comparison requires measured b1_products.parquet, not a clean diagnostic')
    generated_meta = json.loads((args.products.parent / 'b1.json').read_text())
    recipe_path = args.products.parent / 'recipe.json'
    recipe = json.loads(recipe_path.read_text())
    if (generated_meta.get('mode') != 'b1' or generated_meta['recipe_sha256'] != sha256(recipe_path)
            or generated_meta['products_sha256'] != sha256(args.products)
            or recipe['inputs'][str((args.bench / 'manifest.json').resolve())] != sha256(args.bench / 'manifest.json')):
        raise ValueError('measured B1 generator products are not bound to this frozen benchmark/recipe')
    if recipe['conditioning_sources'].get(str(args.inverse.resolve())) != sha256(args.inverse):
        raise ValueError('inverse comparator differs from the measured-condition checkpoint')
    verify_baseline(args.bench, args.baseline)
    q = pl.read_parquet(args.bench / 'b1.parquet')
    if generated_meta['all']['n'] != len(q):
        raise ValueError('measured B1 generation is incomplete')
    model, cfg = load_inverse(args.inverse, 'cuda')
    spectra = SpectrumStore(args.spectra)
    args.out.mkdir(parents=True, exist_ok=True)
    results, readouts = {}, {}
    for name, path in [('edit', args.baseline), ('generator', args.products)]:
        products = pl.read_parquet(path)
        # Use exactly the generator's known-formula condition for the edit comparator.
        products = products.join(q.select('qid', pl.col('formula').alias('truth_formula')), on='qid').filter(
            pl.col('formula') == pl.col('truth_formula')).drop('truth_formula')
        if name == 'generator':
            products = products.filter(pl.col('generator_rank') <= 512)
        ranked = inverse_rank(products, q, model, cfg, spectra, args.workers)
        ranked.write_parquet(args.out / f'{name}_ranked.parquet')
        readout = metrics(q, ranked, 'inverse_rank')
        readout.write_parquet(args.out / f'{name}_reach.parquet')
        results[name] = summarize(readout)
        readouts[name] = readout
    results['scope'] = 'B1 truth formula, inverse cosine ordering, unique metric keys, same 32/128/512 output budgets'
    results['inputs'] = {str(p.resolve()): sha256(p) for p in
                         [args.inverse, args.baseline, args.products, args.bench / 'manifest.json', Path(__file__)]}
    write_scalars(writer, 'inverse_comparison', results)
    comparison = {'scope': results['scope'], 'inputs': results['inputs'],
                  'readouts': {name: sha256(args.out / f'{name}_reach.parquet') for name in readouts}}
    (args.out / 'comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
    gate = paired_gate(readouts['generator'], readouts['edit'])
    gate['comparison_sha256'] = sha256(args.out / 'comparison.json')
    gate['status'] = 'comparable_measured_B1_complete'
    gate['scope'] = results['scope']
    gate['remaining'] = 'Integration, stage-2 refit, and posterior judge with hard-C3 recalibration remain required.'
    write_scalars(writer, 'inverse_comparison/paired_gate', gate)
    decision = {name: gate[name] for name in ('ready_for_integration', 'decision_rule',
                                              'comparison_sha256', 'status', 'scope', 'remaining')}
    (args.out / 'gate.json').write_text(json.dumps(decision, indent=2) + '\n')
    writer.flush()
    print('Inverse comparison complete; scalar readouts in TensorBoard', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('generate')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--corpus', type=Path, default=ROOT / 'data/denovo/corpus')
    p.add_argument('--arrays', type=Path, default=ROOT / 'data/denovo/arrays')
    p.add_argument('--embeddings', type=Path, default=ROOT / 'data/denovo/corpus/embed/emb.f16.npy')
    p.add_argument('--conditions', type=Path, default=ROOT / 'data/denovo/conditions')
    p.add_argument('--bench', type=Path, default=ROOT / 'data/denovo/bench')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--modes', nargs='+', choices=['b1', 'b2', 'clean_b1', 'clean_b2'], default=['b1', 'b2', 'clean_b1', 'clean_b2'])
    p.add_argument('--draws', type=int, default=4096)
    p.add_argument('--beam', type=int, default=512)
    p.add_argument('--sample-batch', type=int, default=256)
    p.add_argument('--temperature', type=float, default=1)
    p.add_argument('--retrieval-batch', type=int, default=32)
    p.add_argument('--session-minutes', type=float, default=25)
    p = sub.add_parser('rescore')
    p.add_argument('--inverse', type=Path, default=ROOT / 'runs/inverse/v3_frag/best.pt')
    p.add_argument('--bench', type=Path, default=ROOT / 'data/denovo/bench')
    p.add_argument('--baseline', type=Path, default=ROOT / 'data/denovo/bench/baseline_products.parquet')
    p.add_argument('--products', type=Path, required=True)
    p.add_argument('--spectra', type=Path, default=ROOT / 'data/corpus/spectra_store')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    (generate if args.command == 'generate' else rescore)(args)


if __name__ == '__main__':
    main()
