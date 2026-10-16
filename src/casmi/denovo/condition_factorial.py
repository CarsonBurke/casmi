"""Development condition intervention with fixed measured-retrieved relatives.

Prepare bindings on CPU; execute only as queued compiled native-BF16 CUDA sessions.
Required cells replace measured by oracle molecule conditioning at identical
production context. Optional empty cells estimate the context interaction.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.tensorboard import SummaryWriter

from casmi.chem import metric_key
from casmi.denovo.chemistry import classify_smiles
from casmi.denovo.data import Arrays, retrieve
from casmi.denovo.dev_generation import (
    atomic_json,
    atomic_parquet,
    object_digest,
    sampling_seed,
    validate_records,
)
from casmi.denovo.evaluate import checked_manifest, load_generator, ordered_union, relative_context
from casmi.denovo.generation_retrieval import BLOCK, retrieve_shared
from casmi.denovo.prepare_hash import digest
from casmi.denovo.sample import (
    DecodeResult,
    GeneratedCandidate,
    GeneratorCondition,
    beam_decode,
    sample_decode,
)
from casmi.denovo.tokens import Vocab
from casmi.denovo.train import development_data

BUDGET = {'draws': 4096, 'beam_width': 512, 'retained': 512, 'temperature': 1.0}
RAW_SCHEMA = {'method': pl.String, 'ordinal': pl.UInt32, 'tokens': pl.List(pl.Int32),
              'log_probability': pl.Float64, 'terminated': pl.Boolean, 'smiles': pl.String,
              'canonical': pl.String, 'metric_key': pl.String, 'status': pl.String}
KEY_SCHEMA = {'metric_key': pl.String, 'smiles': pl.String, 'max_log_probability': pl.Float64,
              'sample_count': pl.UInt32, 'sample_frequency': pl.Float64,
              'sample_distinct_strings': pl.UInt32, 'sample_observed_string_log_mass': pl.Float64,
              'sample_rank': pl.UInt32, 'beam_rank': pl.UInt32, 'union_rank': pl.UInt32}


def account(result: DecodeResult, vocab: Vocab, formula: str) -> pl.DataFrame:
    """Validate every outcome, caching chemistry by spelling while retaining draws."""
    cache, rows = {}, []
    for i, (ids, score) in enumerate(zip(result.sequences, result.log_probabilities, strict=True)):
        if not math.isfinite(score):
            raise FloatingPointError('nonfinite raw sequence score')
        terminated = vocab.eos in ids
        smiles = vocab.decode(ids) if terminated else None
        if smiles is None:
            status, canonical, key = 'incomplete', None, None
        else:
            if smiles not in cache:
                cache[smiles] = classify_smiles(smiles, formula)
            status, canonical, key = cache[smiles]
        rows.append({'method': result.method, 'ordinal': i, 'tokens': list(ids),
                     'log_probability': score, 'terminated': terminated, 'smiles': smiles,
                     'canonical': canonical, 'metric_key': key, 'status': status})
    return pl.DataFrame(rows, schema=RAW_SCHEMA)


def selected(raw: pl.DataFrame, method: str, limit: int) -> list[GeneratedCandidate]:
    """Match legacy metric maximum score and first-spelling tie order exactly."""
    found = {}
    # First collapse exact spellings, as validate_candidates does before chemistry.
    strings = {}
    for r in raw.filter((pl.col('method') == method) & (pl.col('status') == 'valid')).iter_rows(named=True):
        old = strings.get(r['smiles'])
        if old is None or r['log_probability'] > old['log_probability']:
            strings[r['smiles']] = r
    for ordinal, r in enumerate(strings.values()):
        old = found.get(r['metric_key'])
        if old is None:
            found[r['metric_key']] = [r['canonical'], r['log_probability'], ordinal]
        elif r['log_probability'] > old[1]:
            old[:2] = r['canonical'], r['log_probability']
    ordered = sorted(found.items(), key=lambda item: (-item[1][1], item[1][2]))[:limit]
    return [GeneratedCandidate(s, k, score, i + 1, method)
            for i, (k, (s, score, _)) in enumerate(ordered)]


def proposal_readout(raw: pl.DataFrame, truth: str, retained: int = 512) -> tuple[pl.DataFrame, dict]:
    sample = selected(raw, 'sample', retained)
    beam = selected(raw, 'beam', retained)
    union = ordered_union([sample, beam], retained)
    ranks = [{r.key: r.rank for r in part} for part in (sample, beam, union)]
    valid = raw.filter(pl.col('status') == 'valid')
    rows = []
    sample_draws = raw.filter(pl.col('method') == 'sample').height
    groups = {}
    for row in valid.iter_rows(named=True):
        groups.setdefault(row['metric_key'], []).append(row)
    for key, group in groups.items():
        samples = [r for r in group if r['method'] == 'sample']
        distinct = {}
        for r in samples:
            distinct[r['smiles']] = max(r['log_probability'], distinct.get(r['smiles'], -math.inf))
        values = np.asarray(list(distinct.values()))
        # Distinct observed spellings only; repeated draws do not double-count mass.
        log_mass = float(np.logaddexp.reduce(values)) if len(values) else None
        winner = max(group, key=lambda r: r['log_probability'])
        rows.append({'metric_key': key, 'smiles': winner['canonical'],
                     'max_log_probability': winner['log_probability'], 'sample_count': len(samples),
                     'sample_frequency': len(samples) / sample_draws if sample_draws else 0.,
                     'sample_distinct_strings': len(distinct), 'sample_observed_string_log_mass': log_mass,
                     'sample_rank': ranks[0].get(key), 'beam_rank': ranks[1].get(key),
                     'union_rank': ranks[2].get(key)})
    products = pl.DataFrame(rows, schema=KEY_SCHEMA)
    truth_row = products.filter(pl.col('metric_key') == truth)
    read = {'raw_sample_draws': sample_draws, 'raw_completed_beam_hypotheses': raw.filter(pl.col('method') == 'beam').height,
            'valid_outcomes': len(valid), 'valid_metric_keys': len(products),
            'sample_metric_keys': valid.filter(pl.col('method') == 'sample')['metric_key'].n_unique(),
            'beam_metric_keys': valid.filter(pl.col('method') == 'beam')['metric_key'].n_unique(),
            'sample_selected_count': len(sample), 'beam_selected_count': len(beam), 'union_selected_count': len(union),
            'truth_valid_support': bool(len(truth_row)),
            'truth_sample_support': bool(len(valid.filter((pl.col('method') == 'sample') & (pl.col('metric_key') == truth)))),
            'truth_beam_support': bool(len(valid.filter((pl.col('method') == 'beam') & (pl.col('metric_key') == truth)))),
            'truth_sample_rank': ranks[0].get(truth), 'truth_beam_rank': ranks[1].get(truth),
            'truth_union_rank': ranks[2].get(truth)}
    for status in ('incomplete', 'invalid', 'formula_mismatch', 'metric_unsupported'):
        read[f'outcomes_{status}'] = raw.filter(pl.col('status') == status).height
    return products, read


def all_queries(conditions: Path, vocab: Vocab, max_len: int, expected: int):
    records, coverage = development_data(conditions, vocab, max_len)
    validate_records(records, coverage, len(records[0]['embedding']))
    supported = {r['key']: r for r in records}
    table = pl.read_parquet(conditions / 'validation.parquet')
    held = np.load(conditions / 'development.npy')
    calibration = np.load(conditions / 'calibration.npz')
    seen, queries = set(), []
    for row_id in np.flatnonzero(held):
        row = table.row(int(row_id), named=True)
        key = metric_key(row['smiles'])
        if key is None or key in seen:
            continue
        seen.add(key)
        acquisitions = np.flatnonzero(calibration['owner'] == row_id)
        queries.append({'qid': len(queries), 'metric_key': key, 'validation_row': int(row_id),
                        'formula': row['formula'], 'supported': key in supported,
                        'spectrum_id': int(calibration['spectra'][acquisitions[0]]) if len(acquisitions) else None})
    if len(queries) != expected or coverage['identities'] != expected:
        raise ValueError(f'full development denominator differs from frozen {expected}')
    return pl.DataFrame(queries, schema_overrides={'qid': pl.UInt32, 'spectrum_id': pl.Int64}), supported, coverage


def verify_outputs(folder: Path, binding: str, names: set[str]) -> bool:
    marker = folder / 'complete.json'
    if not marker.exists():
        return False
    meta = json.loads(marker.read_text())
    if meta['binding_sha256'] != binding or set(meta['outputs']) != names:
        raise ValueError('shard binding or payload differs')
    for name, expected in meta['outputs'].items():
        if digest(folder / name) != expected:
            raise ValueError(f'shard payload changed: {folder / name}')
    return True


def commit_outputs(folder: Path, binding: str, tables: dict[str, pl.DataFrame]):
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        atomic_parquet(folder / name, frame)
    atomic_json(folder / 'complete.json', {'binding_sha256': binding,
                                         'outputs': {name: digest(folder / name) for name in tables}})


def prepare(args):
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    vocab = Vocab(tuple(json.loads((args.corpus / 'vocab.json').read_text())['tokens']))
    queries, _, coverage = all_queries(args.conditions, vocab, state['model_config']['max_len'], args.expected_identities)
    condition_meta = checked_manifest(args.conditions)
    checked_manifest(args.arrays)
    corpus_meta = json.loads((args.corpus / 'manifest.json').read_text())
    expected_embed = corpus_meta['artifacts']['embed/emb.f16.npy']['sha256']
    if digest(args.embeddings) != expected_embed:
        raise ValueError('retrieval embeddings differ from certified corpus')
    inverse_hashes = [v for p, v in condition_meta['inputs'].items() if Path(p).name == 'best.pt']
    if inverse_hashes != [corpus_meta['embedding_metadata']['checkpoint_sha256']]:
        raise ValueError('retrieval and condition inverse checkpoints differ')
    if corpus_meta['artifacts']['vocab.json']['sha256'] != digest(args.corpus / 'vocab.json'):
        raise ValueError('vocabulary differs from certified corpus')
    # Match frozen checkpoint inputs by content; source paths may be archived.
    if corpus_meta['artifacts']['corpus.parquet']['sha256'] != digest(args.corpus / 'corpus.parquet'):
        raise ValueError('corpus differs from certified checkpoint corpus')
    for directory, names in (
            (args.arrays, ('manifest.json', 'keys.npy')),
            (args.conditions, ('manifest.json', 'calibration.npz', 'development.npy')),
            (args.corpus, ('manifest.json',))):
        for name in names:
            prior = [v for p, v in state['binding']['inputs'].items()
                     if Path(p).name == name and Path(p).parent.name == directory.name]
            if prior != [digest(directory / name)]:
                raise ValueError(f'checkpoint input differs: {directory / name}')
    paths = [args.checkpoint, args.embeddings, args.corpus / 'corpus.parquet', args.corpus / 'vocab.json',
             args.corpus / 'manifest.json', args.arrays / 'manifest.json', args.arrays / 'keys.npy',
             args.conditions / 'manifest.json', args.conditions / 'validation.parquet',
             args.conditions / 'development.npy', args.conditions / 'calibration.npz']
    paths += sorted(Path(__file__).parents[1].rglob('*.py'))
    paths += [Path(__file__).parents[3] / 'scripts/v13/run_condition_factorial.py']
    binding = {'artifacts': {n: str(getattr(args, n).resolve())
                             for n in ('checkpoint', 'corpus', 'arrays', 'conditions', 'embeddings')},
               'inputs': {str(p.resolve()): digest(p) for p in paths},
               'checkpoint_step': int(state['step']),
               'config': state['model_config'], 'coverage': coverage, 'budget': BUDGET,
               'sample_batch': args.sample_batch,
               'cells': ['measured_fixed', 'clean_fixed'] + (['measured_empty', 'clean_empty'] if args.empty_cells else []),
               'query_rows': queries.to_dicts(),
               'scope': 'development known-formula oracle intervention; no B1/B2 selection; no uplift claim',
               'retrieval': 'full corpus nonexcluded nonempty keys excluding every validation metric identity; measured scores fixed',
               'retrieval_execution': {'implementation': 'shared-corpus-blocks-per-query-fp32',
                                       'block': BLOCK, 'tie_breaking': 'unchanged per-query torch.topk'},
               'acquisition': 'first eligible acquisition per development identity, matching existing development diagnostic; not production multi-acquisition aggregation',
               'beam_scope': 'finite EOS continuations archived across beam positions; discarded non-EOS branches unavailable'}
    existing = args.out / 'recipe.json'
    if existing.exists() and json.loads(existing.read_text()) != binding:
        raise ValueError('immutable recipe differs; choose a distinct output')
    atomic_json(existing, binding)
    atomic_parquet(args.out / 'queries.parquet', queries)
    return binding


def log_scalars(writer, cell: str, reads: list[dict], denominator: int, step: int, scope: str):
    for field in ('truth_valid_support', 'truth_sample_support', 'truth_beam_support'):
        writer.add_scalar(f'{scope}/{cell}/{field}', sum(bool(r[field]) for r in reads) / denominator, step)
    for k in (1, 32, 128, 512):
        hits = sum(r['truth_union_rank'] is not None and r['truth_union_rank'] <= k for r in reads)
        writer.add_scalar(f'{scope}/{cell}/recall_{k}', hits / denominator, step)


def verify_certificate(out: Path, binding: dict):
    certificate = json.loads((out / 'certificate.json').read_text())
    if (certificate.get('status') != 'complete'
            or certificate.get('binding_sha256') != object_digest(binding)
            or certificate.get('budget') != binding['budget']
            or set(certificate.get('cells', [])) != set(binding['cells'])
            or certificate.get('raw_selection_parity') is not True
            or certificate.get('native_bf16_caches') is not True):
        raise ValueError('CUDA preparation certificate does not bind this recipe')
    root = out / 'shards' / f'{certificate["qid"]:06d}'
    for cell in binding['cells']:
        if not verify_outputs(root / cell, object_digest(binding), {'raw.parquet', 'products.parquet', 'readout.parquet'}):
            raise ValueError('certificate raw/selection evidence is incomplete')
    if not verify_outputs(root / 'context', object_digest(binding), {'relatives.parquet'}):
        raise ValueError('certificate relative evidence is incomplete')
    return certificate


def certify_caches(model):
    states = getattr(model, '_denovo_decode_workspaces', {})
    if not states:
        raise ValueError('compiled decode workspaces missing')
    for state in states.values():
        tensors = [*state.cache.keys, *state.cache.values,
                   *(tensor for pair in state.cache.cross for tensor in pair)]
        if any(t.dtype != torch.bfloat16 for t in tensors):
            raise ValueError('decoder caches must remain native BF16')


def initialize_cuda():
    from casmi.cuda_graph import use_expandable_segments
    use_expandable_segments()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('queued native BF16 CUDA required')
    torch.set_float32_matmul_precision('high')


def pending_context_queries(queries: pl.DataFrame, out: Path, binding_sha: str,
                            cells: list[str], *, certify: bool = False) -> list[dict]:
    """Only retrieve supported, uncompleted contexts in this exact bound universe."""
    names = {'raw.parquet', 'products.parquet', 'readout.parquet'}
    pending = []
    for q in queries.iter_rows(named=True):
        if not q['supported']:
            continue
        root = out / 'shards' / f'{q["qid"]:06d}'
        needs_decode = certify or any(not verify_outputs(root / cell, binding_sha, names) for cell in cells)
        if needs_decode and not verify_outputs(root / 'context', binding_sha, {'relatives.parquet'}):
            pending.append(q)
        if certify:
            # Certification executes the first supported identity, not the full
            # experiment. A subsequent session prepares all remaining contexts.
            break
    return pending


def execute(args):
    started = time.monotonic()
    binding = json.loads((args.out / 'recipe.json').read_text())
    if binding.get('retrieval_execution') != {
            'implementation': 'shared-corpus-blocks-per-query-fp32',
            'block': BLOCK, 'tie_breaking': 'unchanged per-query torch.topk'}:
        raise ValueError('this runtime requires a newly bound shared-retrieval recipe')
    if binding['artifacts'] != {n: str(getattr(args, n).resolve()) for n in binding['artifacts']}:
        raise ValueError('session artifact locations differ from frozen recipe')
    if not args.certify:
        verify_certificate(args.out, binding)
    checked_manifest(args.arrays)
    # Every session verifies numerical sources and immutable content before execution.
    for path, expected in binding['inputs'].items():
        if digest(Path(path)) != expected:
            raise ValueError(f'frozen input changed: {path}')
    if args.sample_batch != binding['sample_batch'] or args.empty_cells != ('measured_empty' in binding['cells']):
        raise ValueError('session options differ from frozen recipe')
    initialize_cuda()
    model, vocab, _ = load_generator(args.checkpoint, args.corpus)
    queries, records, coverage = all_queries(args.conditions, vocab, model.config.max_len, args.expected_identities)
    if queries.to_dicts() != binding['query_rows']:
        raise ValueError('development query identity/acquisition list changed')
    arrays, embeddings = Arrays(args.arrays), np.load(args.embeddings, mmap_mode='r')
    if arrays.keys is None or len(arrays.tokens) != len(embeddings):
        raise ValueError('retrieval arrays/embeddings/keys are not aligned')
    corpus = pl.read_parquet(args.corpus / 'corpus.parquet', columns=['excluded'])
    validation_keys = [metric_key(s) for s in pl.read_parquet(args.conditions / 'validation.parquet')['smiles']]
    permitted = np.flatnonzero(~corpus['excluded'].to_numpy() & (arrays.keys != b'')
                              & ~np.isin(arrays.keys, np.asarray(validation_keys, dtype='S14')))
    if len(corpus) != len(embeddings) or arrays.tokens.shape[1] != model.config.rel_len:
        raise ValueError('corpus retrieval/model capacities differ')
    binding_sha = object_digest(binding)
    names = {'raw.parquet', 'products.parquet', 'readout.parquet'}
    writer = SummaryWriter(str(args.out / 'tb'))
    accumulated = {cell: [] for cell in binding['cells']}
    try:
        missing_contexts = pending_context_queries(queries, args.out, binding_sha,
                                                   binding['cells'], certify=args.certify)
        if missing_contexts:
            began = time.monotonic()
            conditions = torch.as_tensor(np.stack([records[q['metric_key']]['embedding']
                                                   for q in missing_contexts]), device='cuda')
            rows, scores = retrieve_shared(conditions, embeddings, permitted, model.config.relatives)
            for q, relative_rows, relative_scores in zip(missing_contexts, rows, scores, strict=True):
                rels = pl.DataFrame({'corpus_row': relative_rows, 'score': relative_scores,
                                     'metric_key': [bytes(arrays.keys[i]).decode() for i in relative_rows]})
                commit_outputs(args.out / 'shards' / f'{q["qid"]:06d}' / 'context', binding_sha,
                               {'relatives.parquet': rels})
            writer.add_scalar('cost/shared_retrieval_seconds', time.monotonic() - began, 0)
            writer.add_scalar('cost/shared_retrieval_queries', len(missing_contexts), 0)
        completed_shards = sum(verify_outputs(args.out / 'shards' / f'{q["qid"]:06d}' / cell, binding_sha, names)
                               for q in queries.iter_rows(named=True) for cell in binding['cells'])
        writer.add_scalar('progress/completed_condition_queries', completed_shards, completed_shards)
        for q in queries.iter_rows(named=True):
            qid, key = q['qid'], q['metric_key']
            root = args.out / 'shards' / f'{qid:06d}'
            pending = [cell for cell in binding['cells'] if args.certify or not verify_outputs(root / cell, binding_sha, names)]
            context, relative_rows = {}, np.empty(0, np.int64)
            if pending and q['supported']:
                context_path = root / 'context'
                if verify_outputs(context_path, binding_sha, {'relatives.parquet'}):
                    rels = pl.read_parquet(context_path / 'relatives.parquet')
                    relative_rows, scores = rels['corpus_row'].to_numpy(), rels['score'].to_numpy()
                else:
                    e = torch.as_tensor(np.array(records[key]['embedding'])[None], device='cuda')
                    rows, values = retrieve(e, embeddings, permitted, model.config.relatives)
                    relative_rows, scores = rows[0], values[0]
                    rels = pl.DataFrame({'corpus_row': relative_rows, 'score': scores,
                                         'metric_key': [bytes(arrays.keys[i]).decode() for i in relative_rows]})
                    commit_outputs(context_path, binding_sha, {'relatives.parquet': rels})
                if len(relative_rows):
                    context = relative_context(relative_rows, scores, arrays, embeddings)
            for cell in binding['cells']:
                folder = root / cell
                if not args.certify and verify_outputs(folder, binding_sha, names):
                    read = pl.read_parquet(folder / 'readout.parquet').row(0, named=True)
                else:
                    began = time.monotonic()
                    torch.cuda.reset_peak_memory_stats()
                    raw = pl.DataFrame(schema=RAW_SCHEMA)
                    if q['supported']:
                        row = records[key]
                        embedding = row['clean'] if cell.startswith('clean') else row['embedding']
                        c = GeneratorCondition(torch.as_tensor(np.array(embedding)[None], device='cuda'),
                            torch.as_tensor(row['heavy'][None], device='cuda'),
                            torch.tensor([row['hydrogen']], device='cuda'), torch.tensor([row['mass']], device='cuda'),
                            **(context if cell.endswith('fixed') else {}))
                        rng = torch.Generator(device='cuda').manual_seed(sampling_seed(key))
                        sampled = sample_decode(model, vocab, c, row['formula'], draws=BUDGET['draws'],
                                                batch_size=args.sample_batch, rng=rng)
                        beamed = beam_decode(model, vocab, c, row['formula'], width=BUDGET['beam_width'])
                        raw = pl.concat([account(sampled, vocab, row['formula']), account(beamed, vocab, row['formula'])])
                        if args.certify:
                            if len(sampled.sequences) != BUDGET['draws'] or any(
                                    len(ids) != model.config.max_len for result in (sampled, beamed) for ids in result.sequences):
                                raise ValueError('full draw/position capacity was not exercised')
                            for result in (sampled, beamed):
                                if result.select(vocab, row['formula'], 512) != selected(raw, result.method, 512):
                                    raise ValueError('raw accounting changes legacy selected candidates')
                            certify_caches(model)
                    products, read = proposal_readout(raw, key)
                    read.update(qid=qid, cell=cell, metric_key=key, supported=q['supported'],
                                n_relatives=len(relative_rows) if cell.endswith('fixed') else 0)
                    # Durations and memory are scalar metrics only; operational JSON binds artifacts.
                    writer.add_scalar(f'cost/{cell}/seconds', time.monotonic() - began, qid)
                    writer.add_scalar(f'cost/{cell}/cuda_peak_bytes', torch.cuda.max_memory_allocated(), qid)
                    completed_shards += 1
                    writer.add_scalar('progress/completed_condition_queries', completed_shards, completed_shards)
                    commit_outputs(folder, binding_sha, {'raw.parquet': raw, 'products.parquet': products,
                                   'readout.parquet': pl.DataFrame([read], schema_overrides={'qid': pl.UInt32,
                                       'truth_sample_rank': pl.UInt32, 'truth_beam_rank': pl.UInt32, 'truth_union_rank': pl.UInt32})})
                accumulated[cell].append(read)
                for name, value in read.items():
                    if name != 'qid' and isinstance(value, (bool, int, float)):
                        writer.add_scalar(f'identity/{cell}/{name}', value, qid)
                log_scalars(writer, cell, accumulated[cell], len(accumulated[cell]), qid, 'completed')
                log_scalars(writer, cell, accumulated[cell], coverage['identities'], qid, 'all_lower_bound')
                writer.flush()
                if not args.certify and cell in pending and time.monotonic() - started >= args.session_minutes * 60:
                    atomic_json(args.out / 'session.json', {'complete': False, 'binding_sha256': binding_sha})
                    return
            if args.certify and q['supported']:
                if len(relative_rows) != model.config.relatives:
                    raise ValueError('preparation requires full production relative context')
                for path, expected in binding['inputs'].items():
                    if digest(Path(path)) != expected:
                        raise ValueError(f'frozen input changed during preparation: {path}')
                atomic_json(args.out / 'certificate.json', {'status': 'complete',
                    'binding_sha256': binding_sha, 'budget': binding['budget'], 'cells': binding['cells'],
                    'qid': qid, 'relative_rows': relative_rows.tolist(),
                    'raw_selection_parity': True, 'native_bf16_caches': True,
                    'scope': 'actual full-budget compiled CUDA preparation and raw-selection parity; no quality claim'})
                return
        for cell, reads in accumulated.items():
            log_scalars(writer, cell, reads, coverage['identities'], binding['checkpoint_step'], 'final_all')
        atomic_json(args.out / 'complete.json', {'binding_sha256': binding_sha,
                     'queries_sha256': digest(args.out / 'queries.parquet'), 'cells': binding['cells']})
        atomic_json(args.out / 'session.json', {'complete': True, 'binding_sha256': binding_sha})
    finally:
        writer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'corpus', 'arrays', 'conditions', 'embeddings', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--verify-certificate', action='store_true', help='CPU verification through the selected frozen source')
    p.add_argument('--certify', action='store_true', help='queued full-budget actual first supported query preparation; required before sessions')
    p.add_argument('--empty-cells', action='store_true')
    p.add_argument('--sample-batch', type=int, default=4096)
    p.add_argument('--expected-identities', type=int, default=436)
    p.add_argument('--session-minutes', type=float, default=25)
    args = p.parse_args()
    if args.sample_batch <= 0 or BUDGET['draws'] % args.sample_batch or not 0 < args.session_minutes <= 25:
        raise ValueError('batch must divide full draws; session must be positive and at most25minutes')
    if sum((args.prepare, args.certify, args.verify_certificate)) > 1:
        raise ValueError('preparation, CUDA certification and verification are separate phases')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.verify_certificate:
            verify_certificate(args.out, json.loads((args.out / 'recipe.json').read_text()))
        elif args.prepare:
            prepare(args)
        else:
            execute(args)


if __name__ == '__main__':
    main()
