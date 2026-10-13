"""Development-only generation diagnostic: known formula, no retrieved relatives.

This uses every supported development identity, retaining unsupported identities
in the final denominator. It is neither production retrieval nor an uplift estimate.
Model execution requires queued native BF16 CUDA. Scalar readouts use TensorBoard.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.tensorboard import SummaryWriter

from casmi.denovo.evaluate import checked_manifest, load_generator, ordered_union, product_table
from casmi.denovo.prepare_hash import digest
from casmi.denovo.sample import GeneratorCondition, beam_search, sample
from casmi.denovo.tokens import HEAVY
from casmi.denovo.train import development_data

BUDGETS = (1, 32, 128)
MODES = ('measured', 'clean')
LIMITS = {'conditioning': 'known true formula; no relatives context ablation',
          'selection': 'immutable selected EMA checkpoint; development only',
          'scope': 'not production retrieval, B1/B2, or leaderboard uplift',
          'draws': 256, 'sample_batch': 128, 'beam_width': 32, 'union_limit': 128}


def object_digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_records(records: list[dict], coverage: dict, dimension: int) -> None:
    if (not records or coverage['supported'] != len(records)
            or coverage['identities'] != len(records) + coverage['unsupported']):
        raise ValueError('supported/unsupported development identity denominators differ')
    if len({r['key'] for r in records}) != len(records):
        raise ValueError('development identities must be metric unique')
    for row in records:
        for name in ('embedding', 'clean'):
            value = np.asarray(row[name])
            if value.shape != (dimension,) or not np.isfinite(value).all() or np.linalg.norm(value) < .9:
                raise ValueError(f'invalid {name} embedding shape or values')
        if (np.asarray(row['heavy']).shape != (len(HEAVY),) or not np.isfinite(row['heavy']).all()
                or (np.asarray(row['heavy']) < 0).any() or not math.isfinite(row['mass'])
                or row['mass'] <= 0 or row['hydrogen'] < 0):
            raise ValueError('invalid development formula features')


def query_digest(records: list[dict], coverage: dict) -> str:
    return object_digest({'coverage': coverage, 'queries': [
        {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in row.items()}
        for row in records]})


def sampling_seed(key: str) -> int:
    """Identity-fixed sampling stream, independent of resume order and condition mode."""
    return int.from_bytes(hashlib.sha256(('v13-development:' + key).encode()).digest()[:8], 'little') % (2**63)


def shard_readout(qid: int, mode: str, truth: str, products: pl.DataFrame, sample_unique: int = 0, beam_unique: int = 0) -> pl.DataFrame:
    matched = products.filter(pl.col('metric_key') == truth)
    rank = int(matched['generator_rank'].min()) if len(matched) else None
    return pl.DataFrame({'qid': [qid], 'mode': [mode], 'metric_key': [truth],
                         'truth_rank': [rank], 'n_products': [len(products)],
                         'n_sample_unique': [sample_unique], 'n_beam_unique': [beam_unique]},
                        schema={'qid': pl.UInt32, 'mode': pl.String, 'metric_key': pl.String,
                                'truth_rank': pl.UInt32, 'n_products': pl.UInt32,
                                'n_sample_unique': pl.UInt32, 'n_beam_unique': pl.UInt32})


def readouts(rows: pl.DataFrame, identities: int) -> dict[str, float]:
    if identities < len(rows) or identities < 1:
        raise ValueError('all-identity denominator cannot omit completed queries')
    return {'mean_output_count': float(rows['n_products'].sum()) / identities,
            'mean_sample_unique': float(rows['n_sample_unique'].sum()) / identities,
            'mean_beam_unique': float(rows['n_beam_unique'].sum()) / identities,
            **{f'recall_{k}': float((rows['truth_rank'] <= k).fill_null(False).sum()) / identities
               for k in BUDGETS}}


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_parquet(path: Path, table: pl.DataFrame) -> None:
    temporary = path.with_suffix('.tmp.parquet')
    table.write_parquet(temporary)
    temporary.replace(path)


def verify_shard(path: Path, binding_sha: str) -> bool:
    marker = path / 'complete.json'
    if not marker.exists():
        return False
    saved = json.loads(marker.read_text())
    if saved['binding_sha256'] != binding_sha:
        raise ValueError('development shard belongs to another frozen diagnostic')
    for name, expected in saved['outputs'].items():
        if digest(path / name) != expected:
            raise ValueError(f'development shard changed: {path / name}')
    if set(saved['outputs']) != {'products.parquet', 'readout.parquet'}:
        raise ValueError('incomplete development shard manifest')
    return True


def main() -> None:
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', '--ckpt', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--conditions', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--session-minutes', type=float, default=25)
    args = parser.parse_args()
    if args.session_minutes <= 0 or not math.isfinite(args.session_minutes):
        raise ValueError('session duration must be finite and positive')
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / '.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('queued native BF16 CUDA is required')
    checked_manifest(args.conditions)
    model, vocab, checkpoint_binding = load_generator(args.checkpoint, args.corpus)
    records, coverage = development_data(args.conditions, vocab, model.config.max_len)
    validate_records(records, coverage, model.config.d_embed)
    paths = [args.checkpoint, args.corpus / 'vocab.json', args.corpus / 'manifest.json', args.conditions / 'manifest.json',
             args.conditions / 'validation.parquet', args.conditions / 'development.npy',
             args.conditions / 'calibration.npz']
    paths += sorted(Path(__file__).parents[1].rglob('*.py'))
    binding = {'inputs': {str(p.resolve()): digest(p) for p in paths},
               'queries_sha256': query_digest(records, coverage), 'coverage': coverage,
               'limits': LIMITS, 'checkpoint_step': int(torch.load(
                   args.checkpoint, map_location='cpu', weights_only=False)['step'])}
    # Matching content is required even when source and checkpoint snapshots live
    # at different absolute paths. Conditions are matched by unique filename.
    vocab_hashes = [v for p, v in checkpoint_binding['inputs'].items() if Path(p).name == 'vocab.json']
    # The training recipe binds the corpus manifest rather than vocab directly.
    # Check the manifest too, which certifies its output vocabulary hash.
    corpus_meta = json.loads((args.corpus / 'manifest.json').read_text())
    if vocab_hashes and vocab_hashes != [digest(args.corpus / 'vocab.json')]:
        raise ValueError('vocabulary differs from selected checkpoint')
    corpus_prior = [v for p, v in checkpoint_binding['inputs'].items()
                    if Path(p).name == 'manifest.json' and Path(p).parent.name == args.corpus.name]
    if corpus_prior != [digest(args.corpus / 'manifest.json')]:
        raise ValueError('corpus manifest differs from selected checkpoint')
    if corpus_meta['artifacts']['vocab.json']['sha256'] != digest(args.corpus / 'vocab.json'):
        raise ValueError('corpus vocabulary differs from certified training artifact')
    for name in ('manifest.json', 'calibration.npz', 'development.npy'):
        actual = digest(args.conditions / name)
        prior = [v for p, v in checkpoint_binding['inputs'].items()
                 if Path(p).name == name and Path(p).parent.name == args.conditions.name]
        if len(prior) != 1 or prior[0] != actual:
            raise ValueError(f'development input differs from selected checkpoint: {name}')
    binding_sha = object_digest(binding)
    args.out.mkdir(parents=True, exist_ok=True)
    recipe = args.out / 'recipe.json'
    if recipe.exists() and json.loads(recipe.read_text()) != binding:
        raise ValueError('immutable diagnostic binding changed; use a distinct output')
    atomic_json(recipe, binding)
    torch.set_float32_matmul_precision('high')
    writer = SummaryWriter(str(args.out / 'tb'))
    writer.add_text('diagnostic/scope', json.dumps(LIMITS), binding['checkpoint_step'])
    complete = True
    accumulated = {mode: [] for mode in MODES}
    for mode in MODES:
        for qid in range(len(records)):
            shard = args.out / 'shards' / mode / f'{qid:06d}'
            if verify_shard(shard, binding_sha):
                accumulated[mode].append(pl.read_parquet(shard / 'readout.parquet'))
    try:
        for qid, row in enumerate(records):
            for mode in MODES:
                shard = args.out / 'shards' / mode / f'{qid:06d}'
                if verify_shard(shard, binding_sha):
                    continue
                embedding = row['embedding'] if mode == 'measured' else row['clean']
                condition = GeneratorCondition(
                    torch.as_tensor(np.array(embedding)[None], device='cuda'),
                    torch.as_tensor(row['heavy'][None], device='cuda'),
                    torch.tensor([row['hydrogen']], device='cuda'),
                    torch.tensor([row['mass']], device='cuda'))
                rng = torch.Generator(device='cuda').manual_seed(sampling_seed(row['key']))
                sampled = sample(model, vocab, condition, row['formula'], n=128, draws=256,
                                 batch_size=128, rng=rng)
                beamed = beam_search(model, vocab, condition, row['formula'], n=128, width=32)
                found = ordered_union([sampled, beamed], limit=128)
                if any(not math.isfinite(r.log_probability) for r in found):
                    raise FloatingPointError('generation produced a nonfinite sequence score')
                products = product_table(qid, row['formula'], found, [],
                                         {r.key: r.rank for r in beamed}, {r.key: r.rank for r in sampled})
                readout = shard_readout(qid, mode, row['key'], products, len(sampled), len(beamed))
                shard.mkdir(parents=True, exist_ok=True)
                atomic_parquet(shard / 'products.parquet', products)
                atomic_parquet(shard / 'readout.parquet', readout)
                atomic_json(shard / 'complete.json', {'binding_sha256': binding_sha,
                            'outputs': {n: digest(shard / n) for n in ('products.parquet', 'readout.parquet')}})
                accumulated[mode].append(readout)
                step = sum(len(rows) for rows in accumulated.values())
                partial = pl.concat(accumulated[mode])
                for scope, denominator in (('completed', len(partial)), ('all_lower_bound', coverage['identities'])):
                    for name, value in readouts(partial, denominator).items():
                        writer.add_scalar(f'running/{mode}/{scope}/{name}', value, step)
                for name, value in readouts(readout, 1).items():
                    writer.add_scalar(f'identity/{mode}/{name}', value, step)
                writer.add_scalar('progress/completed_condition_queries', step, step)
                writer.flush()
                if time.monotonic() - started >= args.session_minutes * 60:
                    complete = False
                    break
            if not complete:
                break
        if complete:
            outputs = {}
            for mode in MODES:
                tables, reads = [], []
                for qid in range(len(records)):
                    shard = args.out / 'shards' / mode / f'{qid:06d}'
                    if not verify_shard(shard, binding_sha):
                        raise ValueError('missing completed development identity')
                    tables.append(pl.read_parquet(shard / 'products.parquet'))
                    reads.append(pl.read_parquet(shard / 'readout.parquet'))
                table, read = pl.concat(tables), pl.concat(reads)
                for name, frame in ((f'{mode}_products.parquet', table), (f'{mode}_readout.parquet', read)):
                    atomic_parquet(args.out / name, frame)
                    outputs[name] = digest(args.out / name)
                for scope, denominator in (('all', coverage['identities']), ('supported', len(records))):
                    for name, value in readouts(read, denominator).items():
                        writer.add_scalar(f'generation/{mode}/{scope}/{name}', value, binding['checkpoint_step'])
                writer.add_scalar(f'generation/{mode}/unsupported_identities', coverage['unsupported'], binding['checkpoint_step'])
            atomic_json(args.out / 'complete.json', {'binding_sha256': binding_sha, 'binding': binding,
                        'outputs': outputs, 'diagnostic_limits': LIMITS})
        atomic_json(args.out / 'session.json', {'complete': complete, 'binding_sha256': binding_sha})
    finally:
        writer.close()
        lock.close()


if __name__ == '__main__':
    main()
