"""Prepare compilation caches with one full-budget real generation query.

Run through mlq with a preparation allocation. This records source/input provenance
and completion, without profiling, performance estimates or generation-quality claims.
Reuse the explicit cache directory for the subsequent bounded profile.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            result.update(block)
    return result.hexdigest()


def atomic(path: Path, value: dict) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--conditions', type=Path, required=True)
    parser.add_argument('--bench', type=Path, help='optional B1 benchmark; query index is its absolute row index')
    parser.add_argument('--arrays', type=Path, help='required with --bench for exact full-corpus relatives')
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--query-index', type=int, default=0)
    parser.add_argument('--sample-batch', type=int, default=256)
    args = parser.parse_args()
    if args.query_index < 0:
        raise ValueError('query index must be nonnegative')
    if not 1 <= args.sample_batch <= 4096:
        raise ValueError('sample batch must be positive and no larger than 4096 draws')
    if (args.bench is None) != (args.arrays is None):
        raise ValueError('--bench and --arrays must be supplied together')
    args.cache_dir = args.cache_dir.resolve()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(args.cache_dir / 'inductor')
    os.environ['TRITON_CACHE_DIR'] = str(args.cache_dir / 'triton')
    os.environ['TORCHINDUCTOR_FX_GRAPH_CACHE'] = '1'
    report = {'status': 'incomplete', 'phase': 'imports', 'query_index': args.query_index,
              'cache_directory': str(args.cache_dir),
              'scope': 'compilation preparation only; no performance or quality estimate',
              'budgets': {'draws': 4096, 'sample_batch': args.sample_batch, 'beam_width': 512}}
    with (args.out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic(args.out / 'progress.json', report)
        try:
            import numpy as np
            import polars as pl
            import torch
            import torch.nn.functional as F

            from casmi.cuda_graph import use_expandable_segments
            from casmi.denovo import sample as sampler
            from casmi.denovo.evaluate import (
                checked_manifest,
                load_generator,
                permitted_rows,
                relative_context,
            )
            from casmi.denovo.train import development_data

            use_expandable_segments()
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError('queued native BF16 CUDA required')
            torch.set_float32_matmul_precision('high')
            source = Path(sampler.__file__).resolve().parents[1]
            paths = [args.checkpoint, args.corpus / 'vocab.json', args.conditions / 'manifest.json',
                     args.conditions / 'validation.parquet', args.conditions / 'development.npy',
                     args.conditions / 'calibration.npz', Path(__file__), *sorted(source.rglob('*.py'))]
            if args.bench is not None:
                from casmi.denovo.bench import verify

                verify(args.bench)
                arrays_manifest = checked_manifest(args.arrays)
                paths += [args.bench / name for name in ('manifest.json', 'b1.parquet', 'b2.parquet',
                          'b1_excluded.packbits.npy', 'identity_excluded.npy')]
                paths += [args.arrays / 'manifest.json',
                          *(args.arrays / name for name in arrays_manifest['outputs'])]
                paths += [args.conditions / 'queries.npz', args.corpus / 'corpus.parquet',
                          args.corpus / 'manifest.json', args.corpus / 'embed/emb.f16.npy']
            report['inputs'] = {str(path.resolve()): digest(path) for path in paths}
            atomic(args.out / 'progress.json', report)
            model, vocab, _ = load_generator(args.checkpoint, args.corpus)
            report['model_config'] = vars(model.config)
            if args.bench is None:
                records, _ = development_data(args.conditions, vocab, model.config.max_len)
                row = records[args.query_index]
                report['metric_key'] = row['key']
                report['context_scope'] = 'measured development spectrum; no relatives'
                condition = sampler.GeneratorCondition(
                    torch.as_tensor(np.array(row['embedding'])[None], device='cuda'),
                    torch.as_tensor(row['heavy'][None], device='cuda'),
                    torch.tensor([row['hydrogen']], device='cuda'),
                    torch.tensor([row['mass']], device='cuda'))
            else:
                from casmi.chem import formula_mass, parse_formula
                from casmi.denovo.data import Arrays, retrieve
                from casmi.denovo.tokens import heavy_counts

                table = pl.read_parquet(args.bench / 'b1.parquet')
                row = table.row(args.query_index, named=True)
                if not row['eligible']:
                    raise ValueError('selected B1 row is unsupported; choose an eligible absolute row index')
                arrays = Arrays(args.arrays)
                if arrays.keys is None:
                    raise ValueError('complete metric keys required for B1 retrieval')
                embeddings = np.load(args.corpus / 'embed/emb.f16.npy', mmap_mode='r')
                base = pl.read_parquet(args.corpus / 'corpus.parquet', columns=['excluded'])['excluded'].to_numpy()
                if len(base) != len(embeddings) or len(base) != len(arrays.tokens):
                    raise ValueError('B1 corpus, arrays and embeddings must be row aligned')
                truths = pl.concat([table.select('metric_key'),
                                    pl.read_parquet(args.bench / 'b2.parquet').select('metric_key')])['metric_key'].to_numpy().astype('S14')
                identity = (np.load(args.bench / 'identity_excluded.npy') | np.isin(arrays.keys, truths)
                            | (arrays.keys == b''))
                masks = np.load(args.bench / 'b1_excluded.packbits.npy', mmap_mode='r')
                measured = np.load(args.conditions / 'queries.npz')
                index = {int(qid): i for i, qid in enumerate(measured['qid'])}
                owner = index[int(row['qid'])]
                embedding = F.normalize(torch.as_tensor(measured['condition'][owner:owner + 1],
                                                       device='cuda', dtype=torch.float32), dim=-1)
                report['phase'] = 'exact_full_corpus_retrieval'
                atomic(args.out / 'progress.json', report)
                relatives, scores = retrieve(embedding, embeddings,
                    permitted_rows(base, identity, masks[args.query_index]), model.config.relatives)
                context = relative_context(relatives[0], scores[0], arrays, embeddings) if len(relatives[0]) else {}
                formula = parse_formula(row['formula'])
                condition = sampler.GeneratorCondition(embedding,
                    torch.as_tensor(heavy_counts(row['formula'])[None], device='cuda'),
                    torch.tensor([formula.get('H', 0)], device='cuda'),
                    torch.tensor([formula_mass(formula)], device='cuda'), **context)
                report['metric_key'] = row['metric_key']
                report['query_qid'] = int(row['qid'])
                report['context_scope'] = 'measured B1 spectrum; exact permitted corpus, base/identity/query-cap masks; true formula'
                report['relative_rows'] = relatives[0].tolist()
            report['phase'] = 'full_budget_sample'
            atomic(args.out / 'progress.json', report)
            sampler.sample(model, vocab, condition, row['formula'], n=512, draws=4096,
                           batch_size=args.sample_batch, rng=torch.Generator(device='cuda').manual_seed(20261011 + args.query_index))
            report['phase'] = 'full_budget_beam'
            atomic(args.out / 'progress.json', report)
            sampler.beam_search(model, vocab, condition, row['formula'], n=512, width=512)
            torch.cuda.synchronize()
            def tensor_metadata(tensor):
                return {'dtype': str(tensor.dtype), 'shape': list(tensor.shape), 'stride': list(tensor.stride())}
            report['workspaces'] = [{
                'key': list(key), 'self_keys': [tensor_metadata(t) for t in state.cache.keys],
                'self_values': [tensor_metadata(t) for t in state.cache.values],
                'cross': [{'keys': tensor_metadata(k), 'values': tensor_metadata(v)} for k, v in state.cache.cross],
            } for key, state in getattr(model, '_denovo_decode_workspaces', {}).items()]
            for name, expected in report['inputs'].items():
                if digest(Path(name)) != expected:
                    raise ValueError(f'input/source changed during compilation preparation: {name}')
            report['status'] = report['phase'] = 'complete'
            atomic(args.out / 'complete.json', report)
            atomic(args.out / 'progress.json', report)
        except Exception as error:
            report['status'] = 'failed'
            report['error'] = repr(error)
            atomic(args.out / 'progress.json', report)
            raise


if __name__ == '__main__':
    main()
