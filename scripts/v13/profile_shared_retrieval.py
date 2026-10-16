"""Bounded full-bank/full-development retrieval parity and cost proof (mlq only).

No neural model executes. Exact scalar ranking operations are compared to the
legacy one-query corpus scans on declared first/last supported identities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import time
from pathlib import Path


def atomic(path: Path, value: dict) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def main() -> None:
    started = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'corpus', 'arrays', 'conditions', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {'status': 'incomplete', 'phase': 'setup', 'hard_deadline_seconds': 110,
              'scope': 'full development shared-universe retrieval; no model or quality claim',
              'reference_selection': 'first and last supported development identities'}

    def persist():
        report['wall_seconds'] = time.monotonic() - started
        atomic(args.out / 'progress.json', report)

    def expired(signum, frame):
        report['status'] = 'incomplete_deadline'
        persist()
        os._exit(124)

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 110)
    try:
        import numpy as np
        import polars as pl
        import torch

        from casmi.chem import metric_key
        from casmi.denovo import data, generation_retrieval
        from casmi.denovo.evaluate import checked_manifest
        from casmi.denovo.prepare_hash import digest
        from casmi.denovo.tokens import Vocab
        from casmi.denovo.train import development_data

        if not torch.cuda.is_available():
            raise RuntimeError('queued CUDA required')
        torch.set_float32_matmul_precision('high')
        array_meta = checked_manifest(args.arrays)
        condition_meta = checked_manifest(args.conditions)
        vocab = Vocab(tuple(json.loads((args.corpus / 'vocab.json').read_text())['tokens']))
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        if state['model_config']['d_embed'] != 512:
            raise ValueError('profile requires production 512D checkpoint shape')
        records, coverage = development_data(args.conditions, vocab, state['model_config']['max_len'])
        arrays = data.Arrays(args.arrays)
        bank_path = args.corpus / 'embed/emb.f16.npy'
        embeddings = np.load(bank_path, mmap_mode='r')
        corpus_meta = json.loads((args.corpus / 'manifest.json').read_text())
        for name in ('corpus.parquet', 'vocab.json', 'embed/emb.f16.npy'):
            if digest(args.corpus / name) != corpus_meta['artifacts'][name]['sha256']:
                raise ValueError(f'corpus input differs from certified corpus: {name}')
        inverse_hashes = [v for path, v in condition_meta['inputs'].items() if Path(path).name == 'best.pt']
        if inverse_hashes != [corpus_meta['embedding_metadata']['checkpoint_sha256']]:
            raise ValueError('condition and retrieval inverse checkpoints differ')
        for directory, names in ((args.arrays, ('manifest.json', 'keys.npy')),
                (args.conditions, ('manifest.json', 'calibration.npz', 'development.npy')),
                (args.corpus, ('manifest.json',))):
            for name in names:
                expected = [v for path, v in state['binding']['inputs'].items()
                            if Path(path).name == name and Path(path).parent.name == directory.name]
                if expected != [digest(directory / name)]:
                    raise ValueError(f'input differs from selected checkpoint: {directory / name}')
        base = pl.read_parquet(args.corpus / 'corpus.parquet', columns=['excluded'])['excluded'].to_numpy()
        if arrays.keys is None or len(arrays.tokens) != len(embeddings) or len(base) != len(embeddings):
            raise ValueError('corpus/arrays/embedding rows differ')
        validation_keys = [metric_key(s) for s in pl.read_parquet(args.conditions / 'validation.parquet')['smiles']]
        permitted = np.flatnonzero(~base & (arrays.keys != b'') &
                                  ~np.isin(arrays.keys, np.asarray(validation_keys, dtype='S14')))
        paths = [args.checkpoint, bank_path, args.corpus / 'corpus.parquet',
                 args.corpus / 'vocab.json', args.corpus / 'manifest.json',
                 args.arrays / 'manifest.json', args.conditions / 'manifest.json',
                 args.conditions / 'validation.parquet', args.conditions / 'development.npy',
                 args.conditions / 'calibration.npz', Path(__file__)]
        paths += [args.arrays / name for name in array_meta['outputs']]
        paths += sorted(Path(data.__file__).resolve().parents[1].rglob('*.py'))
        report['inputs'] = {str(path.resolve()): digest(path) for path in paths}
        report['embedding_bank_sha256'] = corpus_meta['artifacts']['embed/emb.f16.npy']['sha256']
        report['coverage'] = coverage
        report['shape'] = {'queries': len(records), 'dimensions': embeddings.shape[1],
                           'bank_rows': len(embeddings), 'permitted_rows': len(permitted),
                           'k': state['model_config']['relatives'], 'block': generation_retrieval.BLOCK}
        report['query_keys_sha256'] = hashlib.sha256('\n'.join(r['key'] for r in records).encode()).hexdigest()
        report['permitted_rows_sha256'] = hashlib.sha256(permitted.tobytes()).hexdigest()
        condition = torch.as_tensor(np.stack([r['embedding'] for r in records]), device='cuda')
        torch.cuda.synchronize()
        report['setup_seconds'] = time.monotonic() - started
        report['phase'] = 'shared_full_bank'
        persist()
        began = time.monotonic()
        rows, scores = generation_retrieval.retrieve_shared(condition, embeddings, permitted,
                                                            state['model_config']['relatives'])
        report['shared_seconds'] = time.monotonic() - began
        report['shared_context_sha256'] = hashlib.sha256(rows.tobytes() + scores.tobytes()).hexdigest()
        np.savez(args.out / 'contexts.npz', rows=rows, scores=scores,
                 metric_key=np.asarray([r['key'] for r in records]))
        report['reference_queries'] = []
        for query in dict.fromkeys((0, len(records) - 1)):
            report['phase'] = f'legacy_reference:{query}'
            persist()
            began = time.monotonic()
            expected_rows, expected_scores = data.retrieve(condition[query:query + 1], embeddings,
                permitted, state['model_config']['relatives'], block=generation_retrieval.BLOCK)
            report['reference_queries'].append({'index': query, 'metric_key': records[query]['key'],
                'wall_seconds': time.monotonic() - began,
                'row_equal': bool(np.array_equal(expected_rows, rows[query:query + 1])),
                'score_bytes_equal': expected_scores.tobytes() == scores[query:query + 1].tobytes(),
                'max_score_error': float(np.max(np.abs(expected_scores - scores[query:query + 1]))),
                'rows': expected_rows[0].tolist(), 'scores': expected_scores[0].tolist()})
        if not all(q['row_equal'] and q['score_bytes_equal'] for q in report['reference_queries']):
            raise ValueError('shared retrieval changed exact context rows or scores')
        report['legacy_full_population_seconds_extrapolated'] = (
            sum(q['wall_seconds'] for q in report['reference_queries']) /
            len(report['reference_queries']) * len(records))
        report['cuda_peak_allocated'] = torch.cuda.max_memory_allocated()
        for path, expected in report['inputs'].items():
            if digest(Path(path)) != expected:
                raise ValueError(f'source/input changed during profile: {path}')
        report['status'] = report['phase'] = 'complete'
        persist()
        atomic(args.out / 'result.json', report)
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = repr(error)
        persist()
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
