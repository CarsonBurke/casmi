"""Queued CUDA certificate and component timings for experimental temporal chunks.

No quality inference: use first/last/first supported development queries, immutable
production U/A/F conditions and their original four common retrieved relatives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bound_json(path):
    """Parse exactly the bytes named by the returned digest."""
    payload = Path(path).read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def verify_files(root, bindings):
    root = Path(root).resolve()
    if not bindings:
        raise ValueError('complete source bindings required')
    for name, expected in bindings.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or digest(path) != expected:
            raise ValueError(f'source changed: {name}')


def same_bytes(left, right):
    return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()


def verify_imports(root, bindings):
    root = Path(root).resolve()
    for name, module in tuple(sys.modules.items()):
        if name != 'casmi' and not name.startswith('casmi.'):
            continue
        filename = getattr(module, '__file__', None)
        if filename is None:
            continue
        path = Path(filename).resolve()
        if not path.is_relative_to(root) or bindings.get(str(path.relative_to(root))) != digest(path):
            raise ValueError(f'unbound runtime import: {name}; actual file={path}; frozen root={root}')


def selected_queries(statuses):
    supported = [row for row in statuses if row['status'] == 'supported']
    if len(supported) < 2 or len({row['qid'] for row in supported}) != len(supported):
        raise ValueError('at least two distinct supported queries required')
    return [supported[0], supported[-1], supported[0]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source-root', 'source-manifest', 'production', 'selection', 'validation',
                 'production-contract', 'checkpoint', 'corpus', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--arms', nargs='+', choices=['U', 'A', 'F'], default=['U', 'A', 'F'])
    p.add_argument('--draws', type=int, default=128)
    p.add_argument('--beam-width', type=int, default=32)
    p.add_argument('--chunk', type=int, default=8)
    p.add_argument('--preflight-only', action='store_true',
                   help='verify frozen imports and input bindings without CUDA/model execution')
    args = p.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.draws < 1 or args.beam_width < 1 or args.chunk <= 1 or len(set(args.arms)) != len(args.arms):
        p.error('positive budgets, experimental chunk >1 and distinct arms required')
    args.out.mkdir(parents=True, exist_ok=False)
    report = {'status': 'incomplete', 'scope': 'execution parity and component timing; no quality evidence',
              'replay_timing_scope': 'DecodeWorkspace.run including reset/RNG management and beam GPU compaction; '
                                     'excludes encoding, projection, capture, D2H and chemistry',
              'settings': {'draws': args.draws, 'beam_width': args.beam_width,
                           'chunks': [1, args.chunk], 'arms': args.arms}, 'observations': []}

    def persist():
        temporary = args.out / 'report.tmp'
        temporary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
        temporary.replace(args.out / 'report.json')

    persist()
    began = time.monotonic()
    try:
        import numpy as np
        import polars as pl
        import torch

        import casmi.denovo.fast_decode as implementation
        from casmi.chem import formula_mass, parse_formula
        from casmi.denovo.dev_generation import sampling_seed
        from casmi.denovo.evaluate import load_generator
        from casmi.denovo.fast_decode import DecodeWorkspace
        from casmi.denovo.sample import DecodeResult, GeneratorCondition, beam_decode, sample_decode
        from casmi.denovo.tokens import heavy_counts

        bindings, source_manifest_sha = bound_json(args.source_manifest)
        verify_files(args.source_root, bindings)
        verify_imports(args.source_root, bindings)
        script = Path(__file__).resolve()
        source_root = args.source_root.resolve()
        if not script.is_relative_to(source_root) or bindings.get(str(script.relative_to(source_root))) != digest(script):
            raise ValueError('profiler must be inside the frozen source manifest')
        module = Path(implementation.__file__).resolve()
        if not module.is_relative_to(args.source_root.resolve()):
            raise ValueError('runtime imported outside frozen source root')
        paths = [args.source_manifest, args.selection, args.validation, args.production_contract,
                 args.checkpoint, args.corpus / 'vocab.json', Path(__file__)]
        paths += [args.production / name for name in
                  ('receipt.json', 'conditions.npz', 'common_context.json', 'statuses.json')]
        report['inputs'] = {str(path.resolve()): digest(path) for path in paths}
        report['inputs'][str(args.source_manifest.resolve())] = source_manifest_sha
        receipt = json.loads((args.production / 'receipt.json').read_text())
        for name in ('conditions.npz', 'common_context.json', 'statuses.json'):
            if digest(args.production / name) != receipt['outputs'][name]:
                raise ValueError(f'production output differs from receipt: {name}')
        contract = json.loads(args.production_contract.read_text())
        if (digest(args.production_contract) != receipt['production_contract']['sha256']
                or digest(args.checkpoint) != contract['generator_checkpoint']['sha256']
                or digest(args.corpus / 'vocab.json') != contract['corpus_vocab']['sha256']):
            raise ValueError('production contract/checkpoint/vocabulary binding differs')
        common = json.loads((args.production / 'common_context.json').read_text())
        if common['relative_count'] != 4 or digest(args.selection) != common['selection_sha256']:
            raise ValueError('four common relatives and exact selection required')
        selection = json.loads(args.selection.read_text())
        if selection['source_files'].get(str(args.validation)) != digest(args.validation):
            # Source manifests conventionally use repository-relative paths.
            expected = [v for k, v in selection['source_files'].items()
                        if Path(k).resolve() == args.validation.resolve()]
            if expected != [digest(args.validation)]:
                raise ValueError('validation formula source differs from selection')
        statuses = json.loads((args.production / 'statuses.json').read_text())
        queries = selected_queries(statuses)
        contexts = {row['metric_key']: row for row in common['contexts']}
        rows = pl.read_parquet(args.validation)
        conditions = np.load(args.production / 'conditions.npz', allow_pickle=False)
        positions = {int(qid): i for i, qid in enumerate(conditions['qid'])}
        if len(positions) != len(conditions['qid']):
            raise ValueError('duplicate production condition query IDs')
        if args.preflight_only:
            verify_files(args.source_root, bindings)
            verify_imports(args.source_root, bindings)
            if any(digest(Path(path)) != expected for path, expected in report['inputs'].items()):
                raise ValueError('input bytes changed during preflight')
            report['status'] = 'passed_source_input_preflight_only'
            report['wall_seconds'] = time.monotonic() - began
            persist()
            return
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError('queued native BF16 CUDA required')
        torch.set_float32_matmul_precision('high')
        model, vocab, _ = load_generator(args.checkpoint, args.corpus)
        torch.cuda.reset_peak_memory_stats()
        if model.config.max_len != 162 or model.config.d != 512 or model.config.dec_layers != 8:
            raise ValueError('actual selected production architecture required')
        if args.chunk >= model.config.max_len:
            raise ValueError('chunk exceeds decoder positions')
        atoms = torch.as_tensor(vocab.atoms(), device='cuda')
        encode = torch.compile(model.encode, fullgraph=True)
        torch.cuda.synchronize()
        report['setup_seconds'] = time.monotonic() - began
        report['sources'] = bindings

        def timed(fn, *positional, **keywords):
            torch.cuda.synchronize()
            start = time.monotonic()
            value = fn(*positional, **keywords)
            torch.cuda.synchronize()
            return value, time.monotonic() - start

        def raw_copy(output):
            return tuple(value.detach().cpu().numpy().copy() for value in output)

        def check_equal(left, right, label):
            if len(left) != len(right) or not all(same_bytes(a, b) for a, b in zip(left, right, strict=True)):
                raise ValueError(f'strict byte parity failed: {label}')

        def condition_for(query, arm):
            key = query['metric_key']
            row = rows.row(query['validation_row'], named=True)
            if row['key'] != key:
                raise ValueError('query identity/formula source mismatch')
            context = contexts[key]
            if len(context['tokens']) != 4:
                raise ValueError('complete four-relative context required')
            if not same_bytes(np.asarray(context['unadapted'], dtype=np.float32),
                              conditions['U'][positions[query['qid']]]):
                raise ValueError('common context belongs to another unadapted condition')
            formula = row['formula']
            counts = parse_formula(formula)
            def tensor(value, dtype):
                return torch.as_tensor(value, dtype=dtype, device='cuda')
            return formula, GeneratorCondition(
                tensor(conditions[arm][positions[query['qid']]][None], torch.float32),
                tensor([heavy_counts(formula)], torch.float32),
                tensor([counts.get('H', 0)], torch.float32),
                tensor([formula_mass(counts)], torch.float32),
                tensor([context['tokens']], torch.long), tensor([context['embeddings']], torch.float32),
                tensor([context['scores']], torch.float32), tensor([context['heavy']], torch.float32))

        states = {}
        first_outputs = {}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for arm in args.arms:
                for visit, query in enumerate(queries):
                    formula, condition = condition_for(query, arm)
                    (memory, mask), encoding_seconds = timed(encode, **vars(condition))
                    for method, width in [('sample', args.draws), ('beam', args.beam_width)]:
                        observation = {'arm': arm, 'visit': visit, 'qid': query['qid'], 'method': method,
                                       'encoding_seconds': encoding_seconds, 'chunks': {}}
                        results = {}
                        for chunk in (1, args.chunk):
                            key = (method, chunk)
                            if key not in states:
                                state, initialization = timed(DecodeWorkspace,
                                    model, vocab, memory, mask, atoms, width, model.config.max_len,
                                    method, graph_chunk=chunk)
                                # Separate compiled-body preparation from graph capture.
                                saved = state.rng.get_state() if state.rng is not None else None
                                def compile_body(state=state, heavy=condition.heavy):
                                    state.reset(heavy)
                                    state._body()
                                _, body_compile = timed(compile_body)
                                if saved is not None:
                                    state.rng.set_state(saved)
                                state.reset(condition.heavy)
                                _, capture_seconds = timed(state.capture, condition.heavy)
                                states[key] = state
                            else:
                                state = states[key]
                                _, initialization = timed(state.update_memory, memory, mask)
                                body_compile = capture_seconds = 0.0
                            if not all(k.dtype == v.dtype == torch.bfloat16 for k, v in
                                       zip(state.cache.keys, state.cache.values, strict=True)):
                                raise ValueError('native BF16 self cache required')
                            if not all(k.dtype == v.dtype == torch.bfloat16 for k, v in state.cache.cross):
                                raise ValueError('native BF16 cross cache required')
                            rng = torch.Generator(device='cuda').manual_seed(sampling_seed(query['metric_key']))
                            output, warmup = timed(state.run, condition.heavy, rng=rng)
                            copied, d2h = timed(raw_copy, output)
                            if int(state.cache.position) != model.config.max_len - 1:
                                raise ValueError('not all decoder positions executed')
                            post_rng = rng.get_state().cpu().numpy().copy() if method == 'sample' else np.empty(0, np.uint8)
                            result = copied + (post_rng,)
                            results[chunk] = result
                            filename = f'{arm}-{visit}-{method}-chunk{chunk}.npz'
                            np.savez(args.out / filename, ids=copied[0], scores=copied[1], post_rng=post_rng)
                            observation['chunks'][str(chunk)] = {
                                'initialization_or_memory_update_seconds': initialization,
                                'body_compile_seconds': body_compile, 'capture_including_two_warm_steps_seconds': capture_seconds,
                                'first_replay_seconds': warmup, 'd2h_seconds': d2h,
                                'raw_sha256': digest(args.out / filename)}
                            identity = (arm, method, chunk)
                            if visit == 0:
                                first_outputs[identity] = result
                            elif visit == 2:
                                check_equal(result, first_outputs[identity], 'A/B/A state reuse')
                        check_equal(results[1], results[args.chunk], 'chunk1 versus experimental chunk')
                        # ABBA windows preserve each workspace and exclude copies/chemistry.
                        observation['counterbalanced_replay_seconds'] = []
                        for chunk in (1, args.chunk, args.chunk, 1):
                            state = states[(method, chunk)]
                            rng = torch.Generator(device='cuda').manual_seed(sampling_seed(query['metric_key']))
                            _, elapsed = timed(state.run, condition.heavy, rng=rng)
                            observation['counterbalanced_replay_seconds'].append({'chunk': chunk, 'seconds': elapsed})
                        raw = results[1]
                        decoded = DecodeResult(tuple(map(tuple, raw[0].tolist())), tuple(raw[1].tolist()), method)
                        _, chemistry = timed(decoded.select, vocab, formula, 128)
                        observation['chemistry_seconds'] = chemistry
                        report['observations'].append(observation)
                        persist()
                    if visit == 0:
                        api_results = {}
                        for chunk in (1, args.chunk):
                            rng = torch.Generator(device='cuda').manual_seed(sampling_seed(query['metric_key']))
                            sampled = sample_decode(model, vocab, condition, formula, draws=args.draws,
                                                    batch_size=args.draws, rng=rng, graph_chunk=chunk)
                            beamed = beam_decode(model, vocab, condition, formula, width=args.beam_width,
                                                 graph_chunk=chunk)
                            api_results[chunk] = (sampled, beamed, rng.get_state().cpu().numpy().copy())
                            if not same_bytes(api_results[chunk][2], first_outputs[(arm, 'sample', chunk)][2]):
                                raise ValueError('full sample API post-RNG differs from direct workspace')
                            for method, value in [('sample', sampled), ('beam', beamed)]:
                                reference = first_outputs[(arm, method, chunk)]
                                check_equal((np.asarray(value.sequences, dtype=np.int64).reshape(-1, model.config.max_len),
                                             np.asarray(value.log_probabilities, dtype=np.float32)),
                                            reference[:2], 'full API versus direct workspace')
                        left, right = api_results[1], api_results[args.chunk]
                        if (left[:2] != right[:2] or not same_bytes(left[2], right[2])
                                or any(a.select(vocab, formula, 128) != b.select(vocab, formula, 128)
                                       for a, b in zip(left[:2], right[:2], strict=True))):
                            raise ValueError('full API/selected candidate parity failed')
        for state in states.values():
            state.close()
        report['peak_allocated_bytes_both_variants_resident'] = torch.cuda.max_memory_allocated()
        verify_files(args.source_root, bindings)
        verify_imports(args.source_root, bindings)
        if any(digest(Path(path)) != expected for path, expected in report['inputs'].items()):
            raise ValueError('input bytes changed during profiling')
        report['status'] = 'passed_execution_parity_only'
        report['wall_seconds'] = time.monotonic() - began
        persist()
    except BaseException as error:
        report['status'] = 'failed'
        report['error'] = f'{type(error).__name__}: {error}'
        report['wall_seconds'] = time.monotonic() - began
        persist()
        raise


if __name__ == '__main__':
    main()
