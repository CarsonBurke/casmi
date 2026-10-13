"""Bounded full-budget CUDA generation profile; run only through mlq (2m limit).

This measures an actual development condition and does not estimate recall or
leaderboard quality. First-call costs include compilation. CUDA stream spans
include idle gaps; summed kernel time comes separately from torch.profiler.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import resource
import signal
import time
from pathlib import Path


def atomic(path: Path, value: dict) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def cuda_activity_kind(event) -> str:
    """Kineto user annotations are duration ranges, never CUDA kernel work."""
    if event.is_user_annotation:
        return 'annotation'
    activity = str(event.activity_type or '').casefold()
    name = event.name.casefold()
    if any(term in activity + name for term in ('memcpy', 'memset')):
        return 'transfer'
    if 'kernel' in activity:
        return 'kernel'
    return 'other'


def main() -> None:
    began = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--conditions', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, help='shared explicit compilation cache prepared beforehand')
    parser.add_argument('--query-index', type=int, default=0)
    parser.add_argument('--queries', type=int, default=2)
    parser.add_argument('--sample-batch', type=int, default=256)
    args = parser.parse_args()
    if args.query_index < 0 or args.queries not in (1, 2):
        raise ValueError('select one or two actual development queries')
    if not 1 <= args.sample_batch <= 4096:
        raise ValueError('sample batch must be positive and no larger than 4096 draws')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cache_dir is not None:
        os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(args.cache_dir.resolve() / 'inductor')
        os.environ['TRITON_CACHE_DIR'] = str(args.cache_dir.resolve() / 'triton')
        os.environ['TORCHINDUCTOR_FX_GRAPH_CACHE'] = '1'
    report = {'status': 'incomplete', 'phase': 'setup', 'queries': [],
              'budgets': {'draws': 4096, 'sample_batch': args.sample_batch, 'beam_width': 512},
              'scope': 'performance only; true formula, measured development spectrum, no relatives',
              'hard_deadline_seconds': 110, 'outer_queue_limit_seconds': 120}
    progress = args.out / 'progress.json'

    def persist():
        report['wall_seconds'] = time.monotonic() - began
        atomic(progress, report)

    def expired(signum, frame):
        report['status'] = 'incomplete_deadline'
        persist()
        os._exit(124)

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(.01, 110 - (time.monotonic() - began)))
    persist()
    try:
        import numpy as np
        import torch

        from casmi.cuda_graph import use_expandable_segments
        from casmi.denovo.evaluate import load_generator
        from casmi.denovo.prepare_hash import digest
        from casmi.denovo.sample import GeneratorCondition
        from casmi.denovo.train import development_data

        use_expandable_segments()
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError('queued native BF16 CUDA required')
        torch.set_float32_matmul_precision('high')
        module = importlib.import_module('casmi.denovo.sample')
        paths = [
            args.checkpoint, args.corpus / 'vocab.json', args.conditions / 'manifest.json',
            Path(module.__file__), Path(module.__file__).with_name('model.py'), Path(__file__)]
        fast = Path(module.__file__).with_name('fast_decode.py')
        if fast.exists():
            paths.append(fast)
        report['inputs'] = {str(p.resolve()): digest(p) for p in paths}
        report['device'] = torch.cuda.get_device_name()
        persist()
        model, vocab, _ = load_generator(args.checkpoint, args.corpus)
        records, coverage = development_data(args.conditions, vocab, model.config.max_len)
        if args.query_index + args.queries > len(records):
            raise ValueError('requested queries exceed supported development identities')
        report['coverage'] = coverage
        report['model_config'] = vars(model.config)
        report['setup_seconds'] = time.monotonic() - began
        persist()
        original_validate = module.validate_candidates
        cache_type = importlib.import_module('casmi.denovo.model').DecodeCache
        original_select = cache_type.index_select
        validation = []

        def profiled_select(cache, indices):
            with torch.profiler.record_function('beam_cache_ancestry'):
                return original_select(cache, indices)

        def timed_validation(*values, **kwargs):
            started = time.monotonic()
            with torch.profiler.record_function('chemistry_validation'):
                result = original_validate(*values, **kwargs)
            validation.append(time.monotonic() - started)
            return result

        module.validate_candidates = timed_validation
        cache_type.index_select = profiled_select
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA], record_shapes=False,
                    profile_memory=False, with_stack=False) as profile:
                for index in range(args.query_index, args.query_index + args.queries):
                    row = records[index]
                    condition = GeneratorCondition(
                        torch.as_tensor(np.array(row['embedding'])[None], device='cuda'),
                        torch.as_tensor(row['heavy'][None], device='cuda'),
                        torch.tensor([row['hydrogen']], device='cuda'),
                        torch.tensor([row['mass']], device='cuda'))
                    item = {'query_index': index, 'metric_key': row['key'], 'formula': row['formula'],
                            'first_query_in_process': index == args.query_index, 'phases': {}}
                    report['queries'].append(item)
                    for phase, fn, options in (
                            ('sample', module.sample, {'n': 512, 'draws': 4096, 'batch_size': args.sample_batch,
                                'rng': torch.Generator(device='cuda').manual_seed(20261011 + index)}),
                            ('beam', module.beam_search, {'n': 512, 'width': 512})):
                        report['phase'] = f'query:{index}:{phase}'
                        persist()
                        torch.cuda.synchronize()
                        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        cpu_before = resource.getrusage(resource.RUSAGE_SELF)
                        wall = time.monotonic()
                        start_event.record()
                        validation.clear()
                        with torch.profiler.record_function(f'generation_{phase}'):
                            candidates = fn(model, vocab, condition, row['formula'], **options)
                        end_event.record()
                        torch.cuda.synchronize()
                        cpu_after = resource.getrusage(resource.RUSAGE_SELF)
                        item['phases'][phase] = {'wall_seconds': time.monotonic() - wall,
                            'cuda_stream_span_ms_including_idle': start_event.elapsed_time(end_event),
                            'process_cpu_seconds': cpu_after.ru_utime + cpu_after.ru_stime - cpu_before.ru_utime - cpu_before.ru_stime,
                            'chemistry_validation_seconds': sum(validation), 'valid_unique': len(candidates),
                            'candidate_keys_sha256': hashlib.sha256(
                                '\n'.join(c.key for c in candidates).encode()).hexdigest(),
                            'cuda_max_memory_allocated': torch.cuda.max_memory_allocated()}
                        persist()
            report['phase'] = 'summarize_profile'
            persist()
            averages = profile.key_averages()
            report['top_host_self_time'] = [{'name': e.key, 'count': e.count,
                'self_cpu_ms': e.self_cpu_time_total / 1000} for e in
                sorted(averages, key=lambda e: e.self_cpu_time_total, reverse=True)[:25]]
            device_events = [e for e in profile.events() if e.device_type == torch.autograd.DeviceType.CUDA]
            kernels = [e for e in device_events if cuda_activity_kind(e) == 'kernel']
            report['cuda_activity_groups'] = {kind: {
                'count': sum(cuda_activity_kind(e) == kind for e in device_events),
                'duration_sum_ms_may_overlap': sum(e.device_time_total for e in device_events
                    if cuda_activity_kind(e) == kind) / 1000}
                for kind in ('annotation', 'kernel', 'transfer', 'other')}
            report['cuda_nonannotation_work_sum_ms_may_overlap'] = sum(
                e.device_time_total for e in device_events if not e.is_user_annotation) / 1000
            report['cuda_kernel_sum_ms_may_overlap'] = sum(e.device_time_total for e in kernels) / 1000
            report['cuda_kernel_count'] = len(kernels)
            totals = {}
            for event in kernels:
                entry = totals.setdefault(event.name, {'name': event.name, 'count': 0, 'device_ms': 0.0})
                entry['count'] += 1
                entry['device_ms'] += event.device_time_total / 1000
            report['top_cuda_kernel_time'] = sorted(totals.values(), key=lambda e: e['device_ms'], reverse=True)[:25]
            report['phase_profiler_totals'] = [{'name': e.key, 'cpu_ms': e.cpu_time_total / 1000,
                'device_ms_may_overlap': e.device_time_total / 1000, 'count': e.count}
                for e in averages if e.key in ('generation_sample', 'generation_beam', 'beam_cache_ancestry', 'chemistry_validation')]
            report['profiler_overhead_included'] = True
            report['status'] = 'complete'
            report['phase'] = 'complete'
            persist()
            atomic(args.out / 'result.json', report)
        finally:
            module.validate_candidates = original_validate
            cache_type.index_select = original_select
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = repr(error)
        persist()
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
