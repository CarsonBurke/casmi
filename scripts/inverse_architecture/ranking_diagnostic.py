"""Instrument the unchanged frozen full ranking; CUDA events include timeline gaps."""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch.utils.data import DataLoader


def candidate_indices(units):
    return (np.repeat(np.arange(len(units)), units[:, 2]-units[:, 1]),
            np.concatenate([np.arange(b-a) for _, a, b in units]),
            np.concatenate([np.arange(a, b) for _, a, b in units]))


class TimedDataset:
    def __init__(self, ranking):
        self.ranking = ranking

    def __len__(self):
        return len(self.ranking)

    def __getitem__(self, i):
        wall, cpu = time.monotonic(), time.process_time()
        self.ranking.shape.fragment_seconds = 0.
        value = self.ranking[i]
        value['worker_wall_seconds'] = time.monotonic()-wall
        value['worker_cpu_seconds'] = time.process_time()-cpu
        value['worker_fragment_seconds'] = self.ranking.shape.fragment_seconds
        return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--soft-seconds', type=float, default=110)
    args = parser.parse_args()
    sys.path.insert(0, str(args.snapshot/'scripts/inverse_architecture'))
    sys.path.insert(0, str(args.snapshot/'src'))
    import benchmark_bounded as bounded

    from casmi.inverse.acquisition_storage import atomic_json
    from casmi.inverse.data import InverseShape

    started = time.monotonic()
    instrument_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    progress_seconds = 0.
    def progress(phase):
        nonlocal progress_seconds
        tick = time.monotonic()
        atomic_json(args.out.with_suffix('.progress.json'), {
            'phase': phase, 'elapsed_seconds': time.monotonic()-started,
            'instrumentation_sha256': instrument_hash})
        progress_seconds += time.monotonic()-tick
        if time.monotonic()-started >= args.soft_seconds:
            raise TimeoutError(f'incomplete diagnostic before {phase}')

    class TimedShape(InverseShape):
        fragment_seconds = 0.
        def _fragments(self, *a, **kw):
            tick = time.monotonic()
            try:
                return super()._fragments(*a, **kw)
            finally:
                self.fragment_seconds += time.monotonic()-tick

    class TimedForward(bounded.core.GraphedForward):
        trace = False
        @torch.no_grad()
        def __call__(self, buf):
            if not self.trace:
                return super().__call__(buf)
            if self.graph is None:
                raise ValueError('measurement requires the already captured graph')
            events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            training = self.model.training
            self.model.eval()
            try:
                events[0].record()
                tick = time.monotonic()
                self.batch.load(buf)
                transfer_host = time.monotonic()-tick
                events[1].record()
                tick = time.monotonic()
                self.graph.replay()
                replay_host = time.monotonic()-tick
                events[2].record()
                self.calls += 1
            finally:
                self.model.train(training)
            self.events.append((events, transfer_host, replay_host))
            return self.out

    try:
        progress('loading_hash_bound_preparation')
        bounded.core.use_expandable_segments()
        torch._inductor.config.compile_threads = 2
        cfg = bounded.read_config(args.config)
        torch._functorch.config.activation_memory_budget = cfg.activation_memory_budget
        torch.manual_seed(cfg.seed)
        manifest, buffers = bounded.load_prepared(args, cfg)
        input_hashes = {str(p): bounded.file_digest(p) for p in (args.config, args.prepared/'manifest.json', Path(__file__))}
        path = args.prepared/'ranking.pt'
        if bounded.file_digest(path) != manifest['artifacts'][path.name]:
            raise ValueError('ranking artifact changed')
        spectra = bounded.core.SpectrumStore()
        ranking = bounded.restore_ranking(torch.load(path, map_location='cpu', weights_only=False), spectra)
        shape = InverseShape(**manifest['shape'])
        device = torch.device('cuda')
        model = bounded.core.InverseModel(cfg.model).to(device)
        model.spec.set_seen_libs(np.array(manifest['seen_libraries']))
        forward = bounded.core.compile_static(model, cfg.compile_mode)
        static = bounded.core.StaticBatch(shape, device)
        evaluation = TimedForward(model, forward, static, torch.bfloat16)
        setup_seconds = time.monotonic()-started
        progress('compile_warmup')
        tick = time.monotonic()
        evaluation(buffers[0])
        torch.cuda.synchronize()
        compile_warmup_seconds = time.monotonic()-tick
        progress('unchanged_full_ranking_reference')
        tick = time.monotonic()
        original_scores = ranking.scores
        raw_scores = {}

        def reference_scoring(self, fwd, scale, dev):
            values = original_scores(fwd, scale, dev)
            raw_scores['reference'] = tuple(None if x is None else x.cpu() for x in values)
            return values

        ranking.scores = MethodType(reference_scoring, ranking)
        reference_metrics = ranking(evaluation, model.scale().item(), device)
        torch.cuda.synchronize()
        reference_seconds = time.monotonic()-tick
        reference_scores = ranking.last_scores.copy()
        ranking.shape = TimedShape(**asdict(shape))
        evaluation.trace, evaluation.events = True, []
        records = []
        totals = {}

        @torch.no_grad()
        def traced_scores(self, fwd, scale, dev):
            score_started = time.monotonic()
            n, C = len(self.cand_spec), self.C
            bi = torch.empty(n, device=dev)
            cross = torch.empty(n, device=dev) if self.shape.cross_peaks else None
            loader = DataLoader(TimedDataset(self), batch_size=None, shuffle=False,
                                num_workers=self.workers, pin_memory=False)
            tick = time.monotonic()
            iterator = iter(loader)
            totals['iterator_startup_seconds'] = time.monotonic()-tick
            child_peak = [0, 0, 0]
            for i in range(len(self)):
                progress(f'measured_batch_{i}')
                tick = time.monotonic()
                item = next(iterator)
                wait_seconds = time.monotonic()-tick
                child_peak = [max(a, b) for a, b in zip(child_peak, bounded.direct_children_rss(), strict=True)]
                units = self.units[self.plans[item['index']]]
                out = fwd(item['buf'])
                aggregate_start = torch.cuda.Event(enable_timing=True)
                aggregate_end = torch.cuda.Event(enable_timing=True)
                aggregate_start.record()
                tick = time.monotonic()
                u, c, dest = [torch.from_numpy(x).to(dev) for x in candidate_indices(units)]
                bi[dest] = scale*(out['spec'][u].float()*out['mol'][u*C+c].float()).sum(-1)
                if cross is not None:
                    cross[dest] = out['cross'][u, c].float()
                aggregate_end.record()
                records.append({'batch': i, 'candidate_pairs': int(len(dest)),
                    'loader_wait_seconds': wait_seconds,
                    'worker_wall_seconds': item['worker_wall_seconds'],
                    'worker_cpu_seconds': item['worker_cpu_seconds'],
                    'worker_fragment_seconds': item['worker_fragment_seconds'],
                    'aggregation_host_seconds': time.monotonic()-tick,
                    '_aggregate_events': (aggregate_start, aggregate_end)})
            tick = time.monotonic()
            if next(iterator, None) is not None:
                raise ValueError('ranking iterator exceeded frozen plan')
            totals['iterator_shutdown_seconds'] = time.monotonic()-tick
            torch.cuda.synchronize()
            totals['scoring_seconds'] = time.monotonic()-score_started
            totals['children_peak_rss_sum_bytes'], totals['children_max_rss_bytes'], totals['children_peak_count'] = child_peak
            raw_scores['measured'] = (bi.cpu(), None if cross is None else cross.cpu())
            return bi, cross

        ranking.scores = MethodType(traced_scores, ranking)
        progress('measured_full_ranking')
        tick = time.monotonic()
        measured_metrics = ranking(evaluation, model.scale().item(), device)
        torch.cuda.synchronize()
        measured_seconds = time.monotonic()-tick
        for record, (events, transfer_host, replay_host) in zip(records, evaluation.events, strict=True):
            record['transfer_timeline_ms'] = events[0].elapsed_time(events[1])
            record['replay_timeline_ms'] = events[1].elapsed_time(events[2])
            record['transfer_host_seconds'], record['replay_host_seconds'] = transfer_host, replay_host
            a, b = record.pop('_aggregate_events')
            record['aggregation_timeline_ms'] = a.elapsed_time(b)
        same = np.array_equal(reference_scores, ranking.last_scores, equal_nan=True)
        raw_same = all(a is None and b is None or a is not None and b is not None and torch.equal(a, b)
                       for a, b in zip(raw_scores['reference'], raw_scores['measured'], strict=True))
        if not same or not raw_same or reference_metrics != measured_metrics:
            raise AssertionError('instrumented full ranking differs from unchanged reference')
        bounded.check_prepared_stats(manifest)
        if manifest['source_hashes'] != bounded.source_hashes():
            raise ValueError('frozen source changed')
        if any(bounded.file_digest(Path(p)) != h for p, h in input_hashes.items()):
            raise ValueError('diagnostic inputs or instrumentation changed')
        progress('complete')
        atomic_json(args.out, {'status': 'complete', 'parity_exact': True, 'pair_scores_parity_exact': True,
            'setup_seconds': setup_seconds, 'compile_warmup_seconds': compile_warmup_seconds,
            'reference_full_ranking_seconds': reference_seconds,
            'measured_full_ranking_seconds': measured_seconds,
            'final_aggregation_and_metrics_seconds': measured_seconds-totals['scoring_seconds'],
            'total_seconds': time.monotonic()-started, 'progress_control_write_seconds': progress_seconds, **totals, 'batches': records,
            'queries': len(ranking.queries), 'candidates': len(ranking.candidates),
            'pairs': len(ranking.owner), 'batch_bytes': shape.layout()[1],
            'source_hashes': manifest['source_hashes'], 'ranking_bindings': manifest['ranking_bindings'],
            'config_sha256': bounded.file_digest(args.config),
            'prepared_sha256': bounded.file_digest(args.prepared/'manifest.json'),
            'instrumentation_sha256': bounded.file_digest(Path(__file__)),
            'gpu_name': torch.cuda.get_device_name(), 'runtime_versions': bounded.runtime_versions(),
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            'scope': 'unchanged full ranking; deferred CUDA events measure stream timeline including host gaps, not kernel busy time; worker times overlap and cannot be added to wall time; summed child RSS double-counts shared pages'})
    except BaseException as exc:
        atomic_json(args.out.with_suffix('.failure.json'), {'status': 'incomplete', 'error': repr(exc),
            'elapsed_seconds': time.monotonic()-started})
        raise


if __name__ == '__main__':
    main()
