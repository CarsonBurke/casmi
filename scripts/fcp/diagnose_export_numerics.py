"""Diagnose frozen FCP export numerics; run CUDA only through a root-owned mlq lease.

This does not amend any tolerance, authorize exports or establish transfer quality.
Two independent captures per family distinguish replay noise, capture noise and
wrapper effects. Only the original full-production held[0] is used; ranking
sensitivity is restricted to candidates completely covered by that physical batch.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ORIGINAL_RTOL = ORIGINAL_ATOL = 2e-5


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def passthrough_contract(path):
    """Prove the frozen wrapper returns the two original tensors without arithmetic."""
    tree = ast.parse(Path(path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PeakExport')
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    expected = ast.parse("""def forward(self, batch):
    out = self.model(batch)
    return {'spec_ll': out['spec_ll'], 'explained': out['explained'],
            'peak_dens': gate_free_density(out, batch, self.model)}
""").body[0]
    if ast.dump(forward, include_attributes=False) != ast.dump(expected, include_attributes=False):
        raise ValueError('frozen wrapper is not the audited single-call passthrough')
    return {'single_model_call': True, 'spec_ll_exact_passthrough': True,
            'explained_exact_passthrough': True,
            'density': 'frozen gate_free_density helper; numerical invariance measured separately'}


def errors(reference, actual):
    """Preserve support failures separately from finite numeric error and old tolerance."""
    reference, actual = np.asarray(reference), np.asarray(actual)
    if reference.shape != actual.shape:
        raise ValueError('comparison shape mismatch')
    valid = np.isfinite(reference) & np.isfinite(actual)
    support = np.array_equal(np.isfinite(reference), np.isfinite(actual))
    nonfinite = bool(np.array_equal(np.isnan(reference), np.isnan(actual)) and
                     np.array_equal(np.isposinf(reference), np.isposinf(actual)) and
                     np.array_equal(np.isneginf(reference), np.isneginf(actual)))
    delta = np.abs(actual[valid].astype(np.float64) - reference[valid].astype(np.float64))
    relative = delta / np.maximum(np.abs(reference[valid].astype(np.float64)), np.finfo(np.float64).tiny)
    return {'elements': int(reference.size), 'finite_pairs': int(valid.sum()),
            'support_identical': bool(support), 'nonfinite_patterns_identical': nonfinite,
            'nan_count': int(np.isnan(reference).sum() + np.isnan(actual).sum()),
            'max_abs': float(delta.max(initial=0)),
            'rms': float(np.sqrt(np.mean(delta ** 2))) if delta.size else 0.,
            'abs_quantiles': dict(zip(('p50', 'p95', 'p99'),
                                     map(float, np.quantile(delta, [.5, .95, .99]) if delta.size else [0] * 3), strict=True)),
            'max_relative': float(relative.max(initial=0)),
            'original_tolerance_mismatches': int(np.sum(~np.isclose(
                actual, reference, rtol=ORIGINAL_RTOL, atol=ORIGINAL_ATOL, equal_nan=False))),
            'bitwise_equal': bool(reference.dtype == actual.dtype and reference.tobytes() == actual.tobytes())}


def order_sensitivity(reference, actual, owners, candidate_qids, acquisition_counts):
    """Within-batch sum LL order; exclude candidates with incomplete acquisition exposure."""
    owners = np.asarray(owners, dtype=np.int64)
    reference, actual = np.asarray(reference)[:len(owners)], np.asarray(actual)[:len(owners)]
    unique, counts = np.unique(owners, return_counts=True)
    complete = unique[counts == np.asarray(acquisition_counts)[unique]]
    sums_a = np.bincount(owners, weights=reference, minlength=len(candidate_qids))
    sums_b = np.bincount(owners, weights=actual, minlength=len(candidate_qids))
    result = {'scope': 'sum spec_ll; complete candidates in held[0] only; no full-query MRR or stage-2 claim',
              'complete_candidates': int(len(complete)), 'candidate_exposures': int(len(unique)),
              'queries_with_two_complete_candidates': 0, 'top1_changes': 0,
              'pair_order_changes_including_ties': 0, 'pairs': 0}
    qids = np.asarray(candidate_qids)
    for qid in np.unique(qids[complete]):
        ids = complete[qids[complete] == qid]
        if len(ids) < 2:
            continue
        a, b = sums_a[ids], sums_b[ids]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError('nonfinite complete-candidate score')
        left, right = np.triu_indices(len(ids), 1)
        result['queries_with_two_complete_candidates'] += 1
        # Stable candidate ids break ties identically; pair accounting retains ties explicitly.
        result['top1_changes'] += int(ids[np.argmax(a)] != ids[np.argmax(b)])
        result['pair_order_changes_including_ties'] += int(np.sum(
            np.sign(a[left] - a[right]) != np.sign(b[left] - b[right])))
        result['pairs'] += len(left)
    return result


def envelope_decision(within, cross):
    """Prospective diagnostic classification, never a production acceptance gate."""
    unsafe = any(not e['support_identical'] or not e['nonfinite_patterns_identical'] or e['nan_count']
                 for e in within + cross)
    if unsafe:
        return 'invalid_support_or_nonfinite: inspect correctness before any continuation'
    bound = max((e['max_abs'] for e in within), default=0.)
    if max((e['max_abs'] for e in cross), default=0.) > bound:
        return 'wrapper_difference_exceeds_sampled_same_family_envelope: unresolved; no semantic attribution'
    return 'within_sampled_same_family_envelope: compatible_with_numeric_noise; not proof_or_export_acceptance'


def main():
    invocation_start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--arm', choices=('control', 'query', 'v2'), default='control')
    parser.add_argument('--replays', type=int, default=12)
    args = parser.parse_args()
    if args.replays < 3:
        raise ValueError('at least three repeated replays required')
    if args.out.exists():
        raise FileExistsError('preserve existing diagnostic: ' + str(args.out))
    import importlib.metadata

    import torch
    import torch._inductor.config

    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
    from casmi.forward.score import load_model

    use_expandable_segments()
    torch._inductor.config.compile_threads = 2
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError('native CUDA BF16 required; no CPU/eager fallback')
    manifest = json.loads(args.manifest.read_text())
    import casmi
    if Path(casmi.__file__).resolve().parents[1] != (Path(manifest['fcp_source']) / 'src').resolve():
        raise ValueError('PYTHONPATH must select immutable fcp_source/src')
    executor = Path(manifest['out']) / 'executor'
    coordinator = load(executor / 'coordinator.py', 'fcp_numerics_coordinator')
    coordinator.verify(manifest)
    worker_path = executor / 'peak_export.py'
    semantics = passthrough_contract(worker_path)
    worker = load(worker_path, 'fcp_numerics_export')
    inputs = manifest['inputs']
    checkpoint = inputs[args.arm + '_checkpoint']
    model, cfg = load_model(Path(checkpoint['path']), torch.device('cuda'))
    cache = Path(manifest['out']) / 'cache/molstore'
    plan = worker.prepared_plan(SimpleNamespace(
        candidates=Path(inputs['shortlist']['path']), queries=Path(inputs['queries']['path']),
        spectra=Path(manifest['fcp_source']) / 'data/corpus/spectra_store', molstore=cache), cfg)
    dataset = worker.PackedPeaks(plan['store'], plan['collator'], plan['units'], plan['costs'],
                                 plan['bases'], plan['spectrum_positions'])
    # Same deterministic first batch as original num_workers=2 ordered loader;
    # consume four batches to preserve its original collation/exposure recipe.
    loader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=2, prefetch_factor=1)
    iterator = iter(loader)
    held = [next(iterator) for _ in range(4)]
    del iterator, loader
    batch = held[0]
    static = StaticBatch(plan['shape'], torch.device('cuda'))
    wrapper = worker.PeakExport(model).eval()
    compiled = {'base': compile_static(model, cfg.compile_mode),
                'wrapper': compile_static(wrapper, cfg.compile_mode)}
    report = {'status': 'running', 'scope': __doc__, 'arm': args.arm,
              'prospective_policy': {'original_rtol': ORIGINAL_RTOL, 'original_atol': ORIGINAL_ATOL,
                  'envelope': 'max absolute discrepancy from same-family replays and independent captures',
                  'decision': 'classify compatibility only; no automatic tolerance amendment, fit release or adoption',
                  'ranking': 'within-batch complete candidates only; report every order change'},
              'semantics': semantics, 'manifest_sha256': digest(args.manifest),
              'diagnostic_sha256': digest(__file__), 'checkpoint': checkpoint,
              'input_bindings': inputs, 'fcp_source_hashes': manifest['fcp_source_hashes'],
              'packet_source_hashes': manifest['source_hashes'],
              'cache_metadata_sha256': digest(cache / 'transfer_cache.json'),
              'shape': plan['shape'].__dict__,
              'batch': {'part_key': batch['part_key'], 'spectra': batch['n_spectra'],
                        'buffer_sha256': hashlib.sha256(memoryview(batch['buf'].numpy())).hexdigest(),
                        'owners_sha256': hashlib.sha256(batch['owner'].numpy().tobytes()).hexdigest(),
                        'spectrum_positions_sha256': hashlib.sha256(batch['spectrum_position'].numpy().tobytes()).hexdigest()},
              'runtime': {name: importlib.metadata.version(name) for name in manifest['runtime_versions']},
              'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
              'preparation_seconds': time.monotonic() - invocation_start, 'captures': [], 'comparisons': []}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temporary = args.out.with_suffix('.partial.json')
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        temporary.replace(args.out)

    save()
    graphs, snapshots = [], {}
    qids = plan['candidates']['qid'].to_numpy()
    owners = batch['owner'].numpy()
    counts = plan['acquisition_counts']

    def record(name, a, b):
        measures = {key: errors(a[key], b[key]) for key in a.keys() & b.keys()}
        order = order_sensitivity(a['spec_ll'], b['spec_ll'], owners, qids, counts)
        report['comparisons'].append({'name': name, 'metrics': measures, 'order': order})

    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for family in ('base', 'wrapper'):
        for capture in range(2):
            capture_start = time.monotonic()
            graph = GraphedForward(model if family == 'base' else wrapper, compiled[family], static,
                                   torch.bfloat16, pool=graphs[0].graph_pool if graphs else lambda: None)
            for _ in range(graph.warmup + 1):
                graph(batch['buf'])
            torch.cuda.synchronize()
            compile_seconds = time.monotonic() - capture_start
            label = f'{family}_{capture}'
            samples = []
            replay_start = time.monotonic()
            for replay in range(args.replays):
                out = graph(batch['buf'])
                keys = ('spec_ll', 'explained') + (('peak_dens',) if family == 'wrapper' else ())
                sample = {key: out[key].detach().float().cpu().numpy().copy() for key in keys}
                if samples:
                    record(f'{label}_replay_{replay}', samples[0], sample)
                samples.append(sample)
            if time.monotonic() - replay_start > 120:
                raise RuntimeError('replay diagnostic exceeded 120s; retain partial receipt')
            report['captures'].append({'label': label, 'compile_capture_seconds': compile_seconds,
                                       'replays': args.replays, 'replay_seconds': time.monotonic() - replay_start})
            snapshots[label] = samples[0]
            graphs.append(graph)
            save()
    for family in ('base', 'wrapper'):
        record(f'{family}_independent_captures', snapshots[f'{family}_0'], snapshots[f'{family}_1'])
    for base in range(2):
        for wrap in range(2):
            record(f'cross_base_{base}_wrapper_{wrap}', snapshots[f'base_{base}'], snapshots[f'wrapper_{wrap}'])
    # Compare the frozen helper on an actual base-model output against the wrapper.
    # The model and the auxiliary tensor calculation are compiled; no eager model or
    # alternative precision reference is substituted. Base outputs remain live only
    # until the next graph replay, so copy density before touching another graph.
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        base_out = graphs[0](batch['buf'])
        density_reference = torch.compile(
            lambda out, views: worker.gate_free_density(out, views, model), dynamic=False)(base_out, static.views)
        base_density = density_reference.detach().float().cpu().numpy().copy()
    report['base_wrapper_density'] = errors(base_density, snapshots['wrapper_0']['peak_dens'])
    # Frozen export's separate gate-free semantic invariant, measured against wrapper's own replay envelope.
    original_bias = model.noise_head[-1].bias.detach().clone()
    try:
        with torch.no_grad():
            model.noise_head[-1].bias.add_(.7)
        shifted = graphs[2](batch['buf'])['peak_dens'].detach().float().cpu().numpy().copy()
    finally:
        with torch.no_grad():
            model.noise_head[-1].bias.copy_(original_bias)
    report['gate_shift_density'] = errors(snapshots['wrapper_0']['peak_dens'], shifted)
    report['classification'] = {}
    for key in ('spec_ll', 'explained'):
        within = [c['metrics'][key] for c in report['comparisons'] if not c['name'].startswith('cross_')]
        cross = [c['metrics'][key] for c in report['comparisons'] if c['name'].startswith('cross_')]
        report['classification'][key] = envelope_decision(within, cross)
    density_within = [c['metrics']['peak_dens'] for c in report['comparisons'] if 'peak_dens' in c['metrics']]
    report['classification']['base_wrapper_density'] = envelope_decision(density_within, [report['base_wrapper_density']])
    report['classification']['gate_shift_density'] = envelope_decision(density_within, [report['gate_shift_density']])
    report.update(status='complete_diagnostic_only', wall_seconds=time.monotonic() - start,
                  invocation_seconds=time.monotonic() - invocation_start,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
    save()
    print(json.dumps({'out': str(args.out), 'classification': report['classification']}, indent=2))


if __name__ == '__main__':
    main()
