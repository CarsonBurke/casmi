"""Prospective full-shape FCP export semantics and BF16 engineering-noise check.

Execute only through a root-owned mlq lease. Historical packets remain immutable.
The engineering guard is not a confidence test, scientific quality gate or transfer
result. held[0] is diagnostic; fresh held[1:4] determine engineering readiness.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

POLICY = {
    'version': 'fcp-export-envelope-v2',
    'reference_rtol': 2e-5,
    'reference_atol': 2e-5,
    'reference_scope': 'same frozen model output; independent FP64 gated edge LSE then gate subtraction',
    'algebra_scope': 'fixed item states; transform log_item and log_noise together, no network rerun',
    'noise_guard': 'for spec_ll and peak_dens: cross RMS <= sqrt(2)*max(base-base RMS, wrapper-wrapper RMS)',
    'noise_budget': 'additional squared error may not exceed inherent BF16 squared jitter',
    'fresh_batches': [1, 2, 3],
    'historically_inspected_batches': [0],
    'null_controls': 'same guard applied to separately sampled base-base and wrapper-wrapper controls',
    'zero_denominator': 'all guarded differences must be exactly zero',
    'tail_and_order': 'report p99/max/signed bias and order changes; no hard caps',
    'scope': 'engineering readiness only; no confidence, fit-quality or adoption claim',
}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def density_reference(out, batch, parameters):
    """Independent FP64 array arithmetic on a fixed output, never a CPU model.

    Unlike production, leave the gate inside each edge and subtract it AFTER
    segmented LSE. Thus gate placement, Gaussian indexing and unsupported support
    are checked without copying the production helper's operation sequence.
    """
    peak_spec = np.asarray(batch['peak_spec'], dtype=np.int64)
    e_peak = np.asarray(batch['e_peak'], dtype=np.int64)
    e_spec = peak_spec[e_peak]
    domain = np.asarray(batch['domain_id'], dtype=np.int64)[e_spec]
    mode = np.asarray(batch['mode'], dtype=np.int64)[e_spec]
    mz = np.asarray(batch['e_mz'], dtype=np.float64)
    dmz = np.asarray(batch['e_dmz'], dtype=np.float64)
    offset = np.asarray(parameters['offset_ppm'], dtype=np.float64)[domain, mode]
    sigma_ppm = np.asarray(parameters['log_sigma_ppm'], dtype=np.float64)[domain]
    sigma_abs = np.asarray(parameters['log_sigma_abs'], dtype=np.float64)
    residual = dmz - offset * mz * 1e-6
    variance = (np.exp(sigma_ppm) * mz * 1e-6) ** 2 + np.exp(sigma_abs) ** 2
    gaussian = -.5 * residual ** 2 / variance - .5 * np.log(2 * np.pi * variance)
    item = np.asarray(out['log_item'], dtype=np.float64).reshape(-1)
    edge = item[np.asarray(batch['e_item'], dtype=np.int64)] + gaussian
    if np.isnan(edge).any() or np.isposinf(edge).any():
        raise ValueError('invalid independent density edge')
    finite = np.isfinite(edge)
    maximum = np.full(len(peak_spec), -np.inf, dtype=np.float64)
    np.maximum.at(maximum, e_peak, edge)
    total = np.zeros(len(peak_spec), dtype=np.float64)
    np.add.at(total, e_peak[finite], np.exp(edge[finite] - maximum[e_peak[finite]]))
    log_noise = np.asarray(out['log_noise'], dtype=np.float64)
    if np.any(log_noise >= 0):
        raise ValueError('noise log probability must be strictly negative')
    gate = np.log(-np.expm1(log_noise))
    with np.errstate(divide='ignore'):
        return maximum + np.log(total) - gate[peak_spec] + np.asarray(batch['log_range'], dtype=np.float64)[peak_spec]


def reference_passes(result):
    return (result['support_identical'] and result['nonfinite_patterns_identical']
            and result['nan_count'] == 0 and result['original_tolerance_mismatches'] == 0)


def rms_guard(baseline_base, baseline_wrapper, candidate):
    """Matched sample energy guard, with exact fallback when baseline energy is zero."""
    arrays = [np.asarray(x, dtype=np.float64) for x in (baseline_base, baseline_wrapper, candidate)]
    if len({x.shape for x in arrays}) != 1 or arrays[0].size == 0:
        raise ValueError('nonempty matched comparison counts required')
    if any(not np.isfinite(x).all() or np.any(x < 0) for x in arrays):
        raise ValueError('finite nonnegative RMS measurements required')
    base, wrapper, actual = [float(np.sqrt(np.mean(x ** 2))) for x in arrays]
    inherent = max(base, wrapper)
    return {'base_rms': base, 'wrapper_rms': wrapper, 'candidate_rms': actual,
            'allowed_rms': math.sqrt(2) * inherent,
            'zero_baseline': inherent == 0,
            'passes': actual <= math.sqrt(2) * inherent,
            'interpretation': 'prospective engineering excess-energy budget, not statistical equivalence'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--analysis-source', type=Path, required=True)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arms', nargs='+', choices=('v2', 'control', 'query'), default=['v2', 'control', 'query'])
    parser.add_argument('--replays', type=int, default=12)
    args = parser.parse_args()
    if args.replays < 12 or len(set(args.arms)) != len(args.arms):
        raise ValueError('at least12 matched trials and unique arms required')
    if args.out.exists():
        raise FileExistsError('preserve existing certificate: ' + str(args.out))
    if json.loads(args.policy.read_text()) != POLICY:
        raise ValueError('prospective policy differs from reviewed implementation')
    diagnostic = load(args.analysis_source, 'fcp_envelope_analysis')
    bound_files = {str(p.resolve()): diagnostic.digest(p) for p in
                   (args.manifest, args.analysis_source, args.policy, Path(__file__))}
    import importlib.metadata

    import torch
    import torch._inductor.config

    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
    from casmi.forward.score import load_model

    started = time.monotonic()
    use_expandable_segments()
    torch._inductor.config.compile_threads = 2
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError('native CUDA BF16 required; no eager or CPU model fallback')
    manifest = json.loads(args.manifest.read_text())
    import casmi
    if Path(casmi.__file__).resolve().parents[1] != (Path(manifest['fcp_source']) / 'src').resolve():
        raise ValueError('immutable FCP source required on PYTHONPATH')
    executor = Path(manifest['out']) / 'executor'
    coordinator = load(executor / 'coordinator.py', 'fcp_envelope_coordinator')
    coordinator.verify(manifest)
    worker = load(executor / 'peak_export.py', 'fcp_envelope_worker')
    semantics = diagnostic.passthrough_contract(executor / 'peak_export.py')
    cache = Path(manifest['out']) / 'cache/molstore'
    report = {'status': 'running', 'policy': POLICY, 'bound_files': bound_files,
              'manifest_sha256': diagnostic.digest(args.manifest),
              'input_bindings': manifest['inputs'], 'source_hashes': manifest['source_hashes'],
              'neural_source_hashes': manifest['fcp_source_hashes'], 'semantics': semantics,
              'runtime': {name: importlib.metadata.version(name) for name in manifest['runtime_versions']},
              'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
              'cache_metadata_sha256': diagnostic.digest(cache / 'transfer_cache.json'), 'arms': {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        partial = args.out.with_suffix('.partial.json')
        partial.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        partial.replace(args.out)

    def analyze(a, b):
        value = diagnostic.errors(a, b)
        finite = np.isfinite(a) & np.isfinite(b)
        value['signed_mean'] = float(np.mean(np.asarray(b)[finite] - np.asarray(a)[finite])) if finite.any() else 0.
        return value

    save()
    for arm in args.arms:
        arm_start = time.monotonic()
        inputs = manifest['inputs']
        model, cfg = load_model(Path(inputs[arm + '_checkpoint']['path']), torch.device('cuda'))
        plan = worker.prepared_plan(SimpleNamespace(
            candidates=Path(inputs['shortlist']['path']), queries=Path(inputs['queries']['path']),
            spectra=Path(manifest['fcp_source']) / 'data/corpus/spectra_store', molstore=cache), cfg)
        dataset = worker.PackedPeaks(plan['store'], plan['collator'], plan['units'], plan['costs'],
                                     plan['bases'], plan['spectrum_positions'])
        loader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=2, prefetch_factor=1)
        iterator = iter(loader)
        held = [next(iterator) for _ in range(4)]
        del iterator, loader
        static = StaticBatch(plan['shape'], torch.device('cuda'))
        wrapper = worker.PeakExport(model).eval()
        compiled = {'base': compile_static(model, cfg.compile_mode),
                    'wrapper': compile_static(wrapper, cfg.compile_mode)}
        graphs = {}
        compile_started = time.monotonic()
        for family in ('base', 'wrapper'):
            for capture in range(2):
                graph = GraphedForward(model if family == 'base' else wrapper, compiled[family], static,
                                       torch.bfloat16, pool=next(iter(graphs.values())).graph_pool if graphs else lambda: None)
                for _ in range(graph.warmup + 1):
                    graph(held[0]['buf'])
                graphs[f'{family}{capture}'] = graph
        torch.cuda.synchronize()
        arm_report = {'checkpoint': inputs[arm + '_checkpoint'], 'shape': plan['shape'].__dict__,
                      'compile_capture_seconds': time.monotonic() - compile_started, 'batches': []}
        report['arms'][arm] = arm_report
        parameters = {name: getattr(model, name).detach().float().cpu().numpy().copy()
                      for name in ('offset_ppm', 'log_sigma_ppm', 'log_sigma_abs')}
        helper = torch.compile(lambda out, views, bound_model=model: worker.gate_free_density(out, views, bound_model), dynamic=False)

        def snapshot(label, batch, bound_graphs=graphs, bound_helper=helper, views=static.views):
            out = bound_graphs[label](batch['buf'])
            # Base returns no density: reconstruct from this EXACT output before
            # any other graph can overwrite shared-pool tensors.
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                density = out['peak_dens'] if label.startswith('wrapper') else bound_helper(out, views)
            result = {key: out[key].detach().float().cpu().numpy().copy() for key in ('spec_ll', 'explained')}
            result['peak_dens'] = density.detach().float().cpu().numpy().copy()
            return result

        qids = plan['candidates']['qid'].to_numpy()
        for batch_index, batch in enumerate(held):
            real = batch['n_spectra']
            owners = batch['owner'].numpy()
            case = {'batch_index': batch_index, 'fresh_for_gate': batch_index in POLICY['fresh_batches'],
                    'part_key': batch['part_key'], 'spectra': real,
                    'buffer_sha256': hashlib.sha256(memoryview(batch['buf'].numpy())).hexdigest(),
                    'owners_sha256': hashlib.sha256(owners.tobytes()).hexdigest(),
                    'spectrum_positions_sha256': hashlib.sha256(batch['spectrum_position'].numpy().tobytes()).hexdigest(),
                    'comparisons': {key: [] for key in ('base', 'wrapper', 'base_null', 'wrapper_null', 'cross')}}
            # Same-output independent reference and intervention: no model rerun
            # contributes to either semantic tolerance check.
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                out = graphs['base0'](batch['buf'])
                cpu_out = {key: out[key].detach().float().cpu().numpy().copy()
                           for key in ('log_item', 'log_noise')}
                cpu_batch = {key: value.detach().cpu().numpy().copy() for key, value in static.views.items()}
                expected = density_reference(cpu_out, cpu_batch, parameters)
                original = helper(out, static.views).detach().float().cpu().numpy().copy()
                case['same_output_density'] = analyze(expected, original)
                # Reconstruct a new gate and shift the item mixture by exactly its
                # change, retaining the same model states and item distribution.
                gate = torch.log(-torch.expm1(out['log_noise']))
                logit = out['log_noise'] - gate
                new_noise = torch.nn.functional.logsigmoid(logit + .7)
                new_gate = torch.nn.functional.logsigmoid(-logit - .7)
                shifted = dict(out)
                shifted['log_noise'] = new_noise
                shifted['log_item'] = out['log_item'] + (new_gate - gate)[static.views['row_spec'].long(), None]
                shifted_density = helper(shifted, static.views).detach().float().cpu().numpy().copy()
                case['fixed_state_gate_intervention'] = analyze(original, shifted_density)
            replay_started = time.monotonic()
            for _ in range(args.replays):
                # Calibration and null/cross samples have equal counts and separate
                # actual executions. All comparisons span independent captures.
                calibration = {label: snapshot(label, batch) for label in graphs}
                fresh = {label: snapshot(label, batch) for label in graphs}
                pairs = {'base': (calibration['base0'], calibration['base1']),
                         'wrapper': (calibration['wrapper0'], calibration['wrapper1']),
                         'base_null': (fresh['base0'], fresh['base1']),
                         'wrapper_null': (fresh['wrapper0'], fresh['wrapper1']),
                         'cross': (fresh['base0'], fresh['wrapper0'])}
                for name, (a, b) in pairs.items():
                    metrics = {key: analyze(a[key], b[key]) for key in a.keys() & b.keys()}
                    order = diagnostic.order_sensitivity(a['spec_ll'], b['spec_ll'], owners, qids, plan['acquisition_counts'])
                    case['comparisons'][name].append({'metrics': metrics, 'order': order})
            case['replay_seconds'] = time.monotonic() - replay_started
            if case['replay_seconds'] > 120:
                raise RuntimeError('steady batch replay section exceeds120s; retain partial receipt')
            comparisons = case['comparisons']
            case['engineering_guards'] = {metric: {name: rms_guard(
                [x['metrics'][metric]['rms'] for x in comparisons['base']],
                [x['metrics'][metric]['rms'] for x in comparisons['wrapper']],
                [x['metrics'][metric]['rms'] for x in comparisons[name]])
                for name in ('cross', 'base_null', 'wrapper_null')}
                for metric in ('spec_ll', 'peak_dens')}
            support = all(m['support_identical'] and m['nonfinite_patterns_identical'] and m['nan_count'] == 0
                          for samples in comparisons.values() for sample in samples for m in sample['metrics'].values())
            case['semantics_passed'] = (reference_passes(case['same_output_density'])
                                        and reference_passes(case['fixed_state_gate_intervention']) and support)
            case['engineering_passed'] = all(x['passes'] for metric in case['engineering_guards'].values() for x in metric.values())
            arm_report['batches'].append(case)
            save()
        arm_report['wall_seconds'] = time.monotonic() - arm_start
        arm_report['fresh_engineering_passed'] = all(c['engineering_passed'] for c in arm_report['batches'] if c['fresh_for_gate'])
        arm_report['all_semantics_passed'] = all(c['semantics_passed'] for c in arm_report['batches'])
        save()
        # Graph objects and their private allocation pools must leave scope before
        # the next model; never retain complete neural outputs in the report.
        del snapshot, helper, graphs, graph, compiled, wrapper, model, static, plan, out, shifted
        del gate, new_noise, new_gate, logit
    coordinator.verify(manifest)
    for path, expected_hash in bound_files.items():
        if diagnostic.digest(path) != expected_hash:
            raise ValueError('diagnostic input/source changed during execution: ' + path)
    report['correctness_passed'] = all(x['all_semantics_passed'] for x in report['arms'].values())
    report['complete_three_arm_scope'] = set(report['arms']) == {'v2', 'control', 'query'}
    report['observed_arms_engineering_passed'] = all(x['fresh_engineering_passed'] for x in report['arms'].values())
    report['engineering_passed'] = report['complete_three_arm_scope'] and report['observed_arms_engineering_passed']
    if not report['complete_three_arm_scope']:
        report['status'] = 'diagnostic_partial_arm_scope'
    else:
        report['status'] = 'passed_engineering_only' if report['correctness_passed'] and report['engineering_passed'] else 'failed'
    report['wall_seconds'] = time.monotonic() - started
    save()
    print(json.dumps({key: report[key] for key in ('status', 'correctness_passed', 'engineering_passed', 'wall_seconds')}, indent=2))
    if report['status'] == 'failed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
