"""Two <=2-minute full-list representation parity leases, never a quality run."""
from __future__ import annotations

import argparse
import fcntl
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import MethodType

import benchmark_bounded as bounded
import numpy as np
import torch

import casmi
from casmi.inverse.acquisition_storage import atomic_json
from casmi.inverse.provenance import file_digest


def compare(actual, expected):
    for name in ('bi', 'cross'):
        if not torch.equal(actual[name], expected[name]):
            delta = (actual[name]-expected[name]).abs()
            raise ValueError(f'{name} changed: max_abs={delta.max().item()}')
    np.testing.assert_array_equal(actual['aggregate'], expected['aggregate'])
    if actual['metrics'] != expected['metrics']:
        raise ValueError('full-list metrics changed')
    for name in ('queries', 'candidates', 'plans', 'units', 'owner', 'cand_row', 'cand_spec',
                 'specs', 'fp_rows', 'graph_rows'):
        left, right = actual[name], expected[name]
        if name in ('queries', 'candidates'):
            if not left.equals(right):
                raise ValueError(f'ordered {name} changed')
        elif name == 'plans':
            if len(left) != len(right):
                raise ValueError('plan count changed')
            for index, (a, b) in enumerate(zip(left, right, strict=True)):
                np.testing.assert_array_equal(a, b, err_msg=f'plan {index}')
        else:
            np.testing.assert_array_equal(left, right, err_msg=name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('reference', 'packed'), required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--envelope', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = args.out.with_suffix('.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    guards = {str(p): file_digest(p) for p in (args.config, args.prepared/'manifest.json', Path(__file__))}
    reference_report_path = args.reference.with_suffix('.json')
    if args.phase == 'packed':
        guards[str(args.reference)] = file_digest(args.reference)
        guards[str(reference_report_path)] = file_digest(reference_report_path)
    envelope = json.loads(args.envelope.read_text())
    snapshot = Path(envelope['snapshot'])
    if Path(casmi.__file__).resolve().parents[2] != snapshot:
        raise ValueError('imported numerical source is not the declared envelope')
    expected_sources = envelope.get('file_sha256', envelope.get('source_sha256'))
    if not expected_sources:
        raise ValueError('source envelope has no immutable source bindings')
    guards[str(args.envelope)] = file_digest(args.envelope)
    for name, digest in expected_sources.items():
        path = snapshot/name
        if file_digest(path) != digest:
            raise ValueError(f'declared numerical source changed: {name}')
        guards[str(path)] = digest
    sources = bounded.source_hashes()
    def progress(phase):
        atomic_json(args.out.with_suffix('.progress.json'), {'phase': phase, 'elapsed_seconds': time.monotonic()-started})
        if time.monotonic()-started >= 110:
            raise TimeoutError(f'bounded parity deadline before {phase}')
    bounded.core.use_expandable_segments()
    torch._inductor.config.compile_threads = 2
    cfg = bounded.read_config(args.config)
    torch._functorch.config.activation_memory_budget = cfg.activation_memory_budget
    progress('loading_exact_preparation')
    manifest, buffers = bounded.load_prepared(args, cfg)
    ranking_path = args.prepared/'ranking.pt'
    if file_digest(ranking_path) != manifest['artifacts'][ranking_path.name]:
        raise ValueError('ranking plan artifact changed')
    guards[str(ranking_path)] = file_digest(ranking_path)
    spectra = bounded.core.SpectrumStore()
    ranking = bounded.restore_ranking(torch.load(ranking_path, map_location='cpu', weights_only=False), spectra)
    diagnostic_cfg = replace(cfg.model, zero_init=False)
    torch.manual_seed(cfg.seed)
    model = bounded.core.InverseModel(diagnostic_cfg).cuda().eval()
    model.spec.set_seen_libs(np.array(manifest['seen_libraries']))
    model_state_path = args.reference.with_suffix('.model.pt')
    if args.phase == 'reference':
        if model_state_path.exists() or args.reference.exists():
            raise ValueError('preserve existing reference proof artifacts')
        bounded.save_tensor(model_state_path, {k: v.detach().cpu() for k, v in model.state_dict().items()})
        guards[str(model_state_path)] = file_digest(model_state_path)
    else:
        prior = json.loads(reference_report_path.read_text())
        if prior['status'] != 'complete' or file_digest(model_state_path) != prior['model_state_sha256']:
            raise ValueError('reference model state is missing, incomplete or changed')
        if asdict(diagnostic_cfg) != prior['diagnostic_model_config'] or torch.cuda.get_device_name() != prior['gpu_name']:
            raise ValueError('reference model geometry or GPU identity changed')
        if bounded.runtime_versions() != prior['runtime_versions']:
            raise ValueError('reference and packed runtime differs')
        guards[str(model_state_path)] = prior['model_state_sha256']
        model.load_state_dict(torch.load(model_state_path, map_location='cpu', weights_only=True))
    shape = bounded.InverseShape(**manifest['shape'])
    static = bounded.core.StaticBatch(shape, torch.device('cuda'))
    forward = bounded.core.compile_static(model, cfg.compile_mode)
    evaluation = bounded.core.GraphedForward(model, forward, static, torch.bfloat16)
    progress('compiling_and_checking_mask_sensitivity')
    # This is a correctness-only state. Nonzero initialization makes the atom
    # pooling and alternative projection observable; deployed conditioning stays unknown.
    seen = model.spec.lib_seen.clone()
    try:
        model.spec.lib_seen.zero_()
        original = evaluation(buffers[0])['cross'].clone()
        masked = buffers[0].clone()
        views = shape.views(masked)
        field, absent = ('x_alt_atoms', 'x_alt_mask') if args.phase == 'reference' else ('x_alt_mask', 'x_alt_atoms')
        if field not in views or absent in views:
            raise ValueError('prepared representation does not match declared parity phase')
        if not views[field].any():
            raise ValueError('real reference plan has no atom evidence to test')
        views[field].zero_()
        changed = evaluation(masked)['cross'].clone()
        if torch.equal(original, changed):
            raise ValueError('alternative atom pooling is numerically invisible in diagnostic state')
    finally:
        model.spec.lib_seen.copy_(seen)
    raw = {}
    original_scores = ranking.scores
    def save_raw(self, fwd, scale, device):
        values = original_scores(fwd, scale, device)
        raw['bi'], raw['cross'] = (value.detach().cpu().clone() for value in values)
        return values
    ranking.scores = MethodType(save_raw, ranking)
    progress('full_unchanged_ranking')
    tick = time.monotonic()
    metrics = ranking(evaluation, model.scale().item(), torch.device('cuda'))
    torch.cuda.synchronize()
    ranking_seconds = time.monotonic()-tick
    result = {**raw, 'aggregate': ranking.last_scores.copy(), 'metrics': metrics,
              'queries': ranking.queries, 'candidates': ranking.candidates}
    for name in ('plans', 'units', 'owner', 'cand_row', 'cand_spec', 'specs'):
        result[name] = getattr(ranking, name)
    for name in ('fp_rows', 'graph_rows'):
        result[name] = getattr(ranking.mols, name)
    progress('checking_and_persisting')
    if args.phase == 'reference':
        bounded.save_tensor(args.reference, result)
        guards[str(args.reference)] = file_digest(args.reference)
    else:
        compare(result, torch.load(args.reference, map_location='cpu', weights_only=False))
    if sources != bounded.source_hashes() or any(file_digest(Path(p)) != h for p, h in guards.items()):
        raise ValueError('source or proof inputs changed during parity lease')
    bounded.check_prepared_stats(manifest)
    report = {'status': 'complete', 'phase': args.phase, 'source_hashes': sources,
              'model_state_sha256': file_digest(model_state_path), 'reference_sha256': file_digest(args.reference),
              'input_bindings': guards, 'data_inputs': manifest['data_inputs'],
              'runtime_versions': bounded.runtime_versions(), 'gpu_name': torch.cuda.get_device_name(),
              'diagnostic_model_config': asdict(diagnostic_cfg), 'ranking_seconds_instrumented': ranking_seconds,
              'total_seconds': time.monotonic()-started, 'queries': len(ranking.queries),
              'candidates': len(ranking.candidates), 'pairs': len(ranking.owner),
              'mask_sensitivity': True, 'comparison': 'exact raw retrieval/cross, aggregate and metric equality',
              'scope': 'Full-list numerical representation parity using nonzero-init diagnostic state; '
                       'includes parity copies and is not a production cost or quality measurement.'}
    atomic_json(args.out, report)


if __name__ == '__main__':
    main()
