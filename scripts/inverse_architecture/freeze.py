"""Freeze the exact feasible source, full recipes and matched initial tensors."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from casmi.inverse.job_names import experiment_name

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'data/tmp/inverse_architecture')
    ap.add_argument('--tested-snapshot', type=Path)
    ap.add_argument('--experiment-name', type=experiment_name, default='inverse-alternatives',
                    help='readable queue label, e.g. inverse-packed; exact identity is recorded separately')
    args = ap.parse_args()
    out = args.out.resolve()
    gate = json.loads((out / 'feasibility.json').read_text())
    if gate.get('passes') is not True:
        raise ValueError('correctness and full-shape cost gate must pass before training freeze')
    from run import feasibility
    profiles = {}
    for arm in ('control', 'alternatives'):
        path = out / f'profile_{arm}.json'
        bound = gate['profile_inputs'][arm]
        if Path(bound['path']).resolve() != path.resolve() or digest(path) != bound['sha256']:
            raise ValueError(f'accepted feasibility profile changed: {arm}')
        profiles[arm] = json.loads(path.read_text())
    recomputed = feasibility(profiles['control'], profiles['alternatives'],
                             profiles['alternatives']['config']['model']['fragment_alternatives'])
    if not recomputed['passes'] or any(recomputed[name] != gate[name] for name in
                                       ('costs', 'coverage_passes', 'production_collator_coverage')):
        raise ValueError('accepted feasibility gate differs from recomputed measured costs/coverage')
    if gate['data_inputs'] != profiles['alternatives']['data_inputs']:
        raise ValueError('accepted feasibility has different training input provenance')
    protocol = out / 'protocol.json' 
    if digest(protocol) != gate['protocol_sha256']:
        raise ValueError('protocol changed after benchmark')
    snapshot = out / 'code_snapshot'
    if snapshot.exists():
        raise ValueError('preserve existing snapshot; choose a new experiment directory')
    tested = (args.tested_snapshot or Path(gate['tested_snapshot'])).resolve()
    bound_sources = gate['source_hashes'] | gate['correctness_source_hashes']
    for relative, expected in bound_sources.items():
        if digest(tested / relative) != expected:
            raise ValueError(f'tested source changed: {relative}')
    snapshot.mkdir()
    for folder in ('src', 'scripts'):
        shutil.copytree(tested / folder, snapshot / folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for folder in ('data', 'runs'):
        (snapshot / folder).symlink_to(ROOT / folder, target_is_directory=True)
    configs = snapshot / 'configs'
    configs.mkdir()
    from dataclasses import asdict

    from casmi.config import apply_overrides
    from casmi.inverse.provenance import verify_data_inputs
    from casmi.inverse.train import InverseTrainConfig

    for profile in profiles.values():
        verify_data_inputs(ROOT, profile['data_inputs'])
    arms, normalized = [], []
    reserve_seconds = 0.
    for arm in ('control', 'alternatives'):
        values = json.loads((out / f'{arm}.json').read_text())
        config = InverseTrainConfig()
        apply_overrides(config, values)
        values = asdict(config)
        profile = profiles[arm]
        if values['epochs'] != 7 or values['batch_mols'] != 256:
            raise ValueError('must retain complete v3_frag exposure and production shape')
        cfg = json.loads(json.dumps(values))
        cfg.pop('run_dir')
        cfg['model'].pop('fragment_alternatives')
        normalized.append(cfg)
        operational = {'run_dir', 'init_common', 'session_minutes', 'session_eval_reserve_minutes'}
        for key, value in values.items():
            if key not in operational and profile['config'].get(key) != value:
                raise ValueError(f'unprofiled full recipe field: {arm}/{key}')
        reserve_seconds = max(reserve_seconds, profile['ranking_steady_seconds'] + profile['ranking_ema_seconds'])
        values['session_minutes'] = 25
        values['init_common'] = str(out / 'common_init.pt')
        path = configs / f'{arm}.json'
        path.write_text(json.dumps(values, indent=2) + '\n')
        arms.append({'name': arm, 'config': str(path), 'run_dir': str(ROOT / values['run_dir'])})
    reserve_minutes = max(8., reserve_seconds / 60 * 1.25 + 1.)
    if reserve_minutes >= 20:
        raise ValueError('resident evaluation exceeds safe session budget; redesign before training')
    for arm in arms:
        path = Path(arm['config'])
        values = json.loads(path.read_text())
        values['session_eval_reserve_minutes'] = reserve_minutes
        path.write_text(json.dumps(values, indent=2) + '\n')
    if normalized[0] != normalized[1]:
        raise ValueError('training arms differ beyond mechanism and output')
    # Parameter initialization on CPU only
    # No model forward/backward is executed.
    import torch

    from casmi.inverse.model import InverseConfig, InverseModel
    control = json.loads((configs / 'control.json').read_text())
    torch.manual_seed(control['seed'])
    model = InverseModel(InverseConfig(**control['model']))
    common = model.state_dict()
    shapes = {name: list(value.shape) for name, value in common.items()}
    torch.save({'model': common, 'tensor_shapes': shapes}, out / 'common_init.pt')
    source = {str(p.relative_to(snapshot)): digest(p)
              for folder in ('src', 'scripts', 'configs') for p in sorted((snapshot / folder).rglob('*'))
              if p.is_file()}
    experiment = {'id': 'inverse-alternatives-' + hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:16],
                  'name': args.experiment_name,
                  'snapshot_root': str(snapshot), 'python': str(ROOT / '.venv/bin/python'),
                  'source_hashes': source, 'protocol_sha256': digest(protocol), 'arms': arms,
                  'common_init_sha256': digest(out / 'common_init.pt'),
                  'common_tensor_shapes': shapes, 'session_eval_reserve_minutes': reserve_minutes,
                  'feasibility_sha256': digest(out / 'feasibility.json'),
                  'data_inputs': gate['data_inputs'],
                  'checkout_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()}
    (out / 'experiment.json').write_text(json.dumps(experiment, indent=2) + '\n')


if __name__ == '__main__':
    main()
