"""CPU-only subphase timings on unchanged real full ranking plans, never a model forward."""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch


def with_fragment_hook(shape, hook):
    """Keep a frozen shape's exact fields; instrumentation lives on its subclass."""
    class TimedShape(type(shape)):
        def _fragments(self, *a, **kw):
            return self.fragment_hook(super()._fragments, *a, **kw)
    traced = TimedShape(**asdict(shape))
    traced.fragment_hook = hook
    return traced


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--snapshot', type=Path, required=True)
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.snapshot/'scripts/inverse_architecture'))
    sys.path.insert(0, str(args.snapshot/'src'))
    import benchmark_bounded as bounded

    from casmi.inverse import data
    from casmi.inverse.acquisition_storage import atomic_json

    started = time.monotonic()
    initial_hashes = {str(Path(__file__)): bounded.file_digest(Path(__file__))}
    records = []
    def progress(phase):
        atomic_json(args.out.with_suffix('.progress.json'), {'phase': phase, 'elapsed_seconds': time.monotonic()-started})
        if time.monotonic()-started >= 110:
            raise TimeoutError('CPU subphase diagnostic incomplete')

    originals = {name: getattr(data, name) for name in ('molecule_fragments', 'match_fragments', 'alternatives', 'unpack_atoms')}
    try:
        spectra = bounded.core.SpectrumStore()
        for arm in ('control', 'alternatives'):
            progress(f'loading_{arm}')
            config = args.base/f'{arm}.json'
            cfg = bounded.read_config(config)
            prepared = args.base/f'prepared_{arm}'
            for bound in (config, prepared/'manifest.json', prepared/'ranking.pt'):
                initial_hashes[str(bound)] = bounded.file_digest(bound)
            manifest, buffers = bounded.load_prepared(argparse.Namespace(config=config, prepared=prepared), cfg)
            del buffers
            path = prepared/'ranking.pt'
            if bounded.file_digest(path) != manifest['artifacts'][path.name]:
                raise ValueError('prepared ranking changed')
            rank = bounded.restore_ranking(torch.load(path, map_location='cpu', weights_only=False), spectra)
            for i in (0, len(rank)//2, len(rank)-1):
                if not len(rank.plans[i]):
                    raise ValueError('selected ranking plan is empty')
                progress(f'{arm}_reference_{i}')
                reference = rank[i]['buf']
                reference_hash = hashlib.sha256(reference.numpy()).hexdigest()
                del reference
                phases = {}
                def timed(name, fn, phases=phases, capacity=cfg.model.fragment_alternatives):
                    def wrapper(*a, **kw):
                        label = name
                        if name == 'unpack_atoms':
                            label += '_alternatives' if a[0].shape[-2] == capacity else '_legacy'
                        wall, cpu = time.monotonic(), time.process_time()
                        try:
                            return fn(*a, **kw)
                        finally:
                            entry = phases.setdefault(label, {'wall_seconds': 0., 'cpu_seconds': 0.})
                            entry['wall_seconds'] += time.monotonic()-wall
                            entry['cpu_seconds'] += time.process_time()-cpu
                    return wrapper
                for name, fn in originals.items():
                    setattr(data, name, timed(name, fn))
                original_shape = rank.shape
                def fragment_hook(fn, *a, _timer=timed, **kw):
                    return _timer('fragment_total', fn)(*a, **kw)
                rank.shape = with_fragment_hook(original_shape, fragment_hook)
                progress(f'{arm}_timed_{i}')
                wall, cpu = time.monotonic(), time.process_time()
                value = rank[i]
                total_wall, total_cpu = time.monotonic()-wall, time.process_time()-cpu
                observed = hashlib.sha256(value['buf'].numpy()).hexdigest()
                if observed != reference_hash:
                    raise AssertionError('instrumentation changed a full flat ranking buffer')
                fragment_residual = phases['fragment_total']['wall_seconds']-sum(
                    phase['wall_seconds'] for name, phase in phases.items() if name != 'fragment_total')
                records.append({'fragment_residual_wall_seconds': fragment_residual, 'arm': arm, 'plan': i, 'wall_seconds': total_wall, 'cpu_seconds': total_cpu,
                                'phases': phases, 'buffer_sha256': observed, 'buffer_bytes': value['buf'].numel(),
                                'full_units': len(rank.plans[i]), 'parity_exact': True})
                del value
                rank.shape = original_shape
                for name, fn in originals.items():
                    setattr(data, name, fn)
            if bounded.file_digest(config) != manifest['config_sha256']:
                raise ValueError('configuration changed')
            bounded.check_prepared_stats(manifest)
            if manifest['source_hashes'] != bounded.source_hashes():
                raise ValueError('frozen source changed')
        if any(bounded.file_digest(Path(p)) != h for p, h in initial_hashes.items()):
            raise ValueError('instrumentation or bound input changed')
        progress('complete')
        atomic_json(args.out, {'status': 'complete', 'records': records,
                              'instrumentation_sha256': initial_hashes[str(Path(__file__))],
                              'input_hashes': initial_hashes,
                              'total_seconds': time.monotonic()-started,
                              'scope': 'single CPU process, first/middle/last full static plans, original reference warms JIT; exact flat buffer hash parity; fragment residual includes uninstrumented gathers/allocations/scatter and wrapper overhead, not pure writes; these timings do not measure12worker contention or establish production cost gates'})
    finally:
        for name, fn in originals.items():
            setattr(data, name, fn)


if __name__ == '__main__':
    main()
