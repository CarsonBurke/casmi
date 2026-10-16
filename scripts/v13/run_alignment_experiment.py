#!/usr/bin/env python3
"""Run one explicitly selected, source-bound alignment stage inside an mlq lease.

Default is a CPU-only command/receipt inventory. This does not submit jobs, change
scheduler state, continue B1, or launch population decoding. A correctness receipt
is not evidence of scientific improvement. Invoke each GPU stage through mlq.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

STAGES = ('export', 'finalize', 'train-A', 'train-F', 'production', 'certify')
DEPENDENCIES = {'export': (), 'finalize': ('export',), 'train-A': ('finalize',),
                'train-F': ('finalize',), 'production': ('train-A', 'train-F'),
                'certify': ('production',)}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def document(path):
    return json.loads(Path(path).read_text())


def publish(path, value):
    """Publish complete bytes atomically without replacing any final path.

    A crash/failure preserves the unique sibling temporary file for inspection.
    Hard-link creation is atomic and fails if another publisher won the name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', prefix=path.name + '.partial-',
                                     dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(json.dumps(value, indent=2, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


class Experiment:
    def __init__(self, source_root, preparation, experiment):
        self.root = Path(source_root).resolve()
        self.preparation = Path(preparation).resolve()
        self.out = Path(experiment).resolve()
        self.out.relative_to(self.root)
        self.runtime = self.preparation.parent
        self.prep = document(self.preparation)
        if not self.prep.get('status', '').startswith('blocked_missing_'):
            raise ValueError('original blocked preparation packet required')
        self.binding = {'preparation': self.bind(self.preparation),
                        'runner_sha256': digest(__file__),
                        'runtime_sources': self.prep['runtime_sources']}

    def bind(self, path):
        path = Path(path)
        return {'path': path.resolve().relative_to(self.root).as_posix(), 'sha256': digest(path)}

    def verify_runtime(self):
        if digest(__file__) != self.binding['runner_sha256']:
            raise ValueError('runner source changed during execution; retain outputs for explicit provenance recovery')
        for name, expected in self.prep['runtime_sources'].items():
            if digest(self.runtime / name) != expected:
                raise ValueError(f'frozen runtime changed: {name}')
        recipe = self.prep['data_files']['recipe']
        if digest(self.root / recipe['path']) != recipe['sha256']:
            raise ValueError('reviewed paired recipe changed')
        if self.bind(self.preparation) != self.binding['preparation']:
            raise ValueError('preparation changed')

    def receipt_path(self, stage):
        return self.out / 'receipts' / (stage + '.json')

    def completed(self, stage):
        path = self.receipt_path(stage)
        if not path.exists():
            return False
        receipt = document(path)
        if receipt['binding'] != self.binding or receipt['stage'] != stage:
            raise ValueError(f'completed stage binding changed: {stage}')
        expected_dependencies = {s: self.bind(self.receipt_path(s)) for s in DEPENDENCIES[stage]}
        if receipt['dependencies'] != expected_dependencies:
            raise ValueError(f'completed dependency receipt changed: {stage}')
        for dependency in DEPENDENCIES[stage]:
            if not self.completed(dependency):
                raise ValueError(f'completed dependency missing: {dependency}')
        if 'started_binding' in receipt:
            started = receipt['started_binding']
            if self.bind(self.root / started['path']) != started:
                raise ValueError('stage start receipt changed')
        for name, expected in receipt['outputs'].items():
            if digest(self.root / name) != expected:
                raise ValueError(f'completed output changed: {name}')
        return True

    def module(self, name, arguments):
        # Insert only the exact frozen tree ahead of inherited site-packages and
        # editable installs. run_module preserves __main__ source attestation.
        bootstrap = ('import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); '
                     'runpy.run_module(sys.argv.pop(1),run_name="__main__",alter_sys=True)')
        return [sys.executable, '-B', '-c', bootstrap, str(self.runtime / 'src'), name, *map(str, arguments)]

    @property
    def packet(self):
        return self.out / 'execution_packet.json'

    def command(self, stage):
        common = ['--source-root', self.root, '--runtime-root', self.runtime]
        if stage == 'export':
            return self.module('casmi.denovo.alignment_export', [*common,
                '--packet', self.preparation, '--packet-sha256', self.binding['preparation']['sha256'],
                '--out', self.out / 'paired'])
        if stage == 'finalize':
            bootstrap = ('import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); '
                         'from casmi.denovo.alignment_packet import finalize_packet,verify_training_packet; '
                         'from pathlib import Path; '
                         'p,r,o,c,recipe,h=sys.argv[1:]; '
                         'finalize_packet(Path(p),h,source_root=Path(r),runtime_root=Path(p).parent,'
                         'certificate=Path(c),recipe=Path(recipe),output=Path(o)); '
                         'import hashlib; '
                         'verify_training_packet(Path(o),hashlib.sha256(Path(o).read_bytes()).hexdigest(),'
                         'source_root=Path(r),runtime_root=Path(p).parent)')
            recipe = self.root / self.prep['data_files']['recipe']['path']
            return [sys.executable, '-B', '-c', bootstrap, str(self.runtime / 'src'),
                    str(self.preparation), str(self.root), str(self.packet),
                    str(self.out / 'paired/embedding_provenance.json'), str(recipe),
                    self.binding['preparation']['sha256']]
        common += ['--packet', self.packet, '--packet-sha256', digest(self.packet)]
        if stage.startswith('train-'):
            arm = stage.removeprefix('train-')
            return self.module('casmi.denovo.train_alignment', [*common, '--arm', arm,
                               '--out', self.out / arm])
        if stage == 'production':
            bundle = self.out / 'checkpoints.json'
            return self.module('casmi.denovo.alignment_production', [*common,
                '--checkpoints', bundle, '--checkpoints-sha256', digest(bundle), '--out', self.out / 'production'])
        if stage == 'certify':
            receipt = self.out / 'production/receipt.json'
            if document(receipt)['status'] != 'conditions_and_common_context_ready':
                raise ValueError('latent gate failed: stop this recipe, do not certify/decode')
            return self.module('casmi.denovo.alignment_certify', [*common,
                '--production-receipt', receipt, '--production-receipt-sha256', digest(receipt),
                '--out', self.out / 'correctness'])
        raise ValueError(stage)

    def outputs(self, stage):
        if stage == 'export':
            return list((self.out / 'paired').glob('*'))
        if stage == 'finalize':
            return [self.packet]
        if stage.startswith('train-'):
            return [self.out / stage.removeprefix('train-') / name for name in ('best.pt', 'last.pt')]
        folder = self.out / ('production' if stage == 'production' else 'correctness')
        return [p for p in folder.rglob('*') if p.is_file()]

    def prepare_bundle(self):
        bundle = {arm: {name: self.bind(self.out / arm / (name + '.pt'))
                        for name in ('best', 'last')} for arm in ('A', 'F')}
        path = self.out / 'checkpoints.json'
        if path.exists():
            if document(path) != bundle:
                raise ValueError('checkpoint bundle changed')
        else:
            publish(path, bundle)

    def recover(self, stage, command):
        if stage not in ('export', 'finalize'):
            raise ValueError('completion recovery supports export/finalize only')
        start = document(self.out / 'receipts' / (stage + '.started.json'))
        expected = {'stage': stage, 'binding': self.binding, 'command': command}
        if start != expected:
            raise ValueError('original stage start binding differs; no recovery')
        # A completed export certificate is necessary; bare/partial NPZ files
        # carry no attestation that tower execution and all source checks finished.
        if not (self.out / 'paired/embedding_provenance.json').is_file():
            raise ValueError('complete paired export certificate required for recovery')
        candidate = self.out / ('recovered-validation-' + uuid.uuid4().hex + '.json')
        validation = self.command('finalize')
        validation[validation.index(str(self.packet))] = str(candidate)
        subprocess.run(validation, cwd=self.root, check=True,
                       env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        if stage == 'finalize' and candidate.read_bytes() != self.packet.read_bytes():
            raise ValueError('orphan finalized packet differs from deterministic reconstruction')
        return self.bind(candidate)

    def run(self, stage, *, execute=False, recover_completed=False):
        self.verify_runtime()
        if self.completed(stage):
            return {'stage': stage, 'status': 'verified_completed', 'receipt': str(self.receipt_path(stage))}
        for dependency in DEPENDENCIES[stage]:
            if not self.completed(dependency):
                return {'stage': stage, 'status': 'blocked', 'requires': dependency}
        if stage == 'production':
            if not execute and not (self.out / 'checkpoints.json').exists():
                return {'stage': stage, 'status': 'ready_to_bind_completed_checkpoints'}
            self.prepare_bundle()
        command = self.command(stage)
        result = {'stage': stage, 'status': 'ready', 'command': shlex.join(command),
                  'scope': 'preparation/latent/correctness only; no decoded quality or B1 continuation'}
        if not execute:
            return result
        if not recover_completed and stage == 'export' and (self.out / 'paired').exists():
            raise ValueError(
                f'Unreceipted immutable export preserved at {self.out / "paired"}; '
                'select a fresh --experiment destination for a new export attempt. '
                'Partial caches cannot certify tower/source execution and are never adopted.')
        self.out.mkdir(parents=True, exist_ok=True)
        started = time.time()
        recovery = None
        if recover_completed:
            recovery = self.recover(stage, command)
        else:
            start_path = self.out / 'receipts' / (stage + '.started.json')
            start = {'stage': stage, 'binding': self.binding, 'command': command}
            if start_path.exists():
                if document(start_path) != start:
                    raise ValueError('stage start binding differs')
            else:
                publish(start_path, start)
            subprocess.run(command, cwd=self.root, check=True,
                           env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        self.verify_runtime()
        outputs = self.outputs(stage)
        if recovery is not None:
            outputs.append(self.root / recovery['path'])
        if not outputs:
            raise ValueError('stage produced no outputs')
        receipt = {'stage': stage, 'binding': self.binding, 'command': command,
                   'elapsed_seconds': time.time() - started,
                   'started_binding': self.bind(self.out / 'receipts' / (stage + '.started.json')),
                   'dependencies': {s: self.bind(self.receipt_path(s)) for s in DEPENDENCIES[stage]},
                   'outputs': {self.bind(p)['path']: digest(p) for p in outputs},
                   'quality_claim': None, 'recovery_validation': recovery}
        publish(self.receipt_path(stage), receipt)
        return {**result, 'status': 'completed', 'receipt': str(self.receipt_path(stage))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--preparation', type=Path, required=True)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--stage', choices=STAGES, required=True)
    parser.add_argument('--execute', action='store_true', help='run exactly this stage; GPU stages require mlq lease')
    parser.add_argument('--recover-completed', action='store_true',
                        help='CPU revalidation of complete orphan export/finalize; requires --execute and original start binding')
    args = parser.parse_args()
    if args.recover_completed and not args.execute:
        parser.error('--recover-completed requires --execute')
    run = Experiment(args.source_root, args.preparation, args.experiment)
    print(json.dumps(run.run(args.stage, execute=args.execute, recover_completed=args.recover_completed), indent=2))


if __name__ == '__main__':
    main()
