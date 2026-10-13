"""Freeze and oversee the complete v13 preparation/training/proposal experiment.

The coordinator is lightweight; all substantial CPU/GPU stages use mlq. Failures
stop progression and retain evidence. Re-running the same journal resumes jobs,
training sessions and generation shards without replacing historical results.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def queue_environment() -> list[str]:
    """Preserve daemon discovery for workers that verify queued evidence."""
    import os
    names = ('MLQUEUE_RUNTIME_DIR', 'MLQUEUE_STATE_DIR', 'MLQUEUE_CONFIG_FILE',
             'XDG_RUNTIME_DIR', 'XDG_STATE_HOME', 'XDG_CONFIG_HOME')
    return [item for name in names if os.environ.get(name)
            for item in ('--inherit-env', name)]


def freeze(out: Path) -> dict:
    marker = out / 'source.json'
    if marker.exists():
        result = json.loads(marker.read_text())
        for relative, expected in result['hashes'].items():
            if digest(Path(result['path']) / relative) != expected:
                raise ValueError(f'frozen source changed: {relative}')
        return result
    files = [p for folder in ('src', 'tests') for p in sorted((ROOT / folder).rglob('*'))
             if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    files += [ROOT / 'pyproject.toml', ROOT / 'uv.lock', Path(__file__),
              ROOT / 'docs/history/v13-generator-plan.md']
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in files}
    source = out / 'source'
    source.mkdir()
    for p in files:
        target = source / p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    for folder in ('data', 'runs', '.venv'):
        (source / folder).symlink_to((ROOT / folder).resolve(), target_is_directory=True)
    for p in files:
        relative = str(p.relative_to(ROOT))
        if digest(source / relative) != hashes[relative] or digest(p) != hashes[relative]:
            raise ValueError(f'source changed while freezing: {relative}')
    result = {'path': str(source), 'hashes': hashes,
              'sha256': hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}
    atomic(marker, result)
    return result


class Coordinator:
    def __init__(self, out: Path, notify_session: str | None = None):
        self.out = out
        self.journal = out / 'journal.json'
        self.state = json.loads(self.journal.read_text()) if self.journal.exists() else {'jobs': {}, 'status': 'created'}
        self.source = freeze(out)
        if self.state.get('worker_source_override'):
            self.source = json.loads(Path(self.state['worker_source_override']).read_text())
            for relative, expected in self.source['hashes'].items():
                if digest(Path(self.source['path']) / relative) != expected:
                    raise ValueError(f'repair source changed: {relative}')
        self.notify_session = notify_session
        self.python = str(ROOT / '.venv/bin/python')
        self.env = ['env', f'PYTHONPATH={self.source["path"]}/src', 'POLARS_MAX_THREADS=8']
        self.checkpoint = ROOT / 'runs/inverse/v3_frag/best.pt'
        self.corpus = ROOT / 'data/denovo/corpus'
        self.conditions = out / 'conditions'
        self.arrays = out / 'arrays'
        self.bench = out / 'bench'
        self.run = out / 'training'
        visible = ROOT / 'runs/denovo'
        visible.mkdir(parents=True, exist_ok=True)
        registered = any(path.is_symlink() and path.resolve() == self.run.resolve() for path in visible.iterdir())
        if not registered:
            link = visible / f'v13-{out.name}'
            if link.exists() or link.is_symlink():
                raise ValueError(f'TensorBoard run path already exists: {link}')
            link.symlink_to(self.run, target_is_directory=True)
        self.evaluation = out / 'evaluation'
        self.state['source'] = self.source['sha256']
        self.state['coordinator_sha256'] = digest(Path(__file__))
        if self.state['status'] == 'stopped_error':
            self.state.setdefault('recoveries', []).append({
                'prior_error': self.state.pop('error', None), 'resumed_unix': time.time(),
                'coordinator_sha256': self.state['coordinator_sha256']})
        self.save()

    def save(self):
        self.state['updated_unix'] = time.time()
        atomic(self.journal, self.state)

    @staticmethod
    def queue_json(call):
        """Retry daemon outages, preserving the exact command/idempotency key."""
        while True:
            try:
                return json.loads(subprocess.check_output(call, text=True, stderr=subprocess.PIPE, timeout=30))
            except subprocess.TimeoutExpired:
                reason = 'queue command timed out'
            except subprocess.CalledProcessError as error:
                reason = error.stderr or ''
                if not any(marker in reason for marker in ('cannot reach mlqd', 'daemon closed',
                                                          'Connection refused', 'Connection reset')):
                    raise
            print(json.dumps({'queue_transport_retry': call[:3], 'reason': reason[:1000]}), flush=True)
            time.sleep(5)

    def submit(self, name, module=None, arguments=(), dependencies=(), limit='2h', command=None):
        if name in self.state['jobs']:
            return self.state['jobs'][name]['id']
        run_id = hashlib.sha256(str(self.out).encode()).hexdigest()[:16]
        call = ['mlq', 'submit', '--json', '--idempotency-key', f'casmi-v13-{run_id}-{self.source["sha256"]}-{name}',
                '--name', f'v13-{name}', '--max-parallel-runs', '1', '--time-limit', limit,
                '--cwd', str(Path(self.source['path']))]
        for job in dependencies:
            call += ['--after-success', str(job)]
        worker = command if command else [self.python, '-m', module, *map(str, arguments)]
        call += ['--', *self.env, *worker]
        response = self.queue_json(call)
        job = response.get('id', response.get('jobId', response.get('job', {}).get('id')))
        if not isinstance(job, int):
            raise ValueError(f'unrecognized queue response: {response}')
        self.state['jobs'][name] = {'id': job, 'command': call, 'submitted_unix': time.time()}
        self.save()
        print(json.dumps({'stage': name, 'job': job}), flush=True)
        return job

    def wait(self, name, job):
        self.state['status'] = f'waiting:{name}'
        self.save()
        while True:
            try:
                follow = subprocess.run(['mlq', 'follow', str(job), '--timeout', '50s'], timeout=60)
            except subprocess.TimeoutExpired:
                follow = None
            detail = self.queue_json(['mlq', 'show', str(job), '--json'])
            if detail['state'] in ('succeeded', 'failed', 'cancelled', 'skipped'):
                break
            if detail['state'] not in ('queued', 'running', 'held'):
                raise ValueError(f'unknown queue job state: {detail["state"]}')
            print(json.dumps({'waiting_stage': name, 'job': job, 'state': detail['state']}), flush=True)
            if follow is None or follow.returncode != 124:
                time.sleep(5)
        self.state['jobs'][name]['outcome'] = detail
        self.save()
        if detail['state'] != 'succeeded':
            raise RuntimeError(f'{name} job {job} did not succeed; inspect preserved queue logs')

    def notify(self, message):
        if self.notify_session:
            result = subprocess.run(['cagents', 'send', self.notify_session,
                                     f'V13 coordinator {self.out}: {message}'], capture_output=True, text=True)
            if result.returncode:
                print(f'Continuation notification failed: {result.stderr}', flush=True)

    def preparation(self):
        for name in self.state.get('required_proofs', []):
            self.wait(name, self.state['jobs'][name]['id'])
        tests = [str(p.relative_to(ROOT)) for p in sorted((ROOT / 'tests').glob('test_denovo*.py'))]
        proof = self.submit('correctness', command=[self.python, '-m', 'pytest', *tests, '-q', '-rA', '--show-capture=stdout'], limit='15m')
        # The opt-in is explicit on the frozen worker command, never on parent tests.
        identities = self.submit('identities', 'casmi.denovo.prepare', ['--identities-only', '--out', self.conditions])
        repair_args = ['--out', self.corpus, '--checkpoint', self.checkpoint,
                       '--additional-holdouts', self.conditions / 'validation.parquet', '--workers', '20']
        repaired = self.submit('repair', 'casmi.denovo.corpus', ['--repair', *repair_args], [identities], '4h')
        benchmark = self.submit('benchmark', 'casmi.denovo.bench', ['prep', '--corpus', self.corpus,
                              '--out', self.bench, '--workers', '20'], [repaired], '4h')
        baseline = self.submit('baseline', 'casmi.denovo.bench', ['baseline', '--bench', self.bench,
                              '--workers', '20'], [benchmark], '8h')
        arrays = self.submit('arrays', 'casmi.denovo.data', ['--corpus', self.corpus, '--out', self.arrays], [repaired], '2h')
        keys = self.submit('keys', 'casmi.denovo.data', ['--keys-only', '--corpus', self.corpus,
                           '--out', self.arrays, '--workers', '20'], [arrays], '8h')
        embeddings = self.submit('embeddings', 'casmi.denovo.embed', ['--ckpt', self.checkpoint,
                                  '--work', self.corpus / 'embed'], [proof], '29m')
        conditions = self.submit('conditions', 'casmi.denovo.prepare', ['--ckpt', self.checkpoint,
                                  '--out', self.conditions], [proof, identities], '45m')
        self.wait('correctness', proof)
        session = 0
        while self.state['jobs'].get('embeddings' if session == 0 else f'embeddings-{session:04d}', {}).get('outcome', {}).get('state') == 'succeeded':
            session += 1
        while True:
            if (self.corpus / 'embed/emb.json').exists() and (self.corpus / 'embed/emb.done').exists():
                metadata = json.loads((self.corpus / 'embed/emb.json').read_text())
                if int((self.corpus / 'embed/emb.done').read_text()) == -(-metadata['rows'] // metadata['chunk']):
                    job = embeddings if session == 0 else self.state['jobs']['embeddings' if session == 1 else f'embeddings-{session - 1:04d}']['id']
                    break
            name = 'embeddings' if session == 0 else f'embeddings-{session:04d}'
            before = (self.corpus / 'embed/emb.done').read_text() if (self.corpus / 'embed/emb.done').exists() else '0'
            recovered = name in self.state['jobs']
            job = embeddings if session == 0 else self.submit(name, 'casmi.denovo.embed',
                ['--ckpt', self.checkpoint, '--work', self.corpus / 'embed'], limit='29m')
            self.wait(name, job)
            metadata = json.loads((self.corpus / 'embed/emb.json').read_text())
            completed = int((self.corpus / 'embed/emb.done').read_text())
            if completed == -(-metadata['rows'] // metadata['chunk']):
                break
            if not recovered and completed <= int(before):
                raise RuntimeError('embedding session made no progress')
            session += 1
        certification = self.submit('certification', 'casmi.denovo.corpus',
                                    ['--certify-embeddings', *repair_args], [job, repaired, conditions], '2h')
        for name, job in [('baseline', baseline), ('keys', keys),
                          ('conditions', conditions), ('certification', certification)]:
            self.wait(name, job)

    def training(self):
        session = 0
        while self.state['jobs'].get(f'train-{session:04d}', {}).get('outcome', {}).get('state') == 'succeeded':
            session += 1
        while True:
            status_path = self.run / 'status.json'
            before = json.loads(status_path.read_text()) if status_path.exists() else {}
            if (before.get('training_complete') or
                    (before.get('stopped_for_development_plateau') and before['validated_step'] == before['step'])):
                return
            name = f'train-{session:04d}'
            recovered = name in self.state['jobs']
            job = self.submit(name, 'casmi.denovo.train', ['--corpus', self.corpus, '--arrays', self.arrays,
                              '--conditions', self.conditions, '--bench', self.bench, '--out', self.run,
                              '--session-minutes', '25'], limit='29m')
            self.wait(name, job)
            after = json.loads(status_path.read_text())
            if not recovered and after == before:
                raise RuntimeError('training session made no progress; inspect setup/evaluation cost')
            session += 1

    def generate(self, mode):
        session = 0
        while self.state['jobs'].get(f'{mode}-{session:04d}', {}).get('outcome', {}).get('state') == 'succeeded':
            session += 1
        while not (self.evaluation / f'{mode}.json').exists():
            name = f'{mode}-{session:04d}'
            before = set(self.evaluation.rglob('*.json')) if self.evaluation.exists() else set()
            recovered = name in self.state['jobs']
            job = self.submit(name, 'casmi.denovo.evaluate', ['generate', '--checkpoint', self.run / 'best.pt',
                              '--corpus', self.corpus, '--arrays', self.arrays, '--conditions', self.conditions,
                              '--bench', self.bench, '--embeddings', self.corpus / 'embed/emb.f16.npy',
                              '--out', self.evaluation, '--modes', mode, '--session-minutes', '25'], limit='29m')
            self.wait(name, job)
            if not recovered and set(self.evaluation.rglob('*.json')) == before and not (self.evaluation / f'{mode}.json').exists():
                raise RuntimeError(f'{mode} generation session made no progress')
            session += 1

    def execute(self):
        self.preparation()
        self.training()
        self.generate('b1')
        rescore = self.submit('compare', 'casmi.denovo.evaluate', ['rescore', '--inverse', self.checkpoint,
                              '--bench', self.bench, '--baseline', self.bench / 'baseline_products.parquet',
                              '--products', self.evaluation / 'b1_products.parquet',
                              '--out', self.evaluation / 'inverse'], limit='8h')
        self.wait('compare', rescore)
        self.generate('b2')
        self.generate('clean_b1')
        self.generate('clean_b2')
        gate = json.loads((self.evaluation / 'inverse/gate.json').read_text())
        self.state['gate'] = gate
        self.state['status'] = ('proposal_passed_integration_required' if gate['ready_for_integration']
                                else 'proposal_recipe_not_adopted')
        self.save()
        print(json.dumps({'status': self.state['status'], 'gate': gate}), flush=True)
        self.notify(f'{self.state["status"]}. Read journal and results, update ABLATIONS, and continue '
                    'through full-chain integration if the measured proposal gate passed. This is '
                    'an experiment handoff, not new authorization or a quality claim.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--prepare-only', action='store_true')
    ap.add_argument('--notify-session', help='existing supervising cagents session for result/failure handoff')
    args = ap.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        coordinator = Coordinator(args.out, args.notify_session)
        # Tests need the same explicit opt-in in their worker environment.
        coordinator.env.append('CASMI_QUEUED_GPU_TESTS=1')
        try:
            if args.prepare_only:
                coordinator.preparation()
            else:
                coordinator.execute()
        except Exception as error:
            coordinator.state['status'] = 'stopped_error'
            coordinator.state['error'] = str(error)
            coordinator.save()
            coordinator.notify(f'Stopped with {error}. Inspect retained evidence, fix the concrete failure '
                               'and resume the authorized v13 work.')
            raise


if __name__ == '__main__':
    main()
