"""Autonomous queued v13 full-budget, full-stack baseline. Never executes models locally.

Workers use separately frozen generator and historical W1 sources. The checkpoint
and a successful inference-correctness certificate must be supplied explicitly.
The independent proposal gate is recorded; authorized full-stack arms run regardless
of its sign. An explicit operational boundary can hold further scheduling without
changing the frozen numerical recipe. Every quality readout goes to TensorBoard.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from run import Coordinator, queue_environment

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'data/organization/v13-20261011/omni/source'
ADAPTER = Path(__file__).with_name('baseline_adapter.py')
PHASES = ('proposal-gate', 'diagnostic', 'deployment')


def require_active(out):
    marker = out / 'stop_requested.json'
    if marker.exists():
        raise RuntimeError(f'baseline explicitly stopped; retained artifacts are read-only: {marker}')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, state):
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(state, indent=2) + '\n')
    temporary.replace(path)


def freeze(args):
    require_active(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    marker = args.out / 'bindings.json'
    bound_paths = [args.bench / 'manifest.json', args.arrays / 'manifest.json', args.conditions / 'manifest.json',
        args.corpus / 'manifest.json', ROOT / 'data/splits/queries.parquet', ROOT / 'data/eval_v2g/pool.parquet',
        ROOT / 'data/eval_v2g/ranked_v3_frag_s2_readout_bag8.parquet', ROOT / 'data/eval_v2g/scores/inv_v3_frag.parquet',
        ROOT / 'data/eval_v2/scores/library_k.parquet', ROOT / 'data/eval_v2/analogs_k.parquet',
        ROOT / 'data/db/structures.parquet', ROOT / 'data/corpus/structures.parquet',
        ROOT / 'runs/inverse/v3_frag/best.pt', ROOT / 'runs/forward/v2/best.pt',
        ROOT / 'data/eval_v2/scores/fwd_v2.parquet', ROOT / 'data/eval_v2/scores/fwd_v2_pk.parquet',
        ROOT / 'data/eval_v2/studies/query_rr.parquet', ROOT / 'data/eval_v2/studies/e7_clr.parquet',
        ROOT / 'data/eval_v2/studies/v2base_clr.parquet', ROOT / 'data/tmp/v10_eval/query_rr_npv.parquet',
        ROOT / 'data/tmp/v10_redteam/probe_rr.parquet']
    bound_paths += [ROOT / 'data/corpus/spectra_store' / name
                    for name in ('mz.npy', 'intensity.npy', 'peak_off.npy', 'ce.npy', 'meta.parquet', 'adducts.txt')]
    requested = {'data': {str(p.resolve()): digest(p) for p in bound_paths},'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': digest(args.checkpoint),
                 'certificate': str(args.certificate.resolve()), 'certificate_sha256': digest(args.certificate),
                 'generator_source': str(args.generator_source.resolve()), 'w1_source': str(ARCHIVE),
                 'adapter_sha256': digest(ADAPTER), 'sample_batch': args.sample_batch, 'cache_directory': str(args.cache_dir.resolve())}
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous['requested'] != requested:
            raise ValueError('baseline source/checkpoint changed; choose a new baseline output')
        for path, checksum in previous['hashes'].items():
            if digest(path) != checksum:
                raise ValueError(f'frozen baseline dependency changed: {path}')
        return
    from baseline_adapter import verify_certificate
    certificate = verify_certificate(args.certificate, args.checkpoint, args.generator_source)
    hashes = {}
    for name, source in [('w1', ARCHIVE), ('generator', args.generator_source)]:
        target = args.out / 'workers' / name
        target.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source / 'src', target / 'src', dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for folder in ('data', 'runs', '.venv'):
            link = target / folder
            expected = (ROOT / folder).resolve()
            if link.is_symlink():
                if link.resolve() != expected:
                    raise ValueError(f'partial snapshot has another data target: {link}')
            elif link.exists():
                raise ValueError(f'partial snapshot data link is not a symlink: {link}')
            else:
                link.symlink_to(expected, target_is_directory=True)
        for path in sorted((target / 'src').rglob('*.py')):
            hashes[str(path)] = digest(path)
    shutil.copy2(ADAPTER, args.out / 'adapter.py')
    shutil.copy2(args.checkpoint, args.out / 'checkpoint.pt')
    hashes[str(args.out / 'adapter.py')] = digest(args.out / 'adapter.py')
    hashes[str(args.out / 'checkpoint.pt')] = digest(args.out / 'checkpoint.pt')
    save(marker, {'requested': requested, 'hashes': hashes, 'certificate': certificate,
                  'scope': 'hard-C3 shifted full-stack paired OOF; B1 truth-formula diagnostic and all-query predicted-formula treatment'})


class Baseline:
    def __init__(self, args):
        self.a = args
        self.out = args.out
        self.path = self.out / 'journal.json'
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {'jobs': {}, 'status': 'created'}
        self.py = str(ROOT / '.venv/bin/python')
        self.queries = ROOT / 'data/splits/queries.parquet'
        self.w1_pool = ROOT / 'data/eval_v2g/pool.parquet'
        self.checkpoint = self.out / 'checkpoint.pt'
        self.adapter = self.out / 'adapter.py'
        self.state['control_sha256'] = digest(Path(__file__))
        self.state['queue_control_sha256'] = digest(Path(__file__).with_name('run.py'))
        self.persist()
        self.uid = hashlib.sha256(str(self.out).encode()).hexdigest()[:16]

    def persist(self):
        save(self.path, self.state)

    def submit(self, name, arguments, source='w1', limit='8h', raw=False):
        require_active(self.out)
        if name in self.state['jobs']:
            saved = self.state['jobs'][name]
            if saved['arguments'] != list(map(str, arguments)) or saved['source'] != source:
                raise ValueError(f'recovered stage {name} belongs to a different command/source')
            return saved['id']
        source_path = self.out / 'workers' / source / 'src'
        worker = arguments if raw else [self.py, str(self.adapter), *arguments]
        response = Coordinator.queue_json(['mlq', 'submit', '--json', '--name', f'v13-baseline-{name}',
            '--idempotency-key', f'casmi-v13-baseline-{self.uid}-{name}-attempt{self.state.get("attempts", {}).get(name, 0)}', '--cwd', str(ROOT), '--max-parallel-runs', '1',
            '--time-limit', limit, *queue_environment(), '--', 'env', f'PYTHONPATH={source_path}', 'POLARS_MAX_THREADS=8',
            'TORCHINDUCTOR_COMPILE_THREADS=2',
            f'TORCHINDUCTOR_CACHE_DIR={self.a.cache_dir / "inductor" if source == "generator" else self.out / "cache_w1/inductor"}',
            f'TRITON_CACHE_DIR={self.a.cache_dir / "triton" if source == "generator" else self.out / "cache_w1/triton"}',
            *map(str, worker)])
        job = response['id']
        self.state['jobs'][name] = {'id': job, 'arguments': list(map(str, arguments)), 'source': source}
        self.persist()
        return job

    queue_json = staticmethod(Coordinator.queue_json)

    def save(self):
        self.persist()

    def wait(self, name, job):
        Coordinator.wait(self, name, job)

    def stage(self, name, arguments, **kwargs):
        self.wait(name, self.submit(name, arguments, **kwargs))

    def module(self, name, module, arguments, source='w1', limit='8h'):
        self.stage(name, ['module', '--root', ROOT, '--module', module, '--', *arguments], source=source, limit=limit)

    def scores(self, arm, folder):
        new = folder / 'new_rows.parquet'
        inverse_new = folder / 'inverse_new.parquet'
        self.stage(f'{arm}-inverse', ['inverse-new', '--root', ROOT,
                    '--checkpoint', ROOT / 'runs/inverse/v3_frag/best.pt', '--pool', new,
                    '--old', ROOT / 'data/eval_v2g/scores/inv_v3_frag.parquet',
                    '--queries', self.queries, '--out', inverse_new])
        inverse = folder / 'inverse.parquet'
        self.stage(f'{arm}-inverse-merge', ['extend', '--root', ROOT, '--old', ROOT / 'data/eval_v2g/scores/inv_v3_frag.parquet',
                    '--new', inverse_new, '--out', inverse])
        analog = folder / 'analogs.parquet'
        self.module(f'{arm}-analogs', 'casmi.analogs', ['--pool', folder / 'treatment_pool.parquet' if not arm.startswith('control') else folder / 'control_pool.parquet',
                    '--queries', self.queries, '--analogs', self.out / 'analogs_pruned.parquet', '--reuse-analogs', '--out', analog])
        return [inverse, ROOT / 'data/eval_v2/scores/library_k.parquet', analog]

    def rank(self, name, pool, scores, out):
        self.stage(name, ['rank', '--root', ROOT, '--', '--pool', pool, '--scores', *scores,
                    '--queries', self.queries, '--out', out, '--hard-neg', '500', '--hard-by', 'joint_mean', '--drop', 'log_pc_sids'])

    def full_stack(self, arm, folder, stage1, scores):
        pool = folder / ('control_pool.parquet' if arm == 'control' else 'treatment_pool.parquet')
        shortlist = folder / 'shortlist.parquet'
        self.module(f'{arm}-shortlist', 'casmi.eval.shortlist', ['--pool', pool, '--ranked', stage1, '--top', '500', '--out', shortlist])
        forward, peaks = folder / 'forward.parquet', folder / 'peaks'
        self.module(f'{arm}-forward', 'casmi.forward.score', ['--ckpt', ROOT / 'runs/forward/v2/best.pt',
                    '--candidates', shortlist, '--queries', self.queries, '--out', forward, '--peaks', peaks])
        readout = folder / 'readout.parquet'
        self.module(f'{arm}-readout', 'casmi.forward.readout', ['--pool', pool, '--rerank', stage1, '--peaks', peaks,
                    '--scores', forward, '--queries', self.queries, '--out', readout])
        ranked = folder / 'ranked_s2.parquet'
        self.stage(f'{arm}-stage2', ['s2', '--root', ROOT, '--', '--pool', pool, '--rerank', stage1,
                    '--scores', *scores, forward, readout, '--queries', self.queries,
                    '--jitter-from', ROOT / 'data/eval_v2/scores/fwd_v2.parquet', ROOT / 'data/eval_v2/scores/fwd_v2_pk.parquet',
                    '--fits', '8', '--fits-dir', folder / 'fits', '--out', ranked])
        return ranked

    def generation(self, full=False, formulas=None):
        folder = self.out / ('all_queries' if full else 'b1_generation')
        completion = folder / ('complete.json' if full else 'b1.json')
        session = 0
        while self.state['jobs'].get(f'{"all" if full else "b1"}-{session:04d}', {}).get('outcome', {}).get('state') == 'succeeded':
            session += 1
        while not completion.exists():
            name = f'{"all" if full else "b1"}-{session:04d}'
            recovered = name in self.state['jobs']
            before = set(folder.rglob('*.json')) if folder.exists() else set()
            common = ['--checkpoint', self.checkpoint, '--corpus', self.a.corpus, '--arrays', self.a.arrays,
                      '--conditions', self.a.conditions, '--bench', self.a.bench, '--out', folder]
            if full:
                arguments = ['generate-all', '--root', ROOT, '--queries', self.queries, '--certificate', self.a.certificate,
                             '--formulas', formulas, '--sample-batch', str(self.a.sample_batch), *common]
                self.stage(name, arguments, source='generator', limit='29m')
            else:
                self.module(name, 'casmi.denovo.evaluate', ['generate', *common, '--modes', 'b1', '--draws', '4096',
                            '--beam', '512', '--sample-batch', str(self.a.sample_batch), '--embeddings', self.a.corpus / 'embed/emb.f16.npy', '--session-minutes', '25'],
                            source='generator', limit='29m')
            if not recovered and before == set(folder.rglob('*.json')) and not completion.exists():
                raise RuntimeError(f'{name} made no generation progress')
            session += 1
        products = folder / ('products.parquet' if full else 'b1_products.parquet')
        metadata = json.loads(completion.read_text())
        if metadata['recipe_sha256'] != digest(folder / 'recipe.json') or metadata['products_sha256'] != digest(products):
            raise ValueError('completed generation artifacts changed')
        return products

    def execute(self):
        require_active(self.out)
        self.state['stop_after'] = self.a.stop_after
        self.state['status'] = 'running_baseline'
        self.state.pop('error', None)
        self.persist()
        # Freezing multi-GB weights/source is itself a queued preprocessing stage.
        frozen = [self.py, str(Path(__file__)), '--freeze-only', '--out', self.out, '--checkpoint', self.a.checkpoint,
                  '--generator-source', self.a.generator_source, '--certificate', self.a.certificate,
                  '--bench', self.a.bench, '--arrays', self.a.arrays, '--conditions', self.a.conditions,
                  '--corpus', self.a.corpus, '--sample-batch', str(self.a.sample_batch), '--cache-dir', self.a.cache_dir]
        invocation = self.state.get('binding_verifications', 0)
        self.state['binding_verifications'] = invocation + 1
        self.persist()
        self.stage(f'bindings-{invocation:04d}', frozen, source='generator', raw=True, limit='30m')
        for folder in ('control_pre', 'control', 'diagnostic', 'deployment', 'results'):
            (self.out / folder).mkdir(exist_ok=True)
        b1_products = self.generation()
        self.module('proposal-gate', 'casmi.denovo.evaluate', ['rescore', '--bench', self.a.bench,
                    '--products', b1_products, '--baseline', self.a.bench / 'baseline_products.parquet',
                    '--inverse', ROOT / 'runs/inverse/v3_frag/best.pt', '--out', self.out / 'proposal_inverse'], source='generator')
        if self.phase_complete('proposal-gate'):
            return
        self.stage('analog-pruning', ['prune-analogs', '--root', ROOT, '--bench', self.a.bench,
                    '--old', ROOT / 'data/eval_v2/analogs_k.parquet', '--out', self.out / 'analogs_pruned.parquet'])
        self.stage('measured-edits', ['measured-edits', '--root', ROOT, '--bench', self.a.bench,
                    '--w1-pool', self.w1_pool, '--out', self.out / 'measured_edits.parquet'])
        self.stage('control-pool', ['pools', '--root', ROOT, '--bench', self.a.bench, '--w1-pool', self.w1_pool,
                    '--edits', self.out / 'measured_edits.parquet', '--out', self.out / 'control_pre'])
        pre_scores = self.scores('control-pre', self.out / 'control_pre')
        pre_s1 = self.out / 'control_pre/ranked_s1.parquet'
        self.rank('control-pre-stage1', self.out / 'control_pre/control_pool.parquet', pre_scores, pre_s1)
        self.stage('reguided', ['reguided', '--root', ROOT, '--bench', self.a.bench,
                    '--pool', self.out / 'control_pre/control_pool.parquet', '--ranked', pre_s1,
                    '--out', self.out / 'guided_pruned.parquet'])
        self.stage('control-guided-pool', ['pools', '--root', ROOT, '--bench', self.a.bench, '--w1-pool', self.w1_pool,
                    '--edits', self.out / 'measured_edits.parquet', '--guided', self.out / 'guided_pruned.parquet',
                    '--out', self.out / 'control'])
        control_scores = self.scores('control', self.out / 'control')
        control_s1 = self.out / 'control/ranked_s1.parquet'
        self.rank('control-stage1', self.out / 'control/control_pool.parquet', control_scores, control_s1)
        control = self.full_stack('control', self.out / 'control', control_s1, control_scores)
        formula_path = self.out / 'predicted_formulas.parquet'
        self.stage('formulas', ['formulas', '--root', ROOT, '--ranked', control_s1,
                    '--pool', self.out / 'control/control_pool.parquet', '--out', formula_path])
        ranked = {'control': control}
        for arm, products in [('diagnostic', b1_products), ('deployment', None)]:
            if products is None:
                products = self.generation(full=True, formulas=formula_path)
            folder = self.out / arm
            self.stage(f'{arm}-pool', ['pools', '--root', ROOT, '--bench', self.a.bench, '--w1-pool', self.w1_pool,
                        '--products', products, '--edits', self.out / 'measured_edits.parquet',
                        '--guided', self.out / 'guided_pruned.parquet', '--out', folder])
            scores = self.scores(arm, folder)
            stage1 = folder / 'ranked_s1.parquet'
            self.rank(f'{arm}-stage1', folder / 'treatment_pool.parquet', scores, stage1)
            ranked[arm] = self.full_stack(arm, folder, stage1, scores)
            names = ['control=' + str(control), arm + '=' + str(ranked[arm]),
                     'W1=' + str(ROOT / 'data/eval_v2g/ranked_v3_frag_s2_readout_bag8.parquet')]
            results = self.out / 'results' / arm
            results.mkdir(exist_ok=True)
            self.stage(f'{arm}-report', ['report', '--root', ROOT, '--queries', self.queries,
                        '--out', results, '--scope', arm, '--arms', *names])
            self.stage(f'{arm}-posterior', ['judge', '--root', ROOT, '--queries', self.queries,
                        '--out', results, '--arms', *names])
            self.state['ranked'] = {name: str(path) for name, path in ranked.items()}
            if self.phase_complete(arm):
                return
        self.state['status'] = 'full_stack_baseline_complete'
        self.state['ranked'] = {name: str(path) for name, path in ranked.items()}
        self.persist()
        self.notify('Full-stack baseline complete. Read TensorBoard and raw pairedRR artifacts; update ABLATIONS. Posterior remains unrecalibrated for hardC3.')

    def phase_complete(self, phase):
        """Record a successful boundary; a hold is neither failure nor full completion."""
        self.state['completed_phase'] = phase
        held = self.a.stop_after == phase and phase != 'deployment'
        if held:
            self.state['status'] = 'held_after_' + phase.replace('-', '_')
        self.persist()
        if held:
            self.notify(f'Held after {phase}; retained evidence is complete for this phase. '
                        'Resume with a broader --stop-after boundary to continue the same frozen baseline.')
        return held

    def retry_stage(self, name):
        require_active(self.out)
        if name not in self.state['jobs']:
            raise ValueError(f'no stage to retry: {name}')
        previous = self.state['jobs'][name]
        outcome = Coordinator.queue_json(['mlq', 'show', str(previous['id']), '--json'])
        if outcome['state'] not in ('failed', 'cancelled', 'skipped'):
            raise ValueError('explicit retries require a terminal unsuccessful job')
        self.state.setdefault('retired_jobs', {}).setdefault(name, []).append({**previous, 'outcome': outcome})
        del self.state['jobs'][name]
        attempts = self.state.setdefault('attempts', {})
        attempts[name] = attempts.get(name, 0) + 1
        self.persist()

    def notify(self, message):
        if self.a.notify_session:
            subprocess.run(['cagents', 'send', self.a.notify_session, f'V13 baseline {self.out}: {message}'], check=False)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--generator-source', type=Path, required=True)
    p.add_argument('--certificate', type=Path, required=True)
    p.add_argument('--bench', type=Path, required=True)
    p.add_argument('--arrays', type=Path, required=True)
    p.add_argument('--conditions', type=Path, required=True)
    p.add_argument('--corpus', type=Path, default=ROOT / 'data/denovo/corpus')
    p.add_argument('--sample-batch', type=int, default=256)
    p.add_argument('--cache-dir', type=Path, default=ROOT / 'data/tmp/v13/generation_cache_fast_v3')
    p.add_argument('--notify-session')
    p.add_argument('--stop-after', choices=PHASES, default='deployment',
                   help='hold scheduling after this successful phase; deployment runs the full frozen baseline')
    p.add_argument('--freeze-only', action='store_true')
    p.add_argument('--retry-stage', action='append', default=[], help='explicitly retry a terminal unsuccessful stage; evidence retained')
    args = p.parse_args()
    for name in ('out', 'checkpoint', 'generator_source', 'certificate', 'bench', 'arrays', 'conditions', 'corpus', 'cache_dir'):
        setattr(args, name, getattr(args, name).resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    require_active(args.out)
    if args.freeze_only:
        freeze(args)
        return
    with (args.out / 'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner = Baseline(args)
        for stage in args.retry_stage:
            runner.retry_stage(stage)
        try:
            runner.execute()
        except Exception as error:
            runner.state['status'] = 'stopped_error'
            runner.state['error'] = str(error)
            runner.persist()
            runner.notify(f'Stopped: {error}. Inspect retained queue evidence and resume authorized baseline.')
            raise


if __name__ == '__main__':
    main()
