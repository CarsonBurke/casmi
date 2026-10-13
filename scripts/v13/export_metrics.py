"""Export historical frozen v13 JSON/stdout measurements into TensorBoard.

Only the current legacy run needs this adapter; new training writes events natively.
Global steps are preserved. Backfilled wall times are export times.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import subprocess
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


def scalars(row):
    for name in ('train_loss', 'no_relative_fraction'):
        if name in row:
            yield 'train/' + ('loss' if name == 'train_loss' else name), row[name]
    for name, value in row.items():
        if name.startswith(('development_', 'clean_greedy_')) or name in ('identities', 'supported', 'unsupported'):
            yield 'val/' + name, value
    for split in ('simulated',):
        values = row.get(f'{split}_cosine_q10_q50_q90')
        if values is not None:
            for quantile, value in zip((10, 50, 90), values, strict=True):
                yield f'condition/{split}_cosine_q{quantile}', value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execution', type=Path, required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    logdir = args.execution / 'training/tb'
    logdir.mkdir(parents=True, exist_ok=True)
    marker = logdir / 'legacy_export_state.json'
    state = json.loads(marker.read_text()) if marker.exists() else {'offsets': {}, 'points': {}}
    if 'points' not in state:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        events = EventAccumulator(str(logdir), size_guidance={'scalars': 0}).Reload()
        state['points'] = {tag: [e.step for e in events.Scalars(tag)] for tag in events.Tags()['scalars']}
        state.pop('steps', None)
    points = {tag: set(steps) for tag, steps in state['points'].items()}
    paths = {}
    with (logdir / 'legacy_export.lock').open('a') as lock, SummaryWriter(logdir, flush_secs=10) as writer:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            journal = json.loads((args.execution / 'journal.json').read_text())
            for name, job in journal['jobs'].items():
                if not name.startswith('train-') or job['id'] in paths:
                    continue
                try:
                    result = subprocess.run(['mlq', 'show', str(job['id']), '--json'],
                                            capture_output=True, text=True, timeout=5, check=True)
                    attempts = json.loads(result.stdout)['attempts']
                    if attempts:
                        paths[job['id']] = Path(attempts[-1]['logDir']) / 'stdout.log'
                except (subprocess.SubprocessError, json.JSONDecodeError):
                    continue
            rows = []
            for path in [*paths.values(), args.execution / 'training/metrics.jsonl']:
                if not path.exists():
                    continue
                key = str(path)
                with path.open() as handle:
                    handle.seek(state['offsets'].get(key, 0))
                    while True:
                        start = handle.tell()
                        line = handle.readline()
                        if not line or not line.endswith('\n'):
                            handle.seek(start)
                            break
                        try:
                            row = json.loads(line)
                            if isinstance(row, dict) and 'step' in row:
                                rows.append(row)
                        except json.JSONDecodeError:
                            pass
                    state['offsets'][key] = handle.tell()
            for row in sorted(rows, key=lambda row: row['step']):
                step = int(row['step'])
                for tag, value in scalars(row):
                    if (isinstance(value, (int, float)) and math.isfinite(value)
                            and step not in points.get(tag, set())):
                        writer.add_scalar(tag, value, step)
                        points.setdefault(tag, set()).add(step)
            writer.flush()
            state['points'] = {tag: sorted(steps) for tag, steps in points.items()}
            temporary = marker.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(state) + '\n')
            temporary.replace(marker)
            if args.once:
                return
            time.sleep(10)


if __name__ == '__main__':
    main()
