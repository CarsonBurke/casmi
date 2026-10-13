"""Legacy-export regression: delayed discovery must retain historical curve points."""
import json
import os
import subprocess
import sys
from pathlib import Path


def test_legacy_export_accepts_late_older_steps(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    script = Path(__file__).resolve().parents[1] / 'scripts/v13/export_metrics.py'
    (tmp_path / 'training').mkdir()
    (tmp_path / 'journal.json').write_text(json.dumps({'jobs': {}}))
    metrics = tmp_path / 'training/metrics.jsonl'
    metrics.write_text(json.dumps({'step': 100, 'development_teacher_loss': .6}) + '\n')
    command = [sys.executable, str(script), '--execution', str(tmp_path), '--once']
    subprocess.run(command, check=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}, timeout=30)
    with metrics.open('a') as handle:
        handle.write(json.dumps({'step': 50, 'development_teacher_loss': .7}) + '\n')
    subprocess.run(command, check=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}, timeout=30)
    values = EventAccumulator(str(tmp_path / 'training/tb')).Reload().Scalars('val/development_teacher_loss')
    assert sorted(event.step for event in values) == [50, 100]
