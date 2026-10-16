import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROOT = Path(__file__).parents[1]
module = load('action_residual_report', ROOT / 'scripts/experiments/report_action_residual.py')
old_tests = load('mechanism_report_fixture', ROOT / 'tests/test_action_mechanism_report.py')


def fixture(tmp_path, monkeypatch):
    packet, original_runs, out = old_tests.fixture(tmp_path)
    queries = pl.read_parquet(packet / 'queries.parquet').with_columns(
        pl.lit([0], dtype=pl.List(pl.Int64)).alias('spectra'))
    queries.write_parquet(packet / 'queries.parquet')
    manifest = json.loads((packet / 'manifest.json').read_text())
    manifest['outputs']['queries.parquet'] = module.sha256(packet / 'queries.parquet')
    (packet / 'manifest.json').write_text(json.dumps(manifest))
    cache = tmp_path / 'baseline-cache'
    cache.mkdir()
    complete = cache / 'complete.json'
    complete.write_text(json.dumps({'bindings': {}, 'outputs': {}}))
    binding = {'path': str(cache), 'complete_sha256': module.sha256(complete)}
    runs = {}
    for old, arm in zip(old_tests.module.ARMS, module.ARMS, strict=True):
        fit, score = original_runs[old]
        scored = json.loads((score / 'receipt.json').read_text())
        scored.update(variant=arm, baseline=binding, packet_sha256=module.sha256(packet / 'manifest.json'))
        if arm == 'baseline':
            scored['checkpoint_sha256'] = None
            baseline_score = score
        else:
            receipt = json.loads((fit / 'receipt.json').read_text())
            receipt.update(variant=arm, population_sha256=scored['packet_sha256'],
                           baseline={**binding, 'coefficient': 1.})
            receipt['model'] = {'relations': True, 'structure_only': False, 'residual': True,
                               'peak_messages': arm == 'residual-full'}
            receipt['code'] = {p: h for p, h in receipt['code'].items() if Path(p).parent.name == 'action_evidence'}
            (fit / 'receipt.json').write_text(json.dumps(receipt))
            (fit / 'plan.json').write_text(json.dumps({k: v for k, v in receipt.items() if k != 'epochs'}))
            completion = json.loads((fit / 'checkpoint.json').read_text())
            completion['receipt_sha256'] = module.sha256(fit / 'receipt.json')
            (fit / 'checkpoint.json').write_text(json.dumps(completion))
            runs[arm] = fit, score
        (score / 'receipt.json').write_text(json.dumps(scored))

    class FakeCache:
        def __init__(self, *_):
            self.manifest_path, self.manifest_sha256 = complete, module.sha256(complete)

        def lookup(self, query_id, rows, specs, acquisition_start):
            return np.ones((len(rows), len(specs)), np.float32), np.ones((len(rows), len(specs)), bool)

    monkeypatch.setattr(module, 'BaselineScores', FakeCache)
    source_manifest = tmp_path / 'sources.json'
    source_manifest.write_text(json.dumps({'src/casmi/action_evidence/' + Path(p).name: h
        for p, h in receipt['code'].items()}))
    return packet, baseline_score, runs, out, source_manifest


def test_exploratory_baseline_and_residual_denominators_and_cost(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch)
    result = module.report(*args)
    assert result['baseline_trained'] is False
    assert 'exploratory' in result['scope'] and 'not fresh confirmation' in result['scope']
    assert result['roles']['test']['arms']['baseline']['queries'] == 64
    assert result['roles']['test']['arms']['baseline']['mrr25'] == 63 / 64
    assert result['roles']['dev']['arms']['residual-full']['mrr25'] == 1
    assert len(result['roles']['test']['contrasts']) == 3
    assert result['baseline_numeric_validation']['maximum_absolute_difference'] == 0
    assert result['training_compute_seconds']['residual-full'] == 8
    assert json.loads(args[3].read_text()) == result


def test_baseline_numeric_error_bound_rejects_wrong_score():
    query = [{'query_id': 'q', 'spectra': list(range(6))}]
    cache = SimpleNamespace(lookup=lambda *_: (np.array([[-1., -2., -3., -4., -5., -6.]], np.float32),
                                               np.ones((1, 6), bool)))
    row = {'query_id': 'q', 'supported': True, 'eligible_acquisitions': 6, 'action_score': -3.5}
    assert module.validate_baseline(cache, query, pl.DataFrame([row]))['maximum_absolute_difference'] == 0
    row['action_score'] = -3.4
    with pytest.raises(ValueError, match='operation error bound'):
        module.validate_baseline(cache, query, pl.DataFrame([row]))
    row.update(action_score=-3.5, eligible_acquisitions=5)
    with pytest.raises(ValueError, match='occurrence support'):
        module.validate_baseline(cache, query, pl.DataFrame([row]))


def test_candidate_spelling_or_fit_exposure_cannot_silently_change(tmp_path, monkeypatch):
    packet, baseline, runs, out, source = fixture(tmp_path, monkeypatch)
    score = runs['residual-full'][1]
    path = score / 'scores.parquet'
    pl.read_parquet(path).with_columns(pl.lit('wrong').alias('smiles')).write_parquet(path)
    receipt = json.loads((score / 'receipt.json').read_text())
    receipt['scores_sha256'] = module.sha256(path)
    (score / 'receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='candidate payload'):
        module.report(packet, baseline, runs, out, source)
    assert not out.exists()


def test_atomic_exclusive_publication_preserves_concurrent_winner(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch)
    original = module.write_json

    def race(path, value):
        original(path, value)
        args[3].write_text('winner')

    monkeypatch.setattr(module, 'write_json', race)
    with pytest.raises(FileExistsError):
        module.report(*args)
    assert args[3].read_text() == 'winner'
