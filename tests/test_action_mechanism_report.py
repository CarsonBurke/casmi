import importlib.util
import json
from pathlib import Path

import polars as pl
import pytest

spec = importlib.util.spec_from_file_location('action_mechanism_report', Path(__file__).parents[1]
    / 'scripts/experiments/report_action_mechanism.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path):
    packet = tmp_path / 'packet'
    packet.mkdir()
    q = [{'query_id': f'eval:{i}', 'split': 'evaluation', 'cell': f'cell{i % 8}',
          'truth_key': f'T{i}', 'evaluation_role': 'dev' if i < 64 else 'test'} for i in range(128)]
    queries = pl.DataFrame(q)
    queries.write_parquet(packet / 'queries.parquet')
    candidates = [{'query_id': r['query_id'], 'metric_key': r['truth_key'], 'smiles': f's{i}'}
                  for i, r in enumerate(q) if i != 127]  # one absent truth/query is retained
    pl.DataFrame(candidates).write_parquet(packet / 'candidates.parquet')
    manifest = {'outputs': {n: module.sha256(packet / n) for n in ('queries.parquet', 'candidates.parquet')}}
    (packet / 'manifest.json').write_text(json.dumps(manifest))
    for folder in ('frozen', 'observations'):
        (packet / folder).mkdir()
        (packet / folder / 'manifest.json').write_text('{}')
    code = tmp_path / 'source.py'
    code.write_text('# boundsource')
    runs = {}
    for arm in module.ARMS:
        fit, score = tmp_path / (arm + '-fit'), tmp_path / (arm + '-score')
        fit.mkdir()
        score.mkdir()
        (fit / 'final.pt').write_bytes(arm.encode())
        epochs = [{'epoch': e, 'loss': 1 / e, 'query_windows': 1024, 'optimizer_steps': 256,
                   'cumulative_optimizer_steps': 256 * e, 'epoch_compute_seconds': 1.} for e in range(1, 9)]
        receipt = {'recipe': {'epochs': 8}, 'variant': arm, 'selection': 'fixed-exposure-final',
            'population_sha256': module.sha256(packet / 'manifest.json'),
            'frozen_sha256': module.sha256(packet / 'frozen/manifest.json'),
            'observations_sha256': module.sha256(packet / 'observations/manifest.json'),
            'frozen_encoder_checkpoint_sha256': 'encoder', 'training_metric_identities': 1024,
            'episodes_per_epoch': 1024, 'skipped_training': [], 'weighting': 'identity',
            'code': {str(code): module.sha256(code),
                     str(Path(module.ranking_metrics.__code__.co_filename).resolve()): module.sha256(
                         Path(module.ranking_metrics.__code__.co_filename))}, 'config_sha256': 'config',
            'epochs': epochs, 'model': {'relations': arm != 'no-pairwise-bias', 'hidden': 128}}
        (fit / 'receipt.json').write_text(json.dumps(receipt))
        (fit / 'plan.json').write_text(json.dumps({k: v for k, v in receipt.items() if k != 'epochs'}))
        (fit / 'checkpoint.json').write_text(json.dumps({'receipt_sha256': module.sha256(fit / 'receipt.json'),
            'checkpoint_sha256': module.sha256(fit / 'final.pt')}))
        rows = [{**r, 'action_score': 1., 'supported': True, 'eligible_acquisitions': 1}
                for r in candidates]
        pl.DataFrame(rows).write_parquet(score / 'scores.parquet')
        pl.DataFrame(module.ranking_metrics(q, rows)).write_parquet(score / 'per_query.parquet')
        (score / 'receipt.json').write_text(json.dumps({'checkpoint_sha256': module.sha256(fit / 'final.pt'),
            'packet_sha256': module.sha256(packet / 'manifest.json'),
            'scores_sha256': module.sha256(score / 'scores.parquet')}))
        runs[arm] = fit, score
    return packet, runs, tmp_path / 'report.json'


def test_full_role_denominator_and_learning_cost_are_preserved(tmp_path):
    packet, runs, out = fixture(tmp_path)
    result = module.report(packet, runs, out)
    test = result['roles']['test']
    assert test['arms']['relational']['queries'] == 64
    assert test['arms']['relational']['mrr25'] == 63 / 64
    assert result['roles']['dev']['arms']['relational']['mrr25'] == 1
    assert test['relational_minus_control']['no-pairwise-bias']['mrr25_delta'] == 0
    assert result['training_compute_seconds']['relational'] == 8
    assert json.loads(out.read_text()) == result
    with pytest.raises(ValueError, match='new report'):
        module.report(packet, runs, out)


def test_unbound_per_query_tampering_rejected(tmp_path):
    packet, runs, out = fixture(tmp_path)
    path = runs['relational'][1] / 'per_query.parquet'
    pl.read_parquet(path).with_columns(pl.lit(0.).alias('rr25')).write_parquet(path)
    with pytest.raises(ValueError, match='per-query metrics'):
        module.report(packet, runs, out)
    assert not out.exists()


def test_consistently_wrong_candidate_spelling_rejected_across_all_arms(tmp_path):
    packet, runs, out = fixture(tmp_path)
    for _, score in runs.values():
        path = score / 'scores.parquet'
        pl.read_parquet(path).with_columns(pl.lit('wrong molecule').alias('smiles')).write_parquet(path)
        receipt = json.loads((score / 'receipt.json').read_text())
        receipt['scores_sha256'] = module.sha256(path)
        (score / 'receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='candidate pools'):
        module.report(packet, runs, out)
    assert not out.exists()


def test_complete_epoch_exposure_required_even_if_receipt_rebound(tmp_path):
    packet, runs, out = fixture(tmp_path)
    fit = runs['relational'][0]
    path = fit / 'receipt.json'
    receipt = json.loads(path.read_text())
    receipt['epochs'].pop()
    path.write_text(json.dumps(receipt))
    completion = json.loads((fit / 'checkpoint.json').read_text())
    completion['receipt_sha256'] = module.sha256(path)
    (fit / 'checkpoint.json').write_text(json.dumps(completion))
    with pytest.raises(ValueError, match='eight epochs'):
        module.report(packet, runs, out)
    assert not out.exists()


def test_paired_rescues_and_losses_use_exact_query_correspondence():
    a = [{'query_id': 'a', 'cell': 'np', 'rr25': 1., 'top1': True},
         {'query_id': 'b', 'cell': 'pub', 'rr25': 0., 'top1': False}]
    b = {'b': {'rr25': 1., 'top1': True}, 'a': {'rr25': .5, 'top1': False}}
    result = module.paired(a, b)
    assert result['rr25_improved_queries'] == result['top1_rescues'] == ['a']
    assert result['rr25_worsened_queries'] == result['top1_losses'] == ['b']
    assert result['entered_top25'] == []
    assert result['exited_top25'] == ['b']
    assert result['mrr25_delta'] == -.25


def test_concurrent_publication_refuses_to_replace_winner(tmp_path, monkeypatch):
    packet, runs, out = fixture(tmp_path)
    original = module.write_json

    def publish_with_racer(path, result):
        original(path, result)
        out.write_text('concurrent winner')

    monkeypatch.setattr(module, 'write_json', publish_with_racer)
    with pytest.raises(FileExistsError):
        module.report(packet, runs, out)
    assert out.read_text() == 'concurrent winner'
    assert not list(out.parent.glob('*.pending'))


def test_unbound_executing_metric_helper_is_rejected(tmp_path, monkeypatch):
    packet, runs, out = fixture(tmp_path)
    original = module.ranking_metrics

    def unbound_helper(*args):
        return original(*args)

    monkeypatch.setattr(module, 'ranking_metrics', unbound_helper)
    with pytest.raises(ValueError, match='executing metric runtime'):
        module.report(packet, runs, out)
    assert not out.exists()
