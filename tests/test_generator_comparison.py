from dataclasses import replace

import polars as pl
import pytest

from casmi.chem import metric_key
from casmi.denovo.comparison import RunSpec, evaluate, import_samples, paired_interval, paired_metrics


def spec(**kwargs):
    return replace(RunSpec('diffms_clean', 'checkpoint', 'training', 'code', 'manifest',
                           'oracle', 'none', 4, 'frequency'), **kwargs)


def queries():
    return pl.DataFrame({'qid': ['a', 'b'], 'truth_key': [metric_key('CCO'), metric_key('CO')],
                         'formula': ['C2H6O', 'CH4O'], 'cell': ['np', 'pub'], 'split': ['dev', 'dev']})


def outcomes():
    return pl.DataFrame({'qid': ['a', 'b'], 'status': ['ok', 'unsupported'],
                         'attempted_samples': [4, 0], 'wall_seconds': [2.0, 0.0]})


def readout(run=None, draws=None):
    run = run or spec()
    samples = import_samples(draws or {'a': ['COC', 'CCO', 'OCC', 'bad']}, run)
    return evaluate(queries(), samples, outcomes(), run)


def test_frequency_merges_metric_equivalent_draws_and_keeps_failure_denominator():
    frame = readout()
    assert frame['top1'].to_list() == [1.0, 0.0]
    assert frame['valid_samples'].to_list() == [3, 0]
    assert frame['unique_candidates'].to_list() == [2, 0]
    assert frame['top1'].mean() == 0.5


def test_native_and_shared_formula_admission_are_separate():
    draws = {'a': ['CC=O', 'CC=O', 'CC=O', 'CCO']}
    assert readout(draws=draws)['truth_rank'][0] == 1
    native = readout(spec(formula_policy='none'), draws)
    assert native['truth_rank'][0] == 2
    assert native['formula_samples'][0] == 1


def test_ranking_changes_are_paired_but_context_mismatch_is_rejected():
    left = readout(spec(ranking='input_order'))
    right = readout()
    paired = paired_metrics(left, right)
    assert paired['rescue'].to_list() == [True, False]
    assert paired_interval(paired, 'top1_delta') == (0.5, 0.5, 0.5)
    with pytest.raises(ValueError, match='context_id'):
        paired_metrics(left, readout(spec(context_id='four_relatives')))


def test_missing_outcome_and_surviving_failed_samples_are_rejected():
    samples = import_samples({'a': ['CCO']}, spec())
    with pytest.raises(ValueError, match='cover exactly'):
        evaluate(queries(), samples, outcomes().head(1), spec())
    failed = outcomes().with_columns(pl.lit('failed').alias('status'))
    with pytest.raises(ValueError, match='must not supply'):
        evaluate(queries(), samples, failed, spec())


def test_partial_budget_and_extra_query_are_rejected():
    samples = import_samples({'a': ['CCO']}, spec())
    partial = outcomes().with_columns(pl.lit(1).alias('attempted_samples'))
    with pytest.raises(ValueError, match='frozen sample budget'):
        evaluate(queries(), samples, partial, spec())
    with pytest.raises(ValueError, match='absent'):
        evaluate(queries(), import_samples({'extra': ['CCO']}, spec()), outcomes(), spec())


def test_published_reference_cannot_become_uplift_claim():
    with pytest.raises(ValueError, match='published-reference'):
        paired_metrics(readout(), readout(spec(data_scope='published_reference')))


def test_raw_import_never_inserts_truth_or_drops_invalid_draws():
    raw = import_samples({'a': ['bad', '', 'C.C']}, spec())
    assert raw.height == 3
    assert raw['metric_key'].null_count() == 3
    assert not raw['valid_connected'].any()
    with pytest.raises(ValueError, match='exceed'):
        import_samples({'a': ['CCO'] * 5}, spec())


def test_frequency_requires_raw_multiplicity_and_manifest_labels_are_nonnull():
    with pytest.raises(ValueError, match='every raw sample'):
        readout(draws={'a': ['CCO']})
    with pytest.raises(ValueError, match='nonnull'):
        evaluate(queries().with_columns(pl.lit(None).alias('truth_key')),
                 import_samples({'a': ['CCO'] * 4}, spec()), outcomes(), spec())


def test_cli_writes_provenance_and_tensorboard_without_json_measurements(tmp_path):
    import json
    import subprocess
    import sys
    from dataclasses import asdict
    from pathlib import Path

    run = spec()
    (tmp_path / 'spec.json').write_text(json.dumps(asdict(run)))
    (tmp_path / 'samples.json').write_text(json.dumps({'a': ['COC', 'CCO', 'OCC', 'bad']}))
    queries().write_parquet(tmp_path / 'manifest.parquet')
    outcomes().write_parquet(tmp_path / 'outcomes.parquet')
    script = Path(__file__).resolve().parents[1] / 'scripts/v13/compare_generators.py'
    output = tmp_path / 'result'
    subprocess.run([sys.executable, str(script), 'import', '--spec', str(tmp_path / 'spec.json'),
                    '--queries', str(tmp_path / 'manifest.parquet'), '--outcomes',
                    str(tmp_path / 'outcomes.parquet'), '--samples', str(tmp_path / 'samples.json'),
                    '--output', str(output)], check=True)
    frame = pl.read_parquet(output / 'queries.parquet')
    assert frame['checkpoint_hash'].to_list() == ['checkpoint', 'checkpoint']
    assert pl.read_parquet(output / 'samples.parquet').height == 4
    assert list((output / 'tb').glob('events.out.tfevents.*'))
    assert not list(output.glob('*.json'))
    subprocess.run([sys.executable, str(script), 'compare', '--left', str(output / 'queries.parquet'),
                    '--right', str(output / 'queries.parquet'), '--output', str(tmp_path / 'paired')],
                   check=True)
    assert pl.read_parquet(tmp_path / 'paired/paired.parquet')['mrr_delta'].sum() == 0


def test_native_inchi_frequency_does_not_collapse_stereoisomers_before_ranking():
    manifest = pl.DataFrame({'qid': ['q'], 'truth_key': [metric_key('C[C@H](O)F')],
                             'formula': ['C2H5FO'], 'cell': ['pub'], 'split': ['dev']})
    execution = pl.DataFrame({'qid': ['q'], 'status': ['ok'], 'attempted_samples': [5],
                              'wall_seconds': [1.0]})
    raw_draws = {'q': ['OCCF', 'OCCF', 'C[C@H](O)F', 'C[C@@H](O)F', 'C[C@H](O)F']}
    native_spec = spec(ranking='native_inchi_frequency', sample_budget=5)
    raw = import_samples(raw_draws, native_spec)
    native = evaluate(manifest, raw, execution, native_spec)
    harmonized = evaluate(manifest, raw, execution, replace(native_spec, ranking='frequency'))
    assert native['truth_rank'][0] == 2  # two draws per distinct InChI; earliest rival wins
    assert harmonized['truth_rank'][0] == 1  # three stereo-equivalent draws merged
