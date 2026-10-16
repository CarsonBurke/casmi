import copy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('ranker_tradeoff',
    Path(__file__).parents[1] / 'scripts/experiments/analyze_ranker_tradeoff.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def report():
    return {'status': 'complete_exploratory_increment', 'primary': 'held', 'primary_queries': 10,
            'protocol': {'limitations': 'Inspected upstream models.'}, 'metrics': {'held': {
                'np': {'queries': 2, 'rr25': {'baseline': .4, 'control_added': .5}},
                'pub': {'queries': 8, 'rr25': {'baseline': .6, 'control_added': .55}},
                'all': {'queries': 10, 'rr25': {'baseline': .55, 'control_added': .5375}}}}}


def test_weighted_mixture_is_not_query_count_mix():
    result = audit.analyze(report())
    assert result['inferred_primary_np_weight'] == pytest.approx(.25)
    assert result['np_weight_at_zero_delta'] == pytest.approx(1 / 3)
    assert sum(result['headline_contributions'].values()) == pytest.approx(-.0125)
    assert result['mixture_scenarios'][0]['rr25_delta'] == pytest.approx(-.05)


@pytest.mark.parametrize('mutation', ['denominator', 'mixture', 'unidentified', 'nonfinite'])
def test_inconsistent_aggregates_are_rejected(mutation):
    data = copy.deepcopy(report())
    cells = data['metrics']['held']
    if mutation == 'denominator':
        cells['all']['queries'] = 11
    elif mutation == 'mixture':
        cells['all']['rr25']['control_added'] = .7
    elif mutation == 'unidentified':
        cells['np']['rr25']['baseline'] = .6
    else:
        cells['np']['rr25']['control_added'] = float('nan')
    with pytest.raises(ValueError):
        audit.analyze(data)


def test_uniform_gain_has_no_unique_breakpoint():
    data = report()
    cells = data['metrics']['held']
    for cell in cells.values():
        cell['rr25']['control_added'] = cell['rr25']['baseline'] + .125
    assert audit.analyze(data)['np_weight_at_zero_delta'] is None


def test_publication_preserves_existing_artifact(tmp_path):
    import json
    source, out = tmp_path / 'source.json', tmp_path / 'audit.json'
    source.write_text(json.dumps(report()))
    audit.run(source, out)
    first = out.read_bytes()
    with pytest.raises(FileExistsError):
        audit.run(source, out)
    assert out.read_bytes() == first
