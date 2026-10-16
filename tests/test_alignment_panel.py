"""Prospective panel selection, source-bound reuse and allocation; no neural runs."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/v13/run_alignment_panel.py'
CORE = SCRIPT.with_name('run_alignment_quality.py')
spec = importlib.util.spec_from_file_location('alignment_panel', SCRIPT)
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)


def population():
    return [{'qid': i, 'metric_key': f'identity{i}',
             'reporting_stratum': 'e180-containing' if i < 147 else 'other',
             'eligible_acquisition_count': int(i < 428)} for i in range(436)]


def test_panels_are_nested_stratified_and_do_not_filter_unsupported():
    rows = population()
    ordered = panel.ordered_population(rows)
    reversed_order = panel.ordered_population(list(reversed(rows)))
    assert ordered[:96] == reversed_order[:96]
    for n in (24, 48, 96):
        assert sum(r['reporting_stratum'] == 'e180-containing' for r in ordered[:n]) == n // 3
    assert len(ordered) == len({r['metric_key'] for r in ordered}) == 436
    # Changing support/outcomes cannot change which identities are selected.
    changed = [{**r, 'eligible_acquisition_count': 0} for r in rows]
    assert [r['qid'] for r in panel.ordered_population(changed)] == [r['qid'] for r in ordered]


def parent_fixture(tmp_path):
    root = tmp_path / 'parent'
    (root / 'source').mkdir(parents=True)
    (root / 'source/run_alignment_quality.py').write_bytes(CORE.read_bytes())
    core = panel.load_core(CORE, panel.digest(CORE))
    inputs = {}
    for name in ('packet', 'production_receipt', 'correctness'):
        path = tmp_path / (name + '.json')
        path.write_text('{}')
        inputs[name] = panel.bind(path, tmp_path)
    recipe = {'budget': core.BUDGET, 'population': population(), 'population_sha256': core.canonical(population()),
              'runner_sha256': panel.digest(CORE), 'inputs': inputs, 'runtime_sources': {}, 'production_inputs': {},
              'aggregation': 'same', 'checkpoint_selection': 'same',
              'statistics': {'report': ['all436 including unsupported misses'], 'np_pub_cells': 'unavailable'},
              'decision': 'complete all436'}
    core.atomic_json(root / 'protocol.json', recipe)
    selected = panel.ordered_population(recipe['population'])[0]
    folder = root / 'shards' / f"{selected['qid']:06d}" / 'A'
    core.publish_shard(folder, core.canonical(recipe),
        {'qid': selected['qid'], 'metric_key': selected['metric_key'], 'arm': 'A',
         'status': 'ok', 'truth_reach128': True, 'elapsed_seconds': 1.0})
    return root, recipe, selected, core


def test_prepare_freezes_before_interpreting_any_reused_truth(tmp_path, monkeypatch):
    root, parent, row, core = parent_fixture(tmp_path)
    original = panel.read

    def no_readout(path):
        if Path(path).name == 'readout.json':
            pytest.fail('outcome interpreted before protocol freeze')
        return original(path)

    monkeypatch.setattr(panel, 'read', no_readout)
    args = SimpleNamespace(core=CORE, parent_protocol=root / 'protocol.json',
                           source_root=tmp_path, out=tmp_path / 'panel', panel_size=48)
    receipt = panel.prepare(args)
    assert receipt['panel_size'] == 48
    assert receipt['reused_arm_shards'] == 1
    protocol = original(args.out / 'protocol.json')
    assert protocol['panel_design']['complete_task_denominator'] == 436
    assert protocol['panel_design']['observed_prior_prefix'] is True
    assert len(protocol['population']) == 48
    assert protocol['statistics']['report'][0] == 'all48 including unsupported misses'
    assert protocol['decision'].startswith('Complete fixed48;')
    # Once frozen, interpreting the hash-verified readout is allowed.
    monkeypatch.setattr(panel, 'read', original)
    reused = panel.verify_reuse(core, args, protocol)
    assert reused[row['qid'], 'A']['truth_reach128'] is True
    assert panel.digest(root / 'protocol.json') == protocol['inputs']['parent_protocol']['sha256']


def test_reused_raw_or_original_source_drift_is_rejected(tmp_path):
    root, parent, row, core = parent_fixture(tmp_path)
    args = SimpleNamespace(core=CORE, parent_protocol=root / 'protocol.json',
                           source_root=tmp_path, out=tmp_path / 'panel', panel_size=48)
    panel.prepare(args)
    recipe = panel.read(args.out / 'protocol.json')
    old = root / 'shards' / f"{row['qid']:06d}" / 'A/readout.json'
    old.write_text('{}')
    with pytest.raises(ValueError, match='changed frozen input'):
        panel.verify_reuse(core, args, recipe)


def summary(n, u_rescues, u_losses, f_rescues, f_losses):
    return {'denominator': n, 'contrasts': {
        'A-U': {'rescues': list(range(u_rescues)), 'losses': list(range(u_losses))},
        'A-F': {'rescues': list(range(f_rescues)), 'losses': list(range(f_losses))}}}


def test_allocation_never_uses_positive_confidence_interval_or_auto436():
    assert panel.screen_decision(summary(24, 0, 4, 0, 4))['action'] == 'complete_fixed48_before_scientific_allocation'
    assert panel.screen_decision(summary(24, 2, 0, 2, 0))['action'] == 'complete_fixed48_before_scientific_allocation'
    assert panel.screen_decision(summary(48, 4, 1, 3, 1))['action'].startswith('promising_advance')
    assert panel.screen_decision(summary(48, 2, 1, 2, 1))['action'].startswith('ambiguous_promising_optional_fixed96')
    assert panel.screen_decision(summary(48, 1, 4, 2, 1))['action'].startswith('stop_this_recipe')
    assert panel.screen_decision(summary(48, 2, 2, 2, 2))['action'] == 'stop_this_recipe_no_net_repair'
    assert 'optional_fixed96' not in panel.screen_decision(summary(96, 2, 1, 2, 1))['action']


def test_bound_core_source_must_match(tmp_path):
    copied = tmp_path / 'core.py'
    copied.write_text('raise RuntimeError("must not execute")')
    with pytest.raises(ValueError, match='core changed'):
        panel.load_core(copied, 'wrong')
