"""Fixed-input density summaries, full-row provenance and matched feature controls."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location('intensity_views', ROOT / 'scripts/experiments/intensity_views.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_uniform_and_sqrt_intensity_are_arithmetic_density_means():
    density = np.log([[1., 9.]])
    intensity = [1., 9.]
    assert module.logmean_density(density, intensity, 0.)[0] == pytest.approx(np.log(5))
    assert module.logmean_density(density, intensity, .5)[0] == pytest.approx(np.log(7))


def test_zero_density_acquisition_contributes_zero_without_dropping_or_collapse():
    values, valid, diagnostics = module.summarize_acquisitions(np.array([[np.log(2), -np.inf]]), [1., 1.], [1, 1])
    np.testing.assert_allclose(values, [[0., 0.]], atol=1e-14)
    assert valid.all()
    np.testing.assert_allclose(diagnostics['zero_acquisition_fraction'], [[.5, .5]])


def test_equal_acquisition_mass_not_equal_peak_mass():
    values, valid, _ = module.summarize_acquisitions(np.log([[2., 4., 8.]]), [1., 1., 1.], [1, 2])
    np.testing.assert_allclose(values, [[np.log(4), np.log(4)]])
    assert valid.all()


def test_repeating_identical_acquisition_leaves_summary_unchanged():
    density = np.log([[1., 9.], [4., 2.]])
    first, _, _ = module.summarize_acquisitions(density, [1., 9.], [2])
    repeated, _, _ = module.summarize_acquisitions(np.tile(density, (1, 2)), [1., 9., 1., 9.], [2, 2])
    np.testing.assert_allclose(first, repeated, rtol=1e-14)


def test_all_zero_density_is_explicitly_missing_not_floored():
    values, valid, diagnostics = module.summarize_acquisitions(np.full((2, 2), -np.inf), [1., 2.], [1, 1])
    assert np.isneginf(values).all()
    assert not valid.any()
    np.testing.assert_array_equal(diagnostics['zero_acquisition_fraction'], np.ones((2, 2)))


def test_zero_intensity_physical_peak_counts_in_uniform_view():
    density = np.log([[1., 9.]])
    assert module.logmean_density(density, [1., 0.], .5)[0] == pytest.approx(0.)
    assert module.logmean_density(density, [1., 0.], 0.)[0] == pytest.approx(np.log(5))
    with pytest.raises(ValueError, match='positive peak intensity'):
        module.logmean_density(density, [0., 0.], .5)


def test_logmean_density_is_stable_without_clamping():
    actual = module.logmean_density(np.array([[1000., 999.]]), [1., 1.], 0.)
    assert actual[0] == pytest.approx(1000 + np.log((1 + np.exp(-1)) / 2))


@pytest.mark.parametrize('density,intensity,power', [([[np.nan]], [1.], 0.), ([[np.inf]], [1.], 0.),
                                                    ([[1.]], [-1.], 0.), ([[1.]], [1.], .65)])
def test_invalid_inputs_do_not_get_silent_fallback(density, intensity, power):
    with pytest.raises(ValueError):
        module.logmean_density(density, intensity, power)


def layout_fixture():
    shortlist = pl.DataFrame({'qid': [0, 0, 1], 'ik14': ['a', 'b', 'c'], 'smiles': ['C', 'O', 'N']})
    candidates = pl.DataFrame({'qid': [0, 0, 1], 'ik14': ['a', 'b', 'c'], 'peak_off': [0, None, 2], 'n_peaks': [2, None, 2]})
    q = pl.DataFrame({'qid': [0, 1, 2], 'spectra': [[0, 1], [2], [3]]})
    qp = pl.DataFrame({'qid': [0, 1], 'peak_off': [0, 2], 'n_peaks': [2, 2]})
    offsets = np.array([0, 1, 2, 4, 5])
    return shortlist, candidates, q, qp, np.zeros((4, 4)), 4, offsets, 128


def test_full_layout_keeps_unsupported_rows_and_no_shortlist_query():
    args = layout_fixture()
    layout, counts = module.validate_layout(*args)
    assert len(layout) == 3
    assert layout['peak_off'].null_count() == 1
    np.testing.assert_array_equal(counts[0], [1, 1])
    assert 2 not in counts  #remains in the full evaluation query table


def test_partial_candidate_universe_and_bad_acquisition_segmentation_rejected():
    args = list(layout_fixture())
    args[1] = args[1].head(2)
    with pytest.raises(ValueError, match='complete shortlist'):
        module.validate_layout(*args)
    args = list(layout_fixture())
    args[3] = args[3].with_columns(pl.lit(3).alias('n_peaks'))
    with pytest.raises(ValueError, match='segmentation'):
        module.validate_layout(*args)


def test_overlapping_candidate_spans_rejected_even_if_individually_in_bounds():
    args = list(layout_fixture())
    args[1] = args[1].with_columns(pl.Series('peak_off', [0, None, 1]))
    with pytest.raises(ValueError, match='overlap'):
        module.validate_layout(*args)


def test_feature_join_is_matched_preserves_nulls_and_excludes_diagnostics():
    candidates = pl.DataFrame({'qid': [0, 0], 'ik14': ['b', 'a'], 'formula': ['O', 'C']})
    features = pl.DataFrame({'qid': [0, 0], 'ik14': ['a', 'b'], module.FEATURES[0]: [1., None],
                             module.FEATURES[1]: [2., None], 'diagnostic_only': [9., 9.]})
    control = module.feature_join(candidates, features, 'intensity_control')
    arm = module.feature_join(candidates, features, 'uniform_add')
    assert control['ik14'].to_list() == ['b', 'a']
    assert module.FEATURES[0] in control.columns and module.FEATURES[1] not in control.columns
    assert module.FEATURES[1] in arm.columns
    assert 'diagnostic_only' not in arm.columns
    assert arm[module.FEATURES[0]].null_count() == 1
    with pytest.raises(ValueError, match='complete matched'):
        module.feature_join(candidates, features.head(1), 'uniform_add')


def cached_packet_fixture(tmp_path):
    root = tmp_path
    directory = root / 'cached'
    directory.mkdir()
    shortlist, candidates, q, qp, _, _, offsets, _ = layout_fixture()
    shortlist.write_parquet(root / 'shortlist.parquet')
    q.write_parquet(root / 'queries.parquet')
    candidates.write_parquet(directory / 'cands.parquet')
    qp.write_parquet(directory / 'queries.parquet')
    np.save(directory / 'dens.npy', np.log([2., 4., 1., 9.]).astype(np.float16))
    desc = np.zeros((4, 4), np.float32)
    desc[:, 2] = [1., 1., 1., 9.]
    np.save(directory / 'desc.npy', desc)
    np.save(directory / 'w.npy', [.5, .5, .25, .75])
    (directory / 'max_peaks.txt').write_text('128')
    fcp_source = root / 'source'
    spectrum_dir = fcp_source / 'data/corpus/spectra_store'
    spectrum_dir.mkdir(parents=True)
    np.save(spectrum_dir / 'peak_off.npy', offsets)
    manifest = {'fcp_source': str(fcp_source), 'inputs': {
        'shortlist': {'path': str(root / 'shortlist.parquet'), 'sha256': module.digest(root / 'shortlist.parquet')},
        'queries': {'path': str(root / 'queries.parquet'), 'sha256': module.digest(root / 'queries.parquet')}}}
    for name in module.PUBLIC:
        manifest['inputs']['v2_peak_' + name] = {'path': str(directory / name), 'sha256': module.digest(directory / name)}
    (root / 'manifest.json').write_text(json.dumps(manifest))
    recipe = json.loads((ROOT / 'configs/experiments/intensity_views.json').read_text())
    recipe.update(shortlist='shortlist.parquet', queries='queries.parquet',
                  spectrum_offsets=str(spectrum_dir / 'peak_off.npy'), expected_candidate_rows=3, expected_queries=3)
    recipe['input_modes']['cached_conditional'] = {'directory': 'cached', 'manifest': 'manifest.json'}
    (root / 'recipe.json').write_text(json.dumps(recipe))
    return root, directory


def test_cached_build_preserves_denominator_publishes_atomically_and_reuses_only_verified_result(tmp_path):
    root, directory = cached_packet_fixture(tmp_path)
    packet = root / 'experiment'
    protocol = module.freeze(root / 'recipe.json', root, 'cached_conditional', packet)
    assert not protocol['lineage']['decisive_source_binding']
    coverage = module.build(packet / 'protocol.json')
    assert coverage['candidate_rows'] == coverage['evaluation_queries'] == 3
    assert coverage['query_ids_without_shortlist'] == [2]
    features = pl.read_parquet(packet / 'features/features.parquet')
    assert len(features) == 3 and features[module.FEATURES[0]].null_count() == 1
    assert module.build(packet / 'protocol.json') == coverage
    with pytest.raises(ValueError, match='cannot authorize decisive'):
        module.prepare_fits(packet / 'protocol.json')
    (packet / 'features/features.parquet').write_bytes(b'changed result')
    with pytest.raises(ValueError, match='payload changed'):
        module.build(packet / 'protocol.json')


def test_frozen_source_input_cannot_change_even_when_features_already_complete(tmp_path):
    root, directory = cached_packet_fixture(tmp_path)
    packet = root / 'experiment'
    module.freeze(root / 'recipe.json', root, 'cached_conditional', packet)
    module.build(packet / 'protocol.json')
    (directory / 'w.npy').write_bytes(b'changed input')
    with pytest.raises(ValueError, match='frozen experiment source/input'):
        module.build(packet / 'protocol.json')


def test_prospective_recipe_rejects_sweep_or_changed_ranker():
    recipe = json.loads((ROOT / 'configs/experiments/intensity_views.json').read_text())
    module.validate_recipe(recipe)
    recipe['powers'] = [.5, .65]
    with pytest.raises(ValueError, match='single prospectively'):
        module.validate_recipe(recipe)
    recipe['powers'] = [.5, 0.]
    recipe['ranker']['rounds'] = 60
    with pytest.raises(ValueError, match='single prospectively'):
        module.validate_recipe(recipe)


def test_exclusive_publication_preserves_existing_result(tmp_path):
    path = tmp_path / 'protocol.json'
    module.write_new(path, {'original': True})
    with pytest.raises(FileExistsError):
        module.write_new(path, {'different': True})
    assert module.read(path) == {'original': True}
