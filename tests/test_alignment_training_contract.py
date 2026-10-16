"""Synthetic numerical and source-structure checks; no model execution."""
import ast
from pathlib import Path

import numpy as np
import pytest

from casmi.denovo.alignment_sampling import IdentitySampler
from casmi.denovo.alignment_selection import SelectionContract
from casmi.denovo.train_alignment import CalibrationSelection, Recipe, validate_embeddings


def sampler():
    # a has two exact structures and becomes e180 by its second acquisition.
    return IdentitySampler(np.array([0, 1, 1, 2, 3, 4]),
                           np.array(['a', 'a', 'b', 'c', 'dev']),
                           np.array([False, False, False, False, True]),
                           np.array(['pub', 'enveda-180', 'pub', 'pub', 'pub', 'enveda-180']))


def test_identity_and_acquisition_law_and_repeat_accounting():
    s = sampler()
    assert s.e180.tolist() == [True, False, False]
    draws = s.sample(20000)
    assert 5 not in draws  # held out identity
    # Fixed synthetic RNG sample: equal strata, uniform identities within other,
    # and uniform acquisitions within a (despite unequal structures/acquisitions).
    frequencies = np.bincount(draws, minlength=6) / len(draws)
    assert np.allclose(frequencies[:5], [1 / 6] * 3 + [1 / 4] * 2, atol=.012)
    assert s.identity_exposures.sum() == s.acquisition_exposures.sum() == s.draws == 20000
    assert s.budget(2) == {'epochs': 12, 'steps_per_epoch': 2, 'total_steps': 24,
                           'draws_per_epoch': 4, 'total_draws': 48, 'retained_training_identities': 3,
                           'stratum_identity_counts': {'other': 2, 'e180-containing': 1}}


def test_replay_reproduces_acquisitions_and_exposures_exactly():
    s = sampler()
    assert sampler().sample(12).tolist() == [0, 1, 0, 4, 4, 3, 4, 3, 4, 2, 2, 1]
    s.sample(7)
    state = s.state_dict()
    expected = s.sample(13)
    replay = sampler()
    replay.load_state_dict(state)
    assert np.array_equal(replay.sample(13), expected)
    assert np.array_equal(replay.identity_exposures, s.identity_exposures)
    assert np.array_equal(replay.acquisition_exposures, s.acquisition_exposures)
    state['draws'] += 1
    with pytest.raises(ValueError, match='replay'):
        replay.load_state_dict(state)


def test_sampler_rejects_split_crossing_and_empty_stratum():
    with pytest.raises(ValueError, match='crosses'):
        IdentitySampler(np.array([0, 1]), np.array(['a', 'a']), np.array([False, True]), np.array(['pub', 'enveda-180']))
    with pytest.raises(ValueError, match='both'):
        IdentitySampler(np.array([0]), np.array(['a']), np.array([False]), np.array(['pub']))


def synthetic_contract():
    return SelectionContract({'gate': [{'validation_row': 0, 'eligible_acquisition_count': 1,
                                        'first3_calibration_npz_rows': [0]}],
                              'calibration_selection': [
                                  {'validation_row': 1, 'eligible_acquisition_count': 2,
                                   'eligible_calibration_npz_rows': [1, 2]},
                                  {'validation_row': 2, 'eligible_acquisition_count': 1,
                                   'eligible_calibration_npz_rows': [3]},
                                  {'validation_row': 3, 'eligible_acquisition_count': 0,
                                   'eligible_calibration_npz_rows': []}]}, 'synthetic')


def test_selection_is_all_acquisition_then_equal_identity_and_gate_blind():
    contract = synthetic_contract()
    targets = np.tile([1., 0.], (4, 1))
    predictions = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    selector = CalibrationSelection(contract)
    score, improved = selector.observe(1, predictions, targets, is_ema=True)
    assert improved and score == .75  # (.5 + 1) / 2, not 2/3 or angular(mean)
    predictions[0] *= -1  # gate changes cannot affect checkpoint choice
    assert selector.observe(2, predictions, targets, is_ema=True) == (.75, False)
    assert selector.best == (1, .75)
    assert CalibrationSelection(contract, selector.history).best == selector.best
    with pytest.raises(ValueError, match='EMA'):
        selector.observe(3, predictions, targets, is_ema=False)
    with pytest.raises(ValueError, match='ordered'):
        selector.observe(4, predictions, targets, is_ema=True)


def test_embedding_order_cannot_silently_remap_original_targets():
    payload = {'molecule': np.eye(2, dtype=np.float32), 'spectrum': np.eye(2, dtype=np.float32),
               'formula': np.zeros((2, 13), dtype=np.float32), 'owner': np.array([0, 1]), 'spectra': np.array([4, 9])}
    ownership = {'original_prepared_owner': np.array([0, 1]), 'store_spectrum_indices': np.array([4, 9])}
    validate_embeddings(payload, ['a', 'b'], ownership)
    payload['spectra'] = np.array([9, 4])
    with pytest.raises(ValueError, match='order'):
        validate_embeddings(payload, ['a', 'b'], ownership)


def test_recipe_rejects_altered_epoch_budget():
    assert Recipe(arm='F', justification='prospective contract').epochs == 12
    with pytest.raises(ValueError, match='12-epoch'):
        Recipe(arm='A', justification='test', epochs=1)


def test_model_structure_preserves_raw_base_for_both_arms_without_forward():
    source = Path(__file__).resolve().parents[1] / 'src/casmi/denovo/alignment.py'
    tree = ast.parse(source.read_text())
    forward = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    text = ast.unparse(forward)
    assert "if self.config.arm == 'A' else formula" in text
    assert 'measured.float() + offset.float()' in text
    assert "measured.device.type != 'cuda'" in text


def test_matched_pair_rejects_recipe_divergence():
    from dataclasses import asdict

    from casmi.denovo.train_alignment import paired_recipe
    pair = {arm: asdict(Recipe(arm=arm, justification='shared prospective recipe')) for arm in ('A', 'F')}
    assert paired_recipe(pair, 'F').arm == 'F'
    pair['F']['lr'] *= 2
    with pytest.raises(ValueError, match='match except arm'):
        paired_recipe(pair, 'A')


def test_export_import_is_model_free_and_output_binding_cannot_escape(tmp_path):
    import sys

    from casmi.denovo.alignment_export import output_binding
    path = tmp_path / 'new.npz'
    path.write_bytes(b'synthetic fixture')
    assert output_binding(path, tmp_path)['path'] == 'new.npz'
    with pytest.raises(ValueError, match='source root'):
        output_binding(path, tmp_path / 'other')
    # Isolate this assertion from unrelated pytest/plugin imports of torch.
    import subprocess
    subprocess.run([sys.executable, '-c',
        "import sys; import casmi.denovo.train_alignment; import casmi.denovo.alignment_export; assert 'torch' not in sys.modules"], check=True)
