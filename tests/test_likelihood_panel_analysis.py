import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / 'scripts/v13/analyze_likelihood_panel.py'
spec = importlib.util.spec_from_file_location('panel_analysis', SCRIPT)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


@pytest.fixture
def prefix():
    # PAD/BOS/EOS/C/C2/punctuation; one heavy atom remains, so only C and
    # punctuation are allowed. This checks the actual heavy-budget/EOS law.
    vocab = {'pad': 0, 'bos': 1, 'eos': 2, 'atoms': [[0], [0], [0], [1], [2], [0]]}
    sequence = {'target_token_ids': [3], 'remaining_heavy_before_prediction': [[1]]}
    row = {'token_log_probabilities': [math.log(.4)], 'prefix_telemetry': [{
        'prefix_position': 1, 'selected_token_id': 3, 'rank_min': 2, 'rank_max': 2,
        'finite_allowed_vocab': 2, 'best_minus_selected_log_probability': math.log(.6 / .4)}]}
    return row, sequence, vocab


def test_formula_mask_rank_and_probability_consistency(prefix):
    analysis.validate_telemetry(*prefix)
    row, sequence, vocab = copy.deepcopy(prefix)
    row['token_log_probabilities'] = [math.log(.5)]
    row['prefix_telemetry'][0].update(rank_min=1, rank_max=2, best_minus_selected_log_probability=0.)
    analysis.validate_telemetry(row, sequence, vocab)  # Exact BF16 ties remain legal.


@pytest.mark.parametrize('field,value', [
    ('finite_allowed_vocab', 3), ('selected_token_id', 5), ('prefix_position', 2),
    ('rank_min', 1), ('rank_max', 1), ('best_minus_selected_log_probability', 1.),
    ('best_minus_selected_log_probability', float('nan'))])
def test_forged_telemetry_is_rejected_even_with_valid_likelihood(prefix, field, value):
    row, sequence, vocab = copy.deepcopy(prefix)
    row['prefix_telemetry'][0][field] = value
    with pytest.raises(ValueError, match='prefix'):
        analysis.validate_telemetry(row, sequence, vocab)


@pytest.mark.parametrize('telemetry', [None, [], [{}, {}]])
def test_missing_or_extra_prefixes_cannot_be_silently_ignored(prefix, telemetry):
    row, sequence, vocab = copy.deepcopy(prefix)
    row['prefix_telemetry'] = telemetry
    with pytest.raises(ValueError, match='exact active'):
        analysis.validate_telemetry(row, sequence, vocab)


def test_eos_requires_exhausted_heavy_budget(prefix):
    row, sequence, vocab = copy.deepcopy(prefix)
    sequence['target_token_ids'] = [2]
    row['prefix_telemetry'][0]['selected_token_id'] = 2
    with pytest.raises(ValueError, match='mask'):
        analysis.validate_telemetry(row, sequence, vocab)


def test_tied_rank_bounds_probability(prefix):
    row, sequence, vocab = copy.deepcopy(prefix)
    row['prefix_telemetry'][0].update(rank_min=1, best_minus_selected_log_probability=0.)
    row['token_log_probabilities'] = [-.1]  # Two tokens cannot each have exp(-.1) probability.
    with pytest.raises(ValueError, match='probability'):
        analysis.validate_telemetry(row, sequence, vocab)


def test_best_gap_and_selected_probability_must_jointly_normalize(prefix):
    row, sequence, vocab = copy.deepcopy(prefix)
    row['token_log_probabilities'] = [-.7]
    row['prefix_telemetry'][0]['best_minus_selected_log_probability'] = .1
    with pytest.raises(ValueError, match='total mass'):
        analysis.validate_telemetry(row, sequence, vocab)


def test_preregistration_mutation_is_not_reclassified_as_original_forecast(tmp_path):
    prereg = tmp_path / 'preregistration.json'
    prereg.write_text('{"prediction":"original"}')
    launch = tmp_path / 'launch-v3.json'
    launch.write_text(json.dumps({'preregistration_sha256': analysis.sha(prereg)}))
    (tmp_path / 'admission-seal.json').write_text(json.dumps({'bindings': {'launch-v3.json': analysis.sha(launch)}}))
    prereg.write_text('{"prediction":"changed after outcomes"}')
    with pytest.raises(ValueError, match='preregistration differs'):
        analysis.verify_preregistration(tmp_path, {}, {})
    launch.write_text('{}')
    with pytest.raises(ValueError, match='sealed launch'):
        analysis.verify_preregistration(tmp_path, {}, {})
