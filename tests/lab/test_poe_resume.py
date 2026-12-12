"""Completed PoE fits resume exactly; stale or interrupted work cannot be mistaken for a fit."""

import json

import numpy as np
import polars as pl
import pytest

from casmi.studies.poe import Combiner, Design, Lists, checkpoint_fit, resume_digest


class Fits:
    n_coef = 3

    def __init__(self):
        self.starts = []

    def fit(self, lists, weights, u0):
        self.starts.append(None if u0 is None else u0.copy())
        u = np.array([np.pi, 1e-200, -2.5]) if u0 is None else u0 * 0.5
        return u, {"loss": 0.4, "iters": 7, "converged": True, "message": "finished", "grad_max": 1e-8}


def test_resume_keeps_exact_coordinates_and_next_penalty_warmstart(tmp_path):
    path = tmp_path / "fold.json"
    fit = Fits()
    expected, info, reused = checkpoint_fit(fit, None, None, None, path, "binding", 0, 0.3)
    assert not reused
    restored, restored_info, reused = checkpoint_fit(fit, None, None, np.ones(3), path, "binding", 0, 0.3)
    assert reused and len(fit.starts) == 1
    np.testing.assert_array_equal(restored, expected)
    assert restored_info == info
    checkpoint_fit(fit, None, None, restored, tmp_path / "next.json", "binding", 0, 0.03)
    np.testing.assert_array_equal(fit.starts[1], expected)


def test_input_and_recipe_changes_invalidate_finished_fit(tmp_path):
    source = tmp_path / "input"
    source.write_text("fixed")
    digest = resume_digest([source], {"smooth": [0.3, 0.03], "drop": []})
    path = tmp_path / "fit.json"
    checkpoint_fit(Fits(), None, None, None, path, digest, 2, 0.03)
    source.write_text("changed")
    changed = resume_digest([source], {"smooth": [0.3, 0.03], "drop": []})
    assert changed != digest
    assert resume_digest([source], {"smooth": [0.3], "drop": []}) != changed
    for binding, fold, smooth in [(changed, 2, .03), (digest, 1, .03), (digest, 2, .3)]:
        with pytest.raises(ValueError, match="cannot resume"):
            checkpoint_fit(Fits(), None, None, None, path, binding, fold, smooth)


@pytest.mark.parametrize("coordinates", [[1.0], [float("nan"), 1.0, 2.0], ["1", "2", "3"], [True, 2, 3]])
def test_malformed_coordinates_are_rejected(tmp_path, coordinates):
    path = tmp_path / "fit.json"
    checkpoint_fit(Fits(), None, None, None, path, "binding", 0, .03)
    data = json.loads(path.read_text())
    data["u"] = coordinates
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="cannot resume"):
        checkpoint_fit(Fits(), None, None, None, path, "binding", 0, .03)


def test_partial_temporary_file_is_not_a_finished_fit(tmp_path):
    path = tmp_path / "fit.json"
    path.with_suffix(".json.tmp").write_text('{"binding":')
    fit = Fits()
    _, _, reused = checkpoint_fit(fit, None, None, None, path, "binding", 0, .03)
    assert not reused and len(fit.starts) == 1
    assert not path.with_suffix(".json.tmp").exists()


def test_repeated_penalties_keep_their_own_warmstarted_fit(tmp_path):
    fit = Fits()
    first, _, _ = checkpoint_fit(fit, None, None, None, tmp_path / "p0.json", "binding", 0, .03, 0)
    second, _, _ = checkpoint_fit(fit, None, None, first, tmp_path / "p1.json", "binding", 0, .03, 1)
    np.testing.assert_array_equal(second, first * .5)
    restored, _, reused = checkpoint_fit(fit, None, None, first, tmp_path / "p1.json", "binding", 0, .03, 1)
    assert reused and len(fit.starts) == 2
    np.testing.assert_array_equal(restored, second)
    with pytest.raises(ValueError, match="cannot resume"):
        checkpoint_fit(fit, None, None, first, tmp_path / "p1.json", "binding", 0, .03, 0)


def test_reloaded_coordinates_produce_identical_heldout_ranks(tmp_path):
    frame = pl.DataFrame({"qid": [0, 0, 1, 1], "is_true": [True, False, True, False],
                          "x": [1., -1., .4, .4], "flag": [False] * 4})
    design = Design(frame, ["x"], ["flag"], {"x": (0., 1.)})
    comb = Combiner(design, design, .03, 1e-5, 1)
    lists = Lists(frame["qid"].to_numpy(), frame["is_true"].to_numpy(), np.array([0, 1]))
    coordinates = np.zeros(comb.n_coef)
    coordinates[0] = np.pi
    fit = Fits()
    fit.n_coef = comb.n_coef
    fit.fit = lambda lists, weights, u0: (coordinates.copy(), Fits().fit(None, None, None)[1])
    path = tmp_path / "fit.json"
    original, _, _ = checkpoint_fit(fit, None, None, None, path, "binding", 0, .03)
    restored, _, _ = checkpoint_fit(fit, None, None, None, path, "binding", 0, .03)
    np.testing.assert_array_equal(comb.theta(original), comb.theta(restored))
    np.testing.assert_array_equal(comb.rr(original, lists), comb.rr(restored, lists))
    np.testing.assert_allclose(comb.rr(restored, lists), [1., .75])
