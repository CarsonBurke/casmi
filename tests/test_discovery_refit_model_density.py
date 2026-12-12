"""Count conditioning removes exactly the constant in each channel."""

import numpy as np
import pytest
import torch

from scripts.discovery import refit_model_density as density
from scripts.discovery import refit_model_density_grade as grade
from scripts.discovery import refit_model_density_terms as terms
from scripts.discovery import refit_model_history as history


def test_channel_centering_has_zero_mean_and_is_equivalent_to_explicit_scoring():
    widths = (8, 8, 16, 8)
    queries, models = {}, {}
    bits = torch.randint(0, 2, (13, sum(widths))).float()
    for name, n in (("v4_m2", 8), ("v4_wide", sum(widths))):
        models[name] = history.StageA(n, width=11, hidden=8, middle=8).eval()
        queries[name] = (23 * torch.randn(5, n), torch.randn(5, 8))
    q = density.split_queries(queries, widths)
    score = density.compare(models, q, slice(0, 5), bits, widths)
    for j, (name, model) in enumerate(models.items()):
        native, centered, cosine = score[:, 3 * j : 3 * j + 3].unbind(1)
        x = bits[:, : model.fp_bits].contiguous()
        logits, spec = queries[name]
        law = logits.clamp(-9.21, 9.21)
        torch.testing.assert_close(native, model.score(logits, spec, x), rtol=0, atol=0)
        torch.testing.assert_close(cosine, model.score(torch.zeros_like(law), spec, x))
        for channel in law.split(widths[:1] if j == 0 else widths, dim=1):
            channel.sub_(channel.mean(dim=1, keepdim=True))
        # Clamping a second time would change this decomposition.
        expected = cosine + model.alpha_nb() * model.nb_scale() * (law @ x.T)
        torch.testing.assert_close(centered, expected)


def test_equal_counts_preserve_logit_contrast_exactly():
    m = history.StageA(8, width=11, hidden=8, middle=8)
    x = torch.eye(8)
    logits = torch.tensor([[-8.0, -8, -7, -5, -5, -4, -7, -6]])
    z = torch.ones(1, 8)
    native, centered, _ = density.terms(m, logits, z, x, x.sum(1, keepdim=True), logits.mean(1, keepdim=True))
    torch.testing.assert_close(native - native[:, :1], centered - centered[:, :1])


def test_native_agreement_requires_every_score_bit():
    trial = np.arange(60, dtype="f4").reshape(6, 10)
    original = trial[[0, 2, 3]]
    assert set(grade.native_agreement(trial, original)) == {"v4_m2", "v4_wide"}
    original[2, 9] = np.nextafter(original[2, 9], np.float32(0))
    with pytest.raises(ValueError, match="different native"):
        grade.native_agreement(trial, original)


def test_equal_and_opposite_branches_cancel_with_no_role_weight():
    x = np.arange(-2, 3)
    y = terms.recover(np.array([0 * x, -2 * x, -x]))
    np.testing.assert_array_equal(y[3] + y[2], y[0])
    np.testing.assert_array_equal(y[4] + y[5], y[3])
    out = terms.geometry(np.array([y @ y.T, 0 * (y @ y.T)]))
    cell = out["nb_and_cos"]
    assert cell["owners"] == 1
    assert cell["correlation"] == [-1, -1, -1]
    assert cell["variance_ratio"] == [0, 0, 0]
