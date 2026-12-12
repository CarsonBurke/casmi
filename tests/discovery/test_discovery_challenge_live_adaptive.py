import numpy as np
import pytest
import torch
from torch.nn import functional as F

from casmi.inverse import refit, tower
from scripts.discovery import (
    challenge_live_adaptive as adaptive,
)
from scripts.discovery import (
    challenge_live_measure as measure,
)
from scripts.discovery import (
    inverse_live,
    recurrence_spectra,
    refit_spectra,
)


def fixture():
    rng = np.random.default_rng(20261211)
    p = inverse_live.Projection(
        np.array([0, 1, 2]),
        np.array([8, 4], np.int32),
        np.ones(2, np.float32),
        rng.integers(0, 256, (3, 1152), np.uint8),
        np.array([0, 2, 1, 1, 2]),
        np.array([0, 0, 1, 1, 1]),
    )
    old = measure.spectral(refit_spectra.Spectra, np.array([0, 1, 3]), (p.indptr, p.indices, p.values), "a")
    extra = measure.spectral(
        recurrence_spectra.Spectra,
        old.owner_offsets,
        ([0, 2, 4], [2, 8, 4, refit.WIDTH + 1], [0.3, 1, 1, -0.2]),
        "b",
    )
    return p, old, extra


def test_overlay_interleaves_signed_measurements_without_moving_a_coordinate():
    p, old, extra = fixture()
    delta = measure.supplemental(old, extra)
    out = measure.recover(p, delta, "ok")
    for key in refit_spectra.TYPES:
        np.testing.assert_array_equal(getattr(out, key), getattr(extra, key))
    with pytest.raises(ValueError, match="moved"):
        measure.recover(p, dict(delta, positions=np.array([0, 1], np.int32)), "bad")
    with pytest.raises(ValueError, match="different physical"):
        measure.supplemental(out, old)


def test_independent_unequal_candidate_and_input_widths_recover_native_and_full_bernoulli_scores():
    p, old, extra = fixture()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261211)
        models = {
            "plain": tower.Tower(width=old.width, spectral=12, hidden=8).eval(),
            "large": tower.Tower(width=extra.width, spectral=16, hidden=16).eval(),
        }
        for model in models.values():
            model.prior.copy_(torch.linspace(-12, 11, refit.BITS))
    restore = np.array([2, 0, 4, 1, 3])
    modes = {"plain": "original", "large": "recurrence"}
    got, stats = adaptive.scores(models, p, extra, restore, modes=modes, chunk=2)
    bits = torch.from_numpy(np.unpackbits(p.bits, axis=1)).float()
    for j, (net, source) in enumerate(zip(models.values(), [old, extra], strict=True)):
        indices = torch.tensor(source.indices.reshape(2, -1), dtype=torch.int64)
        val = torch.tensor(source.values.reshape(2, -1))
        with torch.inference_mode():
            q, pred = net.spectrum(indices, val)
            ref = (q[p.owner] * torch.cat([net.candidate(b) for b in bits.split(2)])[p.drawing]).sum(1)
            np.testing.assert_array_equal(got[j, 0], ref[restore].numpy())
            owner = p.owner[restore]
            for k, width in enumerate((refit.BITS, 2048)):
                logits = pred[owner, :width].clamp(-9.21, 9.21)
                x = bits[p.drawing[restore], :width]
                bce = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(1)
                np.testing.assert_allclose(stats[j, owner, k] - got[j, 5 + k], bce.numpy(), rtol=1e-6)
                active = ((pred[owner, :width] - net.prior[:width]) * x).sum(1)
                np.testing.assert_array_equal(got[j, 3 + k], active.numpy())
    with pytest.raises(ValueError, match="incompatible"):
        adaptive.scores(models, p, extra, restore, modes=dict(modes, large="original"))


def test_equal_count_orders_and_missing_owners_are_independent_of_other_queries():
    from scripts.discovery import challenge_live_adaptive_grade as grade

    owner = np.array([0, 0, 0, 1, 1, 2, 2])
    generated = np.array([0, 0, 1, 0, 1, 1, 0], bool)
    count = np.array([3, 3, 4, 3, 3, 4, 4])
    keys = np.array(["a", "b", "c", "x", "y", "q", "r"])
    truth = np.array(["a", "z", "q"])
    scores = {"tp/posterior_m2": np.array([-5.0, -6.0, -12.0, 1.0, 2.0, 1.0, 1.0])}
    grade.additions(scores, {"tp": np.array([[1.0, -4.0], [0.0, -1.0], [2.0, -2.0]])}, owner, count)
    out = grade.compare_by_density(owner, keys, truth, count, scores, generated)
    assert out["all/all"]["pairs"] == 3
    assert out["equal/all"]["pairs"] == out["equal/all"]["n"] == 2
    assert out["equal/all"]["rate"] == {
        "tp/posterior_m2": 0.75,
        "tp/centered_m2": 0.75,
        "tp/normalized_m2": 0.75,
        "negative_count": 0.5,
    }
    assert out["more/generated"]["pairs"] == 1
    with pytest.raises(ValueError, match="repeated answer"):
        grade.compare_by_density(
            owner, np.array(["a", "a", "c", "x", "y", "q", "r"]), truth, count, scores, generated
        )


def test_mean_logit_and_dispersion_decomposition_matches_bernoulli_loss_and_count_pair_scope():
    from scripts.discovery import challenge_live_partition as part

    logits = np.array([[-0.1, -0.2, 0.1, 0.2], [1.0, 1.0, 1.0, 1.0]])
    labels = np.array([[1, 1, 0, 0], [1, 1, 1, 0]])
    stat = np.column_stack((np.logaddexp(0, logits).sum(1), logits.mean(1)))
    values = part.decomposition((logits * labels).sum(1), stat, labels.sum(1), 4)
    np.testing.assert_allclose(values["loss"], (np.logaddexp(0, logits) - logits * labels).mean(1))
    assert values["alignment"][0] < 0 and values["dispersion"][1] == 0
    out = part.matched(
        np.array([0, 0, 0, 0, 1, 1]),
        np.array(list("abcdef")),
        np.array(["a", "x"]),
        np.array([1, 1, 1, 2, 2, 1]),
        np.array(["A", "A", "B", "", "A", "A"]),
        {"q": np.array([2, 1, 3, 4, 1, 3])},
    )
    assert out["same_both"] == dict(n=1, pairs=1, rates={"q": 1.0})
    assert out["all"]["pairs"] == 3
    assert out["same_count"]["rates"]["q"] == 0.5
