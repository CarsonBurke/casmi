from dataclasses import replace

import numpy as np
import pytest
import torch

from casmi.inverse import tower
from scripts.discovery import inverse_live, mass_live
from scripts.discovery import mass_live_grade as grade
from scripts.discovery import mass_live_inputs as inputs


def projections():
    rng = np.random.default_rng(20261212)
    old = inverse_live.Projection(
        np.array([0, 2, 5]),
        np.array([11, 45000, 12, 70, 37000], np.int32),
        np.array([0.6, 0.8, 0.36, 0.48, 0.8], np.float32),
        rng.integers(0, 256, (3, 1152), np.uint8),
        np.array([0, 2, 1, 1, 2]),
        np.array([0, 0, 1, 1, 1]),
    )
    new = replace(
        old,
        indptr=np.array([0, 3, 5]),
        indices=np.array([100, 200, 45000, 99, 37000], np.int32),
        values=np.array([0.48, 0.36, 0.8, 0.6, 0.8], np.float32),
    )
    return old, new


def test_overlay_replaces_only_mass_prefix_preserving_power_and_variable_suffix():
    old, new = projections()
    delta, gap = inputs.validate(old, new)
    assert gap < 1e-7
    out = inputs.recover(old, delta)
    for k in delta:
        np.testing.assert_array_equal(getattr(out, k), getattr(new, k))
    changed = new.indices.copy()
    changed[2] += 1
    with pytest.raises(ValueError, match="non-mass"):
        inputs.validate(old, replace(new, indices=changed))
    with pytest.raises(ValueError, match="power"):
        inputs.validate(old, replace(new, values=np.array([0.48, 0.36, 0.8, 0.600002, 0.8], np.float32)))
    with pytest.raises(ValueError, match="molecular"):
        inputs.validate(old, replace(new, drawing=new.drawing[::-1]))
    with pytest.raises(ValueError, match="malformed"):
        inputs.recover(old, dict(delta, indices=delta["indices"] + 32768))


def test_independent_registry_uses_only_mass_and_joint_for_the_second_grid():
    old, new = projections()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261212)
        models = {k: tower.Tower(width=old.width, spectral=12, hidden=8).eval() for k in mass_live.ARMS}
    restore = np.array([4, 1, 3, 0, 2])
    got, stats = mass_live.scores(models, old, new, restore, chunk=2)
    assert stats.shape == (3, 2, 3)
    for j, (name, source) in enumerate(zip(("mass", "anchor", "joint"), (new, old, new), strict=True)):
        expected = inverse_live.score(models[name], source, chunk=2)[restore]
        np.testing.assert_array_equal(got[j, 0], expected)
        other = old if source is new else new
        assert not np.array_equal(expected, inverse_live.score(models[name], other, chunk=2)[restore])
    with pytest.raises(ValueError, match="order"):
        mass_live.scores(dict(reversed(models.items())), old, new, restore)


def test_menu_order_matches_official_key_ties_after_arbitrary_permutation():
    rng = np.random.default_rng(20261212)
    owner = np.repeat(np.arange(2), (37, 13))
    keys = np.array([chr(65 + i // 26) + chr(65 + i % 26) * 13 for i in range(len(owner))])
    p = rng.permutation(len(owner))
    scores = {k: rng.integers(0, 3, len(owner)).astype(np.float32) for k in grade.NAMES}
    expected = {k: grade.judge.order(np.array([0, 37]), keys, x) for k, x in scores.items()}
    got = grade.render(owner[p], keys[p], {k: x[p] for k, x in scores.items()})
    for k in grade.NAMES:
        np.testing.assert_array_equal(got[k], expected[k])


def test_factorial_contrasts_are_paired_outcomes_without_model_mixing():
    family = np.repeat(np.arange(20), 2)
    masked = np.tile([True, False], 20)
    baseline = np.linspace(0.01, 0.5, 40)
    active = family < 18
    rr = {"structure": baseline, "mass": baseline + 0.02, "anchor": baseline + 0.06, "joint": baseline + 0.10}
    doc = grade.summarize(family, masked, active, {"test": rr}, {}, draws=128)["test"]
    assert doc["primary"]["joint"]["delta"] == pytest.approx(0.10)
    for k, x in (("mass", 0.03), ("anchor", 0.07), ("interaction", 0.02)):
        assert doc["factorial"][k]["delta"] == pytest.approx(x)
        assert doc["factorial"][k]["simultaneous95"] == pytest.approx([x, x])


def test_cap_sensitivity_preserves_misses_and_is_based_on_observed_sparse_lengths(tmp_path, monkeypatch):
    import json

    from scripts.discovery import common_e

    old = np.r_[np.full(400, 128), np.full(445, 64)]
    new = np.r_[np.full(297, 32), np.full(548, 128)]
    supported = np.arange(845) >= 53
    path = tmp_path / "mass.npz"
    np.savez(path, indptr=np.r_[0, new.cumsum()])
    proof = tmp_path / "receipt.json"
    proof.write_text(json.dumps({"sha256": common_e.sha(path)}))
    monkeypatch.setattr(inputs, "OVERLAY", tmp_path)
    monkeypatch.setattr(mass_live, "OBSERVATIONS", common_e.sha(proof))
    rr = {"retained": dict.fromkeys(grade.NAMES, supported.astype(float))}
    out = grade.capacity(old, supported, rr)
    assert out["original/at"]["n"] == 400 and out["original/at"]["supported"] == 347
    assert out["mass/below"]["scores"]["retained"]["structure"] == pytest.approx(244 / 297)
    assert out["mass/at"]["scores"]["retained"]["joint"] == 1
