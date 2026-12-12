import numpy as np
import pytest

from scripts.v35 import scale_mismatch as scale


def test_caps_ties_and_sparse_fallback():
    mz = np.arange(1.0, 133)
    it = np.arange(1, 133, dtype=np.float32)
    idx, weight = scale.packing(mz, it)
    np.testing.assert_array_equal(idx, np.arange(4, 132))
    np.testing.assert_allclose(weight[-1] / weight[0], np.sqrt(132 / 5))
    np.testing.assert_array_equal(scale.select(mz, np.ones_like(it), 60), np.arange(1, 49))
    np.testing.assert_allclose(scale.denoised(np.array([40.0, 40.2]), np.ones(2), 40, -1), 0.5)
    empty, selected = scale.scan(mz[:1], it[:1], 1, 1, mz[:1], np.ones(1))
    assert empty["selected"] == 0 and empty["precursor"] == 1 and not len(selected)


def test_serving_filter_can_be_harmless_or_displace_a_real_fragment():
    mz = np.arange(1.0, 130)
    it = np.ones(len(mz), np.float32)
    it[0] = 0.75
    for first, change in [(0, True), (1, False)]:
        m, w = mz[first:], it[first:]
        idx, packed = scale.packing(m, w)
        info, _ = scale.scan(m, w, 126, -1, m[idx], packed)
        assert info["serve_changed"] and (info["serve_tv"] > 1e-6) == change


def test_numpy_reference_matches_forward_cpu():
    import torch

    from casmi.forward.physics_v5 import grass_safe_weights, spec_denoise_keep_mask

    mz = torch.tensor([70.02, 77.5, 80.07, 99.9, 100.0, 101.0], dtype=torch.float64)
    w = torch.tensor([0.2, 0.05, 0.1, 0.04, 0.6, 0.01])
    ps = torch.zeros(len(w), dtype=torch.long)
    valid = torch.tensor([True])
    for z in (-1, 1, 2):
        mask = spec_denoise_keep_mask(mz, w, ps, torch.tensor([100.0]), torch.tensor([z]), valid, "ABC")
        expected, _ = grass_safe_weights(w, ps, valid, 0.0005, peak_keep=mask)
        np.testing.assert_allclose(
            scale.denoised(mz.numpy(), w.numpy(), 100.0, z), expected.numpy(), rtol=1e-6
        )


def test_audit_catches_weight_temperature_and_channel_changes():
    g = np.tile([-0.2, 0.0, 0.0, -1.0], (4, 1)).astype(np.float32)
    obs = np.zeros((4, 16), np.float32)
    obs[:, 6] = 1
    obs[:, 7] = [0.2, 0.35, 0.2, 0.35]
    data = {"start": np.array([0, 2, 4]), "ion_off": np.array([0, 0, 0, 2, 4]), "obs": obs, "global": g}

    def read():
        return scale.audit(data, np.array([0, 2]), np.array([0.2, 0.35], np.float32))

    obs[:, -1] = -0.2
    ok = read()
    assert ok["max_weight_error"] == 0 and ok["max_global_error"] < 1e-6
    obs[3, 7] *= 2
    assert read()["errors_gt_1e_minus_4"] == 1
    g[0, 0] *= 0.5
    assert read()["max_global_error"] > 0.09
    obs[0, 6] = 0
    with pytest.raises(ValueError, match="bad observation channel"):
        read()


def test_gap_scale_and_offset():
    start = np.array([0, 3, 5, 8])
    raw = np.array([-1, 4, 2, 8, 8, 2, 4, 1])
    result = scale.gaps(start, raw)
    np.testing.assert_allclose(result["gap"], [2, 0, 2])
    np.testing.assert_allclose(result["relative"], [0.4, 0, 2 / 3])
    np.testing.assert_allclose(scale.gaps(start, 4 * raw + 2)["relative"], result["relative"])


def test_match_never_uses_score_or_mixes_sign():
    fields = (
        "adduct",
        "charge",
        "domain",
        "pmz",
        "ce",
        "effective",
        "selected_mass",
        "selected",
        "floor",
        "precursor",
        "gap",
    )
    ref = {key: np.ones(3) for key in fields}
    ref["charge"][0], ref["adduct"][1], ref["gap"][2] = -1, 2, 100
    target = {key: np.ones(2) for key in fields}
    target["selected_mass"][1] = 0.3
    assert scale.match(ref, target, include_weights=False)[0].tolist() == [2, 2]
    assert scale.match(ref, target, include_weights=True)[0].tolist() == [2]


def test_missing_acquisition_energy_is_unmatched():
    fields = ("adduct", "charge", "domain", "pmz", "ce")
    d = {key: np.ones(3) for key in fields}
    d["ce"][[0, 2]] = np.nan
    i, j = scale.match(d, d, include_weights=False)
    assert i.tolist() == j.tolist() == [1]


def test_absence_removal_reranks_and_keeps_second_place_ties():
    from scripts.v35.scale_mismatch_floor import comparison

    g = np.zeros((10, 4))
    g[:, 1] = [1, 0, 0, 1.2, 2, 0, 1, 0, 9, 9]
    g[[3, 9], 3] = -6
    g[:, 0] = g[:, 1] + 0.2 * g[:, 3]
    g[3, 0] = 0
    result = comparison(np.array([0, 4, 8, 10]), g)
    assert result["n"] == 2 and result["top_floor"] == result["any_floor"] == 1
    assert result["untouched"]["gap"] == result["raw"]["gap"] == 1
    assert result["observed"]["gap"] == pytest.approx(0.6)
