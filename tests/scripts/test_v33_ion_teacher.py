import numpy as np
import pytest

from casmi.forward.data import (
    I_C,
    I_H,
    I_N,
    I_O,
    LANE64_DC,
    LANE64_DH_LOSS,
    LANE64_DN,
    LANE64_DO,
    LANE64_NL_MASS_DELTA,
    MATCH_ABS,
    MATCH_PPM,
    item_table_v10,
)
from scripts.v33.ion_teacher_features import EVIDENCE, MAX_IONS, _block, _peaks, presence_labels


@pytest.mark.slow(reason="Numba compiles the two ragged joins on the first invocation")
def test_physical_support_and_candidate_swap():
    # Check every eligible lane and a set of decoys against Forward's actual CPU implementation.
    mass = np.array([85.0, 76.0, 150.1])
    fm = np.zeros((3, 16), np.int16)
    fm[:, [I_C, I_H, I_N, I_O]] = [[5, 8, 1, 3], [0, 0, 1, 0], [4, 4, 0, 1]]
    conditions = [(1, 22.989769, 0), (-1, np.nan, 0)]
    expected = []
    mz = []
    for charge, carrier, carrier_h in conditions:
        ions, valid = item_table_v10.py_func(
            mass,
            fm[:, I_C],
            fm[:, I_H],
            fm[:, I_N],
            fm[:, I_O],
            charge,
            carrier,
            carrier_h,
            2,
            LANE64_DC,
            LANE64_DH_LOSS,
            LANE64_DN,
            LANE64_DO,
            LANE64_NL_MASS_DELTA,
        )
        peaks = np.sort(np.r_[ions[valid] + 0.0005, ions[valid] - 0.001, np.arange(1.5, 170, 0.5)])
        mz.append(peaks)
        tol = np.maximum(MATCH_ABS, peaks * MATCH_PPM * 1e-6)
        expected.append((np.abs(peaks[:, None] - ions[valid]) <= tol[:, None]).sum(axis=1))
    off = np.array([0, len(mz[0]), len(np.concatenate(mz))])
    obs = (off, np.concatenate(mz), *(np.array(v) for v in zip(*conditions, strict=True)))
    store = (
        np.array([0, 2, 2]),
        np.array([0, 1, 1]),
        np.array([0, 3, 3]),
        np.array([0, 3, 3]),
        np.array([[I_C], [I_N]], np.int8),
        np.array([[0, 1]], np.int16),
        np.array([[1, 0, 0]], np.int8),
        np.array([0, 1, 1], np.int8),
        np.array([[-1], [0], [0]], np.int16),
        np.arange(3, dtype=np.int32),
        mass,
        fm,
    )
    out = np.zeros((off[-1], 2, len(EVIDENCE)), np.float32)
    _block(np.arange(2), np.arange(2), store, obs, out)
    np.testing.assert_allclose(out[:, 0, 1], np.log1p(np.concatenate(expected)), atol=1e-6)
    assert not out[:, 1].any()
    out_swap = np.zeros_like(out)
    _block(np.arange(2), np.array([1, 0]), store, obs, out_swap)
    np.testing.assert_array_equal(out_swap, out[:, ::-1])


@pytest.mark.slow(reason="Numba compiles peak filtering and co-detection on first invocation")
def test_rival_changes_labels_only_and_all_packed_peaks_count():
    ids = np.array([0, 1])
    mz = np.r_[[50.0, 52.0, 149.0], np.arange(50.0, 50.0 + MAX_IONS + 1)]
    off = np.array([0, 3, len(mz)])
    w = np.ones(len(mz), np.float32)
    w[3] = 0.0001
    args = np.full(2, 150.0), np.ones(2, np.int64), np.full((2, 6), 20.0, np.float32)
    a, p, v, f = _peaks(ids, off, mz, w, *args)
    assert a.tolist() == [0, 2, MAX_IONS + 2]
    np.testing.assert_array_equal(p[2:], np.arange(51.0, 51.0 + MAX_IONS))
    y = presence_labels(ids, a, p, off, mz, w)
    assert y[:4].tolist() == [2, 2, 1, 2]
    mz[3] += 0.05
    b, q, z, g = _peaks(ids, off, mz, w, *args)
    assert presence_labels(ids, b, q, off, mz, w)[0] == 0
    for before, after in [(p, q), (v, z), (f, g)]:
        np.testing.assert_array_equal(before[:2], after[:2])
    np.testing.assert_allclose([v[:2].sum(), v[2:].sum()], 1.0, atol=1e-6)


def test_learner_is_equivariant_and_shared_mass_is_neutral():
    import torch

    from scripts.v33.ion_teacher import CONTEXT, fit, frequency_table, margins, predict

    context = torch.randn(14, len(CONTEXT))
    evidence = torch.randn(14, 2, len(EVIDENCE))
    y = torch.arange(14) % 3
    w = torch.full((14,), 0.2)
    idx = np.arange(14)
    model, _ = fit(evidence, context, y, w, idx[:10])
    a = predict(model, evidence, context, idx)
    b = predict(model, evidence.flip(1), context, idx)
    np.testing.assert_allclose(a[:, [1, 0, 2]], b, atol=1e-7)
    np.testing.assert_allclose(margins(a), -margins(b), atol=1e-7)
    assert margins(np.array([[0.0, 0.0, 1.0]]))[0] == 0
    table = frequency_table(idx % 4, y.numpy(), w.numpy())
    np.testing.assert_allclose(table, table[[0, 2, 1, 3]][:, [1, 0, 2]])


def test_judge_includes_empty_scans_and_separates_exchange():
    from scripts.v33.ion_teacher import measurements, paired, summarize

    prob = np.array([[0.8, 0.1, 0.1], [0.7, 0.1, 0.2], [0.1, 0.8, 0.1], [0.2, 0.1, 0.7], [0.1, 0.3, 0.6]])
    full = measurements(prob, np.array([0, 1, 3, 4, 5]), np.array([0, 1, 1, 2, 2]), np.ones(5), 6)
    np.testing.assert_array_equal(full["single"], [0.5, 0.5, 1])
    np.testing.assert_array_equal(full["exchange"], [1, 1, 1])
    np.testing.assert_array_equal(full["both"], [0, 0, 1])
    np.testing.assert_array_equal(full["ties"], [0, 0.5, 0])
    mask = np.ones(3, bool)
    avg = summarize(full, mask)
    assert avg["nll"] == pytest.approx(avg["direction_nll"] + avg["shared_nll"])
    assert avg["exclusive_hit"] == pytest.approx(2 / 3)
    assert paired(full, full, np.array([0, 1, 0]), mask)["nll"] == [0.0, 0.0, 0.0]


def test_shared_probe_has_no_amplitude_input_and_preserves_half_split():
    import torch

    from scripts.v33.ion_teacher import CONTEXT, Differential, margins
    from scripts.v33.ion_teacher_control import allocate, ion_coordinates, log_ratio

    context = torch.randn(8, len(CONTEXT))
    other = context.clone()
    other[:, 4:6] += 99
    clean = ion_coordinates(context)
    torch.testing.assert_close(clean, ion_coordinates(other))
    model = Differential(len(EVIDENCE))
    x = torch.randn(8, 2, len(EVIDENCE))
    measured = torch.randn(8)
    f = log_ratio(model, x, clean, measured)
    np.testing.assert_allclose(f, -log_ratio(model, x.flip(1), clean, measured))
    p = np.array([[0.3, 0.1, 0.6]])
    np.testing.assert_allclose(allocate(p, np.zeros(1)), margins(p))


def test_shared_targets_include_no_other_query_amplitude():
    from scripts.v33.ion_teacher_control import own_log_weight, training_targets

    ids = np.array([0, 1])
    mz = np.array([51.0, 52.0, 51.0001, 55.0])
    off = np.array([0, 2, 4])
    w = np.array([0.8, 0.2, 0.3, 0.7], np.float32)
    own = own_log_weight.py_func(ids, mz, off, mz, off, w)
    eligible = np.array([True, False, True, False])
    y = training_targets.py_func(ids, mz, off, mz, off, w, own, eligible)
    np.testing.assert_allclose(y, np.log([[0.8, 0.3], [0.8, 0.3]]), atol=1e-6)


@pytest.mark.slow(reason="Numba compiles the bounded selector on first use")
def test_peak_selection_matches_stable_sort_at_cap_and_ties():
    # In every overflowing row the strongest peaks include both late arrivals
    # and ties at the boundary. Test full order, counts and normalization.
    sizes = np.array([0, 1, 47, 48, 49, 97, 127, 512])
    off = np.r_[0, np.cumsum(sizes)]
    mz = np.concatenate([np.arange(size) * 0.125 + 10 for size in sizes])
    weights = np.arange(len(mz)) % 5 + 1
    weights[-512:] = 2
    weights[-10:] = 5
    weights = weights.astype(np.float32)
    ids = np.arange(len(sizes))[::-1].copy()
    outputs = _peaks(
        ids,
        off,
        mz,
        weights,
        np.full(len(ids), 150.0),
        np.ones(len(ids), np.int64),
        np.full((len(ids), 6), 20.0, np.float32),
    )
    offsets, peaks, w, context = outputs
    for i, sid in enumerate(ids):
        sl = slice(off[sid], off[sid + 1])
        ranked = np.argsort(-weights[sl], kind="stable")
        chosen = np.sort(ranked[:MAX_IONS])
        selected = weights[sl][chosen]
        observed = slice(offsets[i], offsets[i + 1])
        np.testing.assert_array_equal(mz[sl][chosen], peaks[observed])
        np.testing.assert_array_equal(selected / selected.sum(), w[observed])
        np.testing.assert_allclose(context[observed, 5], np.log1p(sizes[sid]) / 4, rtol=1e-6)


def test_historical_bridge_binds_features_and_observed_bytes(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from scripts.v33 import ion_teacher_parity as bridge

    expected = dict(features=bridge.ORIGINAL, learner="a", pairs="b", manifest="c")
    report = tmp_path / "receipt"
    report.write_text(json.dumps(dict(inputs=expected)))
    monkeypatch.setattr(bridge.primary, "REPORT", report)
    monkeypatch.setattr(bridge, "PRIMARY", bridge._sha(report))
    peaks = SimpleNamespace(
        off=np.array([0, 1]),
        mz=np.array([52.0]),
        weight=np.ones(1, np.float32),
        context=np.zeros((1, 8), np.float32),
    )
    y = np.array([0])
    monkeypatch.setattr(bridge, "OBSERVED", bridge._digest(peaks, y))
    current = dict(expected, features=bridge.REPLACEMENT)
    for meta in (expected, current):
        bridge.verify_features(expected, meta, peaks, y)
    for k in ("features", "learner", "manifest", "pairs"):
        with pytest.raises(ValueError, match="unapproved"):
            bridge.verify_features(expected, {**current, k: "other"}, peaks, y)
    with pytest.raises(ValueError, match="observations"):
        bridge.verify_features(expected, current, peaks, y + 1)
    peaks.mz[0] += 1
    with pytest.raises(ValueError, match="observations"):
        bridge.verify_features(expected, current, peaks, y)
