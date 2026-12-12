"""Synthetic checks on the nested view before any shared-weight normalization."""

import numpy as np
import pytest

from scripts.v35.nested_view import half


def _grid(widths=(2, 6, 4, 8), counts=(0, 3, 48, 1)):
    start = np.r_[0, np.cumsum(widths, dtype=np.int64)]
    off = np.r_[0, np.repeat(counts, widths).cumsum(dtype=np.int64)]
    obs = np.arange(off[-1] * 16, dtype=np.float32).reshape(-1, 16)
    obs[:, 7] = np.arange(len(obs), dtype=np.float32) / max(1, len(obs))
    return {
        "start": start,
        "ion_off": off,
        "global": np.arange(start[-1] * 4, dtype=np.float32).reshape(-1, 4),
        "obs": obs,
    }


def test_compact_offsets_order_and_local_outside_targets():
    full = _grid() | {"target": np.array([1, 2, 0, 4], np.int64)}
    for value in full.values():
        value.flags.writeable = False
    small, visible = half(full)
    assert small.keys() == full.keys() and visible.dtype == bool
    assert np.flatnonzero(visible).tolist() == [0, 2, 3, 4, 8, 9, 12, 13, 14, 15]
    assert small["start"].tolist() == [0, 1, 4, 6, 10]
    assert small["ion_off"].tolist() == [0, 0, 3, 6, 9, 57, 105, 106, 107, 108, 109]
    assert small["target"].tolist() == [-1, 2, 0, -1]
    for k, a in small.items():
        assert a.flags.c_contiguous and a.flags.writeable and a.flags.owndata
        assert a.dtype == full[k].dtype and not np.shares_memory(a, full[k])
    for i, slot in enumerate(np.flatnonzero(visible)):
        x, y = small["ion_off"][i : i + 2]
        a, b = full["ion_off"][slot : slot + 2]
        np.testing.assert_array_equal(small["global"][i], full["global"][slot])
        np.testing.assert_array_equal(small["obs"][x:y], full["obs"][a:b])


def test_hidden_values_and_target_cannot_change_visible_training_or_inference_features():
    import torch

    from scripts.v35.train import prepare

    full = _grid()
    reference, visible = half(full)
    assert "target" not in reference
    hidden = np.repeat(~visible, np.diff(full["ion_off"]))
    full["global"][~visible] = np.inf
    full["obs"][hidden] = np.nan
    full["obs"][hidden, 7] = 1.0
    small, mask = half(full | {"target": np.array([-1, 3, 2, 7], np.int64)})
    np.testing.assert_array_equal(mask, visible)
    assert small.pop("target").tolist() == [-1] * 4
    for k in reference:
        np.testing.assert_array_equal(small[k], reference[k])
        assert torch.from_numpy(small[k]).is_contiguous()
    left = prepare(reference, "cpu", training=False)
    right = prepare(small, "cpu", training=False)
    for a, b in zip(left, right, strict=True):
        assert a.target is b.target is None
        for x, y in zip(a.inputs(), b.inputs(), strict=True):
            assert torch.equal(x, y)


def test_all_empty_ions_keep_every_global_and_group():
    full = _grid((2, 42), (0, 0))
    small, mask = half(full)
    assert small["obs"].shape == (0, 16)
    assert small["start"].tolist() == [0, 1, 22]
    assert small["ion_off"].tolist() == [0] * 23
    np.testing.assert_array_equal(small["global"], full["global"][mask])


@pytest.mark.parametrize(
    "bad",
    [
        "identifier",
        "missing",
        "negative",
        "odd",
        "zero",
        "terminal",
        "dtype",
        "ion_start",
        "ion_end",
        "hidden_ion_count",
        "too_many",
        "obs",
        "global",
        "target",
        "target_shape",
    ],
)
def test_reject_invalid_axes_or_side_channels(bad):
    full = _grid()
    if bad == "identifier":
        full["owner"] = np.arange(4)
    elif bad == "missing":
        del full["obs"]
    elif bad == "negative":
        full["start"][1] = -2
    elif bad == "odd":
        full["start"][1] = 3
    elif bad == "zero":
        full["start"][1] = 0
    elif bad == "terminal":
        full["start"][-1] -= 2
    elif bad == "dtype":
        full["ion_off"] = full["ion_off"].astype(float)
    elif bad == "ion_start":
        full["ion_off"][0] = 1
    elif bad == "ion_end":
        full["ion_off"] = full["ion_off"][:-1]
    elif bad == "hidden_ion_count":
        full["ion_off"][6] -= 1
    elif bad == "too_many":
        full = _grid((2,), (49,))
    elif bad in ("obs", "global"):
        full[bad] = full[bad][:-1]
    elif bad == "target":
        full["target"] = np.array([2, 0, 0, 0])
    else:
        full["target"] = np.array([1])
    with pytest.raises(ValueError):
        half(full)
