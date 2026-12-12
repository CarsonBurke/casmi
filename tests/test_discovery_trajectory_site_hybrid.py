"""Boundary and assignment bytes must roundtrip under exact codebook lookups."""

import numpy as np
import pytest

from scripts.discovery import trajectory_site_hybrid_codec as codec


def test_inventory_addresses():
    rng = np.random.default_rng(193)
    rows = rng.integers(0, 256, (83, 24), np.uint8)
    rows[30:, 5:] = rows[:53, 5:].copy()
    state = codec.Inventory(64)
    native = rows.view(np.int64)
    tokens, size = codec._inventory(native, state.ranks, state.dictionary, 0)
    codec._check_inventory(native, tokens, state.dictionary)
    assert size == 53
    recovered = state.dictionary[tokens >> 40].view(np.uint8)
    recovered[:, :5] = tokens.copy().view(np.uint8).reshape(-1, 8)[:, :5]
    assert np.array_equal(recovered, rows)
    tokens[-1] ^= 1 << 35
    with pytest.raises(ValueError, match="boundary"):
        codec._check_inventory(native, tokens, state.dictionary)


def test_incidence_owner_isolation_and_little_endian():
    data = np.array(
        [
            [29, 18, 17, 1, 187, 149, 105, 234],
            [29, 18, 173, 128, 187, 149, 105, 234],
            [29, 18, 173, 1, 187, 149, 105, 234],
            [29, 18, 173, 1, 187, 149, 105, 233],
        ],
        np.uint8,
    )
    raw = data.view(np.int64).flatten()
    off = np.array([0, 2, 2, 4], np.int32)
    coded, ptr, reference = codec._block(raw, off)
    assert ptr.tolist() == [0, 1, 1, 3]
    r = reference[np.repeat(ptr[:-1], np.diff(off)) + (coded & 65535)].copy().view(np.uint8).reshape(-1, 8)
    r[:, 2:4] = coded.view(np.uint8).reshape(-1, 4)[:, 2:4]
    assert np.array_equal(r, data)
    coded[1] ^= 1
    with pytest.raises(ValueError, match="incidence"):
        codec._check_events(raw, off, coded, ptr, reference)


@pytest.mark.parametrize("word", [np.int32, np.int64])
def test_selected_csr_ranges(word):
    import torch

    from scripts.discovery import trajectory_site_hybrid as mixed

    payload = np.arange(32, dtype=word)
    starts = np.array([0, 4, 7, 12, 30], dtype=np.int32)
    ends = np.array([1, 7, 7, 18, 32], dtype=np.int32)
    starts.setflags(write=False)
    ends.setflags(write=False)
    out = np.empty(12, word)
    writer = mixed.Selected(torch.from_numpy(out), starts, ends, out.dtype)
    for start in range(0, len(payload), 5):
        writer.write(start * out.itemsize, payload[start : start + 5].view(np.uint8))
    desired = np.concatenate([payload[i:j] for i, j in zip(starts, ends, strict=True)])
    assert np.array_equal(out, desired)
    assert writer.consumed == payload.nbytes and writer.cursor == len(out)


def test_both_virtual_and_identity_owners_restore():
    from types import SimpleNamespace

    import torch

    from scripts.discovery import trajectory_site_hybrid as mixed

    indexed = np.array([[3, 1, 0], [5, 0, 0]], np.int32)
    raw = SimpleNamespace(
        source=SimpleNamespace(index=indexed),
        owner=np.array([0, 0, 1], np.int32),
        index=np.array([[0, 1, 0], [3, 0, 0], [5, 0, 0]], np.int32),
        position=np.array([[-1, 1, -1], [0, -1, -1], [3, -1, -1]], np.int32),
    )
    b = np.array([[10, 11, 0], [2, 1, 3]], np.int32)
    starts, length, back = mixed.planning.routes(raw, b)
    assert starts.dtype == length.dtype == back.dtype == np.int32
    route = mixed.fit_routes_table.Router(starts, length, back, 6, "cpu")
    idx = torch.tensor([0, 2, 0, 1], dtype=torch.int32)
    rows = route(idx)
    candidates = torch.from_numpy(np.vstack((raw.index, b, np.zeros(3, np.int32))))
    expected = torch.from_numpy(np.vstack((indexed, b)))
    assert torch.equal(mixed.store.virtual_draws(route, candidates), expected)
    assert torch.equal(rows.restore(candidates[rows.ids]), expected[idx])
    assert not rows.overflow.item()
    assert route(torch.zeros_like(idx)).overflow.item()


def test_compressed_table_capacity():
    import torch

    from casmi.inverse import trajectory_site_deploy as layer

    def i(x):
        return torch.tensor(x, dtype=torch.int32)

    fields = [
        i([[0, 0, 0], [0, 2, 0], [2, 1, 1]]),
        torch.empty(6, dtype=torch.int32),
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int16),
        3,
        i([0, 0, 2, 2]),
        i([0, 0, 0, 0]),
    ]
    store = layer.Store(*fields)
    store.schedule(i([[1, 2, 0], [1, 1, 1]]), np.array([[[1, 0]]], np.int32))
    assert store.extra == 128
    fields[0][1, 2] = 1
    with pytest.raises(ValueError, match="offsets"):
        layer.Store(*fields)


def test_native_uses_physical_fit_and_authorized_deployment_rows():
    from types import SimpleNamespace as S

    from scripts.discovery import trajectory_site_hybrid_inputs as projected

    a = np.array([[1.0, 2.0], [3.0, 0.0]], np.float32)
    x = S(bridge=S(source=S(native=a)))
    y = S(menu=S(scores=np.array([[10.0, 0.0], [11.0, 0.0], [12.0, 0.0]], np.float32)))
    plan = S(
        inputs=(x, y),
        slots=S(picks=(np.arange(4), np.array([0, 2]))),
        groups=np.array([[0, 1], [0, -1], [0, -1], [0, -1]], np.int32),
    )
    assert projected.native(plan).tolist() == [[1.0, 2.0], [3.0, 0.0], [10.0, 0.0], [12.0, 0.0]]
    y.menu.scores[-1, -1] = 1
    with pytest.raises(ValueError, match="native"):
        projected.native(plan)


def test_weighted_preserves_role_order_and_zero_padding():
    import torch

    from scripts.discovery import trajectory_site_hybrid_slope as slope

    a = np.array([[1.93, 0.0], [-0.015, 0.01], [54.0, 0.0], [52.0, 23.0]], np.float32)
    w = np.array([[0.18], [0.8]], np.float32)
    t = torch.from_numpy(a.copy())
    result = slope._weights(t, w, 2, np.float32(0.25))
    assert np.array_equal(t.numpy(), a)
    assert np.array_equal(result.numpy()[:2], a[:2] * w)
    assert np.array_equal(result.numpy()[2:], a[2:] * 0.25)
    with pytest.raises(ValueError, match="slopes"):
        slope._weights(t, w, 3, np.float32(0.25))
