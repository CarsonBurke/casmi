import numpy as np
import pytest
import torch

from scripts.discovery import inverse_edit_features as s
from scripts.discovery import refit_spectra_features as f


def dataset():
    scans = np.array([0, 1, 3], np.int64)
    offsets = np.array([0, 3, 5, 8], np.int64)
    pmz = np.array([200.0, 800.0, 1250.0])
    carrier = np.array([0, 1, 0])
    ions = np.array([[1, -1.007], [-2, 2.01]])
    ce = np.array([[15], [22], [25]], np.float32)
    mz = np.array([50.0, 51.003355, 51.99705, 50.0, 150.0, 50.0, 701.0, 1205.0])
    power = np.array([4, 1, 1, 7, 15, 6, 1, 2], np.float32)
    sparse = f._encode(scans, offsets, mz, power, pmz, carrier, ce, ions)
    original = (scans, offsets, pmz, carrier, ions, mz, power)
    own, events, worst = s.occurrences(*original, *sparse)
    assert worst < 5e-7
    return own, events, sparse, original


def unpack(view):
    idx = view & 65535
    assert len(idx) == len(np.unique(idx))
    weight = (view & 0xFFFF0000).view(np.float32)
    assert np.isclose(np.linalg.norm(weight), 1.0, atol=0.005)
    return dict(zip(idx, weight, strict=True))


def test_original_sparse_projection_and_noop_all_views():
    own, events, sparse, original = dataset()
    p, a = s.transport(0, 2, np.array([0, 1, 2]), np.zeros(2), own, events, *sparse, 250)
    ptr, idx, val = sparse
    for i in range(2):
        section = slice(ptr[i], ptr[i + 1])
        expected = dict(zip(idx[section], torch.tensor(val[section]).bfloat16().float().numpy(), strict=True))
        for j in range(i * 6, i * 6 + 6):
            assert unpack(a[p[j] : p[j + 1]]) == expected
    val[1] *= 0.97
    with pytest.raises(ValueError, match="signed"):
        s.occurrences(*original, *sparse)


def test_charge_direction_and_mass_conservation():
    own, events, sparse, _ = dataset()
    p, a = s.transport(0, 2, np.array([0, 1, 2]), np.array([12.0, 12.0]), own, events, *sparse, 300)
    fixed, precursor, product, loss, mix, phase = (unpack(a[p[i] : p[i + 1]]) for i in range(6))
    # Singly charged 50 in 200 has product 50 or 38 and neutral loss 138 or 150.
    f0, f1, f2 = 2500, 1900, 3100
    p0, p1, p2 = np.int64(s.BASE[1]) + np.array([7500, 6900, 8100])
    assert f0 in fixed and f0 in precursor and f0 in product and f1 in loss
    assert p0 in fixed and p0 in precursor and p1 in product and p0 in loss
    assert f2 not in mix and p2 not in mix and f2 in phase and p2 in phase
    assert s._mass(198.993) in fixed and s._mass(186.993) in precursor
    assert np.isclose(mix[f1] / mix[f0], 1 / 3, rtol=0.01)
    assert np.isclose(mix[p1] / mix[p0], 3.0, rtol=0.01)
    assert s.BASE[5] + 38 in loss and s.BASE[5] + 1024 + 38 in loss
    # Negative doubly charged precursor moves the product by neutral d / 2.
    q = unpack(a[p[9] : p[10]])
    assert s.BASE[6] + 44 in q and s.BASE[6] + 896 + 44 not in q and 2200 in q
    assert s._split(9, 200, 1, 12) == 0
    assert s._split(199, 200, 1, 12) == 1
    assert s._split(9, 200, 2, 12) == 9 / 200


def test_workspace_and_declared_boundaries_fail_closed():
    own, events, sparse, _ = dataset()
    with pytest.raises(BufferError):
        s.transport(0, 2, np.array([0, 1, 2]), np.zeros(2), own, events, *sparse, 1)
    assert s._address(0, -0.01, 2) < 0
    assert s._address(s.BASE[3], 7, 0.55) < 0


def test_packing_matches_nearest_even_on_bf16_boundaries():
    values = (np.arange(0x3E008000, 0x3E048000, 0x10000, dtype=np.uint32)).view(np.float32)
    expected = torch.from_numpy(values).bfloat16().float().numpy()
    code = np.array([s._pack(65535, w) for w in values], np.uint32)
    np.testing.assert_array_equal((code & 0xFFFF0000).view(np.float32), expected)
