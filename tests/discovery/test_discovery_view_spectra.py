"""Role isolation and byte parity of complementary acquisition views."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scripts.discovery import panel_spectra as physical
from scripts.discovery import refit_spectra_features as encoder
from scripts.discovery import view_spectra as pack
from scripts.discovery import view_spectra_issue as issue
from scripts.discovery.refit_model_data import sha


def batch(counts):
    ids = np.repeat(np.arange(len(counts), dtype=np.uint32), counts)
    n = sum(counts)
    ix = np.arange(n, dtype=np.uint32)
    ce = np.full((n, 6), np.nan, np.float32)
    ce[:, 0] = 20 + 10 * (ix % 4)
    return physical.TrainingBatch(
        scan=ix,
        mol_id=ids,
        precursor_mz=np.full(n, 176.0),
        adduct_id=np.zeros(n, np.int16),
        lib_id=np.zeros(n, np.int8),
        domain_id=np.zeros(n, np.int8),
        high_res=np.ones(n, bool),
        owner_offsets=np.r_[0, np.cumsum(counts)],
        ce=ce,
        peak_off=np.arange(n + 1, dtype=np.int64) * 3,
        mz=np.repeat(ix.astype(float), 3) + np.tile([5.0, 6.0, 7.0], n),
        intensity=np.ones(3 * n, np.float32),
        _vocab=("[M+H]+", "[M-H]-"),
    )


def test_balanced_acquisition_energy_and_adduct():
    x = batch([4, 1, 21, 2, 17])
    x.adduct_id[5:] = np.arange(len(x) - 5) % 2
    x.ce[7::4] = np.nan
    side = issue.split(x.mol_id, x.adduct_id, x.ce, x.scan)
    np.testing.assert_array_equal(side[:4], [False, True, True, False])
    for owner in x.owners:
        for mask in (
            x.mol_id == owner,
            (x.mol_id == owner) & (x.adduct_id == 0),
            (x.mol_id == owner) & (x.adduct_id == 1),
        ):
            assert abs(2 * side[mask].sum() - mask.sum()) <= 1
    idx = np.arange(len(x))[::-1]
    np.testing.assert_array_equal(
        issue.split(x.mol_id[idx], x.adduct_id[idx], x.ce[idx], x.scan[idx]), side[idx]
    )


@pytest.mark.parametrize("counts", [[1, 1, 1, 1], [1, 4, 11, 4, 1], [2, 2, 2, 2, 2]])
def test_views_match_physical_rows_and_fit_order(tmp_path, monkeypatch, counts):
    x = batch(counts)
    use = x.mol_id != 2
    rows = np.column_stack((x.scan[use], x.mol_id[use]))
    monkeypatch.setattr(pack.fit, "PAIRS_SHA", sha(rows))
    monkeypatch.chdir(tmp_path)
    stage = Path("test")
    stage.mkdir()
    pin = issue.build(stage, [x], rows)
    a, b = pack._open(stage, pin, rows)
    for view in (a, b):
        y = issue.select(x, view.scan, np.diff(view.owner_offsets))
        ptr, cols, values = encoder.encode(y)
        np.testing.assert_array_equal(ptr, view.indptr)
        np.testing.assert_array_equal(cols, view.indices)
        np.testing.assert_array_equal(values, view.values)
        assert not view.values.flags.writeable
    with pytest.raises(ValueError, match="changed view role"):
        pack._open(stage, pin, rows[::-1])
    if max(counts) > 1:
        with pytest.raises(ValueError, match="incomplete scan partition"):
            pack._validate((a, a), rows)
    if min(counts) == 1:
        with pytest.raises(ValueError, match="singleton"):
            indices = b.indices.copy()
            indices[0] -= 1
            pack._validate((a, replace(b, _indices=indices.tobytes())), rows)
    with pytest.raises(ValueError):
        pack._validate((a, replace(b, _scan=b.scan[::-1].tobytes())), rows)
    (stage / "first_indices").write_bytes(b"changed")
    with pytest.raises(ValueError):
        pack._open(stage, pin, rows)


def test_zero_length_measurement_is_never_selected():
    x = batch([1, 2])
    x.peak_off[1] = 0
    with pytest.raises(ValueError, match="empty acquisition"):
        list(issue.scatter(x, x.scan))
