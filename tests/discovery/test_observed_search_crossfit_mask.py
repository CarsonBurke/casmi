from types import SimpleNamespace

import numpy as np
import pytest

from casmi import chem
from scripts.discovery import observed_search_crossfit_fused as fast


@pytest.mark.slow(reason="Compile bitmask traversal and reference implementation")
def test_products_equal_for_mixed_carriers_and_branch_masks():
    z = chem.parse_adduct("[M+H]+")
    atom = chem.formula_vector
    grid = np.stack(
        [
            atom(chem.parse_formula(x))
            for x in ["C9H15NO4SCl", "C7H11N3O5", "C4H8", "C10H20N2O2Br", "C4H6Cl2", "C10H12O2"]
        ]
    )
    mass = grid @ chem.ELEMENT_MASSES
    catalogue = SimpleNamespace(formula=grid, mass=mass)
    roots = np.arange(155) % len(grid)
    roots[::2] = 0
    peaks = np.r_[
        35.0,
        44.997,
        60.032,
        76.05,
        [
            atom(chem.parse_formula(x)) @ chem.ELEMENT_MASSES - chem.ELECTRON
            for x in ["C3H7", "C4H5NO", "C3H4Cl", "C2H3Br", "C2H2S", "C7H11O3"]
        ],
    ]
    mz = np.sort(np.r_[peaks, peaks + fast.base.iso.DM_C13, peaks + fast.base.iso.DM_CL37])
    pmz = z.ion_mz(mass[0])
    prec = np.array(
        [
            pmz,
            pmz + fast.base.iso.DM_C13,
            pmz + fast.base.iso.DM_C13_2,
            pmz + fast.base.iso.DM_CL37,
            pmz + fast.base.iso.DM_S34,
            mass[2] - 1.0073,
        ]
    )
    n = len(prec)
    b = SimpleNamespace(
        _vocab=("[M+H]+", "[M-H]-"),
        adduct_id=np.r_[np.zeros(n - 1, np.int32), np.int32(1)],
        precursor_mz=prec,
        owner_offsets=np.array([0, n - 1, n]),
        peak_off=np.arange(n + 1) * len(mz),
        mz=np.tile(mz, n),
        intensity=np.arange(1, n * len(mz) + 1, dtype=np.float32),
    )
    for count in [0, 1, 64, 65, 155]:
        owner = np.zeros(count, np.int32)
        actual, _ = fast.project(b, catalogue, owner, roots[:count])
        expected, _ = fast.base.project(b, catalogue, owner, roots[:count])
        assert np.array_equal(actual, expected)


def test_shared_hydrogen_index_respects_local_parent_bounds():
    # A global hydrogen witness can lie beyond a previous small 64-root block's mask.
    from scripts.discovery.observed_search_crossfit_fused import _scan

    atoms = np.zeros((65, 16), np.int32)
    atoms[:, 0] = 12
    atoms[:64, 1] = 5
    atoms[64, 1] = 28
    measured = float(12 * 12 + 24 * chem.MONOISOTOPIC["H"])
    out = np.zeros((65, 17))
    _scan(np.array([[measured, 1000.0, 1.0]]), 300.0, atoms, np.zeros(65), np.ones(65), out, 0, 0, 0.0)
    assert np.all(out[:64, 0] == 0) and out[-1, 0] > 0


def test_contiguous_owner_rebase_matches_explicit_take():
    from scripts.discovery import observed_search_crossfit_extend as ext
    from scripts.discovery import observed_search_training as source
    from scripts.discovery.panel_spectra import COLUMNS, TrainingBatch

    batch = TrainingBatch(
        **{name: np.arange(6) for name in (*COLUMNS, "ce")},
        owner_offsets=np.array([0, 2, 3, 5, 6]),
        peak_off=np.array([0, 3, 4, 7, 9, 13, 15]),
        mz=np.arange(15),
        intensity=np.arange(15),
        _vocab=("z",),
    )
    result = ext.take(batch, 1, 3)
    reference = source.take(batch, np.arange(1, 3))
    assert all(np.array_equal(getattr(reference, k), getattr(result, k)) for k in vars(batch))
    assert np.shares_memory(result.mz, batch.mz)
