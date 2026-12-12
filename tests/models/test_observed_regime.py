from types import SimpleNamespace

import numpy as np
import pytest

from casmi.core import chem
from casmi.models.inverse import observed_regime as score
from casmi.models.inverse import observed_search as bank


def fixture():
    formulas = ["C8H14O2", "C8H12O3Cl2", "C6H12O6", "C7H12O2S"]
    atoms = np.stack([chem.formula_vector(chem.parse_formula(f)) for f in formulas])
    catalog = SimpleNamespace(mass=atoms @ chem.ELEMENT_MASSES, formula=atoms)
    names = ("[M+H]+", "[M-H]-")
    mz = np.r_[
        chem.parse_adduct(names[0]).ion_mz(catalog.mass[0]) + 0.0006,
        chem.parse_adduct(names[1]).ion_mz(catalog.mass[1]) + score.base.iso.DM_CL37,
        chem.parse_adduct("[M+Na]+").ion_mz(catalog.mass[2]),
    ]
    obs = SimpleNamespace(
        counts=np.array([1, 1, 1, 0], np.int32),
        adduct=np.array([0, 1, 0], np.int16),
        mz=mz,
        values=np.ones((3, 11)),
    )
    return catalog, names, obs


@pytest.mark.slow(reason="Compile signed mass response")
def test_fixed_shift_equals_direct_channel_logsumexp():
    grid, names, x = fixture()
    rows = score.project(x, names, grid, np.array([4, 4, 4, 0]), np.tile(np.arange(4), 3))
    for q, mz in enumerate(x.mz):
        key = names[x.adduct[q]]
        for j, m in enumerate(grid.mass):
            best = biased = -np.inf
            for branch in bank.channels(key):
                if branch.allowed(grid.formula[j : j + 1])[0]:
                    ion = chem.parse_adduct(branch.adduct)
                    theory = ion.ion_mz(m) + branch.shift / abs(ion.charge)
                    best = np.logaddexp(best, branch.log_prior + bank.isotope.log_p_ppm(float(mz), theory))
                    biased = np.logaddexp(
                        biased,
                        branch.log_prior
                        + bank.isotope.log_p_ppm(float(mz), theory, 1.75 if key.endswith("+") else 0.0),
                    )
            assert abs((biased - best) - rows[4 * q + j, -3]) < 2.0e-6
    assert rows[0, 3] > 0 and rows[0, -3] > 0
    assert rows[5, -1] > 0.99 and rows[10, -2] > 0.99
    assert np.all(rows[4:8, -3] == 0)


def test_signed_control_no_unsupported_prior():
    assert not set(score.SIGNED) & set(score.EVEN)
    assert len(score.SIGNED) + len(score.EVEN) == score.WIDTH
    assert not any(name in column for column in score.FEATURES for name in ("carrier", "isotope", "known"))
