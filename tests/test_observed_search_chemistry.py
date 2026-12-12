import numpy as np
import polars as pl
import pytest

from casmi.chem import parse_adduct
from casmi.inverse import observed_search as s
from scripts.discovery import observed_search_chemistry as issue


def raw(i, k, a):
    return dict(
        molecule_id=i,
        spectrum_id=k,
        precursor_mz=parse_adduct(a).ion_mz(200.0),
        adduct=a,
        collision_energy_ev=[10.0, 40.0],
        ms2_mzs=[23.0, 14.0, 55.0],
        ms2_normalized_intensities=[0.2, 0.3, 0.4],
    )


def test_multiplicity_and_charge_ablation():
    dimer = raw("dimer", "1", "[2M+H]+")
    table = pl.DataFrame(
        [dimer, raw("double", "3", "[M+2H]2+"), raw("mono", "4", "[M-H]-"), dict(dimer, spectrum_id="2")]
    )
    ids = np.asarray(["mono", "dimer", "double"])
    names = issue.vocabularies(table)
    assert issue.metadata(table, ids, names["monomer"])[0].tolist() == [1, 0, 0]
    assert issue.metadata(table, ids, names["dimer"])[0].tolist() == [1, 2, 0]
    assert issue.metadata(table, ids, names["all"])[1].tolist() == [1, 1, 1]
    f = np.zeros((2, 16), np.int16)
    f[:, 0] = 10
    grid = s.Inventory(np.array([200.0, 200.001]), f, np.array([0, 3, 5]), np.array([3, 2]))
    all_rows = issue.acquisitions(table, ids, names["all"])
    assert all_rows.precursor_mz[1] == dimer["precursor_mz"]
    banned = np.array([0])
    whole = s.enumerate_routes(all_rows, grid, banned)
    mono = issue.on_full_axis(
        issue.acquisitions(table, ids, names["monomer"]), np.array([0]), 3, grid, banned
    )
    for idx, arm in [(1, "dimer"), (2, "all")]:
        batch = issue.acquisitions(table, ids[[idx]], names[arm])
        delta = issue.on_full_axis(batch, np.array([idx]), 3, grid, banned)
        changed = np.arange(3) == idx
        with pytest.raises(ValueError):
            issue.restore(mono, delta, ~changed)
        mono = issue.restore(mono, delta, changed)
    for name in issue.FIELDS:
        assert np.array_equal(getattr(mono, name), getattr(whole, name)), name


def test_malformed_carrier():
    assert not issue.admits("bad", "all", ())
    assert not issue.admits(None, "all", ())
    assert not issue.admits("[0M+H]+", "all", ())
