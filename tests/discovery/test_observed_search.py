from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.chem import parse_adduct
from casmi.inverse import observed_search as s
from scripts.discovery import observed_search as issuer


def catalogue(mass=(200.0, 200.0003), counts=(3, 2)):
    formula = np.zeros((len(mass), 16), np.int16)
    formula[:, 0] = 9
    return s.Inventory(np.asarray(mass), formula, np.r_[0, np.cumsum(counts)], np.array(counts))


def one(adduct="[M+H]+", rows=(200.0,), delta=0):
    ion = parse_adduct(adduct)
    return SimpleNamespace(
        _vocab=(adduct,),
        adduct_id=np.zeros(len(rows), np.int32),
        precursor_mz=ion.ion_mz(np.array(rows)) + delta / abs(ion.charge),
        owner_offsets=np.array([0, len(rows)]),
    )


def routes(batch, grid=None, banned=()):
    return s.enumerate_routes(batch, grid if grid is not None else catalogue(), np.asarray(banned, np.int64))


def test_union_and_unknown():
    r = routes(one(rows=(200.0, 200.0003)))
    assert r.group.tolist() == [0, 1]
    assert r.start.tolist() == [0, 3]
    assert np.allclose(r.probability, [0.6, 0.4], atol=0.0001)
    assert not r.unknown.any()
    assert r.offsets.tolist() == [0, 2]
    assert r.select(1).sum() == 1
    assert r.select(0).sum() == 0
    assert routes(one(rows=(700.0,))).unknown[0]


def test_repeating_a_precursor_does_not_multiply_odds():
    a = routes(one(rows=(200.0, 200.002)))
    b = routes(one(rows=(200.0, 200.0, 200.002)))
    assert np.array_equal(a.probability, b.probability)
    assert np.array_equal(a.evidence, b.evidence)


@pytest.mark.parametrize("carrier", ["[M+2H]2+", "[2M+H]+", "[M+NH4]+", "[M-H]-"])
def test_exact_isotope_measured_on_whole_ion(carrier):
    r = routes(one(carrier, delta=s.isotope.DM_C13))
    assert r.group.tolist() == [0, 1]
    assert not r.declared.any()
    assert r.probability.sum() == pytest.approx(1.0)


def test_carrier_and_halo_requirement():
    ch = s.Channel("[M+Cl]-", s.isotope.DM_CL37, 0, "Cl", 1)
    grid = catalogue()
    assert ch.allowed(grid.formula).all()
    assert not s.Channel("[M-H]-", ch.shift, 0, "Cl", 1).allowed(grid.formula).any()
    z = one("[M+H]+")
    z.precursor_mz[:] = parse_adduct("[M+Na]+").ion_mz(200.0)
    assert routes(z).group.tolist() == [0, 1]
    assert not routes(z).declared.any()


def test_mask_and_alias_closure():
    assert s.exclusions([9, 10], np.array([[8, 9], [12, 13]])).tolist() == [8, 9, 10, 13]
    z = routes(one(), banned=(0, 1, 2, 4))
    assert z.visible.tolist() == [0, 1]
    assert z.probability.tolist() == [0, 1]
    idx, groups, off = z.layout()
    assert (idx.tolist(), groups.tolist(), off.tolist()) == ([1], [0], [0, 1])
    assert routes(one(), banned=range(5)).unknown[0]


def raw(i, k, a):
    return dict(
        molecule_id=i,
        spectrum_id=k,
        precursor_mz=parse_adduct(a).ion_mz(200.0),
        adduct=a,
        collision_energy_ev=[10.0, 40.0],
        ms2_mzs=[23.0, 14.0, 55.0],
        ms2_normalized_intensities=[0.2, 0.3, 0.4],
        secret_truth="unused",
    )


def test_acquisition_adapter_preserves_empty_owners_and_reorders_only_peaks(tmp_path):
    from scripts.discovery import rel_ions_encode

    path = tmp_path / "test.parquet"
    rows = [
        raw("A", "x", "[M+H]+"),
        raw("B", "y", "[2M+H]+"),
        raw("A", "z", "[M-H]-"),
        raw("D", "w", "[M+H]+"),
    ]
    pl.DataFrame(rows).write_parquet(path)
    p = issuer.from_parquet(path, grid=catalogue())
    assert p.ids.tolist() == ["A", "B", "D"] and p.observed.tolist() == [2, 0, 1]
    assert p.unsupported.tolist() == [0, 1, 0] and p.routes.unknown.tolist() == [False, True, False]
    assert np.array_equal(p.ions.values[[0, 2]], rel_ions_encode.encode(p.batch).values)
    assert not p.ions.valid[1].any()
    assert p.sparse[0][1] == p.sparse[0][2]
    pl.DataFrame([rows[1]]).write_parquet(path)
    blank = issuer.from_parquet(path, grid=catalogue())
    assert blank.routes.unknown.tolist() == [True] and not blank.ions.valid.any()
    assert len(blank.routes.owner) == 0 and blank.batch is None


def test_malformed_roster_rejected(tmp_path):
    path = tmp_path / "test.parquet"
    rows = [raw("A", "x", "[M+H]+"), raw("B", "x", "[M+H]+")]
    pl.DataFrame(rows).write_parquet(path)
    with pytest.raises(ValueError, match="identity"):
        issuer.from_parquet(path, grid=catalogue())


def test_production_and_verification_masks_close_exactly_once(tmp_path):
    path = tmp_path / "test.parquet"
    pl.DataFrame([raw("A", "x", "[M+H]+")]).write_parquet(path)
    panel = issuer.from_parquet(path, grid=catalogue(), banned=issuer.removed("test"))
    assert np.array_equal(panel.banned, issuer.exclusions("test"))
    assert np.array_equal(panel.banned, s.ALIASES[:, 1])
