import numpy as np
import polars as pl
import pytest

from scripts.specworld import union_native_stock as stock


def test_only_exact_archived_bags_qualify_for_stock_external_read():
    archived = pl.DataFrame({"qid": [1, 2, 3], "bag_id": [11, 22, 33], "spectra": [[2, 4], [7], [10]]})
    subset = archived.filter(pl.col("qid") != 2).reverse()
    assert stock._exact_external_bags(subset, archived, 2).rows() == [(1, [2, 4]), (3, [10])]
    with pytest.raises(ValueError, match="differ from the signed archive"):
        stock._exact_external_bags(subset.with_columns(spectra=pl.lit([7])), archived, 2)
    with pytest.raises(ValueError, match="differ from the signed archive"):
        stock._exact_external_bags(subset, archived, 3)
    with pytest.raises(ValueError, match="unsupported stock"):
        stock.open_stock(None, None, None, "physics-v5", "unknown")


def test_plateau_stock_veto_requires_excluded_physical_copies_and_disjoint_families():
    fit = pl.DataFrame({"qid": [1], "metric_key": ["AAA"], "group": ["a"], "family": ["f1"]})
    safe = pl.DataFrame({"qid": [2], "metric_key": ["BBB"], "group": ["b"], "family": ["f2"]})
    scans, copy, fit_scans = np.array([3, 4]), np.array([3, 4, 5]), np.array([1, 2])
    stock._plateau_veto(fit, safe, scans, copy, fit_scans)
    for role in fit.columns:
        with pytest.raises(ValueError, match="overlaps stock fit"):
            stock._plateau_veto(fit, safe.with_columns(fit[role]), scans, copy, fit_scans)
    with pytest.raises(ValueError, match="overlaps stock fit"):
        stock._plateau_veto(fit, safe, scans, copy, np.array([1, 3]))
    with pytest.raises(ValueError, match="overlaps stock fit"):
        stock._plateau_veto(fit, safe, scans, np.array([3, 5]), fit_scans)


def test_candidate_null_layout_allows_shared_donors_but_requires_exact_candidate_qids():
    physical = pl.DataFrame({"null_scan": [0, 1], "source_scan": [7, 7], "precursor_shift": [0., 1.5]})
    bags = pl.DataFrame({"qid": [20, 22], "spectra": [[0, 1], [0]]})
    owners = bags.select("qid")
    slate = owners.with_columns(metric_key=pl.lit("A" * 14), isomer_row=pl.Series([5, 7]))
    stock._null_layout(physical, bags, owners, slate)
    with pytest.raises(ValueError, match="ordered keys"):
        stock._null_layout(physical, bags, owners, slate.reverse())
    with pytest.raises(ValueError, match="consume all virtual scans"):
        stock._null_layout(physical, bags.with_columns(spectra=pl.lit([0])), owners, slate)
    with pytest.raises(ValueError, match="distinct rows"):
        stock._null_layout(physical, bags.with_columns(spectra=pl.lit([0, 1, 1])), owners, slate)
    with pytest.raises(ValueError, match="physical scan ordinals or transform"):
        stock._null_layout(physical.with_columns(precursor_shift=pl.lit(0.)), bags, owners, slate)


def test_candidate_null_prefers_same_formula_without_own_key_or_copy_repeats():
    from casmi.chem import formula_mass, parse_adduct, parse_formula
    from scripts.specworld.union_candidate_null import _choices

    adduct = "[M+H]+"
    formula = "C2H6O"
    target_mz = parse_adduct(adduct).ion_mz(formula_mass(parse_formula(formula)))
    donors = pl.DataFrame({
        "mol_id": [10, 11, 12, 13, 14, 15, 16],
        "scan": [100, 101, 102, 103, 104, 105, 106],
        "metric_key": ["own", "other", "copy", "near", "negative", "far", "wrong-adduct"],
        "copy_root": [10, 11, 11, 13, 14, 15, 16],
        "formula": [formula] * 3 + ["C2H4O"] * 3 + [formula],
        "adduct": [adduct] * 6 + ["[M-H]-"],
        "precursor_mz": [target_mz] * 3 + [target_mz - 1., target_mz + 1., target_mz - 3., target_mz],
        "min_mz": [5.] * 4 + [.5, 5., 5.],
    })
    target = pl.DataFrame({"qid": [1], "formula": [formula], "metric_key": ["own"], "adduct": [adduct]})
    chosen = _choices(target, donors)
    assert chosen["source_scan"][0] in (101, 102)
    assert chosen.select("same_formula", "precursor_shift").rows() == [(True, 0.), (False, 1.)]
    assert chosen["source_scan"][1] == 103


def test_native_candidate_null_moves_precursor_and_products_and_rebuilds_peak_features(monkeypatch):
    import casmi.spectra
    from casmi.forward.data import peak_features

    mz = np.array([5., 9., 16.])
    intensity = np.array([1., 9., 25.])

    class Raw:
        adducts = casmi.spectra.AdductVocab(["[M+H]+"])
        precursor_mz = np.array([16.])
        ce = np.array([[30., np.nan]], dtype=np.float32)
        adduct_id = lib_id = domain_id = np.array([0])

        def __len__(self):
            return 1

        def peaks(self, i):
            assert i == 0
            return mz, intensity

    monkeypatch.setattr(casmi.spectra, "SpectrumStore", lambda path: Raw())
    scans = np.array([0, 0])
    shifts = np.array([1.5, -.25])
    packed, sidecar = stock._compact_bank(None, scans, ("[M+H]+",), {"sha256": "example"}, shifts)
    np.testing.assert_array_equal(packed.precursor_mz, 16. + shifts)
    for i, shift in enumerate(shifts):
        a, b = packed.off[i:i + 2]
        np.testing.assert_array_equal(packed.mz[a:b], mz + shift)
        np.testing.assert_array_equal(packed.precursor_mz[i] - packed.mz[a:b], 16. - mz)
        np.testing.assert_array_equal(packed.w[a:b], (np.array([1., 3., 5.]) / 9).astype(np.float32))
        np.testing.assert_array_equal(sidecar.features[a:b], peak_features(mz + shift, intensity, 16. + shift))
    np.testing.assert_array_equal(packed.ce, np.repeat(Raw.ce, 2, axis=0))
    with pytest.raises(ValueError, match="product m/z must stay"):
        stock._compact_bank(None, np.array([0]), ("[M+H]+",), {}, np.array([-6.]))


def test_candidate_null_request_requires_exact_bank_slate_and_owner_witnesses(tmp_path):
    from casmi import receipt
    from scripts.specworld.score_union_forward_v4 import _check_candidate_null_request

    roles = ("candidate_null_bank", "slate", "query_owners")
    spec = {}
    for role in roles:
        path = tmp_path / role
        path.write_bytes(b"named physical receipt")
        spec[role] = {"path": path.name, **receipt.file_digest(path)}
    binding = {role: {**spec[role], "path": str(tmp_path / role)} for role in roles}
    _check_candidate_null_request(tmp_path, spec, binding)
    for role in roles:
        invalid = {**spec, role: {**spec[role], "path": "another-signed-path"}}
        with pytest.raises(ValueError, match=f"signed {role} alignment"):
            _check_candidate_null_request(tmp_path, invalid, binding)
