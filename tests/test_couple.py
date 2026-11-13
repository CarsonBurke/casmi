import numpy as np
import polars as pl
import pytest

import casmi.generate.couple as cp
from casmi.chem import metric_key


@pytest.fixture
def private_caches(monkeypatch, tmp_path):
    for name in ("HYDROLYSIS_CACHE", "SITES_CACHE", "COUPLE_CACHE", "PART_CACHE"):
        monkeypatch.setattr(cp, name, tmp_path / name)
    from casmi.generate import pipeline
    monkeypatch.setattr(pipeline, "IDENTITY_CACHE", tmp_path / "identities")


@pytest.mark.parametrize("smiles", [
    "O=C(C1CCCN1C(=O)Cc1ccccc1)N1CCN(c2ncc(Cl)cc2Cl)CC1",  # two amides, one with a symmetric piperazine
    "Cc1nc(CCCC(=O)N2CCCC2C(=O)O)cs1",
    "OCC1OC(Oc2ccccc2)C(O)C(O)C1O",  # phenyl glycoside
    "CCOC(C)=O",
    "O=C(O)c1ccccc1C(=O)n1ccc2ccccc21",  # N-acyl indole: the aromatic [nH] takes the H back
    "CC[C@H](C)C(=O)O[C@@H]1CCCC1",  # stereo is dropped
])
def test_every_cut_recouples_to_its_molecule(smiles):
    cuts = cp.hydrolyse(smiles)
    assert cuts
    for kind, e, e_site, n, n_site in cuts:
        assert e_site in cp.role_sites(e, "glycosyl" if kind == "acetal" else "acid")
        assert metric_key(cp.couple(e, e_site, n, n_site)) == metric_key(smiles)


def test_ring_bonds_are_not_cut():
    assert cp.hydrolyse("O=C1CCCCN1") == []  # lactam
    assert cp.hydrolyse("O=C1CCCCO1") == []  # lactone
    # a glycoside's ring oxygen bond is not an acetal cut; only the glycosidic bond is
    assert [c[0] for c in cp.hydrolyse("COC1OC(CO)C(O)C(O)C1O")] == ["acetal"]


def test_role_sites_are_symmetry_classes():
    assert len(cp.role_sites("NC1CCNCC1", "amine")) == 2  # ring NH and the primary amine
    assert len(cp.role_sites("C1CNCCN1", "amine")) == 1  # piperazine's two NH are one class
    assert cp.role_sites("CC(=O)NC1CCNCC1", "amine") == cp.role_sites("CC(=O)NC1CCNCC1", "amine")[:1]  # amide N is no site
    assert len(cp.role_sites("OC(=O)CC(=O)O", "acid")) == 1
    assert cp.role_sites("CC(=O)O", "alcohol") == []  # an acid OH is no alcohol


def test_couple_refuses_sites_that_cannot_react():
    acid_site = cp.role_sites("CC(=O)O", "acid")[0]
    tertiary = Chem_rank("CN(C)C", 1)
    assert cp.couple("CC(=O)O", acid_site, "CN(C)C", tertiary) is None


def Chem_rank(smiles, atom):
    from rdkit import Chem
    return int(Chem.CanonicalRankAtoms(Chem.MolFromSmiles(smiles), breakTies=False)[atom])


def test_packing_round_trips_and_flags_out_of_range():
    vecs = cp.formula_vectors(["C8H9NO", "C2H4O2", "CH4O"]).astype(np.int64)
    p = cp.Packing.fit(vecs)
    keys = p.pack(vecs)
    assert len(set(keys.tolist())) == 3 and (keys >= 0).all()
    assert p.pack(vecs - 20)[0] == -1  # negative counts
    assert p.pack(vecs * 3)[0] == -1  # beyond every part


def spectra(mz, precursor, sign=1.0):
    mz = np.sort(np.asarray(mz, np.float64))
    return cp.QuerySpectra([mz], [np.ones(len(mz), np.float32)], np.array([precursor]), np.array([sign]),
                           np.array([20.0]), np.array([0.003]))


def test_peak_evidence_counts_ions_and_complementary_losses():
    acetic = 60.021129
    acylium = acetic - cp.M_H2O + cp.PROTON  # 43.018
    n, rel = cp.peak_evidence(np.array([acetic, 100.0]), spectra([acylium, 150.0], 200.0))
    assert n.tolist() == [1, 0] and rel[0] == 1.0
    # the precursor minus the part is a fragment too; values above precursor - 1.5 are not
    n, _ = cp.peak_evidence(np.array([acetic]), spectra([200.0 - acetic], 200.0))
    assert n[0] == 1
    n, _ = cp.peak_evidence(np.array([1.0]), spectra([199.0], 200.0))
    assert n[0] == 0


SOURCES = pl.DataFrame({
    "smiles": ["CC(=O)Nc1ccccc1", "CCC(=O)Nc1ccccc1", "CC(=O)NC1CCNCC1", "CCC(=O)OC", "OCC1OC(Oc2ccccc2)C(O)C(O)C1O"],
    "key": [None] * 5,
    "formula": ["C8H9NO", "C9H11NO", "C7H14N2O", "C4H8O2", "C12H16O6"],
    "origin": ["e180", "e180", "e180", "e180", "np"]})


def test_index_join_and_products(private_caches):
    index = cp.PartsIndex.build(SOURCES, 2)
    parts = set(index.parts["smiles"].to_list())
    assert {"CC(=O)O", "CCC(=O)O", "Nc1ccccc1", "NC1CCNCC1", "CO", "Oc1ccccc1"} <= parts
    # 4-aminopiperidine is attested at its primary amine; the ring NH is an enumerated, unattested site
    amine = index.units.join(index.parts, on="part").filter((pl.col("smiles") == "NC1CCNCC1") & (pl.col("role") == cp.ROLE["amine"]))
    assert sorted(amine["attested"].to_list()) == [False, True]
    joiner = cp.Joiner(index)
    # propanoyl-4-aminopiperidine (C8H16N2O): propanoic acid (from two sources) + the amine, at either N
    target = cp.formula_vectors(["C8H16N2O"])
    pairs = joiner.query_pairs(target, spectra([], 200.0), require_peak=False)
    prods = cp.products(index, pairs.with_columns(qid=pl.lit(0, pl.UInt32)), 2)
    keys = {metric_key(s) for s in prods["smiles"].to_list()}
    assert keys == {metric_key("CCC(=O)NC1CCNCC1"), metric_key("CCC(=O)N1CCC(N)CC1")}
    assert set(prods["kind"].to_list()) == {"amide"}
    # every product has the target formula
    assert set(prods["formula"].to_list()) == {"C8H16N2O"}
    # the peak filter needs a diagnostic of one part; with none observed nothing is left
    assert joiner.query_pairs(target, spectra([300.0], 400.0)).height == 0
    acylium = 74.036779 - cp.M_H2O + cp.PROTON
    assert joiner.query_pairs(target, spectra([acylium], 200.0)).height == pairs.height
    # per-structure rows: one per ik14, with the attested route first
    s = cp.per_structure(prods)
    assert s.height == 2 and s["routes"].sum() == prods.height


def test_withholding_removes_parts_only_the_truth_contributes(private_caches):
    index = cp.PartsIndex.build(SOURCES, 2)
    joiner = cp.Joiner(index)
    target = cp.formula_vectors(["C8H16N2O"])
    src = index.sources.with_row_index("i")
    only_amine = src.filter(pl.col("smiles") == "CC(=O)NC1CCNCC1")["src"].to_numpy()
    assert joiner.query_pairs(target, spectra([], 200.0), only_amine, require_peak=False).height == 0
    # propanoic acid has a second source: withholding one leaves the pair, with its support corrected
    one_acid = src.filter(pl.col("smiles") == "CCC(=O)Nc1ccccc1")["src"].to_numpy()
    p = joiner.query_pairs(target, spectra([], 200.0), one_acid, require_peak=False)
    assert p.height == 2 and set(p["e_support"].to_list()) == {1}


def test_withheld_sources_follow_the_class_rule(private_caches):
    index = cp.PartsIndex.build(SOURCES, 2)
    truth = "CC(=O)Nc1ccccc1"
    k = metric_key(truth)
    e180_record = index.sources.filter(pl.col("smiles") == truth)["src"].to_list()
    keys = {s: metric_key(s) for s in index.sources["smiles"].to_list()}
    assert cp.withheld_sources(index, cp.Withheld(k, truth, "C8H9NO", "C1"), keys).tolist() == []
    assert cp.withheld_sources(index, cp.Withheld(k, truth, "C8H9NO", "C2"), keys).tolist() == e180_record


def test_c3_withholds_database_derivatives_that_carry_the_truths_parts(private_caches):
    # 4-acetoxyphenol (C3) and a database glucoside of it: the glucoside's ester cut contributes acetic acid, one
    # of the truth's own parts, so it is withheld; an unrelated database acid is not.
    truth = "CC(=O)Oc1ccc(O)cc1"
    sources = pl.DataFrame({"smiles": ["CC(=O)Oc1ccc(OC2OC(CO)C(O)C(O)C2O)cc1", "CC(=O)OCCc1ccccc1"],
                            "key": [None] * 2, "formula": ["C14H18O8", "C10H12O2"], "origin": ["np", "np"]})
    index = cp.PartsIndex.build(sources, 2)
    w = cp.Withheld(metric_key(truth), truth, "C8H8O3", "C3")
    assert cp.withheld_sources(index, w, {}).tolist() == [0]
    assert cp.withheld_sources(index, cp.Withheld(w.key, truth, "C8H8O3", "C2"), {}).tolist() == []


def test_a_site_only_the_withheld_truth_attests_is_not_joined(private_caches):
    # The urea N of the truth's amide cut is no enumerated amine site; another source carries the same part
    # (1-ethylurea) as an amine at its other N. Withholding the truth must not leave its own site joinable.
    sources = pl.DataFrame({"smiles": ["CC(=O)NC(=O)NCC", "CCN(C(C)=O)C(N)=O"], "key": [None] * 2,
                            "formula": ["C5H10N2O2"] * 2, "origin": ["e180"] * 2})
    index = cp.PartsIndex.build(sources, 2)
    joiner = cp.Joiner(index)
    target = cp.formula_vectors(["C5H10N2O2"])
    truth = index.sources.filter(pl.col("smiles") == "CC(=O)NC(=O)NCC")["src"].to_numpy()
    prods = cp.products(index, joiner.query_pairs(target, spectra([], 200.0), truth, require_peak=False)
                        .with_columns(qid=pl.lit(0, pl.UInt32)), 2)
    assert metric_key("CC(=O)NC(=O)NCC") not in {metric_key(s) for s in prods["smiles"].to_list()}
