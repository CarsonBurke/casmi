from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import casmi.generate.partspec as ps
from casmi.chem import ELECTRON, metric_key


@pytest.mark.parametrize("smiles", [
    "CC(C)Cc1ccc(cc1)C(C)C(=O)NCc1ccncc1",
    "O=C(C1CCCN1C(=O)Cc1ccccc1)N1CCN(c2ncc(Cl)cc2Cl)CC1",
    "CC[C@H](C)C(=O)O[C@@H]1CCCC1",  # stereo is dropped
    "O=S(=O)(NCCc1ccccc1)c1ccc(Cl)cc1",  # sulfonamide: not a hydrolytic cut in casmi.generate.couple
])
def test_every_cut_recouples_to_its_molecule(smiles):
    cuts = ps.single_bond_cuts(smiles)
    assert cuts
    for a, _, a_mass, b, _, b_mass in cuts:
        assert metric_key(ps.couple(a, b)) == metric_key(smiles)
        assert a_mass + b_mass == pytest.approx(ps.ExactMolWt(ps.Chem.MolFromSmiles(smiles)), abs=1e-6)


def test_only_acyclic_single_bonds_with_two_sizeable_sides_are_cut():
    assert ps.single_bond_cuts("O=C1CCCCN1") == []  # ring bonds
    assert ps.single_bond_cuts("CCCC=CCCC") == []  # the double bond is not cut; every single bond leaves a side under 4 atoms
    ends = {frozenset((a_end, b_end)) for _, a_end, _, _, b_end, _ in ps.single_bond_cuts("CCCCOc1ccccc1")}
    assert ends == {frozenset(("C", "O")), frozenset(("O", "c"))}  # both ether bonds; aromatic ends are lower case


def test_energy_class():
    nan = np.nan
    assert ps.energy_class(np.array([20.0, nan, nan])) == 0
    assert ps.energy_class(np.array([60.0, nan, nan])) == 2
    assert ps.energy_class(np.array([20.0, 40.0, 60.0])) == 3
    assert ps.energy_class(np.array([35.0, nan, nan])) == -1
    assert ps.energy_class(np.array([nan, nan, nan])) == -1


class Store:
    """The slice of SpectrumStore that partspec reads."""

    def __init__(self, spectra):  # (mol_id, ce, {mz: intensity})
        self.mol_id = np.array([s[0] for s in spectra], np.int64)
        self.ce = np.array([[s[1], np.nan] for s in spectra], np.float32)
        self.adduct_id = np.zeros(len(spectra), np.int64)
        self.adducts = SimpleNamespace(names=[ps.ADDUCT], index={ps.ADDUCT: 0})
        self._peaks = [(np.array(list(s[2]), np.float64), np.array(list(s[2].values()), np.float32)) for s in spectra]

    def peaks(self, i):
        return self._peaks[i]


ACYL, ACYL2 = "CC(C)Cc1ccc(cc1)C(C)C(=O)", "O=C(c1ccc(Cl)cc1)"
AMINES = ["NCc1ccncc1", "NCCc1ccccc1", "N1CCCCC1", "NCC1CCCO1", "NCCCCC"]


def part_ion(smiles_with_dummy: str) -> float:
    return ps.ExactMolWt(ps.Chem.MolFromSmiles(smiles_with_dummy)) - ELECTRON


@pytest.fixture
def library():
    """Two acyl parts times five amines; every molecule's spectrum is its acyl cation plus a peak of its own."""
    structures, spectra = [], []
    for i, (acyl, amine) in enumerate((x, y) for x in (ACYL, ACYL2) for y in AMINES):
        smiles = ps.Chem.MolToSmiles(ps.Chem.MolFromSmiles(acyl + amine))
        structures.append((i, smiles))
        acylium = part_ion(acyl + "*")
        spectra.append((i, 20.0, {acylium: 100.0, 50.0 + i: 40.0, acylium + 30.0: 80.0}))
    return pl.DataFrame(structures, schema=["mol_id", "smiles"], orient="row"), Store(spectra)


def test_signature_keeps_what_parents_share_below_the_part_ion(library):
    structures, store = library
    index = ps.PartSpectra.build(structures, store, workers=1)
    acyl = index.part_index[(ps.Chem.MolToSmiles(ps.Chem.MolFromSmiles(ACYL + "*")), "N")]
    assert index.parts["n_parents"][acyl] == len(AMINES)
    bins, values = index.signature(acyl, 0)
    assert bins.tolist() == [round(part_ion(ACYL + "*") / ps.BIN)]  # own peaks are not shared, the +30 is above the ion
    assert values[0] == pytest.approx(1.0)
    assert len(index.signature(acyl, 1)[0]) == 0  # no parent measured at 40 eV


def test_withholding_a_parent_matches_an_index_built_without_it(library, tmp_path):
    structures, store = library
    full = ps.PartSpectra.build(structures, store, workers=1)
    full.save(tmp_path / "index")
    full = ps.PartSpectra.load(tmp_path / "index")
    rest = ps.PartSpectra.build(structures.filter(pl.col("mol_id") != 0), store, workers=1)
    withheld = full.withheld([0])
    for key, part in rest.part_index.items():
        for c in range(len(ps.ENERGIES)):
            a, b = full.signature(full.part_index[key], c, withheld), rest.signature(part, c)
            assert a[0].tolist() == b[0].tolist() and np.allclose(a[1], b[1])


def test_join_finds_the_withheld_molecule_and_ranks_it_first(library):
    structures, store = library
    index = ps.PartSpectra.build(structures, store, workers=1)
    truth = structures.row(0, named=True)
    query = ps.Query.of(store, [0])
    mass = ps.ExactMolWt(ps.Chem.MolFromSmiles(truth["smiles"]))
    short = index.products(index.shortlist(query, [mass], withheld=index.withheld([0])))
    assert short.height >= 1
    assert metric_key(short["smiles"][0]) == metric_key(truth["smiles"])
    assert short["partspec"][0] > 0.5
    # the other acyl's amide with the same amine has another mass: not joined
    assert all(metric_key(s) != metric_key(structures["smiles"][5]) for s in short["smiles"])


def test_bound_equals_composed_cosine_for_disjoint_signatures():
    vec = np.zeros(ps.N_BINS, np.float32)
    vec[[10, 20, 30]] = [0.6, 0.0, 0.8]
    a = (np.array([10, 20]), np.array([1.0, 0.5], np.float32))
    b = (np.array([30]), np.array([0.7], np.float32))
    dot = [float((s[1] * vec[s[0]]).sum()) for s in (a, b)]
    norm = [float(np.linalg.norm(s[1])) for s in (a, b)]
    bound = ps.pair_bound(np.array([dot[0]]), np.array([norm[0]]), np.array([dot[1]]), np.array([norm[1]]))
    assert bound[0] == pytest.approx(ps.composed_cosine([a, b], vec))


def test_score_smiles_is_zero_without_an_indexed_cut(library):
    structures, store = library
    index = ps.PartSpectra.build(structures, store, workers=1)
    query = ps.Query.of(store, [0])
    scores = index.score_smiles(query, [structures["smiles"][0], "CCCCCCCCCCCC", "not a smiles"])
    assert scores[0] > 0.5 and scores[1] == 0 and scores[2] == 0
    # with its own molecule withheld the amine part is an orphan only if no other parent carries it
    withheld = index.withheld([0])
    assert index.score_smiles(query, [structures["smiles"][0]], withheld)[0] > 0.5
