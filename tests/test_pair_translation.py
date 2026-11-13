import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi.chem import (
    ELECTRON,
    MONOISOTOPIC,
    formula_mass,
    metric_key,
    morgan_fingerprints,
    parse_formula,
    tanimoto,
)
from casmi.fragments import atom_mask, fragment, mol_graph
from casmi.generate import exchange
from casmi.studies import pair_translation as pt
from casmi.studies.mmp_reach import HYDROGEN, graph, single_cuts, standardise

M_H = MONOISOTOPIC["H"]


def test_site_cuts_are_the_single_cuts_with_their_atoms():
    mol = Chem.MolFromSmiles("COc1ccccc1O")
    found = pt.site_cuts(mol)
    assert {(s.core, s.sub) for s in found} == {(c.core, c.subs[0]) for c in single_cuts(mol)}
    marker = {(s.core, s.sub): s.marker for s in found}
    assert marker["*Oc1ccccc1O", "*C"] == {0}  # the methyl
    assert marker["*c1ccccc1O", "*OC"] == {0, 1}  # the methoxy
    assert marker["*C", "*Oc1ccccc1O"] == set(range(1, 9))  # the other side of the same bond
    assert marker["*c1ccc(O)c(OC)c1", HYDROGEN] == {4}  # a hydrogen's marker is the atom it sits on
    assert pt.seed_cuts(found) == tuple(dict.fromkeys((c.core, c.subs[0], c.n_core, c.core_formula) for c in single_cuts(mol)))


def test_shifts_label_each_reference_peak():
    mz_b = np.array([100.0, 130.0, 164.0])
    label = pt.shifts(np.array([100.004, 116.0, 150.0, 86.0, 50.0]), mz_b, 14.0)
    # 100 stays; 116 moves to 130; 150 stays? no: 164 = 150 + 14, moved; 86 has 100 = 86 + 14 only; 50 nothing
    assert label.tolist() == [pt.UNSHIFTED, pt.SHIFTED, pt.SHIFTED, pt.SHIFTED, pt.NONE]
    assert pt.shifts(np.array([100.0, 116.0]), np.array([100.0, 116.0, 130.0]), 14.0).tolist() == [pt.UNSHIFTED, pt.BOTH]
    assert pt.shifts(np.array([100.0, 116.0]), mz_b, 0.0).tolist() == [pt.UNSHIFTED, pt.NONE]  # no difference, no shift


def test_pooled_merges_peaks_of_several_spectra():
    one = np.array([[50.0, 10.0], [100.0, 40.0]])
    two = np.array([[100.002, 5.0], [120.0, 5.0]])
    mz, w = pt.pooled([one, two, np.zeros((0, 2))])
    assert np.allclose(mz, [50.0, (100.0 * 1 + 100.002 * 1) / 2, 120.0])
    assert np.allclose(w, np.sqrt([0.25, 1.0, 1.0]))
    assert pt.pooled([])[0].size == 0


def test_explanations_name_the_fragments_of_a_peak():
    mol = Chem.MolFromSmiles("CCO")
    frags = fragment(mol_graph(mol))
    member = atom_mask(frags, 3)
    ethyl = next(i for i in range(len(frags.masses)) if member[i].tolist() == [True, True, False])
    positive = frags.masses[ethyl] + M_H - ELECTRON  # C2H5 + H, protonated: h = 0
    found = pt.explanations(frags.masses, np.array([positive, positive - 2 * M_H, 500.0]), positive=True)
    assert ethyl in found[0] and ethyl in found[1] and found[2].size == 0
    negative = frags.masses[ethyl] - 4 * M_H + ELECTRON  # deprotonated with three hydrogens fewer: h = -3
    assert ethyl in pt.explanations(frags.masses, np.array([negative]), positive=False)[0]
    assert ethyl not in pt.explanations(frags.masses, np.array([negative]), positive=True)[0]


def test_placed_counts_what_is_above_and_tied():
    scores = np.array([3.0, 2.0, 2.0, 1.0, 2.0])
    assert pt.placed(scores, np.array([False, True, False, False, False])) == (1, 3, 1)
    assert pt.placed(scores, np.array([False, True, False, True, True])) == (1, 3, 2)  # the best true entry counts


def test_hit_is_the_chance_a_true_entry_of_a_tied_class_is_in_the_first_k():
    above, tied, true = np.array([1, 0, 30, 0, 0, 2]), np.array([3, 1, 2, 4, 4, 5]), np.array([1, 1, 1, 2, 2, 5])
    assert np.allclose(pt.hit(above, tied, true, 1), [0, 1, 0, 0.5, 0.5, 0])
    assert np.allclose(pt.hit(above, tied, true, 2), [1 / 3, 1, 0, 1 - 1 / 6, 1 - 1 / 6, 0])  # two of four: 1 - C(2,2)/C(4,2)
    assert np.allclose(pt.hit(above, tied, true, 25), [1, 1, 0, 1, 1, 1])
    assert np.isnan(pt.hit(np.array([np.nan]), np.array([1.0]), np.array([1.0]), 1)).all()


def test_one_pairs_are_ordered_towards_a_core_that_is_half_of_the_target():
    singles = pl.DataFrame({
        "id": [1, 2, 3, 4, 1], "core": [7, 7, 7, 9, 9], "sub": ["*C", "*O", "*CCCCCC", "*N", "*F"],
        "n_core": [5, 5, 5, 3, 3], "n_sub": [1, 1, 6, 1, 1], "vocab": [False, True, True, True, True],
    }, schema={**pt.SINGLE, "vocab": pl.Boolean})
    keys = pl.DataFrame({"id": [1, 2, 3, 4], "key": ["A", "B", "C", "A"]}, schema={"id": pl.UInt32, "key": pl.String})
    found = pt.one_pairs(singles, keys, parts=2)
    # 3's core is under half of it, so it is a reference only; 1 and 4 share a core but are one structure
    assert found.drop("share").rows() == [(1, 2, True, 1), (2, 1, False, 1), (3, 1, False, 6), (3, 2, True, 6)]
    assert np.allclose(found["share"], 5 / 6)  # the shared core's part of the target
    assert pt.join_size(singles, pl.col("n_core") >= pl.col("n_sub")) == 2 * 3 + 2 * 2


def test_two_pairs_share_a_core_under_two_marks():
    doubles = pl.DataFrame({"id": [1, 2, 3, 3, 4], "core": [5, 5, 5, 6, 6]}, schema=pt.DOUBLE)
    keys = pl.DataFrame({"id": [1, 2, 3, 4], "key": ["A", "B", "C", "C"]}, schema={"id": pl.UInt32, "key": pl.String})
    assert pt.two_pairs(doubles, keys, parts=3).rows() == [(1, 2), (1, 3), (2, 3)]


def test_band_counts_agree_with_all_pairs():
    smiles = ["CCO", "CCN", "CCCO", "c1ccccc1O", "c1ccccc1N", "CCCCO", "OCCO"]
    fp = morgan_fingerprints(smiles)
    sim = tanimoto(fp, fp)
    np.fill_diagonal(sim, -1)
    counts = pt.band_counts(fp, np.array([0, 3, 6]), threads=2)
    for row, anchor in zip(counts, (0, 3, 6), strict=True):
        edges = [*pt.BANDS, 1.01]
        assert row.tolist() == [int(((sim[anchor] >= lo) & (sim[anchor] < hi)).sum()) for lo, hi in zip(edges, edges[1:], strict=False)]
    assert pt.band(np.array([0.39, 0.4, 0.75, 1.0], np.float32)).tolist() == [-1, 0, 3, 5]


def test_peak_shifts_place_the_edited_site_first():
    # N-acetyltyramine and its O-methyl ether. The ring fragment moves by CH2, the acetamide fragment stays: the
    # methyl is on an atom of the ring fragment, and not on the acetyl or the nitrogen.
    a, b = standardise("CC(=O)NCCc1ccc(O)cc1")[0], standardise("CC(=O)NCCc1ccc(OC)cc1")[0]
    mol = Chem.MolFromSmiles(a)
    order = {atom.GetIdx(): atom for atom in mol.GetAtoms()}
    ring = {i for i, atom in order.items() if atom.GetIsAromatic()}
    oxygen = next(i for i, atom in order.items() if atom.GetSymbol() == "O" and atom.GetTotalNumHs() == 1)
    benzylic = next(n.GetIdx() for i in ring for n in order[i].GetNeighbors() if n.GetSymbol() == "C" and not n.GetIsAromatic())
    nitrogen = next(i for i, atom in order.items() if atom.GetSymbol() == "N")
    acyl = {n.GetIdx() for n in order[nitrogen].GetNeighbors() if not n.GetTotalNumHs()}
    acetamide = {nitrogen, *acyl, *(n.GetIdx() for i in acyl for n in order[i].GetNeighbors())}
    frags = fragment(mol_graph(mol))
    member = atom_mask(frags, mol.GetNumAtoms())

    def ion(atoms: set[int]) -> float:
        return next(frags.masses[i] for i in range(len(frags.masses)) if set(np.flatnonzero(member[i])) == atoms) + M_H - ELECTRON

    delta = formula_mass(parse_formula("CH2"))
    mz_a = np.array(sorted([ion(acetamide), ion(ring | {oxygen, benzylic})]))
    vocab = {"CH3": [("*C", 1, 10)]}
    row = pt.localise_pair(mol, (mz_a, np.ones(2)), (np.array([mz_a[0], mz_a[1] + delta]), np.ones(2)), delta, True,
                           exchange.normal("C11H15NO2"), graph(b), metric_key(b), vocab, np.random.default_rng(0))
    assert row["status"] == "scored" and (row["used_unshifted"], row["used_shifted"]) == (1, 1)
    assert (row["old_heavy"], row["new_heavy"], row["true_sites"]) == (0, 1, 1)
    assert row["products"] == row["sites"] == 7  # methyl, N, two chain CH2, two ring CH (by symmetry), O
    # first with the benzylic carbon, which every reading of the moved peak holds too; a ring CH is missing from
    # the readings that take the next chain carbon in its place (the same mass with a hydrogen fewer)
    assert (row["above"], row["tied"], row["site_above"], row["site_tied"], row["site_true"]) == (0, 2, 0, 2, 1)
    # without the target's moved peak, the peak that stays only rules out what its readings hold: the acetyl, the
    # nitrogen and in part the chain carbon next to it, leaving the oxygen tied with the benzylic and ring carbons
    still = pt.localise_pair(mol, (mz_a, np.ones(2)), (mz_a[:1], np.ones(1)), delta, True, exchange.normal("C11H15NO2"), graph(b),
                             metric_key(b), vocab, np.random.default_rng(0))
    assert (still["used_unshifted"], still["used_shifted"], still["above"], still["tied"]) == (1, 0, 0, 4)
    # the peak that stays says nothing about the sites of the moved peak's readings; alone, the moved peak ties
    # the oxygen with the benzylic carbon as before, and no moved peak ties every site
    assert (row["moved_above"], row["moved_tied"], still["moved_above"], still["moved_tied"]) == (0, 2, 0, 7)
    assert row["against"] == 0
    # bonds from the first cores to the true one: the oxygen itself and the benzylic carbon five bonds off
    assert (row["distance"], row["true"], row["true_products"]) == (2.5, 1, 1)
    assert row["chance_distance"] > row["distance"]
    # the reference alone calls both peaks unshifted: first is the acetyl's methyl, which the fewest readings
    # hold, nine bonds from the oxygen, and the oxygen comes after three cores
    assert (row["ref_above"], row["ref_site_above"], row["ref_distance"]) == (3, 3, 9.0)
    # with nothing of the target's spectrum, every explained peak of the reference unshifted: here the same two
    assert all(row[f"free_{f}"] == row[f"ref_{f}"] for f in ("above", "tied", "true", "distance"))
    assert all(still[f"free_{f}"] == row[f"free_{f}"] for f in ("above", "tied", "true", "distance"))
    # a peak that stays is not held against a hydrogen's site: the truth stays in the first class
    assert (row["aware_above"], row["aware_tied"]) == (0, 2)
    # every product's own fragments explain both of the target's peaks (a methyl anywhere keeps both masses), so
    # the judge alone ties them all and with the site score it is the site score
    assert row["judge_truth"] == row["judge_best"] == 1.0
    assert (row["judge_only_above"], row["judge_only_tied"], row["judge_above"], row["judge_tied"]) == (0, 7, 0, 2)
    assert pt.localise_pair(mol, (mz_a, np.ones(2)), (mz_a, np.ones(2)), delta, True, "C30H40", graph(b), metric_key(b), vocab,
                            np.random.default_rng(0))["status"] == "not made"


def test_covered_is_the_share_of_the_target_at_the_reference_peaks():
    peaks_b = np.array([100.0, 130.0, 164.0, 200.0]), np.array([1.0, 2.0, 3.0, 4.0])
    assert pt.covered(peaks_b, np.array([100.004, 116.0, 150.0]), 14.0) == (0.1, 0.5, 0.6)
    assert pt.covered(peaks_b, np.array([100.0, 116.0]), 0.0) == (0.1, 0.0, 0.1)
    assert pt.covered(peaks_b, np.zeros(0), 14.0) == (0.0, 0.0, 0.0)
    # agreement: the reference says 1 at 100 and 2 at 130 (its 116, moved); 164 and 200 it does not have
    said = pt.agreement(peaks_b, (np.array([100.004, 116.0]), np.array([1.0, 2.0])), 14.0)
    assert np.isclose(said, (1 * 1 + 2 * 2) / (np.sqrt(30) * np.sqrt(5)))
    # one reference peak may speak for two target peaks; the cosine stays one at most
    assert pt.agreement((np.array([100.0, 114.0]), np.ones(2)), (np.array([100.0]), np.ones(1)), 14.0) == pytest.approx(1.0)
    assert pt.agreement(peaks_b, peaks_b, 0.0) == pytest.approx(1.0) and pt.agreement(peaks_b, (np.zeros(0), np.zeros(0)), 1.0) == 0.0


def test_explained_share_is_the_weight_at_a_structure_s_fragments():
    mol = Chem.MolFromSmiles("CCO")
    frags = fragment(mol_graph(mol))
    ion = frags.masses[0] + M_H - ELECTRON
    assert pt.explained_share("CCO", (np.array([ion, 500.0]), np.array([1.0, 3.0])), True) == 0.25
    assert np.isnan(pt.explained_share("CCO", (np.zeros(0), np.zeros(0)), True))


def test_decoys_are_unrelated_references_of_the_mode_and_mass():
    tasks = pl.DataFrame({"a": [1, 2, 3, 3, 4, 5, 6], "b": [10, 11, 12, 13, 14, 15, 11], "positive": [True, True, True, True, False, True, True],
                          "formula_a": ["C10H22", "C10H20", "C20H42", "C20H42", "C10H22", "C40H82", "C10H18"],
                          "rows_a": [[1], [2], [3], [3], [5], [6], [7]]}, schema_overrides={"a": pl.UInt32, "b": pl.UInt32})
    none = pl.DataFrame(schema={"a": pl.UInt32, "b": pl.UInt32})
    found = pt.with_decoys(tasks, none.vstack(pl.DataFrame({"a": [2], "b": [10]}, schema=none.schema)))
    # 1's decoy is 6, as 2 is related to its target; 2 and 6 share a target, so each has 1; 3 has only itself
    # near its mass, the negative task and the heavy one nothing
    assert found["rows_decoy"].to_list() == [[7], [1], None, None, None, None, [1]]
    assert found["formula_decoy"].to_list() == ["C10H18", "C10H22", None, None, None, None, "C10H22"]
    assert found.drop("rows_decoy", "formula_decoy").equals(tasks)
    assert set(pt.with_decoys(tasks, none)["rows_decoy"].to_list()[0]) <= {2, 7}


def test_with_hits_reads_the_places():
    rows = pl.DataFrame({name: [None] for name in pt.LOCALISED}, schema=pt.LOCALISED).with_columns(
        products=pl.lit(4, pl.UInt32), true_products=pl.lit(2, pl.UInt32), order=pl.lit(1, pl.UInt32),
        above=pl.lit(0, pl.UInt32), tied=pl.lit(2, pl.UInt32), true=pl.lit(1, pl.UInt32), status=pl.lit("scored"), b=pl.lit(7, pl.UInt32))
    found = pt.with_hits(rows).row(0, named=True)
    assert (found["top1"], found["top5"], found["chance_top1"], found["order_top1"], found["order_top5"]) == pytest.approx((0.5, 1.0, 0.5, 0.0, 1.0))
    assert found["perm_top1"] is None and found["judge_only_top1"] is None and found["judged_chance_top1"] is None
    assert pt.contrast_table(pt.with_hits(rows), 1).filter(first="top1", second="order_top1").row(0, named=True)["mean_difference"] == 0.5
