import argparse
import json
import random

import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi.chem import metric_key
from casmi.studies import mmp_reach
from casmi.studies.mmp_reach import (
    HYDROGEN,
    Cut,
    _double_cores,
    _doubles,
    _hashes,
    _rebuilt,
    _want,
    couple,
    cut,
    cut_tables,
    double_sites,
    emitted,
    exchange_by_key,
    graph,
    marked_core,
    one_exchange,
    own_counts,
    rebuild,
    seal,
    single_cuts,
    sites,
    standardise,
    vocabulary,
    world_digest,
    world_tables,
)

MOLECULES = (
    "COc1ccc(CC(=O)O)cc1O",  # aromatic ring, ether, acid
    "CC(=O)Nc1ccc(O)cc1",  # amide
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # N-methyls on an aromatic system
    "c1ccc2[nH]ccc2c1",  # aromatic N-H
    "C[N+](C)(C)CCO",  # charged, no H on the nitrogen
    "CC[NH2+]CCc1ccccc1",  # charged, explicit H
    "OCC1OC(Oc2ccccc2)C(O)C(O)C1O",  # glycoside
    "CC(C)=CCc1c(O)cc(O)c2c1OC(c1ccc(O)cc1)CC2=O",  # prenylated flavanone
)


def canonical(smiles: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def test_standardise_is_the_metric_form():
    for smiles in ("C[C@H](N)C(=O)O", "Oc1ccccn1", "CC(=O)CC(C)=O", "OC(=CC(C)=O)C"):
        form, key = standardise(smiles)
        assert key == metric_key(smiles) == metric_key(form)
        assert "@" not in form
    # Two drawings of one molecule are cut as the same structure.
    assert standardise("Oc1ccccn1") == standardise("O=c1cccc[nH]1")
    assert standardise("not a molecule") is None
    assert standardise("CC(=O)[O-].[Na+]") is None


def test_sites_are_acyclic_single_bonds_and_hydrogen_bearing_atoms():
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1")
    bonds, hydrogens = sites(mol)
    ends = {frozenset((mol.GetBondWithIdx(b).GetBeginAtomIdx(), mol.GetBondWithIdx(b).GetEndAtomIdx())) for b in bonds}
    assert ends == {frozenset((0, 1)), frozenset((1, 3)), frozenset((3, 4))}  # not C=O, not the ring
    assert hydrogens == [0, 5, 6, 7, 8, 9]


def test_single_cut_gives_both_readings_with_sizes_and_formulas():
    mol = Chem.MolFromSmiles("COc1ccccc1")
    bond = mol.GetBondBetweenAtoms(0, 1).GetIdx()
    assert set(cut(mol, bonds=(bond,))) == {
        Cut("*Oc1ccccc1", ("*C",), 7, (1,), "C6H5O", ("CH3",)),
        Cut("*C", ("*Oc1ccccc1",), 1, (7,), "CH3", ("C6H5O",)),
    }
    assert cut(mol, hydrogens=(0,)) == [Cut("*COc1ccccc1", (HYDROGEN,), 8, (0,), "C7H7O", ("H",))]


def test_hydrogen_cuts_merge_equivalent_atoms_and_keep_distinct_ones():
    cuts = single_cuts(Chem.MolFromSmiles("Cc1ccccc1"))
    assert sorted(c.core for c in cuts if c.subs == (HYDROGEN,)) == sorted(
        canonical(s) for s in ("*Cc1ccccc1", "*c1ccccc1C", "*c1cccc(C)c1", "*c1ccc(C)cc1"))


@pytest.mark.parametrize("smiles", MOLECULES)
def test_every_cut_couples_back_to_the_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    cuts = single_cuts(mol)
    assert cuts
    for c in cuts:
        assert couple(c.core, c.subs) == canonical(smiles)
        assert c.n_core + sum(c.n_subs) == mol.GetNumHeavyAtoms()
    n = 0
    for bonds, hydrogens, atoms in double_sites(mol):
        (c,) = cut(mol, bonds, hydrogens)
        assert c.n_core == len(atoms) and c.core.count("*") == 2
        assert c.core == marked_core(mol, bonds, hydrogens, next(iter(atoms)))
        assert canonical(smiles) in (couple(c.core, c.subs), couple(c.core, c.subs[::-1]))
        n += 1
    assert n


@pytest.mark.parametrize("smiles", MOLECULES)
def test_cuts_do_not_depend_on_atom_order(smiles):
    mol = Chem.MolFromSmiles(smiles)
    order = list(range(mol.GetNumAtoms()))
    random.Random(0).shuffle(order)
    shuffled = Chem.RenumberAtoms(mol, order)
    assert set(single_cuts(shuffled)) == set(single_cuts(mol))

    def doubles(m):
        return {(c.core, tuple(sorted(c.subs))) for b, h, _ in double_sites(m) for c in cut(m, b, h)}

    assert doubles(shuffled) == doubles(mol)


def test_two_hydrogens_of_one_atom_are_two_marks():
    mol = Chem.MolFromSmiles("CO")
    marked = {marked_core(mol, b, h, 0) for b, h, _ in double_sites(mol)}
    assert canonical("*C(*)O") in marked and canonical("*CO*") in marked
    assert all(h != (1, 1) for _, h, _ in double_sites(mol))  # the hydroxyl has one


def test_couple_rejects_mismatched_marks():
    assert couple("*c1ccccc1", ("*C", "*O")) is None
    assert couple("*c1ccccc1", ("CC",)) is None
    assert couple("*c1ccccc1", (HYDROGEN,)) == "c1ccccc1"
    assert couple("*c1ccc(*)cc1", ("*O", "*C")) == canonical("Cc1ccc(O)cc1")


def test_graph_is_shared_by_tautomers_and_keeps_the_mark():
    assert graph("Oc1ccccn1") == graph("O=c1cccc[nH]1")
    assert graph("*Oc1ccccn1") != graph("*n1ccccc1=O")
    assert graph("*c1ccccc1") != graph("c1ccccc1")


def test_generator_rebuilds_from_the_seeds_own_form():
    anisole, phenol = "COc1ccccc1", "Oc1ccccc1"

    def rebuilt(seed, sub, need, truth):
        return _rebuilt((seed, sub, need, metric_key(truth)))

    assert rebuilt(phenol, "*C", "C6H5O", anisole)  # added
    assert rebuilt(anisole, HYDROGEN, "C6H5O", phenol)  # removed
    assert rebuilt("CCOc1ccccc1", "*C", "C6H5O", anisole)  # exchanged
    assert not rebuilt(phenol, "*CC", "C6H5O", anisole)  # the wrong product
    assert not rebuilt("c1ccccc1", "*C", "C6H5O", anisole)  # the seed lacks the core
    assert not rebuilt("Cc1ccc(O)cc1", "*C", "C6H5O", "Cc1ccccc1O")  # the group is on another atom
    assert not rebuilt("O=c1cccc[nH]1", "*C", "C5H4NO", "COc1ccccn1")  # the seed's form has no H on the oxygen
    assert rebuilt("O=c1cccc[nH]1", "*C", "C5H4NO", "Cn1ccccc1=O")  # ... and has one on the nitrogen


WORLD = ("Oc1ccccc1", "COc1ccccc1", "CCOc1ccccc1", "Cc1ccc(O)cc1", "O=c1cccc[nH]1", "CCOc1ccccn1", "Cc1c[nH]cn1",
         "CC(C)c1ccccc1", "CCc1ccccc1", "CCCCCCCCc1ccccc1")
SAMPLE = {"anisole": "COc1ccccc1", "o-cresol": "Cc1ccccc1O", "2-methoxypyridine": "COc1ccccn1",
          "1,5-dimethylimidazole": "Cc1cncn1C", "benzene": "c1ccccc1", "2-hydroxypyridine": "Oc1ccccn1",
          "octylphenol": "CCCCCCCCc1ccccc1O"}


def study(out, world: tuple[str, ...], sample: dict[str, str]):
    """`world` indexed under `out` as `index` writes it, and what `reach` finds for `sample` (name -> SMILES) with
    a vocabulary of every substituent: the sample, its cuts and its exchanges, with names and the seeds' SMILES."""
    seeds = pl.DataFrame({"id": range(len(world)), "smiles": world}, schema_overrides={"id": pl.UInt32})
    mols, cuts = cut_tables(seeds, 2)
    (out / "world").mkdir()
    seeds.join(mols, on="id").write_parquet(out / "world/mols-000.parquet")
    cuts.write_parquet(out / "world/cuts-000.parquet")
    seal(out, seeds.height)
    saved = pl.DataFrame({"id": range(len(sample)), "name": sample.keys(), "smiles": sample.values()},
                         schema_overrides={"id": pl.UInt32})
    mols, cuts = cut_tables(saved, 2)
    sample = saved.join(mols, on="id").with_columns(known=pl.col("key").is_in(world_tables(out)[0].collect()["key"].implode()))
    cuts = own_counts(sample, cuts, vocabulary(world_tables(out)[1]), out)
    matches = pl.concat([one_exchange(sample, cuts, out), exchange_by_key(sample, cuts, out, 1, 2)])
    names = sample.select("id", "name")
    return sample, cuts.join(names, on="id"), matches.join(names, on="id").join(seeds.select(seed="id", seed_smiles="smiles"), on="seed")


@pytest.fixture(scope="module")
def exchanges(tmp_path_factory):
    out = tmp_path_factory.mktemp("mmp")
    return out, *study(out, WORLD, SAMPLE)


def found(matches: pl.DataFrame, name: str, kind: str, how: str = "form", min_cores: int = 1) -> set[tuple[str, str]]:
    """(seed, substituent) of a molecule's exchanges of a kind."""
    rows = matches.filter((pl.col("name") == name) & (pl.col("kind") == kind) & (pl.col("how") == how)
                          & (pl.col("cores") >= min_cores))
    return set(rows.select("seed_smiles", "sub").iter_rows())


def test_one_exchange_names_the_kind_and_leaves_out_the_molecule_itself(exchanges):
    _, sample, _, matches = exchanges
    assert sample.filter("known")["name"].to_list() == ["anisole", "2-hydroxypyridine"]  # the latter as its tautomer
    assert found(matches, "anisole", "added") == {("Oc1ccccc1", "*C")}
    assert found(matches, "anisole", "exchanged") == {("CCOc1ccccc1", "*C")}
    assert found(matches, "anisole", "removed") == {("CCOc1ccccc1", HYDROGEN)}  # the ethyl's methyl for an H
    assert ("COc1ccccc1", HYDROGEN) in found(matches, "benzene", "removed")
    assert all(seed != SAMPLE[name] for name, seed in matches.select("name", "seed_smiles").iter_rows())
    assert not matches.filter(pl.col("name") == "2-hydroxypyridine").filter(pl.col("seed_smiles") == "O=c1cccc[nH]1").height
    assert matches.filter(pl.col("kind") != "moved").filter(pl.col("sub") == pl.col("seed_sub")).is_empty()
    # o-Cresol is p-cresol with the methyl (or the hydroxyl) on another atom, anisole with the methyl off the
    # oxygen and on a carbon, and phenol with a methyl added. Ethylbenzene shares the toluene too.
    assert found(matches, "o-cresol", "moved") == {
        ("Cc1ccc(O)cc1", "*C"), ("Cc1ccc(O)cc1", "*O"), ("COc1ccccc1", "*C"), ("CCOc1ccccc1", "*C"),
        ("CCc1ccccc1", "*O"), ("CCCCCCCCc1ccccc1", "*O")}
    assert ("Oc1ccccc1", "*C") in found(matches, "o-cresol", "added")


def test_one_exchange_keeps_at_least_half_of_the_molecule_in_the_core(exchanges):
    _, _, _, matches = exchanges
    # Octylphenol is octylbenzene with a hydroxyl added, but not phenol with an octyl: the phenol is 7 of 15 atoms.
    assert ("CCCCCCCCc1ccccc1", "*O") in found(matches, "octylphenol", "added")
    assert not any(seed == "Oc1ccccc1" for seed, _ in found(matches, "octylphenol", "added"))


def test_own_counts_leave_the_molecule_out_of_the_vocabulary(exchanges):
    out, _, cuts, _ = exchanges
    vocab = dict(vocabulary(world_tables(out)[1]).select("sub", "cores").iter_rows())

    def count(name, sub):
        return cuts.filter((pl.col("name") == name) & (pl.col("sub") == sub))["cores"].unique().to_list()

    # Anisole is the only world molecule with a methyl on *Oc1ccccc1 and a methoxy on *c1ccccc1.
    assert count("anisole", "*C") == [vocab["*C"] - 1] and count("anisole", "*OC") == [0]
    assert count("o-cresol", "*C") == [vocab["*C"]]  # not in the world
    assert count("octylphenol", "*c1ccccc1O") == [0]  # no such world substituent, and no wrap below zero
    assert cuts["cores"].min() == 0 and cuts["cores"].dtype == pl.Int64
    # The count of H falls by the cores only anisole has: each of its own H cuts.
    own = cuts.filter((pl.col("name") == "anisole") & (pl.col("sub") == HYDROGEN))
    assert own["cores"].unique().to_list() == [vocab[HYDROGEN] - own.height]


def test_exchanges_between_tautomers_are_found_by_key(exchanges):
    _, _, _, matches = exchanges
    # The world draws 2-pyridone as the lactam: no core of it has a mark on the oxygen.
    assert not found(matches, "2-methoxypyridine", "added")
    assert found(matches, "2-methoxypyridine", "added", "key") == {("O=c1cccc[nH]1", "*C")}
    assert found(matches, "2-methoxypyridine", "exchanged") == {("CCOc1ccccn1", "*C"), ("CCOc1ccccn1", "*OC")}
    # 4(5)-Methylimidazole is drawn with the H on the far nitrogen.
    assert not found(matches, "1,5-dimethylimidazole", "added")
    assert found(matches, "1,5-dimethylimidazole", "added", "key") == {("Cc1c[nH]cn1", "*C")}
    # 2-Hydroxypyridine is the world's 2-pyridone: only its ethyl ether is a seed, by key.
    assert found(matches, "2-hydroxypyridine", "removed", "key") == {("CCOc1ccccn1", HYDROGEN)}
    # What the forms share is found both ways.
    assert found(matches, "anisole", "added", "key") == found(matches, "anisole", "added")
    assert found(matches, "benzene", "removed", "key") == found(matches, "benzene", "removed")


def test_rebuild_tells_the_additions_a_generator_on_the_seeds_form_makes(exchanges):
    out, sample, cuts, matches = exchanges
    by_key = matches.filter((pl.col("how") == "key") & (pl.col("kind") == "added")).drop("name", "seed_smiles")
    built = rebuild(by_key, sample, cuts.drop("name"), out, 5, 2).join(sample.select("id", "name"), on="id")
    # The seed's own form has no H where the methyl goes: found by key, not made by cutting that form.
    assert dict(built.group_by("name").agg(pl.col("built").any()).iter_rows()) == {
        "2-methoxypyridine": False, "1,5-dimethylimidazole": False, "anisole": True, "o-cresol": True, "octylphenol": True}
    assert built.height == built.select("id", "seed").n_unique()


# (seed, molecule, how the molecule is found from that seed): pairs one substituent apart.
PAIRS = (
    ("Oc1ccccc1", "COc1ccccc1", {"added:form", "added:key", "exchanged:form"}),  # exchanged: a hydroxyl for a methoxy
    ("OC(=O)c1ccccc1", "COC(=O)c1ccccc1", {"added:form", "added:key", "exchanged:form"}),
    ("O=c1cccc[nH]1", "Cn1ccccc1=O", {"added:form", "added:key"}),  # 2-pyridone, on the nitrogen its form has an H on
    ("O=c1cccc[nH]1", "COc1ccccn1", {"added:key"}),  # ... and on the oxygen, where it has none
    ("Cc1c[nH]cn1", "Cc1cn(C)cn1", {"added:form", "added:key"}),
    ("Cc1c[nH]cn1", "Cc1cncn1C", {"added:key"}),  # the other nitrogen of 4(5)-methylimidazole
    ("O=C1CC(C)(C)CC(=O)C1", "COC1=CC(=O)CC(C)(C)C1", {"added:key"}),  # dimedone's enol ether
    ("O=c1cc[nH]c2ccccc12", "COc1ccnc2ccccc12", {"added:key"}),  # 4-quinolone, on the oxygen
    ("Nc1nc2[nH]cnc2c(=O)[nH]1", "Cn1cnc2c(=O)[nH]c(N)nc21", {"added:key"}),  # guanine, 9-methyl
    ("CC(=O)CC(C)=O", "CC(=O)C(C)C(C)=O", {"added:form", "added:key"}),
    ("O=[N+]([O-])c1ccccc1", "Cc1ccc([N+](=O)[O-])cc1", {"added:form", "added:key"}),
    ("C[S+](C)[O-]", "CC[S+](C)[O-]", {"added:form", "added:key", "exchanged:form"}),  # read as CS(C)=O
    ("COc1cc(C=CC(=O)CC(=O)C=Cc2ccc(O)c(OC)c2)ccc1O", "COc1cc(C=CC(=O)CC(=O)C=Cc2ccc(O)cc2)ccc1O",
     {"removed:form", "removed:key", "exchanged:form"}),  # curcumin less a methoxy
    ("CN(C)Cc1ccccc1", "C[N+](C)(C)Cc1ccccc1", {"exchanged:form"}),  # the amine for the ammonium; no methyl onto N
    ("c1ccncc1", "C[n+]1ccccc1", set()),  # the key does not see the charge, the formula does
    ("c1ccncc1", "[O-][n+]1ccccc1", set()),
    ("[2H]c1ccccc1", "Cc1ccccc1", set()),  # an isotope label is not an H to cut at
)


def test_pairs_one_substituent_apart_are_found(tmp_path):
    _, _, matches = study(tmp_path, tuple(p[0] for p in PAIRS), {str(i): p[1] for i, p in enumerate(PAIRS)})
    own = matches.filter(pl.col("seed") == pl.col("id")).select("id", how=pl.col("kind") + ":" + pl.col("how"))
    got = dict(own.group_by("id").agg("how").iter_rows())
    assert [set(got.get(i, ())) for i in range(len(PAIRS))] == [p[2] for p in PAIRS]


def test_two_exchanges_end_to_end(tmp_path):
    world = ("COc1ccc(OC)cc1", "CCCCO")  # the butanol puts an ethyl in the vocabulary
    sample, cuts, matches = study(tmp_path, world, {"diethoxy": "CCOc1ccc(OCC)cc1", "chloro": "CCOc1ccc(Cl)cc1",
                                                    "anisole": "COc1ccccc1"})
    # Only anisole is one exchange from the world (a methoxy off), and it is left out of the search.
    assert set(matches.filter(pl.col("kind") != "moved")["name"]) == {"anisole"}
    reached = pl.col("name") == "anisole"
    sample.with_columns(group=pl.lit("target"), removed=reached, added=pl.lit(False), exchanged=reached).write_parquet(tmp_path / "sample.parquet")
    cuts.write_parquet(tmp_path / "sample_cuts.parquet")
    args = argparse.Namespace(out=tmp_path, workers=2, shards=2, minutes=5, min_cores=1, n_two=10)
    with pytest.raises(RuntimeError, match="not of its index"):
        mmp_reach.pairs(args)
    (tmp_path / "reach.json").write_text(json.dumps({"world": world_digest(tmp_path)}))
    mmp_reach.pairs(args)
    two = pl.read_parquet(tmp_path / "two.parquet").join(sample.select("id", "name"), on="id")
    # Dimethoxybenzene with both methyls made ethyls; the world has no chlorine to put on.
    assert dict(two.select("name", "two_form").iter_rows()) == {"diethoxy": True, "chloro": False}
    assert two.filter(pl.col("name") == "diethoxy")["two_seeds"].item() == 1


def test_world_cores_under_two_marks_are_filtered_to_the_wanted():
    target, seed = "CCOc1ccc(OCC)cc1", "COc1ccc(OC)cc1"
    rows = _doubles((7, target))
    assert all(r[0] == 7 for r in rows)
    core = canonical("*Oc1ccc(O*)cc1")
    assert (7, core, "*CC", "*CC", "C6H4O2") in rows
    assert all(Chem.MolFromSmiles(r[1]).GetNumHeavyAtoms() >= 5 for r in rows)  # at least half of ten atoms
    _want(np.unique(_hashes([core])), frozenset({"C6H4O2"}))
    assert _double_cores((3, seed)) == [(3, core)]
    _want(np.unique(_hashes([core])), frozenset({"C7H6O2"}))  # no core of the seed has this formula
    assert _double_cores((3, seed)) == []
    _want(np.unique(_hashes(["*c1ccc(*)cc1"])), frozenset({"C6H4O2"}))  # the formula, but not the core
    assert _double_cores((3, seed)) == []
    _want(np.unique(_hashes([core])[:0]), frozenset())  # nothing is wanted
    assert _double_cores((3, seed)) == []


def test_vocabulary_counts_distinct_cores_of_at_least_half_the_molecule():
    cuts = pl.DataFrame({"core": ["a", "a", "b", "c"], "sub": ["x", "x", "x", "x"], "n_core": [5, 5, 5, 2],
                         "n_sub": [1, 1, 1, 3], "sub_formula": ["CH3"] * 4})
    assert vocabulary(cuts.lazy()).rows() == [("x", 2, 1, "CH3")]


def test_emitted_products_have_the_formula_and_a_core_of_at_least_half():
    # Cores and substituents are numbered: cores 0 (C6H5O, 7 atoms) and 1 (CH3, 1 atom); substituents 0 = *C,
    # 1 = *N, 2 = *CC, 3 = a seven-atom C6H5O group.
    vocab = {"CH3": [(0, 1, 50)], "H2N": [(1, 1, 9)], "C2H5": [(2, 2, 7)], "C6H5O": [(3, 7, 5)]}
    cuts = [(0, 0, 7, "C6H5O"), (1, 3, 1, "CH3")]
    assert emitted(cuts, vocab, "C7H8O") == {}  # only the seed's own substituents fit, or outweigh the core
    assert emitted(cuts, vocab, "C8H10O") == {(0, 2): 7}
    assert emitted([(0, 2, 7, "C6H5O")], vocab, "C7H8O") == {(0, 0): 50}
    assert emitted(cuts, vocab, "C5H5") == {}  # the core does not fit in the formula
    assert mmp_reach._complement("C7H8O", "C6H5O") == "CH3"


def test_an_index_with_shards_missing_or_added_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="incomplete"):
        world_tables(tmp_path)
    study(tmp_path, WORLD, {"anisole": "COc1ccccc1"})
    assert world_tables(tmp_path)[0].collect().height == len(WORLD)
    (tmp_path / "world/mols-001.parquet").write_bytes((tmp_path / "world/mols-000.parquet").read_bytes())
    with pytest.raises(RuntimeError, match="changed"):
        world_tables(tmp_path)


@pytest.fixture(scope="module")
def run(tmp_path_factory, monkeypatch_module):
    """`reach`, `pairs`, `cost` and `report` over a world of phenols and a sample of four."""
    out = tmp_path_factory.mktemp("run")
    world = ("Oc1ccccc1", "CCOc1ccccc1", "O=c1cccc[nH]1", "Cc1ccc(O)cc1", "CCCCO", "CCCCOC", "c1ccc2ccccc2c1")
    sample = {"anisole": ("target", "COc1ccccc1"), "2-methoxypyridine": ("target", "COc1ccccn1"),
              "phenol": ("control", "Oc1ccccc1"), "steroid": ("target", "CC12CCC3C(CCC4CC(O)CCC34C)C1CCC2O")}
    study(out, world, {})
    pl.DataFrame({"qid": range(len(sample)), "group": [g for g, _ in sample.values()], "smiles": [s for _, s in sample.values()],
                  "ik14": [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for _, s in sample.values()],
                  "strict_right": ["1 step, NP seed", "no", "1 step, any seed", "no"]}).write_parquet(out / "in.parquet")
    # The tautomer check looks structures up in the database; here no tautomer is in the world.
    monkeypatch_module.setattr(mmp_reach, "tautomer_known", lambda sample, *_: sample.select("id", tautomer_known=pl.lit(False)))
    args = argparse.Namespace(out=out, sample=out / "in.parquet", years=out / "in.parquet", year=2017, cid_cut=0, workers=2,
                              min_cores=1, neighbours=3, tries=5, shards=1, minutes=5, n_two=10, n_keyed=10)
    mmp_reach.reach(args)
    mmp_reach.pairs(args)
    mmp_reach.cost(args)
    mmp_reach.report(args)
    return out, dict(zip(sample, range(len(sample)), strict=True))


@pytest.fixture(scope="module")
def monkeypatch_module():
    with pytest.MonkeyPatch.context() as patch:
        yield patch


def test_reach_flags_each_molecule(run):
    out, ids = run
    per = {r["id"]: r for r in pl.read_parquet(out / "sample.parquet").iter_rows(named=True)}
    anisole, pyridine, phenol, steroid = (per[ids[n]] for n in ("anisole", "2-methoxypyridine", "phenol", "steroid"))
    # Anisole: phenol with a methyl on, ethoxybenzene with a methyl for the ethyl or less its methyl, in one form.
    assert all(anisole[k] for k in ("added", "added_form", "exchanged_form", "removed_form"))
    assert anisole["built"] and anisole["any_count"] and anisole["sub_6"] and anisole["grammar_np"]
    # 2-Methoxypyridine: 2-pyridone with a methyl on the oxygen, where the pyridone's form has no H.
    assert (pyridine["added"], pyridine["added_form"], pyridine["built"]) == (True, False, False)
    # Phenol is in the world and is not its own seed: ethoxybenzene less its ethyl, p-cresol less its methyl.
    assert phenol["known"] and phenol["removed_form"] and phenol["grammar"] and not phenol["grammar_np"]
    assert not any(steroid[k] for k in ("removed", "added", "exchanged", "moved", "any_count"))
    assert not any(r["tautomer_known"] for r in per.values() if r["group"] == "target")
    assert steroid["nn_tanimoto"] < anisole["nn_tanimoto"] < 1


def test_cost_counts_distinct_products_and_finds_the_truth(run):
    out, ids = run
    cost = {r["id"]: r for r in pl.read_parquet(out / "cost.parquet").iter_rows(named=True)}
    assert set(cost) == {ids["anisole"], ids["2-methoxypyridine"]}  # the targets one exchange reaches
    anisole = cost[ids["anisole"]]
    assert anisole["keyed"] and anisole["shared_seeds"] == 2 and anisole["near_seeds"] == 3
    # On the cores it shares with phenol and ethoxybenzene, a C7H8O product is anisole or, from phenol's
    # hydrogens, a cresol; each is one key however many (core, substituent) pairs make it.
    assert anisole["shared_same_5"] and anisole["near_same_5"] and anisole["near_truth_5"]
    assert 1 <= anisole["near_keys_5"] <= anisole["near_smiles_5"] <= anisole["near_pairs_5"]
    assert 1 <= anisole["shared_smiles_5"] <= 4  # anisole and the three cresols
    # The pyridone's form has no H on its oxygen, so the methoxypyridine is not among what its cuts make.
    pyridine = cost[ids["2-methoxypyridine"]]
    assert not pyridine["shared_same_5"] and not pyridine["near_truth_5"]


def test_report_states_the_world_and_the_reach(run):
    out, _ = run
    text = (out / "tables.md").read_text()
    assert "world molecules cut: 7 of 7;" in text
    rows = {}  # of the first table that has the row: reach by group
    for line in text.splitlines():
        if line.startswith("|"):
            rows.setdefault(line.split("|")[1].strip(), [c.strip() for c in line.split("|")[2:-1]])
    assert rows["n"] == ["1", "3"]  # control, target
    assert rows["one exchange"] == ["1", "0.667"] and rows["one exchange, same form"] == ["1", "0.333"]
    assert rows["one exchange, made on the seeds' canonical form"] == ["1", "0.333"]
    assert rows["grammar, NP seed"] == ["0", "0.333"]
    assert "distinct products (keys) per reached target" in text
