import itertools

import numpy as np
import polars as pl
import pytest

from casmi.e2s import coupling as cp
from casmi.e2s import graphs

# Isomer families small enough to enumerate every element-preserving bijection.
FAMILIES = {
    "C4H8O": ["CCCC=O", "CCC(C)=O", "C1CCOC1", "CC1CCO1", "C=CCCO", "CC=CCO", "C=COCC", "OC1CCC1", "CC1(C)CO1"],
    "C3H7NO2": ["CC(N)C(=O)O", "NCCC(=O)O", "CNCC(=O)O", "CCOC(N)=O", "CC(O)C(N)=O", "CCC[N+](=O)[O-]", "COC(=O)NC"],
    "C6H6O": ["Oc1ccccc1", "C=CC#CC(C)=O", "O=C1C=CC=CC1", "C1=CC2OC2C=C1", "C#CC=CC(C)=O"],
    "C5H5NO": ["Oc1ccccn1", "Oc1cccnc1", "O=Cc1ccc[nH]1", "[O-][n+]1ccccc1", "C#CC(=O)NC=C"],
    "C2H5NO2": ["NCC(=O)O", "[NH3+]CC(=O)[O-]", "CC[N+](=O)[O-]", "COC(N)=O", "CN(O)C=O"],
}
PAIRS = [(a, b) for group in FAMILIES.values() for a, b in itertools.combinations(group, 2)]


def brute_force(a, b) -> int:
    """The least n_diff over every element-preserving bijection."""
    classes = [np.flatnonzero(a.element == e) for e in np.unique(a.element)]
    targets = [np.flatnonzero(b.element == e) for e in np.unique(a.element)]
    best = None
    perm = np.empty(len(a), np.int64)
    for images in itertools.product(*(itertools.permutations(t) for t in targets)):
        for atoms, image in zip(classes, images, strict=True):
            perm[atoms] = image
        best = n_diff(a, cp.permuted(b, perm)) if best is None else min(best, n_diff(a, cp.permuted(b, perm)))
    return best


def n_diff(a, b) -> int:
    return int(np.triu(a.bonds != b.bonds).sum() + (a.hs != b.hs).sum() + (a.charge != b.charge).sum())


@pytest.mark.parametrize(("smiles_a", "smiles_b"), PAIRS)
def test_coupling_is_minimal_on_small_isomers(smiles_a, smiles_b):
    a, b = cp.mol_tensors(smiles_a), cp.mol_tensors(smiles_b)
    c = cp.couple_tensors(a, b, rng=np.random.default_rng(3))
    assert sorted(c.perm.tolist()) == list(range(len(a)))
    assert np.array_equal(a.element, b.element[c.perm])
    assert c.n_diff == n_diff(a, cp.permuted(b, c.perm)) == c.n_bond + c.n_node
    least = brute_force(a, b)
    assert c.lower <= least == c.n_diff
    assert cp.exact(a, b)[0] == least
    assert cp.exact(a, b, upper=least) == (None, None, True)  # nothing below the minimum


def test_one_drawing_or_another_is_no_difference():
    perm, d = cp.couple("CC(C)Cc1ccc(cc1)C(C)C(=O)O", "OC(=O)C(C)c1ccc(CC(C)C)cc1")
    assert d == 0
    a, b = cp.mol_tensors("CC(C)Cc1ccc(cc1)C(C)C(=O)O"), cp.mol_tensors("OC(=O)C(C)c1ccc(CC(C)C)cc1")
    assert np.array_equal(a.bonds, cp.permuted(b, perm).bonds)


def test_tautomers_are_read_as_drawn():
    # two drawings of one key couple at the entries where they differ: the bonds and hydrogens a proton moves
    assert cp.couple("CC(=O)CC(C)=O", "CC(O)=CC(C)=O")[1] > 0
    assert cp.couple("Oc1ccccn1", "O=c1cccc[nH]1")[1] > 0
    t = cp.mol_tensors("CC(O)=CC(C)=O")
    assert t.hs.tolist() == [3, 0, 1, 1, 0, 3, 0] and np.array_equal(t.element, graphs.tensors("CC(O)=CC(C)=O").element)


def test_known_edits_cost_what_they_move():
    # a hydroxyl moved: one bond gone, one made and a hydrogen count at each end, or (as cheap) the carbons
    # between coupled one position off, which moves four bonds and no hydrogen
    for a, b in (("CCCCC(O)CC", "CCCC(O)CCC"), ("CC1CCCC(C)(C)C1O", "CC1CCC(O)C(C)(C)C1")):
        c = cp.couple_tensors(cp.mol_tensors(a), cp.mol_tensors(b))
        assert c.n_diff == 4 and (c.n_bond, c.n_node) in {(2, 2), (4, 0)}
    # an alcohol against an ether has no such choice
    c = cp.couple_tensors(cp.mol_tensors("CCCCC(O)CC"), cp.mol_tensors("CCCCOCCC"))
    assert (c.n_bond, c.n_node) == (2, 2)
    # a proton moved between charged sites changes node variables only
    c = cp.couple_tensors(cp.mol_tensors("NCC(=O)O"), cp.mol_tensors("[NH3+]CC(=O)[O-]"))
    assert (c.n_bond, c.n_node) == (0, 4)


def test_a_shifted_chain_is_found_from_both_ends():
    # swaps alone leave this coupled one position off along the chain (n_diff 6 and more)
    a = "CCC=CCC=CCC=CCCCCCCCC(=O)OCC(O)CO"
    b = "CC=CCC=CCC=CCCCCCCCCC(=O)OCC(O)CO"
    assert all(cp.couple(a, b, rng=np.random.default_rng(s))[1] == 4 for s in range(5))


def test_ties_are_broken_by_the_generator():
    a = "CC(C)(C)c1ccccc1"
    perms = {tuple(cp.couple(a, a, rng=np.random.default_rng(s))[0]) for s in range(12)}
    assert len(perms) > 1  # methyls and ring positions are interchangeable
    assert all(cp.couple(a, a, rng=np.random.default_rng(s))[1] == 0 for s in range(3))
    assert np.array_equal(cp.couple(a, a)[0], cp.couple(a, a)[0])  # the default generator is fixed


def test_other_atoms_are_refused():
    with pytest.raises(ValueError, match="same heavy atoms"):
        cp.couple("CCO", "CCN")
    with pytest.raises(ValueError, match="same heavy atoms"):
        cp.couple("CCO", "CCCO")
    with pytest.raises(ValueError, match="no tensors"):
        cp.couple("CCO", "not a molecule")


def test_a_start_has_to_be_an_element_preserving_bijection():
    a = cp.mol_tensors("CCO")
    assert cp.couple_tensors(a, a, budget=0, start=np.array([1, 0, 2])).n_diff == 0  # the descent swaps them back
    for start in ([2, 1, 0], [0, 0, 2]):
        with pytest.raises(ValueError, match="element-preserving"):
            cp.couple_tensors(a, a, start=np.array(start))


def test_rounds_make_a_coupling_a_function_of_its_generator():
    a = cp.mol_tensors("CC1=C(O)C(=O)C=C2C1=CC=C1C2(C)CCC2(C)C3CC(C)C(=O)CC3(C)CCC12C")
    b = cp.mol_tensors("CC1(C)CC2C(C)(CCC3(C)C4=CC=C5C=C(O)C(=O)C=C5C4(C)CCC23C)CC1=O")
    runs = [cp.couple_tensors(a, b, rng=np.random.default_rng(5), rounds=2) for _ in range(3)]
    assert all(np.array_equal(r.perm, runs[0].perm) for r in runs)
    assert all(r.restarts <= 2 for r in runs)
    assert cp.couple_tensors(a, b, rounds=0).restarts == 0


def test_tensors_are_read_only_and_bounded_like_the_graphs():
    t = cp.mol_tensors("CCO")
    with pytest.raises(ValueError, match="read-only"):
        t.bonds[0, 1] = 0
    assert cp.mol_tensors("C" * graphs.MAX_ATOMS) is not None
    assert cp.mol_tensors("C" * (graphs.MAX_ATOMS + 1)) is None


def test_diff_region_is_the_coupled_difference_in_target_order():
    target, rival = "CCCCC(O)CC", "CCCCOCCC"
    pairs, nodes = cp.diff_region(target, rival)
    n = len(cp.mol_tensors(target))
    assert pairs.shape == (n, n) and np.array_equal(pairs, pairs.T) and not pairs.diagonal().any()
    assert np.triu(pairs).sum() == 2 and nodes.sum() == 2
    t = cp.mol_tensors(target)
    oxygen = int(np.flatnonzero(t.element == cp.ELEMENT_INDEX["O"])[0])
    assert pairs[oxygen].sum() == 1 and nodes[oxygen]  # the oxygen's new bond, for its hydrogen
    assert not cp.diff_region(target, target)[0].any()
    # of a coupling already found: the seed `sample_seed` returned is in the target's order
    seed, d = cp.sample_seed(target, [rival], np.random.default_rng(0))
    pairs, nodes = cp.diff_region(t, seed, perm=np.arange(n))
    assert np.triu(pairs).sum() + (t.hs != seed.hs).sum() + (t.charge != seed.charge).sum() == d
    assert np.array_equal(nodes, (t.hs != seed.hs) | (t.charge != seed.charge))


def test_sample_seed_returns_the_seed_in_target_order(tmp_path):
    target = "CCCCC(O)CC"
    candidates = ["CCCC(O)CCC", "CCO", "CC(C)(C)C(C)(C)O", "CCCCOCCC"]
    cache = cp.CouplingCache(tmp_path / "couplings")
    rng = np.random.default_rng(0)
    t = cp.mol_tensors(target)
    seen = set()
    for _ in range(30):
        seed, d = cp.sample_seed(target, candidates, rng, cache=cache)
        assert np.array_equal(seed.element, t.element)
        assert d == n_diff(t, seed)
        seen.add(d)
    assert len(cache) == 3 and len(seen) > 1  # the other formula is never a seed; each coupling is solved once
    allowed = np.array([False, True, False, True])
    assert all(cp.sample_seed(target, candidates, rng, allowed)[1] == cp.couple(target, "CCCCOCCC")[1] for _ in range(5))
    assert cp.sample_seed(target, candidates, rng, np.array([False, True, False, False])) is None

    cache.flush()
    again = cp.CouplingCache(tmp_path / "couplings")
    assert len(again) == 3
    perm, d = again.get(target, "CCCC(O)CCC")
    assert d == n_diff(t, cp.permuted(cp.mol_tensors("CCCC(O)CCC"), perm)) == 4


def test_a_cache_part_of_the_canonical_reading_is_refused(tmp_path):
    root = tmp_path / "couplings"
    root.mkdir()
    pl.DataFrame({"target": ["a"], "seed": ["b"], "tautomer": [True], "perm": [[0, 1]], "n_diff": [0]},
                 schema={"target": pl.String, "seed": pl.String, "tautomer": pl.Boolean, "perm": pl.List(pl.Int16),
                         "n_diff": pl.Int32}).write_parquet(root / "old.parquet")
    with pytest.raises(ValueError, match="predates the drawn reading"):
        cp.CouplingCache(root)


def test_couple_pairs_keeps_order_and_marks_the_uncoupled():
    pairs = [("CCCCC(O)CC", "CCCC(O)CCC"), ("CCO", "CCN"), ("CCO", "nonsense"), ("Oc1ccccn1", "O=c1cccc[nH]1")]
    d = cp.couple_pairs(pairs, workers=1)
    # the pyridone pair, read as drawn: the C-O bond order, and the hydrogen moved from O to N
    assert d["n_diff"].to_list() == [4, None, None, 3] and (d["n_bond"][3], d["n_node"][3]) == (1, 2)
    assert d["n_presence"][0] == d["n_bond"][0] and d["n_presence"][3] == 0  # the C-O bond changes order only
    assert d["n_atoms"].to_list() == [8, None, None, 7]


def across_cost(a, b, perm) -> int:
    """n_diff of a partial coupling, written out: matched atoms compare, an unmatched atom of either molecule
    costs itself, its bonds and its hydrogen count and charge where not zero."""
    lone_a, lone_b = perm < 0, ~np.isin(np.arange(len(b)), perm)
    cost = int(lone_a.sum() + lone_b.sum())
    for t, lone in ((a, lone_a), (b, lone_b)):
        cost += int(np.triu((t.bonds > 0) & (lone[:, None] | lone[None])).sum())
        cost += int((t.hs[lone] != 0).sum() + (t.charge[lone] != 0).sum())
    m = np.flatnonzero(~lone_a)
    cost += int(np.triu(a.bonds[np.ix_(m, m)] != b.bonds[np.ix_(perm[m], perm[m])]).sum())
    return cost + int((a.hs[m] != b.hs[perm[m]]).sum() + (a.charge[m] != b.charge[perm[m]]).sum())


def brute_force_across(a, b) -> int:
    """The least `across_cost` over every element-preserving partial coupling, of any number of matched atoms."""
    best = [across_cost(a, b, np.full(len(a), -1))]
    perm = np.full(len(a), -1, np.int64)

    def place(i: int) -> None:
        if i == len(a):
            best[0] = min(best[0], across_cost(a, b, perm))
            return
        place(i + 1)  # atom i unmatched
        for k in np.flatnonzero(b.element == a.element[i]):
            if k not in perm[:i]:
                perm[i] = k
                place(i + 1)
                perm[i] = -1

    place(0)
    return best[0]


ACROSS = [("CCO", "CCCO"), ("CCO", "CC"), ("CC(C)O", "CC(C)=O"), ("CCOC", "CC(=O)OC"), ("c1ccccc1", "Oc1ccccc1"),
          ("NCC(=O)O", "CC(N)C(=O)O"), ("CCN", "CCO"), ("C1CCC1", "CC1CC1O"), ("[NH3+]CC(=O)[O-]", "NCC=O")]


@pytest.mark.parametrize(("smiles_a", "smiles_b"), ACROSS)
def test_coupling_across_formulas_is_minimal_and_counts_the_unmatched(smiles_a, smiles_b):
    a, b = cp.mol_tensors(smiles_a), cp.mol_tensors(smiles_b)
    for x, y in ((a, b), (b, a)):
        c = cp.couple_across(x, y, rng=np.random.default_rng(1))
        matched = c.perm[c.perm >= 0]
        assert len(set(matched.tolist())) == len(matched) and np.array_equal(x.element[c.perm >= 0], y.element[matched])
        assert c.n_diff == across_cost(x, y, c.perm) == brute_force_across(x, y)
        assert c.lower <= c.n_diff and c.n_atom == (c.perm < 0).sum() + len(y) - len(matched)
        al = cp.align(x, y, perm=c.perm, across=True)  # a coupling read back has the counts it was found with
        assert (al.coupling.n_bond, al.coupling.n_node, al.coupling.n_atom) == (c.n_bond, c.n_node, c.n_atom)


def test_a_group_added_costs_its_atoms_bonds_and_hydrogens():
    assert cp.couple_across(cp.mol_tensors("CCC"), cp.mol_tensors("CCCO")).n_diff == 4  # O, its bond, two hydrogens
    assert cp.couple_across(cp.mol_tensors("CCC"), cp.mol_tensors("CCCC")).n_diff == 4
    assert cp.couple_across(cp.mol_tensors("CCCC"), cp.mol_tensors("CC=CC")).n_diff == 3  # H2: a bond order, two counts
    with pytest.raises(ValueError):
        cp.align(cp.mol_tensors("CCC"), cp.mol_tensors("CCCO"))


def test_align_takes_the_graphs_the_model_sees():
    target, seed = graphs.tensors("CCCCC(O)CC"), graphs.tensors("CCCCOCCC")
    al = cp.align(target, seed, rng=np.random.default_rng(0))
    assert al.coupling.n_diff == 4 == np.triu(al.pairs).sum() + al.nodes.sum()
    assert np.array_equal(al.seed.element, target.element)
    assert np.array_equal(al.seed.bonds, cp.permuted(seed, al.coupling.perm).bonds)
    assert np.array_equal(al.pairs, target.bonds != al.seed.bonds)
    again = cp.align(target, al.seed, perm=np.arange(len(target)))  # the seed, already placed
    assert again.coupling.n_diff == 4 and np.array_equal(again.pairs, al.pairs)
    with pytest.raises(ValueError):
        cp.align(target, seed, perm=np.arange(len(target)))  # couples a carbon to the oxygen
    # a seed of another formula, as a state over the target's atoms: the missing atom is bare
    al = cp.align(target, graphs.tensors("CCCCCCC"), across=True)
    oxygen = int(np.flatnonzero(target.element == cp.ELEMENT_INDEX["O"])[0])
    assert al.coupling.perm[oxygen] == -1 and al.coupling.n_diff == 4
    assert not al.seed.bonds[oxygen].any() and al.seed.hs[oxygen] == 0 and al.nodes[oxygen]
    assert al.unmatched.tolist() == (al.coupling.perm < 0).tolist() and al.unmatched[oxygen]
    # an unmatched atom without hydrogen or charge is in no node mask: `unmatched` is where it shows
    al = cp.align(graphs.tensors("CC(C)=O"), graphs.tensors("CCC"), across=True)
    assert al.unmatched.sum() == 1 and not al.nodes[al.unmatched].any()


T = cp.mol_tensors


@pytest.mark.parametrize(("target", "seed", "perm", "across"), [
    ("CCO", "CCN", [2, 0, -1], True),  # a carbon coupled to the nitrogen
    ("CCO", "CCO", [0, 1, -2], True),  # no such atom
    ("CCO", "CCO", [0, 1, 3], False),
    ("CCO", "CCO", [0, 1], False),
    ("CCO", "CCO", [0, 0, 2], False),  # an atom named twice
    ("CCO", "CCO", [0.0, 1.0, 2.0], False),
    ("CCCO", "CC(C)O", [0, 1, -1, 3], False),  # unmatched atoms are for `across`
    ("CCO", "CCCO", [0, 1, 3], False),  # and so is another formula
])
def test_a_coupling_read_back_has_to_be_one(target, seed, perm, across):
    with pytest.raises(ValueError, match="not an element-preserving coupling"):
        cp.align(T(target), T(seed), perm=np.array(perm), across=across)
    with pytest.raises(ValueError):
        cp.diff_region(target, seed, perm=np.array(perm), across=across)


def test_a_coupling_may_be_given_unsigned():
    a, b = T("CCO"), T("COC")
    c = cp.couple_tensors(a, b, rounds=2)
    assert cp.align(a, b, perm=c.perm.astype(np.uint8)).coupling.n_diff == c.n_diff
    with pytest.raises(ValueError):
        cp.align(a, b, perm=np.array([0, 1, 9], np.uint8))
    with pytest.raises(ValueError):  # not the -1 it would wrap to
        cp.align(T("CCCO"), T("CCO"), perm=np.array([2**64 - 1, 0, 1, 2], np.uint64), across=True)


def test_diff_region_across_formulas_is_asked_for():
    pairs, nodes = cp.diff_region("CCO", "CCCO", perm=np.array([1, 2, 3]), across=True)
    assert not pairs.any() and nodes.tolist() == [True, False, False]  # the methyl was a methylene
    with pytest.raises(ValueError):
        cp.diff_region("CCO", "CCCO")
    pairs, nodes = cp.diff_region("CCCO", "CCO", across=True)
    assert np.triu(pairs).sum() == 1 and nodes.sum() == 2


def test_sample_seed_checks_its_mask_keys_and_cached_couplings():
    target, candidates = "CCCCC(O)CC", ["CCCC(O)CCC", "CCCCOCCC"]
    rng = np.random.default_rng(0)
    for allowed in (np.array([1]), np.array([True]), np.array([1, 0])):  # indices, short, not boolean
        with pytest.raises(ValueError, match="boolean mask"):
            cp.sample_seed(target, candidates, rng, allowed)
    with pytest.raises(ValueError, match="every candidate"):
        cp.sample_seed(target, candidates, rng, np.array([False, True]), cp.CouplingCache(), keys=("t", ["only"]))
    # names are of the full list: the second candidate is stored under the second name
    cache = cp.CouplingCache()
    cp.sample_seed(target, candidates, rng, np.array([False, True]), cache, keys=("t", ["a", "b"]))
    assert cache.get("t", "a") is None and cache.get("t", "b") is not None
    with pytest.raises(ValueError):
        cache.get("t", "b")[0][0] = 0  # read-only
    # a name reused for another atom order, or for another molecule, is caught on the hit
    with pytest.raises(ValueError, match="other molecules"):
        cp.sample_seed(target, ["CCCCOCCC", "CCCOCCCC"], rng, np.array([False, True]), cache, keys=("t", ["a", "b"]))
    stale = cp.CouplingCache()
    stale.put("t", "a", np.array([0, 1, 2, 3, 4, 5, 6, -1]), 4)
    with pytest.raises(ValueError, match="other molecules"):
        cp.sample_seed(target, candidates, rng, np.array([True, False]), stale, keys=("t", ["a", "b"]))


def test_the_pairs_command_resumes_only_what_it_made(tmp_path, monkeypatch):
    import polars as pl
    pl.DataFrame({"a": ["CCO", "CCCO"], "b": ["COC", "CCO"]}).write_parquet(tmp_path / "pairs.parquet")
    args = ["coupling", "pairs", "--pairs", str(tmp_path / "pairs.parquet"), "--out", str(tmp_path / "out"), "--workers", "1"]
    monkeypatch.setattr("sys.argv", args)
    cp.main()
    d = pl.read_parquet(tmp_path / "out" / "part-00000.parquet")
    assert d["n_diff"].to_list() == [4, None] and (tmp_path / "out" / cp.RECORD).exists()
    cp.main()  # the same settings: nothing to do
    other = tmp_path / "other.parquet"
    pl.DataFrame({"a": ["CCO", "CCCO"], "b": ["CCO", "COC"]}).write_parquet(other)
    for changed in ([*args, "--across"], [*args, "--part", "1"], [*args[:3], str(other), *args[4:]]):
        monkeypatch.setattr("sys.argv", changed)
        with pytest.raises(SystemExit, match="made otherwise"):
            cp.main()
    (tmp_path / "out" / cp.RECORD).write_text('{"budget"')  # a record cut short is no record
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit, match="made otherwise"):
        cp.main()
    (tmp_path / "out" / cp.RECORD).unlink()
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit):
        cp.main()  # parts with no record of how they were made
    monkeypatch.setattr("sys.argv", [*args[:5], str(tmp_path / "across"), *args[6:], "--across"])
    cp.main()
    d = pl.read_parquet(tmp_path / "across" / "part-00000.parquet")
    assert d["n_diff"].to_list() == [4, 4] and d["n_unmatched"].to_list() == [0, 1]


def test_sample_seed_over_graphs_caches_under_the_names_given():
    target = graphs.tensors("CCCCC(O)CC")
    candidates = [graphs.tensors(s) for s in ("CCCC(O)CCC", "CCO", "CCCCOCCC")]
    cache, rng = cp.CouplingCache(), np.random.default_rng(0)
    with pytest.raises(ValueError):
        cp.sample_seed(target, candidates, rng, cache=cache)
    for _ in range(10):
        seed, d = cp.sample_seed(target, candidates, rng, cache=cache, keys=("7", ["3", "4", "5"]))
        assert d == n_diff(target, seed) == 4
    assert len(cache) == 2 and cache.get("7", "4") is None and cache.get("7", "5")[1] == 4
    assert cp.sample_seed(target, candidates, rng)[1] == 4
