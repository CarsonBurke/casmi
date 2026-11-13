import itertools

import numpy as np
import pytest
from rdkit import Chem

from casmi.chem import ELEMENT_INDEX, metric_key
from casmi.e2s import coupling as cp
from casmi.e2s import decode as dc
from casmi.e2s import graphs
from casmi.e2s.flow import MAX_CHARGE, MAX_HS, N_CHARGE, N_HS, Mask
from casmi.e2s.graphs import N_BOND_TYPES, MolTensors

# Every kind of atom the valence model has to get right: charged, hypervalent sulfur and phosphorus, aromatic
# nitrogen with and without hydrogen, halogens (one hypervalent), boron, silicon, selenium, arsenic.
MOLECULES = [
    "CC(=O)Nc1ccc(O)cc1", "NCC(=O)O", "[NH3+]CC(=O)[O-]", "CC[N+](=O)[O-]", "CS(=O)(=O)Nc1ccccc1", "CS(C)=O",
    "COP(=O)(O)OC", "c1cc[nH]c1", "c1ccncc1", "C[n+]1ccccc1", "[O-][n+]1ccccc1", "Cn1cnc2c1c(=O)[nH]c(=O)n2C",
    "OB(O)c1ccccc1", "C[Si](C)(C)O", "C[Se]CC(N)C(=O)O", "FC(F)(Cl)CBr", "O=I(=O)c1ccccc1", "C[As](C)(=O)O",
    "C[N+](C)(C)CC([O-])=O", "c1ccc2[nH]ccc2c1", "N#CC=C=O", "c1ccsc1", "CC1=NOC(C)C1", "C[S+](C)[O-]",
]
# What an atom's bond orders plus hydrogens may be, by element and charge -2..2: RDKit's rules, written out.
_PNICTOGEN = [{1, 3}, {2, 4, 5, 6}, {3, 5}, {4}, {3}]
_CHALCOGEN = [{0, 2, 4}, {1, 3, 5}, {2, 4, 6}, {3, 5}, {4}]
_HALOGEN = [set(), {0}, {1}, {2, 3, 4, 5, 6}, {3, 4, 5}]
_ALKALI = [{3, 5, 6}, {2, 6}, {1}, {0}, set()]
VALENCES = {
    "C": [{2}, {3}, {4}, {3}, {2}], "N": [{1}, {2}, {3}, {4}, {3}], "O": [{0}, {1}, {2}, {3}, {4}],
    "P": _PNICTOGEN, "As": _PNICTOGEN, "S": _CHALCOGEN, "Se": _CHALCOGEN,
    "F": [set(), {0}, {1}, {2}, {3}], "Cl": _HALOGEN, "Br": _HALOGEN,
    "I": [{1}, {0, 2, 4, 5, 6}, {1, 3, 5}, {2, 4, 6}, {3, 5}],
    "Si": [{2, 3, 4, 5, 6}, {3, 4, 5}, {4}, {3}, {2, 6}], "B": [{3}, {4}, {3}, {2}, {1}],
    "Na": _ALKALI, "K": _ALKALI, "H": [set()] * 5,
}
# (masked pairs, masked nodes): what a brute force over 5 bond types and 25 node states can afford.
SIZES = [(5, 0), (4, 1), (3, 2), (2, 3), (1, 3), (0, 3)]


def region(t: MolTensors, n_pairs: int, n_nodes: int, rng: np.random.Generator) -> Mask:
    """A random region around a random atom: pairs and nodes among it and its nearest atoms."""
    n = len(t.element)
    reach = np.where(t.bonds > 0, 1.0, np.inf)
    np.fill_diagonal(reach, 0)
    for k in range(n):
        reach = np.minimum(reach, reach[:, [k]] + reach[[k]])
    near = np.argsort(reach[rng.integers(n)] + rng.random(n) / 2)[:rng.integers(3, 6)]
    pairs = list(itertools.combinations(near.tolist(), 2))
    pair = np.zeros((n, n), bool)
    for p in rng.permutation(len(pairs))[:n_pairs]:
        i, j = pairs[p]
        pair[i, j] = pair[j, i] = True
    node = np.zeros(n, bool)
    node[rng.permutation(near)[:n_nodes]] = True
    return Mask(pair, node)


def valid(t: MolTensors) -> Chem.Mol | None:
    """The module's definition of a valid completion, read off RDKit alone (the totals are the caller's)."""
    try:
        mol = graphs.to_mol(t)
    except Exception:
        return None
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()) or len(Chem.GetMolFrags(mol)) != 1:
        return None
    if not same(graphs.mol_tensors(mol), t):  # written as E2S writes it: sanitisation changed nothing
        return None
    kekule = Chem.Mol(mol)
    Chem.Kekulize(kekule, clearAromaticFlags=True)
    for a in kekule.GetAtoms():
        total = int(sum(b.GetBondTypeAsDouble() for b in a.GetBonds())) + a.GetTotalNumHs()
        if total not in VALENCES[a.GetSymbol()][a.GetFormalCharge() + MAX_CHARGE]:
            return None
    return mol


def brute_force(t: MolTensors, mask: Mask, bond_lp, hs_lp, charge_lp) -> list[tuple[float, MolTensors, str]]:
    """Every valid completion as (log-probability, tensors, canonical SMILES), best first."""
    pair_i, pair_j = np.nonzero(np.triu(mask.pair, 1))
    nodes = np.flatnonzero(mask.node)
    h_total, q_total = int(t.hs[nodes].sum()), int(t.charge[nodes].sum())
    states = [(h, q) for h in itertools.product(range(MAX_HS + 1), repeat=len(nodes)) if sum(h) == h_total
              for q in itertools.product(range(-MAX_CHARGE, MAX_CHARGE + 1), repeat=len(nodes)) if sum(q) == q_total]
    found = []
    for types in itertools.product(range(N_BOND_TYPES), repeat=len(pair_i)):
        bonds = t.bonds.copy()
        bonds[pair_i, pair_j] = bonds[pair_j, pair_i] = types
        for h, q in states:
            hs, charge = t.hs.copy(), t.charge.copy()
            hs[nodes], charge[nodes] = h, q
            done = MolTensors(t.element, charge, hs, bonds)
            mol = valid(done)
            if mol is not None:
                score = (bond_lp[pair_i, pair_j, types].sum() + hs_lp[nodes, h].sum()
                         + charge_lp[nodes, np.array(q, int) + MAX_CHARGE].sum())
                found.append((float(score), done, Chem.MolToSmiles(mol)))
    return sorted(found, key=lambda f: -f[0])


def logits(t: MolTensors, rng: np.random.Generator):
    n = len(t.element)
    bond = rng.normal(size=(n, n, N_BOND_TYPES)) * 2
    return bond + bond.transpose(1, 0, 2), rng.normal(size=(n, N_HS)) * 2, rng.normal(size=(n, N_CHARGE)) * 2


def same(a: MolTensors, b: MolTensors) -> bool:
    return all(np.array_equal(getattr(a, f), getattr(b, f)) for f in ("bonds", "hs", "charge"))


@pytest.mark.parametrize("case", range(2 * len(MOLECULES)))
def test_completions_are_the_brute_force_in_order(case):
    rng = np.random.default_rng(case)
    t = cp.mol_tensors(MOLECULES[case % len(MOLECULES)])
    mask = region(t, *SIZES[case % len(SIZES)], rng)
    lp = logits(t, rng)
    truth = brute_force(t, mask, *lp)
    assert any(same(done, t) for _, done, _ in truth)  # the molecule completes its own region
    search = dc.Completions(t, mask, *lp)
    got = list(search)
    assert search.exhausted and not search.overflow and search.valid == len(got) <= search.candidates
    assert len(got) == len(truth)
    assert np.allclose([c.logp for c in got], [score for score, _, _ in truth], rtol=0, atol=1e-9)
    assert all(same(c.tensors, done) for c, (_, done, _) in zip(got, truth, strict=True))  # no ties: one order
    assert [Chem.MolToSmiles(c.mol) for c in got] == [smiles for _, _, smiles in truth]

    best: dict[str, float] = {}  # a key scores as its best completion
    for score, _, smiles in truth:
        best.setdefault(metric_key(smiles), score)
    best.pop(None, None)
    products = dc.decode(t, mask, None, *lp)
    assert [p.key for p in products] == list(best)
    assert np.allclose([p.logp for p in products], list(best.values()), rtol=0, atol=1e-9)
    assert [p.key for p in dc.decode(t, mask, 3, *lp)] == list(best)[:3]
    assert all(metric_key(Chem.MolToSmiles(graphs.to_mol(p.tensors))) == p.key for p in products[:5])


@pytest.mark.parametrize("smiles", MOLECULES[:8])
def test_uniform_logits_enumerate_the_same_set(smiles):
    t = cp.mol_tensors(smiles)
    mask = region(t, 3, 2, np.random.default_rng(len(smiles)))
    n = len(t.element)
    zero = np.zeros((n, n, N_BOND_TYPES)), np.zeros((n, N_HS)), np.zeros((n, N_CHARGE))
    truth = {done.bonds.tobytes() + done.hs.tobytes() + done.charge.tobytes() for _, done, _ in brute_force(t, mask, *zero)}
    got = [c.tensors for c in dc.Completions(t, mask)]
    assert len(got) == len(truth)
    assert {d.bonds.tobytes() + d.hs.tobytes() + d.charge.tobytes() for d in got} == truth


PAIRS = [("CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccc(N)cc1"), ("CCCC=O", "C1CCOC1"), ("Oc1ccccn1", "[O-][n+]1ccccc1"),
         ("NCC(=O)O", "[NH3+]CC(=O)[O-]"), ("CC(N)C(=O)O", "CCC[N+](=O)[O-]"), ("Oc1ccccc1", "C=CC#CC(C)=O"),
         ("CS(=O)(=O)Nc1ccccc1", "CS(=O)Oc1ccccc1N"), ("c1ccc2[nH]ccc2c1", "N#CCc1ccccc1")]


@pytest.mark.parametrize(("target", "seed"), PAIRS)
def test_truth_is_first_under_logits_peaked_on_it(target, seed):
    a = cp.align(cp.mol_tensors(target), cp.mol_tensors(seed), rng=np.random.default_rng(0), rounds=4)
    truth, n = cp.mol_tensors(target), len(a.seed.element)
    assert a.coupling.n_diff > 0
    rng = np.random.default_rng(1)
    bond, hs, charge = (rng.normal(size=s) for s in ((n, n, N_BOND_TYPES), (n, N_HS), (n, N_CHARGE)))
    bond = bond + bond.transpose(1, 0, 2)
    i, j = np.indices((n, n))
    bond[i, j, truth.bonds] += 20
    hs[np.arange(n), truth.hs] += 20
    charge[np.arange(n), truth.charge + MAX_CHARGE] += 20
    mask = Mask(a.pairs, a.nodes)
    first = next(iter(dc.Completions(a.seed, mask, bond, hs, charge)))
    assert same(first.tensors, truth)
    products = dc.decode(a.seed, mask, 5, bond, hs, charge)
    assert products[0].key == metric_key(target)
    assert all(x.logp >= y.logp for x, y in itertools.pairwise(products))
    assert len({p.key for p in products}) == len(products)


def test_forbidden_values_components_and_overflow():
    t = cp.mol_tensors("CCO")
    n = len(t.element)
    c, o = int(np.flatnonzero(t.element == ELEMENT_INDEX["C"])[0]), int(np.flatnonzero(t.element == ELEMENT_INDEX["O"])[0])
    other = next(i for i in range(n) if i not in (c, o) and t.bonds[i, o])
    pair = np.zeros((n, n), bool)
    pair[other, o] = pair[o, other] = True
    mask = Mask(pair, np.zeros(n, bool))
    assert [x.smiles for x in dc.decode(t, mask, None)] == ["CCO"]  # the bond cut leaves two molecules
    assert dc.decode(t, mask, None, components=2) == []  # and C[CH2] + [OH] are radicals
    bond = np.zeros((n, n, N_BOND_TYPES))
    bond[other, o, graphs.SINGLE] = bond[o, other, graphs.SINGLE] = -np.inf
    assert dc.decode(t, mask, None, bond) == []

    t = cp.mol_tensors("CCCCCC")
    full = dc.Completions(t, Mask(~np.eye(6, dtype=bool), np.zeros(6, bool)), logits(t, np.random.default_rng(0))[0],
                          max_nodes=64)
    list(full)
    assert full.overflow and not full.exhausted


def test_valence_tables_are_the_written_rules():
    v = dc.Valence.rdkit()
    for symbol, by_charge in VALENCES.items():
        for q, states in zip(range(-MAX_CHARGE, MAX_CHARGE + 1), by_charge, strict=True):
            bits = int(v.plain[ELEMENT_INDEX[symbol], q + dc.TABLE_CHARGE])
            assert {x for x in range(dc.MAX_VALENCE + 1) if (bits >> x) & 1} == states, (symbol, q)
    assert np.array_equal(v.arom, v.plain | (v.plain >> 1))


# (molecule, bond to open, every completion of reopening it and its two atoms' nodes): by the written rules, with
# the charge-separated forms RDKit takes for molecules.
EDGES = [
    ("CS(C)(=O)=O", ("S", "O"), ["CS(C)(=O)=O", "C[S+](C)(=O)[O-]"]),  # sulfur's six, and no S#O
    ("COP(=O)(OC)OC", ("P", "O"), ["COP(=O)(OC)OC", "CO[P-](=O)(OC)=[O+]C"]),
    ("c1cc[nH]c1", ("N", "C"), ["c1cc[nH]c1", "c1c[cH-][nH+]c1"]),  # the hydrogen stays on an aromatic nitrogen
    ("C[n+]1ccccc1", ("N", "C"), ["C[n+]1ccccc1"]),
    ("CC[N+](=O)[O-]", ("N", "O"), ["CC[N+](=O)[O-]", "CC[N+2]([O-])[O-]"]),  # and no nitro drawn CCN(=O)=O
    ("CCCl", ("C", "Cl"), ["CCCl", "C[CH-][ClH+]", "C[C-]=[ClH2+]", "C[C-2][ClH2+2]"]),  # no neutral C=Cl
    ("OB(O)c1ccccc1", ("B", "O"), ["OB(O)c1ccccc1", "O[B-](=[OH+])c1ccccc1"]),
    ("C[Si](C)(C)O", ("Si", "O"), ["C[Si](C)(C)O", "C[Si-](C)(C)=[OH+]", "C[Si-2](C)(C)#[OH+2]"]),  # no neutral Si=O
    ("C[Se]CC", ("Se", "C"), ["CC[Se]C", "C=[SeH]CC", "C#[SeH2]CC", "[CH2+][SeH-]CC", "[CH2-][SeH+]CC",
                               "[CH+]=[SeH2-]CC", "[CH-]=[SeH2+]CC", "[CH+2][SeH2-2]CC", "[CH-2][SeH2+2]CC"]),
    ("C[N+](C)(C)CC(=O)[O-]", ("N", "C"), ["C[N+](C)(C)CC(=O)[O-]"]),
]


@pytest.mark.parametrize(("smiles", "bond", "completions"), EDGES)
def test_valence_edge_cases(smiles, bond, completions):
    t = cp.mol_tensors(smiles)
    n = len(t.element)
    first, second = (ELEMENT_INDEX[x] for x in bond)
    i, j = next((i, j) for i in range(n) for j in range(n)
                if t.bonds[i, j] and t.element[i] == first and t.element[j] == second)
    pair, node = np.zeros((n, n), bool), np.zeros(n, bool)
    pair[i, j] = pair[j, i] = node[i] = node[j] = True
    found = sorted(Chem.MolToSmiles(c.mol) for c in dc.Completions(t, Mask(pair, node)))
    assert found == sorted(completions)
    truth = brute_force(t, Mask(pair, node), np.zeros((n, n, N_BOND_TYPES)), np.zeros((n, N_HS)), np.zeros((n, N_CHARGE)))
    assert found == sorted(x for _, _, x in truth)


def test_observed_valences_keep_what_molecules_have():
    t = cp.mol_tensors("CC(=O)Nc1ccc(O)cc1")
    seen = dc.Valence.observed([t, cp.mol_tensors("CC[N+](=O)[O-]")])
    assert not (seen.plain & ~dc.Valence.rdkit().plain).any()
    carbon = seen.plain[ELEMENT_INDEX["C"]]
    assert carbon[dc.TABLE_CHARGE] == 1 << 4 and not carbon[dc.TABLE_CHARGE - 1]  # no carbanion was seen
    n = len(t.element)
    mask = Mask(~np.eye(n, dtype=bool) & (np.arange(n) < 4)[:, None] & (np.arange(n) < 4), np.arange(n) < 4)
    loose = {Chem.MolToSmiles(c.mol) for c in dc.Completions(t, mask)}
    strict = {Chem.MolToSmiles(c.mol) for c in dc.Completions(t, mask, valence=seen)}
    assert Chem.MolToSmiles(graphs.to_mol(t)) in strict < loose
    assert all("-" not in s or "[O-]" in s for s in strict)


def split(mask: Mask, n_blocks: int, rng: np.random.Generator) -> list[Mask]:
    """A random partition of a mask's entries into blocks."""
    pair_i, pair_j = np.nonzero(np.triu(mask.pair, 1))
    nodes = np.flatnonzero(mask.node)
    owner = rng.permutation(len(pair_i) + len(nodes)) % n_blocks
    blocks = []
    for b in range(n_blocks):
        pair, node = np.zeros_like(mask.pair), np.zeros_like(mask.node)
        mine = owner[:len(pair_i)] == b
        pair[pair_i[mine], pair_j[mine]] = pair[pair_j[mine], pair_i[mine]] = True
        node[nodes[owner[len(pair_i):] == b]] = True
        blocks.append(Mask(pair, node))
    return blocks


def model(t: MolTensors, block: Mask):
    """A synthetic model whose log-probabilities depend on everything decided so far and on the block."""
    seed = np.frombuffer(t.bonds.tobytes() + t.hs.tobytes() + t.charge.tobytes() + block.pair.tobytes(), np.uint8)
    return logits(t, np.random.default_rng(seed.astype(np.uint32)))


def within(t: MolTensors, done: MolTensors, blocks: list[Mask]) -> MolTensors:
    """`t` with the entries of these blocks as `done` has them."""
    pair = np.any([b.pair for b in blocks], 0) if blocks else np.zeros_like(t.bonds, bool)
    node = np.any([b.node for b in blocks], 0) if blocks else np.zeros_like(t.hs, bool)
    return MolTensors(t.element, np.where(node, done.charge, t.charge).astype(np.int8),
                      np.where(node, done.hs, t.hs).astype(np.int8), np.where(pair, done.bonds, t.bonds).astype(np.uint8))


def block_score(graph: MolTensors, done: MolTensors, block: Mask) -> float:
    bond, hs, charge = model(graph, block)
    i, j = np.nonzero(np.triu(block.pair, 1))
    nodes = np.flatnonzero(block.node)
    return float(bond[i, j, done.bonds[i, j]].sum() + hs[nodes, done.hs[nodes]].sum()
                 + charge[nodes, done.charge[nodes] + MAX_CHARGE].sum())


@pytest.mark.parametrize("case", range(len(MOLECULES)))
def test_a_wide_beam_is_the_brute_force_under_a_sequential_model(case):
    rng = np.random.default_rng(100 + case)
    t = cp.mol_tensors(MOLECULES[case])
    mask = region(t, *SIZES[1 + case % 3], rng)
    blocks = split(mask, 2 + case % 2, rng)
    zero = np.zeros((len(t.element),) * 2 + (N_BOND_TYPES,)), np.zeros((len(t.element), N_HS)), \
        np.zeros((len(t.element), N_CHARGE))
    best: dict[str, float] = {}
    for _, done, smiles in brute_force(t, mask, *zero):
        score = sum(block_score(within(t, done, blocks[:b]), done, block) for b, block in enumerate(blocks))
        key = metric_key(smiles)
        if key is not None:
            best[key] = max(best.get(key, -np.inf), score)
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    products = dc.beam(t, blocks, model, 10 ** 6)
    assert [p.key for p in products] == [k for k, _ in ranked]
    assert np.allclose([p.logp for p in products], [v for _, v in ranked], rtol=0, atol=1e-9)
    assert [p.key for p in dc.beam(t, blocks, model, 10 ** 6, n=2)] == [k for k, _ in ranked[:2]]

    narrow = dc.beam(t, blocks, model, 2)  # a narrow beam returns completions, not necessarily the best
    assert len(narrow) <= 2 and {p.key for p in narrow} <= set(best)
    assert all(np.isclose(p.logp, best[p.key], rtol=0, atol=1e-9) or p.logp < best[p.key] for p in narrow)


def test_beam_of_one_block_is_decode_and_blocks_of_a_fixed_model_change_nothing():
    t = cp.mol_tensors("CC(=O)Nc1ccc(O)cc1")
    rng = np.random.default_rng(5)
    mask = region(t, 4, 2, rng)
    lp = logits(t, rng)
    whole = dc.decode(t, mask, None, *lp)
    assert [(p.key, p.logp) for p in dc.beam(t, [mask], lambda *_: lp, 10 ** 6)] == [(p.key, p.logp) for p in whole]
    parts = dc.beam(t, split(mask, 3, rng), lambda *_: lp, 10 ** 6)
    assert [p.key for p in parts] == [p.key for p in whole]
    assert np.allclose([p.logp for p in parts], [p.logp for p in whole], rtol=0, atol=1e-9)
