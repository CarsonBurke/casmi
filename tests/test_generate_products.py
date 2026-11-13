"""`casmi.generate.products`: the budget-ordered exchange generator."""

import pickle
from dataclasses import replace

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import metric_key
from casmi.generate import products as products_module
from casmi.generate.exchange import normal
from casmi.generate.products import (
    EXCHANGES,
    Generator,
    Order,
    Rates,
    SeedGraphs,
    database_identities,
    digests,
    ordered,
    product_graph,
    ranked,
    seed_of,
    skeleton_digest,
    skeleton_of,
)
from casmi.generate.reach import seed_graphs
from casmi.structure.certify import certificate, csr

VOCAB = {"CH3O": [("*OC", 2, 900)], "HO": [("*O", 1, 1000)], "CH3": [("*C", 1, 800)], "Cl": [("*Cl", 1, 50)]}
RATES = Rates(["*O", "[H]*", "*Cl"], ["*OC", "*C", "*O"], np.array([.3, .01, .2], np.float32))
SEEDS = ["Oc1ccccc1CCN", "Clc1ccccc1CCNC"]
FORMULA = normal("C9H13NO")


def test_rates_lookup_is_exact_and_zero_for_unseen_pairs():
    assert RATES.of(["*O", "*Cl", "*OC", "nothing"], ["*OC", "*O", "*O", "*O"]).tolist() == [np.float32(.3), np.float32(.2), 0, 0]
    assert Rates([], [], np.zeros(0, np.float32)).of(["*O"], ["*OC"]).tolist() == [0]


def test_products_have_the_formula_and_one_row_per_molecule_as_drawn():
    products = list(ranked(SEEDS, FORMULA, VOCAB, RATES))
    assert products
    drawn = [Chem.CanonSmiles(p.smiles) for p in products]
    assert len(set(drawn)) == len(drawn) and len({p.ident for p in products}) == len(products)
    for p in products:
        mol = Chem.MolFromSmiles(p.smiles)
        assert p.key is None  # no skeleton named
        assert (p.ident, p.skel) == digests(mol) and p.skel == skeleton_of(mol)
        assert CalcMolFormula(mol) == "C9H13NO"


def test_a_products_graph_is_its_seeds_kept_atoms_and_the_substituents():
    seeds = [seed_of(s) for s in SEEDS]
    for p in ranked(SEEDS, FORMULA, VOCAB, RATES):
        label, element, ends, bond = product_graph(seeds[p.seed], p.site, p.sub)
        mol = Chem.RWMol()
        for z in element.tolist():
            mol.AddAtom(Chem.Atom(z))
        for (a, b), kind in zip(ends.tolist(), bond.tolist(), strict=True):
            mol.AddBond(a, b, {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}[kind])
        for atom, packed in zip(mol.GetAtoms(), label.tolist(), strict=True):
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(packed >> 13 & 31)
            atom.SetIsAromatic(any(b.GetBondType() == Chem.BondType.AROMATIC for b in atom.GetBonds()))
        Chem.SanitizeMol(mol)
        assert Chem.MolToSmiles(mol) == Chem.CanonSmiles(p.smiles)


def test_ranked_puts_the_commonest_transformation_first_and_weights_by_seed_rank():
    first = next(ranked(SEEDS, FORMULA, VOCAB, RATES))
    assert metric_key(first.smiles) == metric_key("COc1ccccc1CCN") and first.seed == 0 and first.rate == np.float32(.3)
    rates = [p.rate for p in ranked(SEEDS, FORMULA, VOCAB, RATES)]
    assert rates == sorted(rates, reverse=True)
    swapped = next(ranked(SEEDS[::-1], FORMULA, VOCAB, RATES))
    assert metric_key(swapped.smiles) == metric_key("OC1=CC=CC=C1CCNC") and swapped.seed == 0  # .2 / 1 beats .3 / 2


def test_a_library_seed_is_scored_by_the_library_rates():
    order = Order(RATES, library=Rates(["*Cl"], ["*O"], np.array([.9], np.float32)))
    assert next(ranked(SEEDS, FORMULA, VOCAB, order)).seed == 0  # no seed flagged: the plain rates
    first = next(ranked(SEEDS, FORMULA, VOCAB, order, library=(False, True)))
    assert metric_key(first.smiles) == metric_key("OC1=CC=CC=C1CCNC") and first.seed == 1 and first.rate == np.float32(.9) / 2
    flipped = next(ranked(SEEDS, FORMULA, VOCAB, order, library=(True, False)))  # the library table has no *O -> *OC
    assert flipped.seed == 1 and flipped.rate == np.float32(.2) / 2


def test_the_excess_of_a_substituent_the_seeds_carry_is_added_to_its_rate():
    none = Rates([], [], np.zeros(0, np.float32))
    # *O is on one seed of two (.5) and on .1 of all structures: .4, over the rank + 1 of the seed it is put on.
    (exchange, (score, seed, _)), *rest = ordered(SEEDS, FORMULA, VOCAB, Order(none, prior={"*O": .1, "*C": .9, "*OC": .5, "*Cl": .5}))
    assert exchange[1] == "*O" and seed == 1 and abs(score - .2) < 1e-6 and all(r[1][0] == 0 for r in rest)
    assert ordered(SEEDS, FORMULA, VOCAB, Order(none, prior={}))[0][0][1] == "*C"  # methyl, on the second seed only: .5 on the first
    assert [e for e, _ in ordered(SEEDS, FORMULA, VOCAB, Order(RATES))] == [e for e, _ in ordered(SEEDS, FORMULA, VOCAB, RATES)]


def test_ranked_takes_seeds_made_earlier():
    made = [seed_of(s) for s in SEEDS]
    assert [p.smiles for p in ranked(made, FORMULA, VOCAB, RATES)] == [p.smiles for p in ranked(SEEDS, FORMULA, VOCAB, RATES)]


def test_a_key_is_made_only_for_a_named_skeleton_and_skip_passes_over_it():
    products = list(ranked(SEEDS, FORMULA, VOCAB, RATES))
    first = products[0]
    named = list(ranked(SEEDS, FORMULA, VOCAB, RATES, known={first.skel}))
    assert [p.ident for p in named] == [p.ident for p in products]
    assert all(p.key == (metric_key(p.smiles) if p.skel == first.skel else None) for p in named)
    skip = {metric_key(first.smiles)}
    assert first.ident not in {p.ident for p in ranked(SEEDS, FORMULA, VOCAB, RATES, {first.skel}, skip)}
    assert first.ident in {p.ident for p in ranked(SEEDS, FORMULA, VOCAB, RATES, skip=skip)}  # its skeleton not named


def test_two_tautomers_are_two_products_that_share_a_key():
    # 2-chloropyridine with OH for Cl gives 2-hydroxypyridine; N-methyl-2-pyridone with H for the methyl gives
    # 2-pyridone: one key drawn two ways. Both are kept (serving merges a final list by key), keyed alike where named.
    seeds, formula, vocab = ["Clc1ccccn1", "O=c1ccccn1C"], normal("C5H5NO"), {"HO": [("*O", 1, 1000)], "H": [("[H]*", 0, 10)]}
    products = list(ranked(seeds, formula, vocab, RATES))
    assert [Chem.CanonSmiles(p.smiles) for p in products] == ["Oc1ccccn1", "O=c1cccc[nH]1"]
    assert products[0].skel == products[1].skel and products[0].ident != products[1].ident and products[0].key is None
    keyed = list(ranked(seeds, formula, vocab, RATES, known={products[0].skel}))
    assert [p.key for p in keyed] == [metric_key("Oc1ccccn1")] * 2
    assert list(ranked(["not a molecule"], formula, vocab, RATES)) == []


def test_ranked_counts_a_structure_given_twice_once():
    again = [SEEDS[0], "NCCc1ccccc1O", *SEEDS[1:]]  # the first seed drawn another way
    once = [SEEDS[0], "C", *SEEDS[1:]]  # methane: no cuts, so the later seeds keep the ranks they have in `again`
    products = [(p.smiles, p.rate, p.seed) for p in ranked(again, FORMULA, VOCAB, RATES)]
    assert products == [(p.smiles, p.rate, p.seed) for p in ranked(once, FORMULA, VOCAB, RATES)]
    assert {seed for _, _, seed in products} == {0, 2}  # a seed keeps its place in the list given
    made = [seed_of(s) for s in again]  # seeds made earlier: the same structure has the same cuts
    assert [(p.smiles, p.rate, p.seed) for p in ranked(made, FORMULA, VOCAB, RATES)] == products


def test_ranked_takes_one_seeds_best_way_to_an_exchange():
    made = seed_of(SEEDS[0])
    twice = replace(made, cuts=(*made.cuts, made.cuts[0]), attach=np.append(made.attach, made.attach[0]),
                    lost=np.append(made.lost, made.lost[0]))  # a symmetric seed: one cut made at two places
    assert [(p.smiles, p.rate) for p in ranked([twice], FORMULA, VOCAB, RATES)] == [(p.smiles, p.rate) for p in ranked([made], FORMULA, VOCAB, RATES)]


def _rows(products) -> list[tuple]:
    return [tuple(p) for p in products]


def test_a_list_is_the_ranked_order_cut_at_its_count():
    generator = Generator(VOCAB, Order(RATES))
    every = _rows(ranked(SEEDS, FORMULA, VOCAB, RATES))
    made = generator.products(SEEDS, FORMULA, 2)
    assert _rows(made) == every[:2] and not made.short and made.made is None
    assert _rows(generator.products(generator.seeds(SEEDS), FORMULA, 99)) == every  # seeds coded once, any formula


def test_the_work_budget_counts_exchanges_not_time():
    generator = Generator(VOCAB, Order(RATES))
    exchanges = len(generator.exchanges(SEEDS, FORMULA))
    assert exchanges > 2
    one = generator.products(SEEDS, FORMULA, 99, exchanges=1)
    assert len(one) == 1 and one.examined == 1 and one.short  # exchanges were left
    assert _rows(one) == _rows(generator.products(SEEDS, FORMULA, 99, exchanges=1))  # the same list every time
    whole = generator.products(SEEDS, FORMULA, 99, exchanges=None)
    assert whole.examined == exchanges and not whole.short  # every exchange read: none left, so not short
    assert generator.products(SEEDS, FORMULA, 1).examined <= EXCHANGES  # default: EXCHANGES a product it may hold


def test_the_truth_is_passed_over_and_its_place_kept():
    generator = Generator(VOCAB, Order(RATES))
    every = list(ranked(SEEDS, FORMULA, VOCAB, RATES))
    truth = every[1]
    key = metric_key(truth.smiles)
    made = generator.products(SEEDS, FORMULA, 3, known={truth.skel}, truth=key)
    assert made.made == 1 and Chem.CanonSmiles(made.drawing) == Chem.CanonSmiles(truth.smiles)
    assert truth.ident not in {p.ident for p in made} and len(made) == 3


def test_a_named_identity_gives_its_key_without_rdkit(monkeypatch):
    generator = Generator(VOCAB, Order(RATES))
    first = next(ranked(SEEDS, FORMULA, VOCAB, RATES))
    monkeypatch.setattr(products_module, "metric_key", lambda smiles: (_ for _ in ()).throw(AssertionError(smiles)))
    named = generator.products(SEEDS, FORMULA, 1, known={first.skel}, named={first.ident: "NAMED"})
    assert named[0].ident == first.ident and named[0].key == "NAMED" and named.rdkit == 0


def test_masks_drop_a_blocked_skeleton_and_a_dropped_products_key_stays_with_it():
    generator = Generator(VOCAB, Order(RATES))
    every = list(ranked(SEEDS, FORMULA, VOCAB, RATES))
    first = every[0]
    blocked = np.array([first.skel], np.uint64)
    masked = generator.products(SEEDS, FORMULA, 99, known={first.skel}, blocked=blocked)
    assert all(p.skel != first.skel for p in masked)
    assert masked.dropped == sum(p.skel == first.skel for p in every) and masked.checked == len(every)
    assert all(p.key is None for p in masked)  # the keyed products were dropped: no key lands on the next one
    skip = generator.products(SEEDS, FORMULA, 99, known={first.skel}, skip={metric_key(first.smiles)}, blocked=np.zeros(0, np.uint64))
    assert first.ident not in {p.ident for p in skip} and skip.dropped >= 1


def test_seeds_read_from_structures_arrow_make_the_lists_seeds_made_from_smiles_make(tmp_path):
    seeds = [*SEEDS, "O=c1ccccn1C", "Clc1ccccn1", "CCOC(=O)c1ccc(O)cc1"]
    assert seed_graphs(tmp_path, seeds) == len(seeds)
    graphs = SeedGraphs(tmp_path)
    stored = [graphs.seed(graphs.find(s)) for s in seeds]
    for made, again in zip(stored, (seed_of(s) for s in seeds), strict=True):
        assert made.key == again.key and tuple(made.cuts) == again.cuts
        assert [made.cuts[i] for i in range(-len(again.cuts), len(again.cuts))] == [*again.cuts, *again.cuts]
    vocab = {**VOCAB, "C2H5O": [("*OCC", 3, 100)], "H": [("[H]*", 0, 10)]}
    generator = Generator(vocab, Order(RATES))
    for formula in (FORMULA, normal("C5H5NO"), normal("C10H12O3"), normal("C9H10O4")):
        want = generator.products(seeds, formula, 99, exchanges=None)
        got = generator.products(stored, formula, 99, exchanges=None)
        assert len(want) and _rows(got) == _rows(want)
    assert seed_graphs(tmp_path / "none", []) == 0 and SeedGraphs(tmp_path / "none").find(seeds[0]) == -1
    sent = pickle.loads(pickle.dumps(stored))  # as to a worker: the table by its path, not copied
    assert sent[0].stored[0] is sent[1].stored[0] and sent[0].stored[0].path == tmp_path
    assert _rows(generator.products(sent, FORMULA, 99, exchanges=None)) == _rows(generator.products(seeds, FORMULA, 99, exchanges=None))


def test_a_certificate_tells_graphs_apart_whatever_their_largest_bond_label():
    # One graph a single bond 0-2, the other a double bond 0-1: under a radix of each graph's own largest label
    # plus one the two wrote one certificate.
    labels = np.array([10, 20, 30], np.int64)
    one = certificate(labels, *csr(3, [[0, 2]], [1]))
    two = certificate(labels, *csr(3, [[0, 1]], [2]))
    assert len(one) == len(two) and not (one == two).all()


def test_a_hydrogen_atom_of_its_own_is_no_skeleton_atom():
    # RDKit keeps an [H] that a double bond's stereo needs; the compound, its drawings and its products have none.
    drawn, plain = "[H]/N=C1\\C2=C(NCCC2=O)C2=C3C1=NC=CC3=C1C=CC=CC1=N2", "N=C1C2=C(NCCC2=O)C2=C3C1=NC=CC3=C1C=CC=CC1=N2"
    assert metric_key(drawn) == metric_key(plain)
    assert skeleton_digest(drawn) == skeleton_digest(plain) == skeleton_of(Chem.MolFromSmiles(drawn))
    assert skeleton_digest("[2H]/N=C/C") == skeleton_digest("N=CC")
    assert database_identities(drawn) == database_identities(plain)
