import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import metric_key, morgan_fingerprints
from casmi.generate import exchange
from casmi.studies import exchange_bench
from casmi.studies.mmp_reach import HYDROGEN, cut_tables, graph, vocabulary

WORLD = ("COc1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "Oc1ccccc1", "Nc1ccccc1", "CCO", "CCCO", "COC", "CCOc1ccccc1",
         "Cc1ccccc1O")
TOLUENE, PHENOL = (0, "toluene", "Cc1ccccc1"), (1, "phenol", "Oc1ccccc1")


@pytest.fixture(scope="module")
def vocab(tmp_path_factory):
    path = tmp_path_factory.mktemp("exchange") / "vocabulary.parquet"
    _, cuts = cut_tables(pl.DataFrame({"id": range(len(WORLD)), "smiles": WORLD}, schema_overrides={"id": pl.UInt32}), 2)
    vocabulary(cuts.lazy()).write_parquet(path)
    return path


def test_vocabulary_is_by_formula_most_common_first_and_thresholded(vocab):
    every = exchange.load_vocabulary(vocab, 1)
    assert [sub for sub, _, _ in every["CH3O"]] == ["*CO", "*OC"]
    assert every["CH3"] == [("*C", 1, 8)] and every["H"][0][0] == HYDROGEN
    common = exchange.load_vocabulary(vocab, 3)
    assert set(common) == {"H", "CH3", "HO", "C2H5"}


def test_products_have_the_wanted_formula_and_the_best_route(vocab):
    rows = exchange.exchange([PHENOL, TOLUENE], ["C7H8O"], exchange.load_vocabulary(vocab, 1))
    made = {r[0]: r[1:] for r in rows}
    assert set(made) == {"OCc1ccccc1", "COc1ccccc1", "Cc1ccccc1O", "Cc1cccc(O)c1", "Cc1ccc(O)cc1"}
    assert all(CalcMolFormula(Chem.MolFromSmiles(s)) == "C7H8O" for s in made)
    # Anisole is toluene's methyl exchanged for a methoxy and phenol's O-H for a methyl; the provenance is the
    # best-ranked seed's.
    assert made["COc1ccccc1"][:4] == ("C7H8O", "toluene", 0, "*OC")
    # A cresol is toluene with a hydroxyl at a ring hydrogen and phenol with a methyl at one.
    assert made["Cc1ccccc1O"] == ("C7H8O", "toluene", 0, "*O", 4, 2)
    # With phenol alone the route is phenol's, and the substituent the methyl.
    alone = {r[0]: r[1:] for r in exchange.exchange([PHENOL], ["C7H8O"], exchange.load_vocabulary(vocab, 1))}
    assert alone["Cc1ccccc1O"][1:4] == ("phenol", 1, "*C")
    assert "OCc1ccccc1" in alone  # the hydroxyl for *CO
    # A substituent under the threshold makes nothing, nor does a seed that does not standardise.
    assert "COc1ccccc1" not in {r[0] for r in exchange.exchange([TOLUENE], ["C7H8O"], exchange.load_vocabulary(vocab, 3))}
    assert exchange.exchange([(0, "salt", "CC(=O)[O-].[Na+]")], ["C7H8O"], exchange.load_vocabulary(vocab, 1)) == []
    # Seeds of one rank are taken in the order given, whatever their names.
    assert exchange.exchange([(0, None, TOLUENE[2]), (0, "phenol", PHENOL[2])], ["C7H8O"], exchange.load_vocabulary(vocab, 1))


def test_reach_says_what_the_generator_makes(vocab):
    # Every world molecule as the truth, every other as the seed: `matches` finds a route exactly when the
    # generator, given the truth's formula, makes a product with the truth's key.
    every = exchange.load_vocabulary(vocab, 1)
    counts = {sub: count for subs in every.values() for sub, _, count in subs}
    for truth in WORLD:
        formula, key = exchange.normal(CalcMolFormula(Chem.MolFromSmiles(truth))), metric_key(truth)
        lookups = by_truth(truth, counts)
        for seed in WORLD:
            if seed != truth:
                made = {metric_key(r[0]) for r in exchange.exchange([(0, "seed", seed)], [formula], every)}
                said = exchange_bench.matches(exchange.seed_cuts(seed), *lookups, key)
                assert bool(said) == (key in made), (truth, seed)


def test_a_product_keeps_at_least_half_of_itself_in_the_seed_core(vocab):
    # Methanol's methyl is no core for a phenoxy group: no vocabulary substituent of 7 atoms goes on a core of 1.
    made = exchange.exchange([(0, "methanol", "CO")], ["C2H6O", "C7H8O"], exchange.load_vocabulary(vocab, 1))
    assert {r[0] for r in made} == {"CCO", "COC"}


def test_candidates_per_query(vocab):
    seeds = pl.DataFrame({"qid": [7, 7, 8, 9], "rank": [0, 1, 0, 0], "seed_ik14": ["t", "p", "t", "t"],
                          "seed_smiles": [TOLUENE[2], PHENOL[2], TOLUENE[2], TOLUENE[2]]},
                         schema_overrides={"qid": pl.UInt32, "rank": pl.UInt32})
    formulas = pl.DataFrame({"qid": [7, 8, 8, 5], "formula": ["C7H8O", "C8H10", "NC7H9", "C7H8O"]},
                            schema_overrides={"qid": pl.UInt32})
    out = exchange.candidates(seeds, formulas, exchange.load_vocabulary(vocab, 1), 2)
    assert out.columns == ["qid", "ik14", "smiles", "formula", "source", "seed", "seed_rank", "sub", "cores", "n_routes"]
    assert set(out["qid"]) == {7, 8}  # a query needs seeds and a formula
    assert set(out.filter(pl.col("qid") == 8)["formula"]) == {"C8H10", "C7H9N"}  # formulas are compared in Hill order
    assert out.select("qid", "ik14").is_unique().all() and out["ik14"].str.len_chars().unique().to_list() == [14]
    assert (out["source"] == exchange.SOURCE).all() and out.group_by("qid").len().sort("qid")["len"].to_list() == [5, 8]
    # A budget keeps a query's products of the common substituents first.
    kept = exchange.candidates(seeds, formulas, exchange.load_vocabulary(vocab, 1), 2, budget=2)
    assert kept.group_by("qid").len()["len"].to_list() == [2, 2]
    assert kept.filter(pl.col("qid") == 7)["sub"].to_list() == ["*O", "*O"]
    none = exchange.candidates(seeds.filter(pl.col("qid") == 9), formulas, exchange.load_vocabulary(vocab, 1), 1)
    assert none.height == 0 and none.columns == out.columns


def test_candidates_are_one_per_inchikey_block_in_order_and_the_budget_counts_them():
    rows = [("C(C)(C)=O", "C3H6O", "c", 2, "*C", 9, 4), ("C=C(C)O", "C3H6O", "b", 1, "*O", 5, 2),
            ("CC(C)=O", "C3H6O", "a", 0, "*C", 9, 1), ("not a molecule", "C3H6O", "d", 0, "*C", 99, 1),
            ("CCC=O", "C3H6O", "e", 3, "*C", 9, 1)]
    out = exchange.keyed(rows)
    # The enol is another block; the two drawings of acetone are one, the best seed's; what InChI refuses is left out.
    assert [(r[0], r[1], r[3]) for r in out] == [("CSCPPACGZOOCGX", "CC(C)=O", "a"), ("NARVIWMVBMUEOG", "C=C(C)O", "b"),
                                                 ("NBBJYMSMWIIQGU", "CCC=O", "e")]
    assert [r[3] for r in exchange.keyed(rows, budget=2)] == ["a", "b"]
    assert [r[3] for r in exchange.keyed([rows[0], rows[2], rows[4]], budget=2)] == ["a", "e"]  # two blocks, not two rows


def by_truth(smiles: str, counts: dict[str, int]):
    """`exchange_bench._reach`'s lookups of a truth: its cuts with a core of at least half of it whose
    substituent has a vocabulary count."""
    by_core, by_formula = {}, {}
    heavy = Chem.MolFromSmiles(smiles).GetNumHeavyAtoms()
    for core, sub, n_core, formula in exchange.seed_cuts(smiles):
        if sub in counts and 2 * n_core >= heavy:
            by_core.setdefault(core, []).append((sub, counts[sub]))
            by_formula.setdefault(formula, []).append((graph(core), core, sub, counts[sub]))
    return by_core, by_formula


def test_matches_are_the_exchanges_that_give_the_truth():
    anisole = "COc1ccccc1"
    lookups = by_truth(anisole, {"*OC": 7, "*C": 50, HYDROGEN: 99})
    key = metric_key(anisole)

    def found(seed):
        return sorted(exchange_bench.matches(tuple(exchange.seed_cuts(seed)), *lookups, key))

    # Toluene: its methyl for a methoxy. Phenol: its O-H for a methyl.
    assert found("Cc1ccccc1") == [(True, False, 7)]
    assert found("Oc1ccccc1") == [(True, False, 7), (True, False, 50)]  # and its hydroxyl for a methoxy
    # A methyl more than the truth: the truth has H there, and is the seed less a group.
    assert found("COc1ccccc1C") == [(True, True, 99)]
    assert found(anisole) == [] and found("CCCCO") == []  # the truth itself changes nothing; no shared core


def test_matches_through_another_tautomer_are_found_by_key():
    # The seed's chlorine is on a ring drawn in another tautomer than the truth's: no truth core is that string,
    # but one has its formula and graph, and the product is checked by key.
    truth, seed = "Cc1cc(O)nc(N)n1", exchange.seed_cuts("Clc1cc(O)nc(N)n1")
    by_core, by_formula = by_truth(truth, {"*C": 50})
    assert not {core for core, *_ in seed} >= set(by_core)
    found = exchange_bench.matches(tuple(seed), by_core, by_formula, metric_key(truth))
    assert (False, False, 50) in found
    # The same exchange on a core that only resembles the truth's makes another molecule.
    other = exchange_bench.matches(tuple(seed), by_core, by_formula, metric_key("CCO"))
    assert other == [m for m in found if m[0]]


def test_nearest_is_the_best_allowed_rows_by_the_closest_reference():
    smiles = ["CCO", "CCCO", "c1ccccc1", "Cc1ccccc1", "CCCCO"]
    fp = morgan_fingerprints(smiles)
    refs = morgan_fingerprints(["CCCO", "Cc1ccccc1"])
    at, sim = exchange_bench.nearest(fp, refs, np.array([True, False, True, True, True]), 2)
    assert at.tolist()[0] == 3 and sim[0] == 1.0 and 1 not in at  # the reference itself where allowed
    assert len(at) == 2 and sim[1] < 1
    at, _ = exchange_bench.nearest(fp, refs, np.array([False, False, True, False, False]), 2)
    assert at.tolist() == [2]  # fewer allowed rows than asked for


def test_curves_count_a_query_reached_by_a_seed_within_the_number():
    bench = pl.DataFrame({"qid": [1, 2, 3], "pool": ["pub"] * 3, "in_pool": [False, False, True],
                          "formula": ["C7H8O", "C2H6O", "C3H8O"],
                          "served_formulas": [["C7H8O", "C8H12"], ["C3H2N", "C2H6O"], None]},
                         schema_overrides={"qid": pl.UInt32})
    rows = [(1, "world", 0, 0, 0, 0, 10, 10, 30), (1, "world", 7, 50, 50, 50, 40, 40, 90),
            (2, "world", 0, 0, 3, 0, 5, 0, 5), (2, "pool", 2, 9, 9, 0, 8, 0, 8), (2, "pool", 3, 0, 4, 4, 9, 0, 9),
            (3, "oracle", 0, 9, 9, 9, 4, 0, 0)]
    table = exchange_bench.curves(pl.DataFrame(rows, schema=exchange_bench.REACH, orient="row"), bench, 5)

    def cell(part, source, seeds):
        return table.filter((pl.col("part") == part) & (pl.col("source") == source) & (pl.col("seeds") == seeds)).row(0, named=True)

    assert cell("absent", "world", 5) | {"reach": 0.0, "pairs": 7.5} == cell("absent", "world", 5)
    # At 20 seeds query 1 is reached; query 2's world match has a count under the threshold.
    at20 = cell("absent", "world", 20)
    assert (at20["queries"], at20["reach"], at20["same_form"], at20["first_formula"], at20["three_formulas"]) == (2, .5, .5, .5, .5)
    # The pool reaches query 2, by removal only and not under the served first formula.
    pooled = cell("absent", "pool", 5)
    assert (pooled["reach"], pooled["without_removed"], pooled["first_formula"], pooled["three_formulas"]) == (.5, 0, 0, .5)
    assert pooled["seeds_used"] == 1  # query 1 has no pool seed, query 2 two of the five
    assert cell("absent", "pool+analog", 20)["reach"] == 0  # a source without rows reaches nothing
    assert cell("all C3", "oracle", 5)["queries"] == 3 and cell("all C3", "oracle", 5)["reach"] == pytest.approx(1 / 3)


def test_combined_seeds_take_the_sources_in_turn_and_a_structure_once():
    rows = [(1, "pool", 0, "A"), (1, "pool", 1, "B"), (1, "analog", 0, "B"), (1, "analog", 1, "C"), (1, "oracle", 0, "Z"),
            (2, "analog", 0, "D")]
    planted = pl.DataFrame(rows, schema=["qid", "source", "rank", "seed_ik14"], orient="row").with_columns(
        pl.col("rank").cast(pl.UInt32), seed_smiles=pl.col("seed_ik14"), sim=pl.lit(0.0))
    both = exchange_bench.chosen_seeds(planted, "pool+analog", 3).sort("qid", "rank")
    assert both.select("qid", "rank", "seed_ik14").rows() == [(1, 0, "A"), (1, 1, "B"), (1, 2, "C"), (2, 0, "D")]
    assert both["source"].unique().to_list() == ["pool+analog"]
    assert exchange_bench.chosen_seeds(planted, "pool", 1)["seed_ik14"].to_list() == ["A"]


def test_placing_counts_every_query_of_the_part():
    meta = pl.DataFrame({"qid": [1, 2, 3], "pool": ["pub"] * 3, "in_pool": [False, False, True]})
    table = pl.DataFrame({
        "qid": [1, 1, 1, 2, 2, 3, 3], "source": ["pool", "exchange", "exchange", "pool", "exchange", "pool", "exchange"],
        "is_true": [False, True, False, False, False, True, False], "s": [3.0, 2.0, 1.0, 1.0, 2.0, 5.0, 6.0]})
    got = {(r["part"], r["list"]): r for r in exchange_bench.placing(table, "s", meta).iter_rows(named=True)}
    absent = got["absent", "both"]  # query 1's truth is second of three, query 2 has none
    assert (absent["queries"], absent["truth_in_list"], absent["top1"], absent["top5"], absent["rr"]) == (2, .5, 0, .5, .25)
    assert got["absent", "generated"]["top1"] == .5 and got["absent", "pool"]["truth_in_list"] == 0
    assert got["all C3", "pool"]["top1"] == pytest.approx(1 / 3) and got["all C3", "both"]["rows"] == 2


def test_a_seed_that_cannot_be_cut_says_why_and_gives_no_products():
    assert exchange.uncut("c1ccccc1O") is None and exchange.seed_cuts("c1ccccc1O")
    assert exchange.uncut("not a molecule") == "does not parse"
    assert exchange.uncut("CCO.[Na+]") == "not standardised"  # several fragments
    assert exchange.seed_cuts("CCO.[Na+]") == () and exchange.exchange([(0, "salt", "CCO.[Na+]")], ["C2H6O"], {}) == []
