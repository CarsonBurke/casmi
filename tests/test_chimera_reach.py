from argparse import Namespace

import polars as pl
from rdkit import Chem

from casmi.chem import formula_mass, mol_formula_and_mass
from casmi.studies.chimera_reach import (
    MECHANISMS,
    MassIndex,
    Substituent,
    capped_submol,
    combine,
    counts,
    cuts,
    generate,
    prepare,
    readout,
    vocabulary,
)


def canonical(s):
    return Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False)


def test_capping_and_rooted_recombination_reconstructs_molecule():
    for s in ("CCOc1ccc(OC)cc1", "COC(=O)c1ccc(O)cc1", "CC(O)c1ccccc1",
              "Cn1c2ccccc2cc1", "C[N+](C)(C)CCc1ccccc1", "CC[NH2+]CCc1ccccc1"):
        mol = Chem.MolFromSmiles(s)
        for cut in cuts(mol):
            frag, fm = capped_submol(mol, set(cut.atoms), (cut.root,))
            core, cm = capped_submol(mol, set(range(mol.GetNumAtoms())) - cut.atoms, (cut.anchor,))
            group = Substituent.from_mol(frag, fm[cut.root])
            result = combine(core, (cm[cut.anchor],), (group,))
            assert canonical(Chem.MolToSmiles(result)) == canonical(s)
            assert abs(mol_formula_and_mass(core)[1] + group.mass - mol_formula_and_mass(mol)[1]) < 1e-8


def test_mass_index_matches_formula_compatible_replacements_only():
    groups = vocabulary([])
    index = MassIndex(groups)
    methoxy = next(g for g in groups if canonical(g.smiles) == "CO" and g.smiles.startswith("O"))
    assert (methoxy,) in list(index.lookup(methoxy.mass, .00001, 1))
    for found in index.lookup(methoxy.mass, .00001, 2):
        assert abs(sum(g.mass for g in found) - methoxy.mass) < .00001
    # Hydrogen is the no-added-atom delta, not a detached hydrogen atom mass.
    assert groups[0].mass == 0
    assert groups[0].smiles == ""


def test_recombination_reaches_same_anchor_and_two_site_products_without_truth_input():
    seed = "COc1ccc(OC)cc1"
    target = Chem.MolFromSmiles("CCOc1ccc(OCC)cc1")
    mass = formula_mass(counts(target))
    products, _ = generate([seed], [seed], mass, {"C10H14O2"})
    target_s = canonical(Chem.MolToSmiles(target))
    assert target_s in products
    assert products[target_s][MECHANISMS[2]] == 1
    assert all(abs(formula_mass(counts(Chem.MolFromSmiles(s))) - mass) < mass * 1e-5 for s in products)
    # An incompatible prediction excludes even a mass-matched product.
    assert not generate([seed], [seed], mass, {"C9H12O2"})[0]


def test_ringwalk_moves_only_to_adjacent_aromatic_anchor():
    seed = "COc1ccccc1C"
    target = Chem.MolFromSmiles("COc1cccc(C)c1")
    products, _ = generate([seed], [seed], formula_mass(counts(target)), {"C8H10O"})
    assert MECHANISMS[1] in products[canonical(Chem.MolToSmiles(target))]
    # Two-site cuts must retain both anchors rather than cutting inside a removed side.
    for cut in cuts(Chem.MolFromSmiles(seed)):
        assert cut.anchor not in cut.atoms


def test_methylenedioxy_bridge_uses_existing_adjacent_oxygen_sites():
    target = Chem.MolFromSmiles("c1ccc2c(c1)OCO2")
    products, _ = generate(["Oc1ccccc1O"], [], formula_mass(counts(target)), {"C7H6O2"})
    assert MECHANISMS[2] in products[canonical(Chem.MolToSmiles(target))]
    nitro = next(g for g in vocabulary([]) if "[NH+]" in g.smiles)
    assert dict(nitro.delta) == {"H": -1, "N": 1, "O": 2}
    # An earlier non-diol seed has the same rooted benzene core but must not
    # suppress a later diol's bridge route in the deduplication cache.
    products, _ = generate(["Cc1ccccc1C", "Oc1ccccc1O"], [], formula_mass(counts(target)), {"C7H6O2"})
    assert products[canonical(Chem.MolToSmiles(target))][MECHANISMS[2]] == 2


def test_two_substituents_can_share_an_existing_anchor():
    target = Chem.MolFromSmiles("CCOC(OCC)c1ccccc1")
    products, _ = generate(["COC(OC)c1ccccc1"], [], formula_mass(counts(target)), {"C11H16O2"})
    assert MECHANISMS[2] in products[canonical(Chem.MolToSmiles(target))]


def test_bounded_reach_accounts_for_absent_zero_candidate_queries():
    truths = pl.DataFrame({"scope": ["v12", "v12"], "qid": [1, 2], "pool": ["pub", "pub"],
                           "truth_ik14": ["ZZZ", "NONE"], "truth_key": ["ZZZ", "NONE"]})
    rows = [{"scope": "v12", "qid": 1, "ik14": f"A{i:03}", "metric_key": f"A{i:03}",
             **{m: 1 for m in MECHANISMS}} for i in range(300)]
    rows.append({"scope": "v12", "qid": 1, "ik14": "ZZZ", "metric_key": "ZZZ",
                 **{m: 1 for m in MECHANISMS}})
    result = readout(pl.DataFrame(rows), truths)
    all_candidates = next(r for r in result if r["population"] == "pub" and r["top_k"] == 5
                          and r["mechanism"] == "any" and r["budget"] == 0)
    bounded = next(r for r in result if r["population"] == "pub" and r["top_k"] == 5
                   and r["mechanism"] == "any" and r["budget"] == 299)
    assert all_candidates["key_reach"] == .5
    assert all_candidates["mean_candidates"] == 150.5
    assert bounded["key_reach"] == 0
    assert bounded["max_candidates"] == 299
    assert bounded["median_candidates"] == 149.5



def test_preparation_uses_frozen_query_mass_instead_of_truth_mass(tmp_path):
    v12 = tmp_path / "v12"
    v12.mkdir()
    q = pl.DataFrame({"qid": [0], "pool": ["pub"], "cls": ["C3"], "key": ["TRUTH"],
                      "smiles": ["CCc1ccccc1"], "formula": ["C8H10"], "mass": [999.]})
    q.write_parquet(tmp_path / "queries.parquet")
    q.with_columns(pl.lit(None, dtype=pl.Float64).alias("rank")).write_parquet(v12 / "queries.parquet")
    short = pl.DataFrame({"qid": [0], "ik14": ["SEED"], "smiles": ["Cc1ccccc1"],
                          "formula": ["C7H8"], "rank_score": [1.], "is_true": [False], "query_mass": [106.0788]})
    short.write_parquet(tmp_path / "short.parquet")
    short.with_columns(pl.lit(1).alias("r")).write_parquet(v12 / "top20.parquet")
    short.with_columns(pl.lit(106.0790).alias("query_mass")).write_parquet(tmp_path / "v12_pool.parquet")
    pl.DataFrame(schema={"qid": pl.Int64, "mol_id": pl.Int64, "sim": pl.Float32}).write_parquet(tmp_path / "analogs.parquet")
    pl.DataFrame(schema={"mol_id": pl.Int64, "smiles": pl.String}).write_parquet(tmp_path / "structures.parquet")
    tasks, _ = prepare(Namespace(shortlist=tmp_path / "short.parquet", queries=tmp_path / "queries.parquet",
                                 v12=v12, v12_pool=tmp_path / "v12_pool.parquet", analogs=tmp_path / "analogs.parquet",
                                 structures=tmp_path / "structures.parquet"))
    assert {task[0]: task[4] for task in tasks} == {"a3_absent_C3": 106.0788, "v12_absent_pub_C3": 106.0790}
