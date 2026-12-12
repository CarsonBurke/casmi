from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import formula_mass, parse_formula
from casmi.generate.edits import EDITS, apply_edit

QUERCITRIN = "C[C@H]1[C@@H]([C@H]([C@H]([C@@H](O1)OC2=C(OC3=CC(=CC(=C3C2=O)O)O)C4=CC(=C(C=C4)O)O)O)O)O"
QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"


def _edit(name):
    return next(e for e in EDITS if e.name == name)


def _canon(s):
    return Chem.MolToSmiles(Chem.MolFromSmiles(s))


def test_detach_stereo_annotated_sugar():
    assert _canon(QUERCETIN) in apply_edit(QUERCITRIN, _edit("detach:deoxyhexose"))


def test_attach_detach_roundtrip_mass():
    for e in EDITS:
        for p in apply_edit(QUERCETIN, e):
            m = Chem.MolFromSmiles(p)
            delta = formula_mass(parse_formula(CalcMolFormula(m))) - formula_mass(parse_formula(CalcMolFormula(Chem.MolFromSmiles(QUERCETIN))))
            assert abs(delta - e.mass) < 1e-6, (e.name, p)


def test_stereo_double_bond_does_not_crash():
    assert "C/C=C/C(=O)O" in apply_edit("C/C=C/C(=O)OC", _edit("detach:methyl"))


def test_c3_seed_exclusions_drop_truth_records_and_derivatives():
    import numpy as np
    import polars as pl

    from casmi.chem import metric_key
    from casmi.generate.pipeline import c3_seed_exclusions

    edit = {e.name: i for i, e in enumerate(EDITS)}
    truth = "Oc1ccc(/C=C/C(=O)O)cc1"  # p-coumaric acid
    seeds = pl.DataFrame({
        "qid": [0, 0, 0, 0],
        "edit": [edit["move:methyl"], edit["detach:methyl"], edit["detach:methyl"], edit["attach:methyl"]],
        "seed_ik14": ["SELF", "ESTER", "OTHER", "SMALLER"],
        "seed_smiles": [
            "O=C(O)/C=C/c1ccc(O)cc1",  # the truth under another record
            "COC(=O)/C=C/c1ccc(O)cc1",  # its methyl ester: a derivative
            "COC(=O)/C=C/c1cccc(O)c1",  # a relative (meta isomer) that does not contain it
            "O=C(O)/C=C/c1ccccc1",
        ],
    })
    out = c3_seed_exclusions(seeds, pl.DataFrame({"qid": [0], "key": [metric_key(truth)], "smiles": [truth]}),
                             workers=1)
    assert set(out["seed_ik14"].to_list()) == {"SELF", "ESTER"}
    assert np.all(out["qid"].to_numpy() == 0)


def test_rank_products_same_formula_first_then_similarity():
    import numpy as np

    from casmi.data.generated import rank_products

    mol_id = np.array([7, 3, 7, 7, 3, 7])
    same = np.array([False, True, True, True, True, False])
    sim = np.array([0.9, 0.2, 0.4, 0.6, 0.2, 0.9], np.float32)
    # Structure 7: its isomers by similarity, then the others; ties (and structure 3's) in the order given.
    assert rank_products(mol_id, same, sim).tolist() == [2, 0, 1, 0, 1, 3]
    assert rank_products(np.zeros(0, np.int64), np.zeros(0, bool), np.zeros(0, np.float32)).tolist() == []


def test_distinct_drops_own_key_and_tautomers_before_the_cap():
    import polars as pl

    from casmi.data.generated import distinct

    products = pl.DataFrame({
        "mol_id": [1, 1, 1, 1, 1, 0, 0],
        "rank": [3, 0, 1, 2, 4, 1, 0],
        "key": ["C", "OWN", "A", "A", None, "B", "A"],
        "own_key": ["OWN"] * 5 + ["ZERO"] * 2,
    })
    out = distinct(products, per_mol=2)
    # Structure 1: itself (rank 0), a tautomer of a better product (rank 2) and an unkeyable one do not count.
    assert out.select("mol_id", "rank", "key").rows() == [(0, 0, "A"), (0, 1, "B"), (1, 1, "A"), (1, 3, "C")]
    assert distinct(products, per_mol=1).select("mol_id", "key").rows() == [(0, "A"), (1, "A")]


def test_keep_keys_deeper_only_where_tautomers_fill_the_head():
    import polars as pl

    from casmi.chem import metric_key
    from casmi.data.generated import keep

    enol, ketone = "C=C(O)CC", "CC(=O)CC"
    assert metric_key(enol) == metric_key(ketone)
    # Structure 0's two best products are one answer, so its second lies beyond the ranks keyed first.
    products = pl.DataFrame({
        "mol_id": [0, 0, 0, 1],
        "rank": [0, 1, 2, 0],
        "smiles": [enol, ketone, "CCCC=O", "CCO"],
        "own_key": ["X", "X", "X", metric_key("CCO")],
    })
    out = keep(products, per_mol=1, workers=1)
    assert out.select("mol_id", "smiles").rows() == [(0, enol)]
    products = products.with_columns(rank=pl.Series([0, 1, 4, 0]))
    assert keep(products, per_mol=2, workers=1).select("mol_id", "smiles").rows() == [(0, enol), (0, "CCCC=O")]



def test_far_products_sample_the_formulas_other_products_once_a_key():
    import polars as pl

    from casmi.chem import metric_key
    from casmi.data.generated import COLUMNS, far_products, keep

    enol, ketone = "C=C(O)CC", "CC(=O)CC"
    isomers = [enol, ketone, "CCCC=O", "CC(C)C=O", "C=CCCO", "C=CC(C)O", "OC1CCC1"]
    # Structure 0: seven isomers (two of them one answer) and an other-formula product; its best one kept.
    products = pl.DataFrame({
        "mol_id": [0] * 8, "rank": list(range(8)), "smiles": ["OC1CCC1", *isomers[:6], "CCO"],
        "formula": ["C4H8O"] * 7 + ["C2H6O"], "own_key": [metric_key("CCCCO")] * 8, "tanimoto": [0.5] * 8,
        "same_formula": [True] * 7 + [False], "edit_name": ["e"] * 8,
    })
    kept = keep(products, per_mol=1, workers=1)
    assert kept["smiles"].to_list() == ["OC1CCC1"]
    rows, pool = far_products(products, kept, far=3, seed=0, workers=1)
    assert rows.columns == list(COLUMNS) and pool.rows() == [(0, 6)]  # six of its formula outside the kept one
    keys = [metric_key(s) for s in rows["smiles"]]
    assert len(rows) == 3 and len(set(keys)) == 3 and metric_key("OC1CCC1") not in keys and set(rows["formula"]) == {"C4H8O"}
    every, _ = far_products(products, kept, far=10, seed=1, workers=1)
    assert len(every) == 5  # all of them, the tautomers once
    assert far_products(products, kept, far=3, seed=0, workers=1)[0].equals(rows)

def test_guided_seeds_are_the_window_structures_most_like_the_references(monkeypatch, tmp_path):
    """Per (query, edit), the `k` structures most similar to the query's references seed; a C3 query drops its
    truth's own record and still gets `k`, from the spare ones."""
    import polars as pl
    from rdkit.Chem.Descriptors import ExactMolWt

    import casmi.generate.guided as guided
    import casmi.generate.pipeline as pipeline
    from casmi.chem import metric_key

    ferulic, isoferulic, phthalate = "COc1cc(/C=C/C(=O)O)ccc1O", "COc1ccc(/C=C/C(=O)O)cc1O", "COC(=O)c1ccccc1C(=O)OC"
    db = pl.DataFrame({"ik14": ["FER", "ISO", "PHT"], "smiles": [ferulic, isoferulic, phthalate], "pc_literature": [1.0, 1.0, 50.0]})
    db.with_columns(mono=pl.col("smiles").map_elements(lambda s: ExactMolWt(Chem.MolFromSmiles(s)), pl.Float64)).write_parquet(
        tmp_path / "structures.parquet")
    monkeypatch.setattr(pipeline, "DB", tmp_path / "structures.parquet")
    monkeypatch.setattr(guided, "guided_products", lambda seeds, workers: seeds)
    masses = pl.DataFrame({"qid": [0], "query_mass": [ExactMolWt(Chem.MolFromSmiles(ferulic))]})
    refs = guided.reference_smiles(pl.LazyFrame({"qid": [0, 0], "ik14": ["a", "b"], "smiles": [isoferulic, phthalate]}),
                                   pl.LazyFrame({"qid": [0, 0], "ik14": ["a", "b"], "rank_score": [2.0, 1.0]}), refs=1)
    assert refs.rows() == [(0, isoferulic)]
    moves = {i for i in guided.GUIDED_EDITS if EDITS[i].kind == "move"}

    def seeds(c3_truth=None):
        s = guided.guided(masses, refs, 2, 10.0, 1, c3_truth)
        assert set(s["edit"].to_list()) == moves  # the same-mass window alone holds structures
        return s.group_by("edit").agg(pl.col("seed_ik14").sort())["seed_ik14"].to_list()

    assert seeds() == [["FER", "ISO"]] * len(moves)  # phthalate, though better studied, is least alike
    c3 = pl.DataFrame({"qid": [0], "key": [metric_key(ferulic)], "smiles": [ferulic]})
    assert seeds(c3) == [["ISO", "PHT"]] * len(moves)


def _isomer_keys(smiles):
    from casmi.chem import metric_key
    from casmi.generate.isomers import isomers

    keys = {}
    for p, op, _ in isomers(smiles):
        keys.setdefault(metric_key(p), set()).add(op)
    return keys


def test_isomers_keep_the_formula():
    from casmi.generate.isomers import isomers

    for seed in (QUERCITRIN, "C=C(C)N(C(=O)CSc1nc2ccccc2c(=O)[nH]1)c1ccccc1", "O=C1CCC(=O)N(O)CCCCCN1",
                 "C[N+](C)(C)CCC(=O)[O-]", "CS(=O)(=O)CCC[C@H](N)C(=O)O"):
        formula = CalcMolFormula(Chem.MolFromSmiles(seed))
        products = isomers(seed)
        assert products
        for p, _, _ in products:
            assert CalcMolFormula(Chem.MolFromSmiles(p)) == formula, (seed, p)


def test_isomers_reach_the_common_isomerisations():
    from casmi.chem import metric_key

    cases = {
        ("Cc1ccccc1Cl", "Cc1ccc(Cl)cc1"): "move:any|move:methyl",  # halogen (or methyl) to another ring position
        ("C=C(C)N(C)c1ccccc1", "C=CCN(C)c1ccccc1"): "move:any",  # N-isopropenyl -> N-allyl
        ("CC(N)CCCN", "NCCCCCN"): "move:any",  # amine to the chain end
        ("CC1CCNC1", "C1CCNCC1"): "rewire:ring",  # ring expansion (3-methylpyrrolidine -> piperidine)
        ("NCCN1CCC(O)C1", "NCCN1CCOCC1"): "rewire:ring",  # hydroxypyrrolidine -> morpholine
        ("C=C1CCCCC1", "CC1=CCCCC1"): "shift:CC",  # exo -> endo
        ("CCCCC(C)=O", "CCCC(=O)CC"): "move:oxo",
    }
    for (seed, product), op in cases.items():
        keys = _isomer_keys(seed)
        assert metric_key(product) in keys, (seed, product)
        assert keys[metric_key(product)] & set(op.split("|")), (seed, product, keys[metric_key(product)])


def test_isomers_move_no_metal_or_charged_end():
    from casmi.generate.isomers import isomers

    for seed in ("CC(=O)O[Cu]OC(C)=O", "C[N+](C)(C)CC(=O)[O-]"):
        for p, op, _ in isomers(seed):
            if op == "move:any":
                assert "[Cu][CH2]" not in p and "C[O-]" not in p.replace("C(=O)[O-]", ""), (seed, p)


def test_isomers_make_no_heteroatom_bonds_or_hypervalent_donors():
    from casmi.generate.isomers import isomers

    for p, _, _ in isomers("COc1ccc(Cl)cc1N"):
        m = Chem.MolFromSmiles(p)
        for b in m.GetBonds():
            assert "C" in (b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()), p
