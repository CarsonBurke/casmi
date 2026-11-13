import json
from argparse import Namespace

import numpy as np
import polars as pl
from rdkit import Chem

from casmi.chem import hill, metric_key, mol_formula_and_mass, parse_formula
from casmi.studies import chimera_one_site as c
from casmi.studies.chimera_reach import MECHANISMS
from casmi.studies.chimera_reach import generate as original_generate


def task(seeds):
    formula, mass = mol_formula_and_mass(Chem.MolFromSmiles(seeds[0]))
    return {"qid": 1, "scope": "test", "mass": mass, "formulas": [hill(parse_formula(formula))],
            "seeds": seeds, "local": [{"source": "shortlist", "source_id": str(i), "smiles": s}
                                        for i, s in enumerate(seeds)], "old": []}


def test_one_site_products_match_frozen_chemistry_without_two_site():
    work = task(["COc1ccccc1", "Cc1ccccc1O"])
    products, routes, groups, _ = c.generate(work)
    expected, _ = original_generate(work["seeds"], [r["smiles"] for r in work["local"]],
                                    work["mass"], set(work["formulas"]))
    for m, legacy in zip(("M0", "M1"), MECHANISMS[:2], strict=True):
        assert {r["smiles"] for r in products if r[m] is not None} == {s for s, r in expected.items() if legacy in r}
    assert {r["mechanism"] for r in routes} <= {"M0", "M1"}
    assert all(r["metric_key"] == metric_key(r["smiles"]) for r in products)
    assert all(abs(r["mono"] - work["mass"]) <= work["mass"] * 1e-5 for r in products)
    assert routes and groups
    by_group = {g["group_id"]: g for g in groups}
    for r in routes:
        assert r["group_id"] in by_group
        assert set(r["core_parent_atoms"]).isdisjoint(r["removed_parent_atoms"])
        assert set(r["core_parent_atoms"]) | set(r["removed_parent_atoms"]) == set(range(Chem.MolFromSmiles(r["seed_smiles"]).GetNumAtoms()))
        mapped = Chem.MolFromSmiles(r["product_mapped_smiles"])
        Chem.RemoveStereochemistry(mapped)
        for a in mapped.GetAtoms():
            a.SetAtomMapNum(0)
        assert Chem.MolToSmiles(mapped, isomericSmiles=False) == r["smiles"]
        np.testing.assert_allclose(r["product_mass_shift"], r["new_group_delta_mass"] - r["removed_group_delta_mass"], atol=1e-9)


def row(smiles, ik, key, rank=1, m1=None):
    return {"smiles": smiles, "ik14": ik, "metric_key": key, "M0": rank, "M1": m1}


def test_identity_dedup_precedes_budget_and_prefix_is_nested():
    products = [row("A", "a", "same"), row("B", "b", "same"), row("C", "c", "different", 2),
                row("D", "d", "fourth", 7), row("E", "e", "fifth", 15)]
    selected, diag = c.admit(products, ("M0",), 20, budget=2)
    assert [r["ik14"] for r in selected] == ["a", "c"]
    assert diag["metric_duplicates"] == 1 and diag["unique_before_budget"] == 4
    for k in (5, 10):
        prefix, _ = c.admit(products, ("M0",), k, budget=2)
        assert {r["ik14"] for r in prefix} <= {r["ik14"] for r in selected}
    # Same IK can carry distinct metric keys; first representative is frozen,
    # even when that representative is subsequently a metric duplicate.
    collision = products[:2] + [row("Z", "b", "other", 2)]
    selected, diag = c.admit(collision, ("M0",), 20)
    assert [r["ik14"] for r in selected] == ["a"]
    assert diag["ik_duplicates"] == 1


def test_tautomer_old_overlap_removed_before_admission():
    old_smiles, new_smiles = "O=c1cccc[nH]1", "Oc1ccccn1"
    assert metric_key(old_smiles) == metric_key(new_smiles)
    formula, mass = mol_formula_and_mass(Chem.MolFromSmiles(new_smiles))
    product = row(new_smiles, "new-literal-ik", metric_key(new_smiles)) | {"formula": formula, "mono": mass}
    old = [{"ik14": "old-literal-ik", "smiles": old_smiles, "formula": formula}]
    selected, diagnostics = c.old_identity_filter([product], old)
    assert selected == [] and diagnostics["old_metric_removed"] == 1


def test_representative_and_order_do_not_read_truth_or_provider_fields():
    products = [row("B", "b", "b", 3, m1=1), row("A", "a", "a", 1)]
    control, _ = c.admit(products, ("M0",), 20)
    union, _ = c.admit(products, ("M0", "M1"), 20)
    assert [r["seed_rank"] for r in control] == [1, 3]
    assert [r["seed_rank"] for r in union] == [1, 1]
    poisoned = [r | {"truth": True, "rank_score": 1000, "donor_rank": -100} for r in reversed(products)]
    again, _ = c.admit(poisoned, ("M0", "M1"), 20)
    assert [(r["ik14"], r["seed_rank"]) for r in again] == [(r["ik14"], r["seed_rank"]) for r in union]


def test_worker_checkpoint_and_model_publication_preserve_full_provenance(tmp_path):
    (tmp_path / "parts").mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps({"protocol": c.PROTOCOL}))
    work = task(["COc1ccccc1"])
    record = c.worker((work, "frozen-test-input", tmp_path))
    assert record["diagnostic"]["raw_products"] >= record["diagnostic"]["remaining_products"]
    c.publish(Namespace(out=tmp_path, stage="c3"), [work], [], {"test_1": "frozen-test-input"})
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["complete"]
    c.verify(report["outputs"])
    for policy in c.POLICIES:
        rows = pl.read_parquet(tmp_path / policy / "new_rows.parquet")
        ids = pl.read_parquet(tmp_path / policy / "provenance.parquet")
        assert rows.height == ids.height <= 299
        assert rows.select("qid", "ik14").is_unique().all()
        assert ids["metric_key"].is_unique().all()
    routes = pl.read_parquet(tmp_path / "routes.parquet")
    groups = pl.read_parquet(tmp_path / "groups.parquet")
    products = pl.read_parquet(tmp_path / "products.parquet")
    assert routes.height == record["diagnostic"]["routes"]
    assert set(routes["group_id"]) <= set(groups["group_id"])
    assert set(routes["smiles"]) == set(products["smiles"])
