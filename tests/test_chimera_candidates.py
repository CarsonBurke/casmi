import json
from argparse import Namespace

import polars as pl
import pytest
from rdkit import Chem

from casmi.chem import hill, metric_key, mol_formula_and_mass, parse_formula
from casmi.studies.chimera_candidates import (
    cached_rows,
    collapse_same_anchor,
    export_rows,
    prepare_tasks,
    same_anchor_generate,
)
from casmi.studies.chimera_reach import MECHANISMS, generate, task_fingerprint


@pytest.mark.parametrize("seeds,target", [
    (["COc1ccc(OC)cc1", "CCOc1ccc(O)cc1"], "CCOc1ccc(OC)cc1"),
    (["COC(=O)c1ccc(O)cc1", "O=C(O)c1ccc(OC)cc1"], "O=C(O)c1ccc(OCC)cc1"),
    (["Cn1c2ccccc2cc1"], "Cn1c2ccccc2cc1"),
    (["C[N+](C)(C)CCc1ccccc1"], "C[N+](C)(C)CCc1ccccc1"),
])
def test_single_mass_iterator_equals_filtered_frozen_generator(seeds, target):
    formula, mass = mol_formula_and_mass(Chem.MolFromSmiles(target))
    formulas = {hill(parse_formula(formula))}
    original, _ = generate(seeds, seeds, mass, formulas)
    expected = {s: routes[MECHANISMS[0]] for s, routes in original.items() if MECHANISMS[0] in routes}
    actual, _ = same_anchor_generate(seeds, seeds, mass, formulas)
    assert actual == expected


def test_all_c3_eligibility_never_requires_truth_columns(tmp_path):
    pl.DataFrame({"pool": ["pub", "e180", "np", "np"], "cls": ["C3", "C3", "C1", "C3"]}).write_parquet(
        tmp_path / "queries.parquet")
    pl.DataFrame({"qid": [0, 1, 2, 3], "ik14": ["A", "B", "C", "D"],
                  "smiles": ["Cc1ccccc1"] * 4, "formula": ["C7H8"] * 4,
                  "rank_score": [1.] * 4, "query_mass": [106.0788] * 4}).write_parquet(tmp_path / "short.parquet")
    pl.DataFrame(schema={"qid": pl.Int64, "mol_id": pl.Int64, "sim": pl.Float32}).write_parquet(tmp_path / "analogs.parquet")
    pl.DataFrame(schema={"mol_id": pl.Int64, "smiles": pl.String}).write_parquet(tmp_path / "structures.parquet")
    args = Namespace(shortlist=tmp_path / "short.parquet", queries=tmp_path / "queries.parquet",
                     analogs=tmp_path / "analogs.parquet", structures=tmp_path / "structures.parquet",
                     pools=["np", "pub", "e180"])
    tasks, eligible = prepare_tasks(args)
    assert [t[1] for t in tasks] == [0, 1, 3]
    assert eligible.height == 3
    assert all(t[4] == 106.0788 for t in tasks)


def test_cached_key_availability_cannot_affect_uniform_exports(tmp_path):
    task = ("a3_absent_C3", 0, ["Cc1ccccc1"], ["Cc1ccccc1"], 106.0788, ["C8H10"], set())
    parts = tmp_path / "parts"
    parts.mkdir()
    rows = [{"scope": task[0], "qid": 0, "ik14": "A", "smiles": "CCc1ccccc1", "metric_key": "SENTINEL",
             MECHANISMS[0]: 1, MECHANISMS[1]: None, MECHANISMS[2]: 1},
            {"scope": task[0], "qid": 0, "ik14": "B", "smiles": "Cc1ccccc1C", "metric_key": None,
             MECHANISMS[0]: None, MECHANISMS[1]: None, MECHANISMS[2]: 1}]
    path = parts / "a3_absent_C3_0.json"
    record = {"rows": rows, "fingerprint": task_fingerprint(task), "diagnostic": {"groups": 1, "cores": 1}}
    path.write_text(json.dumps(record))
    first, _, _ = cached_rows(task, tmp_path)
    rows[0]["metric_key"] = None
    rows[1]["metric_key"] = "SENTINEL"
    path.write_text(json.dumps(record))
    second, _, _ = cached_rows(task, tmp_path)
    assert first == second
    candidates, provenance, failures = export_rows(task, first)
    assert len(candidates) == len(provenance) == 1
    assert "is_true" not in candidates[0] and "metric_key" not in candidates[0]
    assert not set(MECHANISMS) & set(candidates[0])
    assert provenance[0]["metric_key"] == metric_key("CCc1ccccc1")
    assert failures == 0
    record["fingerprint"] = "invalid"
    path.write_text(json.dumps(record))
    assert cached_rows(task, tmp_path) is None


def test_other_mechanism_tautomer_order_cannot_change_model_representation(tmp_path):
    task = ("a3_absent_C3", 0, ["Oc1ccccn1"], ["Oc1ccccn1"], 95.037, ["C5H5NO"], set())
    early_two_site = {"scope": task[0], "qid": 0, "ik14": "UBQKCCHYAOITMY", "smiles": "O=c1cccc[nH]1",
                      "metric_key": None, MECHANISMS[0]: 3, MECHANISMS[1]: None, MECHANISMS[2]: 1}
    early_one_site = {**early_two_site, "smiles": "Oc1ccccn1", MECHANISMS[0]: 2, MECHANISMS[2]: None}
    parts = tmp_path / "parts"
    parts.mkdir()
    saved = {"fingerprint": task_fingerprint(task), "rows": [early_two_site, early_one_site], "diagnostic": {}}
    path = parts / "a3_absent_C3_0.json"
    path.write_text(json.dumps(saved))
    cached, _, _ = cached_rows(task, tmp_path)
    fresh = collapse_same_anchor([early_one_site, early_two_site])
    assert cached == fresh
    assert export_rows(task, cached) == export_rows(task, fresh)
    assert export_rows(task, cached)[0][0]["smiles"] == "Oc1ccccn1"
    # A pre-collapsed fast record has irreversibly lost the true M0 SMILES.
    path.unlink()
    fast = tmp_path / "fast_parts"
    fast.mkdir()
    (fast / path.name).write_text(json.dumps({"generation_binding": task_fingerprint(task),
                                            "rows": [{**early_two_site, MECHANISMS[0]: 2}]}))
    assert cached_rows(task, tmp_path) is None
