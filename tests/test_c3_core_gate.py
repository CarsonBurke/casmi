import numpy as np
import polars as pl
from rdkit import Chem

from scripts.c3_core_search import gate


def test_chosen_predecessors_keep_formula_and_independent_source_support():
    queries = pl.DataFrame({"panel": ["np500"], "qid": [4], "formula": ["C7H8"]})
    rows = pl.DataFrame({
        "panel": ["np500"] * 5,
        "qid": [4] * 5,
        "key": ["b", "a", "c", "d", "e"],
        "smiles": ["shared", "writer", "decorator", "wrong formula", "unsupported"],
        "formula": ["C7H8", "H8C7", "C7H8", "C8H10", "C7H8"],
        "writer_rank": [1, 2, None, 3, None],
        "core_rank": [1, None, 2, 3, 4],
        "search_score": [0.2, 0.2, 0.1, 0.9, float("nan")],
        "writer_canon": [0.1, 0.2, 0.3, 0.9, 1.0],
        "is_true": [True, False, False, True, False],
    })
    expected = {
        "search_score": {("np500", 4): [(1, "writer"), (2, "shared"), (3, "decorator")]},
        "writer_canon": {("np500", 4): [(1, "decorator"), (2, "writer"), (3, "shared")]},
    }
    assert gate._predecessors(rows, queries) == expected
    assert gate._predecessors(rows.with_columns(~pl.col("is_true")), queries) == expected


def test_equal_budget_mixed_core_bank_prefers_new_cores(monkeypatch):
    static = [f"s{i}" for i in range(8)]
    generated = ["s0", "n0", "s5", "n1", "n2", "s7"]
    monkeypatch.setattr(gate, "extract_non_oracle_cores", lambda *args, **kwargs: [(x,) for x in generated])
    rows = gate._bank(("z_np", 10, np.zeros(1), static, [], []))
    assert [row[4] for row in rows if row[2] == "static"] == static
    assert [row[4] for row in rows if row[2] == "generated"] == generated
    assert [row[4] for row in rows if row[2] == "mixed"] == [*static[:4], "n0", "n1", "n2", "s4"]


def test_single_anchor_roundtrip_is_distinct_from_a_fused_subgraph():
    core = Chem.MolFromSmiles("c1ccccc1")
    assert gate._topology(Chem.MolFromSmiles("Cc1ccccc1"), core) == (True, True)
    assert gate._topology(Chem.MolFromSmiles("c1ccc2ccccc2c1"), core) == (True, False)
    audited = gate._witness((2, "np500", "Cc1ccccc1", "C7H8", True, True, {"static": ["c1ccccc1"]}))
    assert audited[0]["exact_rem"] == 1
    assert audited[0]["both_miss"]
    assert audited[1]["exact_rem"] is None
    wrong_formula = gate._witness((2, "np500", "Cc1ccccc1", "C8H10", True, True, {"static": ["c1ccccc1"]}))
    assert wrong_formula[0]["single_anchor_rem"] == 1
    assert wrong_formula[0]["exact_rem"] is None


def test_independent_formula_pack_reads_no_archived_static_cores(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "PANEL_SIZES", {"np500": 1, "z_np": 1})
    monkeypatch.setattr(gate, "_parallel", lambda fn, tasks, workers: map(fn, tasks))
    root = tmp_path / gate.DECORATOR
    root.mkdir(parents=True)
    panels = ["np500", "z_np"]
    for panel in panels:
        # Only the query identity is shared with the earlier bank. Its label,
        # formula, and static SMILES are all deliberately unreadable objects.
        np.savez(root / f"{panel}_cores.npz", qids=[4], formulas=np.array(["invalid"], dtype=object),
                 truth_keys=np.array(["invalid"], dtype=object), core_smis=np.array(["invalid"], dtype=object))
    ranked = tmp_path / "ranked.parquet"
    roster = tmp_path / "formula.parquet"
    pl.DataFrame({"panel": panels, "qid": [4, 4], "formula": ["C7H8"] * 2}).write_parquet(roster)
    pl.read_parquet(roster).with_columns(
        key=pl.lit("key"), smiles=pl.lit("Cc1ccccc1"), writer_rank=pl.lit(1), core_rank=pl.lit(1),
        search_score=pl.lit(1.0), writer_canon=pl.lit(1.0),
    ).write_parquet(ranked)

    selected = tmp_path / "selected"
    gate.select(ranked, selected, tmp_path, roster, workers=1)
    cores = pl.read_parquet(selected / "cores.parquet")
    assert set(cores["arm"]) == {"generated", "mixed", "writer_only"}
    packed = tmp_path / "packed"
    gate.pack(selected, packed, "mixed")
    with np.load(packed / "np500_cores.npz", allow_pickle=False) as plan:
        assert plan["qids"].tolist() == [4]
        assert plan["formulas"][0].tolist() == gate._counts("C7H8").tolist()
        assert plan["pair_qi"].tolist() == [0]
        assert "truth_keys" not in plan.files
