from pathlib import Path

import polars as pl

from casmi.absent.evolve import _build_wire
from casmi.chem import metric_key
from scripts.editsearch.c3_neighbor_beam import STATE, _choices, _issue, _products


def _state(smiles, order, *, terminal=True, move="switch"):
    key = metric_key(smiles)
    return {"panel": "clean_z", "qid": 7, "ik14": key, "mkey": key, "smiles": smiles, "formula": "C4H10",
            "lane": "first", "move": move, "terminal": terminal, "proxy": .1, "order": order}


def test_one_edit_nominates_formula_exact_product():
    parent = "c1ccccc1"
    query = {"panel": "clean_z", "qid": 7, "formula": "C7H8", "spectra": [0]}
    seeds = [{"smiles": parent, "mkey": metric_key(parent), "rank": 1}]
    wire = _build_wire(parent)
    rows, _ = _products((Path("unused"), query, seeds, {"first": [0]}, [wire], [wire], []))
    assert any(row["smiles"] == "Cc1ccccc1" and row["terminal"] for row in rows)


def test_exact_issue_excludes_incumbent_keys_and_duplicate_drawings():
    states = [_state("CCC", 0), _state("CCCC", 1), _state("C(C)CC", 2), _state("CC(C)C", 3, move="cross2")]
    blocked = pl.DataFrame(states[:1], schema=STATE)
    rows = _issue([{k: v for k, v in row.items() if k not in {"ik14", "mkey"}} for row in states], blocked, 1)
    assert rows["order"].to_list() == [1, 2]
    assert set(rows["mkey"]) == {metric_key("CCCC"), metric_key("CC(C)C")}


def test_continuations_protect_exact_keys_and_share_open_states():
    blocked, a, b = (_state("C", 1), _state("CC", 2), _state("CCC", 3))
    cross = _state("CCCC", 4, move="cross2")
    open_state = _state("CC(C)C", 1, terminal=False)
    states = pl.DataFrame([blocked, a, b, cross, open_state], schema=STATE)
    scores = states.select("panel", "qid", "mkey").with_columns(spectral=pl.Series([9., 1., 5., 8., None]),
                                                                  explained=pl.lit(0.))
    choices = _choices(states, pl.Series([blocked["mkey"]]), scores)
    assert choices.filter(branch="proxy")["mkey"].to_list() == [a["mkey"], b["mkey"], open_state["mkey"]]
    assert choices.filter(branch="guided")["mkey"].to_list() == [b["mkey"], a["mkey"], open_state["mkey"]]


def test_widened_issue_masks_founders_only_in_their_own_arm():
    row = _state("CCCC", 1)
    k16, k32 = (dict(row, lane=lane) for lane in ("k16", "k32"))
    blocked = pl.DataFrame([k32], schema=STATE).select("panel", "qid", "mkey", "lane")
    raw = [{k: v for k, v in state.items() if k not in {"ik14", "mkey"}} for state in (k16, k32)]
    assert _issue(raw, blocked, 1).select("lane", "mkey").rows() == [("k16", row["mkey"])]
