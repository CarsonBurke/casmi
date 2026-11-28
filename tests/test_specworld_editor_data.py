import io
from dataclasses import replace

import polars as pl
import pyarrow.parquet as pq
import pytest
import torch

from casmi.chem import formula_vector, parse_formula
from casmi.specworld.editor_graph import ACTION_DIM, EditorAction
from scripts.specworld import editor_data


def test_menu_embargo_and_arrow_action_roundtrip(monkeypatch):
    features = (0.0,) * ACTION_DIM
    actions = [
        EditorAction(0, 0, 0, "CCO", "ALLOWED", features),
        EditorAction(0, 1, 0, "CCO", "ALLOWED", features),
        EditorAction(0, 0, 0, "COC", "BLOCKED", features),
    ]
    monkeypatch.setattr(editor_data, "_assert_native", lambda *args: None)
    monkeypatch.setattr(editor_data, "_BLOCKED_KEYS", frozenset({"BLOCKED"}))
    monkeypatch.setattr(editor_data, "build_editor_actions", lambda *args, **kwargs: [actions])
    args = (1, [5], ["C6Fe", "C2H6O"], [(3, 2, "C2H6O", [4], "CCO", "SEED")], [], [])
    fit = editor_data._menu_task(("fit", *args), 128)
    held = editor_data._menu_task(("np500", *args), 128)
    assert fit.pop("blocked") == 1
    assert held.pop("blocked") == 0
    assert [action["key"] for action in held["actions"]] == ["ALLOWED", "ALLOWED", "BLOCKED"]
    schema = editor_data.MENU_SCHEMA
    data = pl.DataFrame([fit], schema=schema, strict=False)
    buf = io.BytesIO()
    pq.write_table(data.to_arrow(), buf)
    records = pl.read_parquet(buf)
    assert records.schema == pl.Schema(schema)

    counts = formula_vector(parse_formula("C2H6O"))[None, None, :]
    tensors = editor_data._action_tensors(
        records["actions"].to_list(), records["formulas"].to_list(), counts, torch.device("cpu"),
    )
    assert tensors.valid.tolist() == [[True, True]]
    assert tensors.key_index.tolist() == [[0, 0]]
    assert tensors.formula_id.tolist() == [[1, 1]]

    provider = object.__new__(editor_data.SignedEditorData)
    provider.menus = records
    provider._indices = {("fit", 1): 0}
    query = editor_data.EditorQuery(1, "fit", (5,), ("C6Fe", "C2H6O"), (3,), ((4,),), owner=1)
    assert provider.supervised_support([(query, "ALLOWED"), (query, "BLOCKED")]) == [True, False]
    with pytest.raises(ValueError, match="seed roles"):
        provider.supervised_support([(replace(query, owner=7), "ALLOWED")])
