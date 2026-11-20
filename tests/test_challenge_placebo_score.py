import json

import numpy as np
import polars as pl
import pytest

from scripts.toys import challenge_placebo_score as reader


def test_endpoints_bind_the_physical_drawing_on_each_side():
    edge = {"edge_id": 7, "qid": 19}
    for side, sid, drawing, q, source in [
        ("rival", 11, 101, -12.0, "written"),
        ("truth", 17, 107, -16.0, "listed"),
    ]:
        edge.update(
            {
                f"{side}_scored_sid": sid,
                f"{side}_drawing_id": drawing,
                f"{side}_formula": "C6H6",
                f"{side}_q": q,
                f"{side}_ik14": f"{side}-key",
                f"{side}_source": source,
            }
        )
    out = reader.endpoints(pl.DataFrame([edge])).sort("side")
    assert out.select("edge_id", "qid", "side", "sid", "drawing_id", "native", "source").rows() == [
        (7, 19, "rival", 11, 101, -12.0, "written"),
        (7, 19, "truth", 17, 107, -16.0, "listed"),
    ]


@pytest.mark.parametrize("same_spelling", [False, True])
def test_duplicate_token_offsets_require_identical_bytes(tmp_path, monkeypatch, same_spelling):
    monkeypatch.setattr(reader, "CROSS", tmp_path)
    banks = [tmp_path / "listed", tmp_path / "written"]
    monkeypatch.setattr(reader, "BANKS", banks)
    for bank, values in zip(banks, [[1, 20, 2], [1, 20 if same_spelling else 30, 2]], strict=True):
        bank.mkdir()
        np.save(bank / "sp_tok.npy", np.array(values, dtype=np.uint8))
    pl.DataFrame(
        {"drawing_id": [19, 19], "usable_identity": [True, True], "token_start": [0, 3], "n_tokens": [3, 3]}
    ).write_parquet(tmp_path / "inputs.parquet")
    drawings = pl.DataFrame({"drawing_id": [19]})
    if same_spelling:
        assert reader.token_map(drawings).rows() == [(19, 0, 3)]
    else:
        with pytest.raises(ValueError, match="nonidentical canonical spellings"):
            reader.token_map(drawings)


def test_sign_sensitivity_accumulates_forward_error_over_views(tmp_path, monkeypatch):
    monkeypatch.setattr(reader, "OUT", tmp_path)
    for name, scale in [("gpu", 0.05), ("q", 0.4)]:
        (tmp_path / f"{name}.json").write_text(json.dumps({"result": {"control_abs_max": scale}}))
    data = pl.DataFrame(
        {
            "pool": ["pub"] * 4,
            "tier": ["exact"] * 4,
            "reader": ["F", "F", "q", "mixed"],
            "n_views": [1, 3, 1, 1],
            "native": [1.0] * 4,
            "baseline": [0.15, 0.15, 0.79, 0.19],
            "residual": [1.0] * 4,
            "k": [8] * 4,
            "allocated_judge_loss": [0.01, 0.02, 0.03, 0.04],
            "allocated_loss": [0.1] * 4,
        }
    )
    reader.precision_sensitivity(data)
    result = pl.read_csv(tmp_path / "precision_sensitivity.tsv", separator="\t").sort("reader")
    assert result.select("reader", "eligible_positive", "near_boundary").rows() == [
        ("F", 2, 1),
        ("mixed", 1, 0),
        ("q", 1, 1),
    ]
    assert result["near_boundary_judge"].to_list() == pytest.approx([0.02, 0, 0.03])


def test_external_ledger_cannot_publish_historical_insertion_report(tmp_path, monkeypatch):
    monkeypatch.setattr(reader, "PLACEBO", tmp_path)
    with pytest.raises(ValueError, match="caller.s own ledger"):
        reader.report()


def test_checkout_gpu_source_is_selected_before_casmi_import(monkeypatch):
    monkeypatch.delenv("CASMI_F0_CHECKOUT", raising=False)
    assert reader.reader_source("gpu") == reader.SNAP
    monkeypatch.setenv("CASMI_F0_CHECKOUT", "1")
    assert reader.reader_source("gpu") == reader.WORK / "src"
    assert reader.reader_source("prepare-f") == reader.SNAP
    assert reader.reader_source("q") == reader.RELEASE / "src"


@pytest.mark.parametrize("metadata, expected", [
    ({"static_slot_extent": 20, "computed_views": 15}, 20),
    ({"computed_views": 15}, 15),
    ({}, 0),
])
def test_published_peer_does_not_need_scratch_instances(tmp_path, metadata, expected):
    (tmp_path / "gpu.json").write_text(json.dumps({"result": metadata}))
    assert reader.peer_slot_extent(tmp_path) == expected


def test_peer_prepared_extent_can_include_padding(tmp_path):
    (tmp_path / "gpu.json").write_text(json.dumps({"result": {"computed_views": 15}}))
    (tmp_path / "f").mkdir()
    np.savez(tmp_path / "f/instances.npz", spec=np.zeros(20, dtype=np.int64))
    assert reader.peer_slot_extent(tmp_path) == 20
