from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.specworld.generator import GeneratorRollout
from scripts.specworld import export_discrete_rollouts as exporter
from scripts.specworld.evaluate_generator import Query, _rows
from scripts.specworld.judge_rollouts import open_rollouts, training_queries


def test_outer_gate_requires_plateau_and_the_same_checkpoint(tmp_path, monkeypatch):
    args = SimpleNamespace(checkpoint=tmp_path / "generator.pt", posterior=tmp_path)
    fit = tmp_path / "train.json"
    decode = tmp_path / "decode.json"
    header = {"posterior_checkpoint": {"sha256": "weights"}, "posterior_receipt": {"sha256": "receipt"}}
    monkeypatch.setattr(exporter, "_header", lambda *_: header)
    hashes = {"generator_checkpoint": {"sha256": "A"}}
    monkeypatch.setattr(exporter, "_load_checkpoint", lambda *_: hashes | {
        "generator_train_receipt": receipt.file_digest(fit),
    })
    monkeypatch.setattr(exporter, "_read_locked", lambda *_: (None, None, {"decode_receipt": decode}, "panel"))
    receipt.write(fit, {"plateau_reached": False})
    with pytest.raises(ValueError, match="held-loss plateau"):
        exporter._qualify_locked(args, None, None)
    receipt.write(fit, {"plateau_reached": True})
    fit_digest = receipt.file_digest(fit)
    receipt.write(decode, {"recipe": header, "inputs": {
        "generator_checkpoint": {"sha256": "another"},
        "generator_train_receipt": fit_digest,
    }})
    with pytest.raises(ValueError, match="exact generator fit"):
        exporter._qualify_locked(args, None, None)
    receipt.write(decode, {"recipe": header, "inputs": hashes | {"generator_train_receipt": fit_digest}})
    inputs, pinned, panel = exporter._qualify_locked(args, None, None)
    assert panel == "panel"
    assert inputs["generator_checkpoint"] == args.checkpoint
    assert pinned["generator_train_receipt"] == fit_digest
    assert pinned["decode_receipt"] == receipt.file_digest(decode)


def test_gradient_and_calibration_rollouts_pass_judge_roster_preflight(tmp_path, monkeypatch):
    owners = np.arange(10, 17)
    keys = np.array([ch * 14 for ch in "ABCDEFG"])
    families = np.array([1, 1, 2, 3, 2, 4, 4])
    formulas = np.array(["C2H6", "C2H6", "C3H8", "C2H6", "C3H8", "C4H10", "C4H10"])
    members = pl.DataFrame({"mol_id": owners, "key": keys, "formula": formulas, "group": families})
    counts = np.array([3, 2, 1, 1, 1, 1, 1])
    flow = SimpleNamespace(
        scans=np.arange(10), scan_member=np.repeat(np.arange(7), counts), scan_counts=counts,
        scan_starts=np.r_[0, counts.cumsum()[:-1]], max_scans=3, raw=None,
    )
    wrong_scan = np.array([3, 4, 6, 0, 1, -1, 2, -1, 9, 8])
    monkeypatch.setattr(exporter, "matched_controls", lambda *_: wrong_scan)
    data = SimpleNamespace(
        owners=owners, keys=keys, flow=flow, fit=np.array([0, 1, 2, 5]), selection=np.array([4, 6]),
        graph_data=SimpleNamespace(source=SimpleNamespace(members=members, pairs=None)),
        kekule=SimpleNamespace(member_supported=np.ones(7, dtype=bool)),
    )
    roles = exporter._training_roles(data, SimpleNamespace(fit_queries=0, calibration_queries=0, seed=2))
    assert roles[0]["owner"].to_list() == [10, 11]
    assert roles[0]["scans"].to_list() == [[0, 1], [3, 4]]
    assert roles[1]["owner"].to_list() == [14, 16]

    rows = []
    for lane in roles:
        for qid, scans, formula, split in lane.select("qid", "scans", "formula", "split").iter_rows():
            rollout = GeneratorRollout([["CC", "CC", ""]], [["X" * 14] * 2 + [""]],
                                       [["Y" * 14, "Y" * 14, ""]], np.array([[0, 0, -1]]))
            rows.extend(_rows(split, [Query(qid, tuple(scans), (formula,))], rollout, 3, frozenset()))
    ledger, roster = tmp_path / exporter.LEDGER, tmp_path / "training-queries.parquet"
    pl.DataFrame(rows, schema=exporter.SCHEMA, orient="row").write_parquet(ledger)
    pl.concat(roles).write_parquet(roster)
    opened = open_rollouts(ledger, roster, {"config": {
        "format": exporter.FORMAT, "draws": 3, "issue_cap": 3, "fit_queries": 2, "calibration_queries": 2,
    }})
    qualified = training_queries(opened.roster, SimpleNamespace(
        owners=owners, groups=families, formulas=formulas, keys=keys, wrong_scan=wrong_scan,
        scan_member=flow.scan_member,
    ))
    assert qualified["fit"]["wrong_scans"].to_list() == [[3, 4], [0, 1]]
    assert qualified["source-calibration"]["owner"].to_list() == [14, 16]
    assert opened.issued("fit").height == 2
