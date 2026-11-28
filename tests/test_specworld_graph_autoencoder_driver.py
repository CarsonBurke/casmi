import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.chem import ELEMENTS, metric_key
from casmi.specworld.graph_autoencoder import GraphAutoencoder
from scripts.specworld.train_graph_autoencoder import (
    CORE_MODULE,
    FORMAT,
    _cycle_rank,
    _selection_key,
    evaluate,
)


def _fixture(tmp_path):
    """Independent ethane and cyclopropane queries with exact decoder logits."""
    source = SimpleNamespace(members=pl.DataFrame({
        "mol_id": [11, 12],
        "key": [metric_key("CC"), metric_key("C1CC1")],
    }))
    atoms = np.array([[6, 6, 0], [6, 6, 6]])
    formulas = np.zeros((2, len(ELEMENTS)), dtype=np.int16)
    formulas[:, ELEMENTS.index("C")] = [2, 3]
    formulas[:, ELEMENTS.index("H")] = [6, 6]
    charges = np.array([[2, 2, 0], [2, 2, 2]], dtype=np.uint8)
    hydrogens = np.array([[3, 3, 0], [2, 2, 2]], dtype=np.uint8)
    bonds = np.array([[[0, 1, 0], [1, 0, 0], [0, 0, 0]],
                      [[0, 1, 1], [1, 0, 1], [1, 1, 0]]], dtype=np.uint8)
    data = SimpleNamespace(source=source, atom_counts=np.array([2, 3]), held=np.array([0, 1]), selection=np.array([0]))
    data.graph_batches = lambda *args, **kwargs: iter([(data.held, (atoms, formulas, charges, hydrogens, bonds))])

    chunks, records = [], []
    offset = 0
    for i, n in enumerate(data.atom_counts):
        graph = np.eye(5, dtype=np.float32)[bonds[i, :n, :n]]
        graph[..., 0] = np.where(bonds[i, :n, :n] > 0, 1., -1.)
        chunks.extend((np.eye(5, dtype=np.float32)[charges[i, :n]].ravel(),
                       np.eye(5, dtype=np.float32)[hydrogens[i, :n]].ravel(), graph.ravel()))
        records.append({"owner": 11 + i, "batch": 0, "heavy_atoms": int(n), "offset": offset})
        offset += 5 * n * (n + 2)
    decode_dir, output_dir = tmp_path / "decode", tmp_path / "gate"
    decode_dir.mkdir()
    output_dir.mkdir()
    logits = decode_dir / "logits.npy"
    rows = decode_dir / "decode-rows.parquet"
    np.save(logits, np.concatenate(chunks), allow_pickle=False)
    pl.DataFrame(records).write_parquet(rows)
    header = {
        "format": FORMAT, "condition": "fixture", "fit_binding": {"fixture": "signed"},
        "code": {CORE_MODULE: receipt.source_digests()[GraphAutoencoder.__module__]},
    }
    manifest = {
        **header, "selected_step": 5, "selected_held_loss": .01, "inputs": {}, "timing": {},
        "batch_size": 2, "timed_batches": [{"batch": 0, "rows": 2, "neural_ms": .24}],
        "outputs": {"oracle_logits": receipt.file_digest(logits), "oracle_decode_rows": receipt.file_digest(rows)},
    }
    receipt.write(decode_dir / "decode.json", manifest)
    args = SimpleNamespace(decode_run=decode_dir, out=output_dir, projection_budget_ms=10.)
    return args, data, header, logits


def test_oracle_gate_binds_rows_and_reports_locked_ring_stratum(tmp_path):
    args, data, header, logits = _fixture(tmp_path)
    evaluate(args, SimpleNamespace(report=lambda: {}), data, header)
    gate = json.loads((args.out / "gate.json").read_text())
    assert gate["gate"]["passed"]
    assert gate["strata"]["locked"]["rings"][0]["ring_band"] == "1"
    assert gate["strata"]["all_held"]["full"]["exact"] == 2
    assert pl.read_parquet(args.out / "held.parquet")["neural_amortized_ms"].to_list() == [.12, .12]
    with logits.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="oracle_logits differs from receipt"):
        evaluate(args, SimpleNamespace(report=lambda: {}), data, header)


def test_disconnected_cycle_rank_and_stable_key_selection():
    bonds = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0]])
    assert _cycle_rank(bonds, connected=False) == 1
    assert _selection_key("AAAAAAAAAAAAAA")
    assert not _selection_key("BBBBBBBBBBBBBB")
