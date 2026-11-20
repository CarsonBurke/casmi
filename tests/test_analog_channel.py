import json

import numpy as np
import polars as pl
import pytest
import torch

from casmi.aligned.head import Judge, PairTable, list_loss
from casmi.analog_channel import AnalogBank, PairAnalogChannel
from casmi.analog_conditions import CONDITION_FIELDS, condition_features
from casmi.analog_evidence import mirror_exclusions, peak_evidence, shift_usable
from casmi.molgraph import GraphStore, graph_cache
from casmi.receipt import file_digest


def test_peak_matches_are_acquisition_aligned_and_distinct():
    q = np.array([[100, .3], [150, .7]])
    d = np.array([[86.006, .2], [100.004, .3], [136, .5]])
    e = peak_evidence(q, d, 200, 14, shift_usable("[M+H]+", "[M+H]+", 14), 32)
    np.testing.assert_allclose(e[:, [3, 5]], [[.3, .2], [0, .5]])
    np.testing.assert_allclose(e[:, [4, 6]], [[.004, .006], [0, 0]], atol=1e-12)
    assert not shift_usable("[M+H]+", "[M+Na]+", 14)
    assert not shift_usable("[M+H]+", "[M+H]+", .01)
    assert not shift_usable("[2M+H]+", "[2M+H]+", 14)
    np.testing.assert_array_equal(peak_evidence(q, d, 200, 14, False, 1)[:, [0, 5]], [[150, 0]])


def test_mirror_exclusions_union_with_supplied_holdouts():
    queries = pl.DataFrame({"qid": [0, 1], "spectra": [[0], []], "exclude_spectra": [[3], None]})
    got = mirror_exclusions(queries, np.array([0, 1, 0, 3]))
    assert sorted(got["exclude_spectra"][0].to_list()) == [0, 2, 3]
    assert got["exclude_spectra"][1].to_list() == []


def test_pairtable_judge_trains_through_analog_channel(tmp_path):
    q = tmp_path / "query.parquet"
    pl.DataFrame({"qid": [15, 3]}).write_parquet(q)
    cache = graph_cache()
    (tmp_path / "build.json").write_text(json.dumps({
        "schema": 1, "k": 2, "query_input": file_digest(q), "graph_cache": cache.root.name,
        "graph_generation": cache.generation(),
    }))
    pl.DataFrame({"qid": [15, 15], "graph_row": [0, 0], "sim": [.3, .8],
                  "delta_mz": [0., 14.], "shift_usable": [False, True]}
                 ).cast({"sim": pl.Float32, "delta_mz": pl.Float32}).write_parquet(tmp_path / "donors.parquet")
    np.save(tmp_path / "peaks.npy", np.ones((2, 7), np.float32))
    np.save(tmp_path / "peak_off.npy", [0, 1, 2])
    record = np.array([2, 1, 0, *([1] * 9), *([2] * 9), 0, 1, 1, 0, 0], np.uint8)
    store = GraphStore(record, np.array([0, len(record)]))
    condition = np.zeros((2, len(CONDITION_FIELDS)), np.float32)
    condition[:, 0] = 1
    np.save(tmp_path / "conditions.npy", condition)
    (tmp_path / "conditions.json").write_text(json.dumps({
        "donors": file_digest(tmp_path / "donors.parquet"), "fields": CONDITION_FIELDS,
    }))
    bank = AnalogBank(tmp_path, q, graphs=store)
    control = AnalogBank(tmp_path, q, graphs=store, conditioned=False)
    assert not control.batch(np.array([15])).conditions.any()
    with pytest.raises(ValueError, match="different query table"):
        AnalogBank(tmp_path, tmp_path / "donors.parquet", graphs=store)
    b = bank.batch(np.array([15, 3, 15]))
    assert b.graph_count == 1
    assert torch.equal(b.donor_graph, torch.tensor([0, 0]))

    channel = PairAnalogChannel(bank, np.array([3, 15, 15]), candidate_width=16, width=8)
    judge = Judge(vocab=3, hidden=16, d=16, layers=1, channels=[channel])
    table = PairTable(torch.tensor([0, 1, 2]), torch.ones(3, 2), torch.arange(4))
    ids = torch.tensor([2, 1, 0])
    value = channel(ids, torch.randn(3, 16))
    assert value.shape == (3, 9)
    assert torch.equal(value[:, -1], torch.tensor([1., 1., 0.]))
    assert torch.equal(value[-1], torch.zeros(9))
    assert torch.equal(channel(torch.tensor([0]), torch.randn(1, 16)), torch.zeros(1, 9))

    group = torch.tensor([0, 0, 1])
    with torch.no_grad():
        judge.out.weight.fill_(0.1)
    score = judge(*table.gather(ids), pairs=len(ids), group=group, ids=ids)
    loss = list_loss(score, group, torch.tensor([True, False, True]), 2)
    loss.backward()
    assert torch.isfinite(score).all()
    grad = channel.encoder.donor.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    cond_grad = channel.encoder.condition.weight.grad
    assert cond_grad is not None and torch.isfinite(cond_grad).all() and cond_grad.abs().sum() > 0


def test_condition_comparison_distinguishes_unknown_and_mismatch():
    query = pl.DataFrame({"lib": ["a", "a", "unknown"], "domain": ["qtof"] * 3,
                          "instrument": ["QTOF", "QTOF", None], "adduct": ["[M+H]+"] * 3,
                          "ce": [[20., 40.], [25.], None], "ce_units": ["eV", "NCE", None]})
    donor = pl.DataFrame({"lib": ["b", "a", None], "domain": ["qtof", "itft", "unknown"],
                          "instrument": [" qtof ", "itft", None], "adduct": ["[M+H]+", "[M+Na]+", None],
                          "ce": [[20.], [25.], [10.]], "ce_units": ["ev", "eV", "eV"]})
    got = condition_features(query, donor)
    np.testing.assert_allclose(got[:, :8], [[1, 0, 1, 1, 1, 1, 1, 1],
                                           [1, 1, 1, 0, 1, 0, 1, 0],
                                           [0, 0, 0, 0, 0, 0, 0, 0]])
    np.testing.assert_allclose(got[:, 8:], [[1, .2, .4, .2], [0, 0, 0, 0], [0, 0, 0, 0]])
