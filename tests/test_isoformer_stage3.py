import numpy as np
import polars as pl
import pytest
import torch

from casmi.isoformer.loss import isoformer_loss
from casmi.isoformer.stage3 import _inner_split, _present_lists, _signed_units, _structures
from casmi.omni import data as odata
from casmi.omni.contracts import Units


def _roster():
    a, b, c, d, spare = [symbol * 14 for symbol in "ABCDX"]
    bags = pl.DataFrame({"bag_id": [10, 20, 30, 40], "mol_id": [3, 5, 7, 9], "group": [2, 8, 4, 5],
                         "truth_formula": ["C2H6O", "C2H6O", "C3H8O", "C4H10O"], "truth_key": [a, b, c, d],
                         "bag_has_truth": [True, True, True, False], "split": ["fit"] * 4,
                         "spectra": [[16, 19], [20], [64, 67], [71]]})
    members = bags.select("mol_id", "group").with_columns(row=pl.Series([1, 2, 3, 4]),
            list_row=pl.Series([1, 2, 3, 4]), e180=pl.lit(False))
    rows = [
        (10, 2, 1, a, 0, True, 0), (10, 2, 3, c, 255, False, 1), (10, 2, 99, spare, 255, False, 2),
        (20, 8, 99, spare, 255, False, 0), (20, 8, 2, b, 0, True, 1), (20, 8, 3, c, 255, False, 2),
        (30, 4, 1, a, 255, False, 0), (30, 4, 3, c, 0, True, 1), (30, 4, 99, spare, 255, False, 2),
        (40, 5, 2, b, 255, False, 0), (40, 5, 99, spare, 255, False, 1),
    ]
    candidates = pl.DataFrame(rows, schema=["bag_id", "group", "row", "key", "kind", "is_true", "rank"],
                              orient="row").with_columns(logw=pl.lit(0.0))
    return bags, candidates, members


def test_stage3_groups_whole_formulas_and_never_injects_a_truth_or_a_spectrum():
    bags, rows, members = _roster()
    positive, candidates = _present_lists(bags, rows)
    assert positive["bag_id"].to_list() == [10, 20, 30]
    filtered, by_formula, val, _ = _inner_split(positive, candidates, 1, seed=0)
    assert by_formula[0] == by_formula[1] and val[0] == val[1] and val[1] != val[2]
    fit_ids = positive.filter(pl.Series(~val))["bag_id"].to_list()
    val_keys = positive.filter(pl.Series(val))["truth_key"].to_list()
    assert filtered.filter(pl.col("bag_id").is_in(fit_ids) & pl.col("key").is_in(val_keys)).is_empty()
    g, lists = _structures(positive, filtered, members)
    units = _signed_units(g, np.asarray([1, 0]))
    assert units.spec.tolist() == [20, 16, 19]
    assert units.k.tolist() == [1, 1]
    assert lists.row[units.col[units.c_off[:-1] + units.truth]].tolist() == [2, 1]
    mols, scans, *_ = odata.unit_instances(units, lists)
    assert set(scans) == {16, 19, 20}
    assert 4 not in mols and 71 not in scans


def test_stage3_rejects_a_truth_alias_marked_negative():
    bags, rows, _ = _roster()
    corrupted = rows.with_columns(pl.when((pl.col("bag_id") == 40) & (pl.col("row") == 99))
                                  .then(pl.lit("D" * 14)).otherwise(pl.col("key")).alias("key"))
    with pytest.raises(ValueError, match="truth-presence"):
        _present_lists(bags, corrupted)


def test_singleton_loss_propagates_to_both_heads_and_ignores_padding():
    live = torch.tensor([[[True, True, True]], [[False, False, False]]])
    u = Units(k=torch.tensor([1, 0]), n=torch.tensor([3, 0]), truth=torch.tensor([[2], [0]]),
              mol=torch.zeros(2, 3, dtype=torch.long), member=live.any(-1), live=live, prior_den=live,
              logw=torch.zeros(2, 3), query=None)
    ll = torch.tensor([[[1.0, -2.0, 0.0]], [[0.0, 0.0, 0.0]]], requires_grad=True)
    axial = torch.tensor([[[0.0, 2.0, 1.0]], [[0.0, 0.0, 0.0]]], requires_grad=True)
    loss = isoformer_loss(ll, torch.ones_like(ll), axial, u, single_query=True,
                         hard_cols=torch.tensor([[True, False, False], [False, False, False]]), hard_aux_weight=.5)
    expected = torch.nn.functional.cross_entropy((ll + axial)[0], torch.tensor([2]))
    assert loss.ce.item() == pytest.approx(expected.item())
    assert loss.units.item() == 1 and loss.qce.item() == 0.0
    loss.total.backward()
    assert torch.equal(ll.grad, axial.grad) and ll.grad[0, 0, 2] < 0 and ll.grad[1].abs().sum() == 0
