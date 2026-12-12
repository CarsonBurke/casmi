"""Independent-arm, batching, support and paired density checks with miniature models."""

from dataclasses import replace

import numpy as np
import pytest
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33.async_pack import prepack_joint_batch_host
from scripts.v33 import peak_response_replication as scan
from scripts.v33 import peak_response_replication_stats as stats


@pytest.mark.parametrize("saturated", [False, True])
def test_batched_replication_matches_singleton_response_and_direct_calls(toy_world, saturated):
    model = _make_joint_model(len(toy_world["adducts"])).eval()
    ms, sp = toy_world["ms"], toy_world["packed"]
    bag = toy_world["bags"][0]
    sizes = np.diff(sp.off)[bag.scan_ids]
    n = int(sizes.max())
    scans = bag.scan_ids if saturated else bag.scan_ids[[sizes.argmax()]]
    b = replace(bag, target=-1, owner_id="", fold_id=-1, bag_formula="", cand_ik14=None, scan_ids=scans)
    other = scan.original.joint.take_bag_candidates(b, np.arange(len(b.cand_mc_rows))[::-1])
    batch = [b, other]
    cfg = model.joint_cfg = replace(
        model.joint_cfg,
        max_obs_peaks=n + 1,
        max_absent_peaks=2,
        separate_precursor_peak=False,
        absent_min_p_pred=0,
    )
    pf = model.pairformer
    pc = pf.cfg = replace(pf.cfg, max_obs_peaks=n + 1, max_absent_peaks=2)

    def pack(rows):
        return prepack_joint_batch_host(rows, ms, sp, cfg, pc, training=False)

    host = pack(batch)
    actual = scan.score(model, batch, ms, sp, host, check=True)
    for row, (values, direct, counts) in zip(batch, actual, strict=True):
        ref, _, expected = scan.original.score(model, [row], ms, sp, pack([row]))
        assert counts == expected
        assert counts["saturated"] == saturated
        assert len(direct) == 3
        for arm in values:
            np.testing.assert_allclose(values[arm], ref[arm], atol=2e-5)
            if arm in direct:
                np.testing.assert_allclose(values[arm], direct[arm], atol=2e-5)
    host.obs_infos[0]["n_obs"] -= 1
    with pytest.raises(ValueError, match="incompatible|Incompatible"):
        scan.score(model, batch, ms, sp, host)


def test_physical_shapes_and_scan_bound_are_preserved():
    rows = [(scan.Shape(128, 124, True), s) for s in (4, 3, 2, 1, 4, 4, 2)]
    rows += [
        (scan.Shape(128, 128, True), 1),
        (scan.Shape(127, 124, True), 2),
        (scan.Shape(128, 124, False), 1),
    ]
    layout = scan.plan(rows)
    assert sorted(i for batch in layout for i in batch) == list(range(len(rows)))
    for batch in layout:
        assert len({rows[i][0] for i in batch}) == 1 and 1 <= len(batch) <= 4
        assert sum(rows[i][0].candidates * rows[i][1] for i in batch) <= 1024


def test_primary_uses_shared_formula_weights_and_pooled_deltas_are_diluted():
    # Every formula contains one dense win and one partial loss.
    y = np.array([[0.5, 0.5, 0.5, 1.0], [1.0, 1.0, 1.0, 0.5]] * 3)
    primary, _ = stats.density(y, ["a", "a", "b", "b", "c", "c"], [1, 0] * 3)
    assert primary["all"]["family95"] == [0.0, 0.0]
    assert primary["dense"]["family95"] == [0.5, 0.5]
    assert primary["dense_minus_partial"]["family95"] == [1.0, 1.0]
    assert primary["dense_supported"] and primary["specificity_supported"]

    def results(gain):
        win = np.tile([1.0, 0.0], (3, 1))
        loss = 1 - win
        v = dict(fixed=loss, expanded=win, drop=loss, first=win if gain else loss)
        return [(v, {}, {"saturated": i % 2}) for i in range(4)]

    grading = [(str(i), ("a", "b"), [True, False]) for i in range(4)]
    prior = scan.grade.summarize(results(False), grading)
    x = stats.summarize(results(True), grading, prior, 8)
    assert x["replication"]["contrasts"]["first-fixed"]["total"]["delta"] == 0.5
    assert x["descriptive"]["affected_changes"]["first-fixed"]["total"] == 0.25
    assert x["descriptive"]["full_changes"]["first-fixed"]["total"] == 0.125


def test_underfilled_batch_does_not_copy_column_zero_into_padding(monkeypatch):
    import torch

    # The shorter row must retain neither a physical score nor a match flag
    # in the last column, even though the legal gather index there is zero.
    valid = torch.tensor([[True, True, True], [True, True, False]])
    monkeypatch.setattr(scan.static_batch, "judge_inputs", lambda *args: {"peak_valid": valid})
    kwargs = dict.fromkeys(scan.original.EDGES)
    kwargs.update(
        cand_valid=torch.ones((2, 1), dtype=torch.bool),
        peak_ll=torch.tensor([[[10.0, 11.0, 12.0]], [[20.0, 21.0, 22.0]]]),
        peak_matched=torch.ones((2, 1, 3), dtype=torch.bool),
        frag_post=torch.ones((2, 1, 3, 4)),
    )
    kwargs["cand_sketch"] = kwargs["frag_post"]
    out = scan._slice(kwargs, None, None, [np.array([0, 1, 2]), np.array([0, 2])], None, None)
    assert out["peak_ll"][1, 0].tolist() == [20.0, 22.0, 0.0]
    assert not out["peak_matched"][1, 0, 2]
    assert not out["frag_post"][1, 0, 2].any()
    assert out["cand_sketch"] is out["frag_post"]
