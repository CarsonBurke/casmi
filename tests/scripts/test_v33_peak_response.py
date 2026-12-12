from dataclasses import replace

import numpy as np
import pytest
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33.async_pack import prepack_joint_batch_host
from scripts.v33 import peak_response as pr
from scripts.v33 import peak_response_report as rr


@pytest.mark.parametrize("saturated", [False, True])
def test_one_physical_grid_matches_all_three_direct_arms(toy_world, saturated):
    model = _make_joint_model(len(toy_world["adducts"])).eval()
    ms, sp = toy_world["ms"], toy_world["packed"]
    bag = toy_world["bags"][0]
    sizes = np.diff(sp.off)[bag.scan_ids]
    i = int(sizes.argmax())
    assert sizes.min() > 0 and sizes[i] >= 2
    n = int(sizes[i])
    sids = bag.scan_ids if saturated else bag.scan_ids[[i]]
    # Widening a single scan recovers a deliberately template-matched ion.
    sid = sids[0]
    lo, hi = sp.off[sid : sid + 2]
    omitted = np.lexsort((sp.mz[lo:hi], -sp.w[lo:hi]))[-1]
    t = replace(bag.templates[0], mz=np.array([sp.mz[lo + omitted]]), intensity=np.array([1.0]), sketch=None)
    blind = replace(
        bag, target=-1, owner_id="", fold_id=-1, bag_formula="", cand_ik14=None, scan_ids=sids, templates=[t]
    )
    cfg = replace(
        model.joint_cfg,
        max_obs_peaks=n + 1,
        max_absent_peaks=2,
        separate_precursor_peak=False,
        absent_min_p_pred=0,
    )
    assert pr._eligible(blind, sp, replace(cfg, max_obs_peaks=n - 1))
    assert not pr._eligible(blind, sp, replace(cfg, max_obs_peaks=2 * n))
    model.joint_cfg = cfg
    pf = model.pairformer
    pc = replace(pf.cfg, max_obs_peaks=n + 1, max_absent_peaks=2)
    pf.cfg = pc
    packed = prepack_joint_batch_host([blind], ms, sp, cfg, pc, training=False)
    values, direct, counts = pr.score(model, [blind], ms, sp, packed, check=True)
    assert model.joint_cfg == cfg and pf.cfg == pc
    assert not pf._forward_pre_hooks
    assert counts["saturated"] == int(saturated)
    assert counts["added"] == counts["removed"] == 1 + int(saturated)
    if not saturated:
        assert counts["template_flag_changes"] > 0
    assert set(values) == set(rr.ARMS) and len(direct) == 3
    for key, ref in direct.items():
        np.testing.assert_allclose(values[key], ref, atol=2e-5)
    with pytest.raises(ValueError, match="blinded"):
        pr.score(model, [replace(blind, target=0)], ms, sp, packed)


def test_priority_prefix_can_be_any_subset_of_physical_columns():
    pool = dict(n_abs=3, abs_scan_idx=[0, 0, 1], abs_mz=[12.0, 14.0, 14.0])
    kept = dict(n_abs=2, abs_scan_idx=[0, 1], abs_mz=[14.0, 14.0])
    assert pr._indices(pool, kept, "abs").tolist() == [1, 2]
    with pytest.raises(ValueError, match="ambiguous"):
        pr._indices(pool, {**kept, "abs_scan_idx": [1, 1]}, "abs")


def test_conditional_report_groups_by_formula_and_checks_direct_ties():
    keys = ("a", "b")
    truth = [True, False]
    win = np.tile([2.0, 1.0], (3, 1))
    loss = np.tile([1.0, 2.0], (3, 1))
    tie = win * 0
    assert np.array_equal(rr.grade(tie, keys, truth)[:, 0], np.full(3, 0.75))
    assert np.all(rr.grade(win, keys, [False, False]) == 0)

    def obs(x, y, z, s):
        return {"expanded": x, "fixed": x, "drop": y, "first": z}, {}, {"saturated": s}

    rows = [obs(loss, win, win, 0), obs(win, win, loss, 1), obs(tie, win, win, 1)]
    grading = [(f, keys, truth) for f in ("X", "X", "Y")]
    report = rr.summarize(rows, grading)
    assert report["formulas"] == 2 and report["n"] == 3
    primary = report["contrasts"]["first-fixed"]["total"]
    assert (primary["wins"], primary["losses"]) == (2, 1)
    assert primary["gain"] == 0.25 and primary["loss"] == 1 / 6
    assert primary["ci95"] == [0.0, 0.25]
    assert report["total_first_minus_fixed"]["partial"]["delta"] == 0.5
    rows[0][1].update(fixed=win, drop=win, first=win)
    with pytest.raises(ValueError, match="rank mismatch"):
        rr.summarize(rows, grading)
