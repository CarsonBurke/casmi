"""CPU parity of the fixed reciprocal reader against independent full replays."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from scripts.v33 import reciprocal_score as reader


def test_failed_summary_only():
    last = dict(epoch=5, steps=3350, gates_passed=False, failed_gates=["a", "b", "c"])
    valid = dict(blind_split_sha256=reader.ARM_A_SHA256, history=[last])
    reader._validate_summary(valid)
    with pytest.raises(ValueError, match="failed diagnostic"):
        reader._validate_summary(dict(valid, blind_split_sha256="different"))
    with pytest.raises(ValueError, match="failed diagnostic"):
        reader._validate_summary(dict(valid, history=[dict(last, gates_passed=True)]))


def test_paired_intervals_use_same_formula_draw():
    def example(x):
        def metrics(y):
            return dict(original_auc=y, swapped_auc=y, exchange=y, correct_reversal=y)

        scores = {"forward": metrics(x)}
        for name in ("physical", "cleared"):
            for suffix in ("", "_no_templates", "_no_extras", "_neither"):
                scores[name + suffix] = metrics(x + (0.25 if not suffix else 0))
        return scores

    result = reader.summarize([example(0), example(0.5)])
    assert result["means"]["physical"]["exchange"] == 0.5
    assert result["paired_ci95"]["physical"]["exchange"] == [0.25, 0.75]
    assert result["paired_ci95"]["cleared_minus_cleared_no_templates"]["exchange"] == [0.25, 0.25]


@torch.no_grad()
def test_cached_interventions_match_independent_joint_calls(toy_world):
    rng = np.random.default_rng(101)
    base = _make_joint_model(len(toy_world["adducts"]))
    cfg = replace(
        base.pairformer.cfg, ctx_dim=24, cand_phys_dim=16, prior_clear_col_indices=tuple(range(1, 12))
    )
    model = type(base)(base.forward_model, cfg, base.joint_cfg).eval()
    for name, p in model.pairformer.named_parameters():
        if name.endswith(("head_out.weight", "ctx_fc2.weight", "res_gate")):
            p.normal_(0, 0.1)
    source = toy_world["bags"][0]
    bags = tuple(
        replace(
            b,
            cand_mc_rows=source.cand_mc_rows,
            formula_ids=source.formula_ids,
            owner_id="",
            fold_id=-1,
            target=-1,
            cand_ik14=None,
            bag_formula="",
            ctx_feat=rng.random((6, 24), dtype=np.float32),
            cand_phys_extra=rng.normal(size=(6, 12)).astype("f4"),
        )
        for b in toy_world["bags"][:2]
    )
    ms, spectra = toy_world["ms"], toy_world["packed"]
    for bad in (source, replace(bags[0], cand_mc_rows=source.cand_mc_rows[::-1])):
        with pytest.raises(ValueError, match="blinded and aligned"):
            reader.score_pair(model, (bad, bags[1]), ms, spectra, None)

    with reader.async_pack.AsyncJointBatchPrefetcher(
        [bags],
        ms,
        spectra,
        model.joint_cfg,
        cfg,
        training=False,
        num_workers=1,
        prefetch_depth=1,
    ) as stream:
        for sub, host in stream:
            actual = reader.score_pair(model, sub, ms, spectra, host)
    assert not model.pairformer._forward_pre_hooks
    assert not np.array_equal(actual["physical"], actual["physical_no_extras"])
    assert not np.array_equal(actual["cleared"][0], actual["cleared"][3])

    def crossed(b, origin):
        ctx = b.ctx_feat.copy()
        ctx[:, reader.swap.LIVE_CTX] = origin.ctx_feat[:, reader.swap.LIVE_CTX]
        return replace(b, ctx_feat=ctx, is_gen=origin.is_gen)

    for suffix, templates, extras in (
        ("", True, True),
        ("_no_templates", False, True),
        ("_no_extras", True, False),
        ("_neither", False, False),
    ):
        a, b = (
            replace(
                x,
                templates=x.templates if templates else None,
                cand_phys_extra=x.cand_phys_extra if extras else None,
            )
            for x in bags
        )
        native = model([a, b], ms, spectra, clear_priors=True)
        other = model([crossed(b, a), crossed(a, b)], ms, spectra, clear_priors=True)
        for head, key in (
            ("forward", "ll_fwd"),
            ("physical" + suffix, "ll_phys"),
            ("cleared" + suffix, "ll_total"),
        ):
            expected = torch.cat([native[key], other[key]]).numpy()
            np.testing.assert_allclose(actual[head], expected, atol=1e-5, rtol=1e-6, err_msg=head)


def test_grade_by_metric_key_even_when_rows_alias(toy_world):
    bags = [
        replace(
            b,
            cand_mc_rows=np.ones(6, dtype=np.int64),
            ctx_feat=np.zeros((6, 24)),
            cand_phys_extra=np.zeros((6, 12)),
        )
        for b in toy_world["bags"][:2]
    ]
    meta = [dict(metric_keys=list(k), formulas=["X"] * 6) for k in ("cabdef", "bacdef")]
    assert reader._grade_positions(bags, meta, [bags]) == [(2, 1)]
    with pytest.raises(ValueError, match="Ambiguous acquisition"):
        reader._grade_positions(bags[:1] * 2, meta, [bags])
