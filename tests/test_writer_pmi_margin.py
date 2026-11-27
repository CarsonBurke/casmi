from __future__ import annotations

import torch
from torch.nn import functional as F

from casmi.aligned.pmi_margin import losses


def test_truth_supervision_masks_padding_and_only_anchors_truth():
    logp = torch.tensor([[-10., -12., -1.], [-20., -22., -28.]], requires_grad=True)
    null = torch.tensor([[-14., -18., -20.], [-25., -25., -24.]])
    targets = torch.tensor([[5, 3, 7], [10, 3, 8]])
    valid = torch.tensor([[True, True, False], [True, True, True]])
    rank, acquisition, anchor = losses(logp, null, targets, valid, torch.arange(2), .5)
    expected = (torch.logsumexp(torch.tensor([0., 1.]), 0)
                + torch.logsumexp(torch.tensor([0., -1., -4.5]), 0)) / 2
    torch.testing.assert_close(rank, expected)
    torch.testing.assert_close(acquisition, torch.tensor(0.))
    torch.testing.assert_close(anchor, torch.tensor(2.))
    rank.backward(retain_graph=True)
    assert logp.grad[0, 2] == 0 and logp.grad[0, 0] < 0 < logp.grad[0, 1]
    (anchor_grad,) = torch.autograd.grad(anchor, logp)
    torch.testing.assert_close(anchor_grad, torch.tensor([[-.1, 0., 0.], [-.05, 0., 0.]]))


def test_matched_acquisition_retains_gradients_and_cancels_drawing_prior():
    logp = torch.tensor([[-8., -17.], [-10., -11.], [-8., -9.]], requires_grad=True)
    null = torch.tensor([[-15., -23.], [-23., -15.], [-9., -13.]])
    offset = torch.tensor([[6., -2.], [-2., 6.], [3., 1.]])
    targets = torch.ones_like(logp)
    valid = torch.ones_like(logp, dtype=torch.bool)
    partner = torch.tensor([1, 0, 2])
    ranking, acquisition, _ = losses(logp, null, targets, valid, partner, .25)
    shifted = losses(logp + offset, null + offset, targets, valid, partner, .25)
    torch.testing.assert_close(ranking, shifted[0])
    torch.testing.assert_close(acquisition, shifted[1])
    torch.testing.assert_close(acquisition, F.softplus(torch.tensor([-.75, -1.75])).mean())
    (grad,) = torch.autograd.grad(acquisition, logp)
    assert (grad[:2, 0] < 0).all() and (grad[:2, 1] > 0).all()
    assert (grad[2] == 0).all()


def test_same_token_rows_share_null_only_when_formula_bytes_agree():
    import numpy as np

    from scripts.aligned.pmi_margin_fit import exact_null_rows

    tokens = np.array([[[[1, 8, 2], [1, 9, 2]], [[1, 8, 2], [1, 8, 2]]]])
    # A robust cache keys every formula component, including hydrogen.
    formula = np.array([[[1, 2], [1, 3]]], dtype=np.int16)
    unique, inverse = exact_null_rows(tokens.astype(np.uint8), formula)
    assert len(unique) == 3 and inverse[2] == inverse[3] and inverse[0] != inverse[2]


def test_writer_permutation_nominations_use_their_own_scores_and_keep_absent_truths(tmp_path):
    import numpy as np
    import polars as pl

    from scripts.aligned.pmi_margin_eval import nominal_rows, read_scope, score_rows

    first = pl.DataFrame({"qid": [0] * 65, "ik14": [str(i) for i in range(65)], "pool": ["db"] * 65,
                         "ok": [False, *([True] * 64)]})
    table, kin = tmp_path / "table.parquet", tmp_path / "kin.parquet"
    first.write_parquet(table)
    first.select("qid", "ik14").with_columns(score=pl.Series(np.arange(65))).write_parquet(kin)
    roster = nominal_rows(table, kin)
    assert len(roster) == 64 and "0" not in roster["ik14"]
    labels = pl.DataFrame({"qid": np.arange(500), "ik14": ["x"] * 500, "is_true": [True] * 500,
                           "formula": ["CH4"] * 500})
    model = labels.with_columns(writer_perm=pl.lit(-2.), writer_prior=pl.lit(-5.))
    base = labels.with_columns(writer_prior=pl.lit(-6.))
    rows = score_rows(model, base, "writer_perm")
    assert rows["live_pmi"][0] == 3. and rows["frozen_pmi"][0] == 4.
    got = read_scope(labels.select("qid", "ik14", "is_true"), rows.head(250))
    assert got["canonical"] == {"mrr25": .5, "finite_truths": 250}


def test_compacted_context_matches_masked_native_attention():
    import numpy as np

    from casmi.aligned.writer import ContextAttention
    from scripts.aligned.pmi_margin_fit import context_order

    token = np.array([[[[2, 3, 0], [0, 0, 0]], [[0, 0, 0], [4, 0, 0]], [[0, 0, 0], [0, 0, 0]]]])
    order = torch.from_numpy(context_order(token, 0)[0])
    assert order.shape == (3, 3)
    mask = torch.tensor([[True, True, True, False, False, False, False, False],
                         [False, False, False, False, True, True, False, False],
                         [False] * 8])
    query, context = torch.randn(6, 4, 16), torch.randn(3, 8, 16)
    attention = ContextAttention(16, 4)
    owner = torch.tensor([0, 1, 1, 2, 0, 2])
    row = torch.arange(3)[:, None]
    torch.testing.assert_close(attention(query, context, mask, owner),
                               attention(query, context[row, order], mask[row, order], owner))


def test_swapped_rejection_only_backpropagates_to_wrong_drawings():
    from casmi.aligned.pmi_margin import swapped_excess

    logp = torch.tensor([[-8., -17.], [-10., -11.], [-8., -9.]], requires_grad=True)
    null = torch.tensor([[-15., -23.], [-23., -15.], [-9., -13.]], requires_grad=True)
    partner = torch.tensor([1, 0, 2])
    valid = torch.ones_like(logp, dtype=torch.bool)
    value = swapped_excess(logp, null, valid, partner, .25)
    torch.testing.assert_close(value, torch.tensor(.75))
    grad, null_grad = torch.autograd.grad(value, (logp, null), allow_unused=True)
    assert null_grad is None
    assert (grad[:2, 1] > 0).all() and (grad[:, 0] == 0).all() and (grad[2] == 0).all()
    valid[1, 1] = False
    torch.testing.assert_close(swapped_excess(logp, null, valid, partner, .25), torch.tensor(1.))
    below = logp.detach() - 20
    assert swapped_excess(below, null, valid, partner, .25) == 0


def test_np_switch_menu_uses_distinct_owner_specific_roles():
    from scripts.aligned.pmi_margin_batches import np_switch_menu

    far = {"key": "far", "near": -1}
    near = {"key": "near", "near": 7}
    peer = {"key": "peer"}
    owner = {"key": "owner", "mol_id": 7, "menu": [far, near, peer]}
    switches = {7: [peer, near], 8: [far]}
    assert np_switch_menu(owner, peer, switches) == [far, near]
    assert np_switch_menu(owner, peer, {8: [far]}) is None


def test_frozen_rank_has_no_formula_only_score():
    import numpy as np

    from scripts.aligned.pmi_frozen_rank import reduce_tokens

    target = np.array([1, 1, 3, 4])
    nll = np.array([[2., 3.], [4., 1.], [5., 5.], [np.nan, 0.]])
    rows, canon = reduce_tokens(target, nll, np.array([0, 0, 1, 2]), 4, 5)
    np.testing.assert_array_equal(rows[0, 2:4], [1., -3.])
    np.testing.assert_array_equal(canon[:2], [-6., -5.])
    assert (rows[1] @ np.arange(10)) == 0.
    assert np.isnan(rows[2:]).all()


def test_frozen_rank_veto_compares_the_wrong_truth_to_the_np_rival():
    from scripts.aligned.pmi_frozen_rank import loss_terms

    scores = torch.tensor([[[10., 2., 0., 20.], [10., 3., 1., 20.]]], requires_grad=True)
    _, _, veto = loss_terms(scores)
    (grad,) = torch.autograd.grad(veto, scores)
    assert (grad[..., 1] > 0).all() and (grad[..., 2] < 0).all()
    assert (grad[..., (0, 3)] == 0).all()
