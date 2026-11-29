from dataclasses import replace

import numpy as np
import polars as pl
import pytest
import torch
from test_e2s_kpack import packed, ragged_of, setup  # noqa: F401
from test_forward import _shape

from casmi.chem import ELEMENTS
from casmi.e2s.gpumatch import ITEMS
from casmi.e2s.kpack import PackedSpectra, RaggedCollator
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.model import ForwardConfig
from casmi.specworld.fragment_reader import (
    FragmentReader,
    annotation_moments,
    fragment_moments,
    listwise_loss,
    mine_candidates,
)
from scripts.specworld.fragment_reader_roster import check_offsets
from scripts.specworld.profile_fragment_reader import (
    ProfileShape,
    catalogue_debug_positions,
    mixed_debug_positions,
)


def test_combined_debug_selects_two_exclusive_rivals_per_source_per_owner():
    flags = np.array([1, 7, 2, 4, 4, 1, 2, 3, 1, 2, 4, 1, 2, 4])
    starts, counts = np.array([0, 7]), np.array([7, 7])
    rows = mixed_debug_positions(flags, starts, counts, (1, 2, 4))
    np.testing.assert_array_equal(rows, [[0, 2, 3, 4, 5, 6], [8, 9, 10, 11, 12, 13]])
    with pytest.raises(ValueError, match="exclusive rivals"):
        mixed_debug_positions(flags, starts, np.array([7, 6]), (1, 2, 4))


def test_catalogue_debug_preserves_canonical_key_order_with_a_scored_tail():
    positions = np.arange(80).reshape(2, 40)
    ranks = np.stack((np.arange(1, 41)[::-1], np.roll(np.arange(1, 41), 3)))
    selected = catalogue_debug_positions(positions, ranks)
    np.testing.assert_array_equal(selected, [[7, 38, 39], [43, 44, 75]])
    ranks[0, 7] = 32
    with pytest.raises(ValueError, match="complete V7 draw"):
        catalogue_debug_positions(positions, ranks)


def test_shared_roster_offsets_keep_empty_owners_and_reject_cross_owner_rows():
    owners = pl.DataFrame({"qid": [11, 12, 13], "negative_count": [2, 0, 1], "negative_offset": [0, 2, 2]})
    negative = pl.DataFrame({"qid": [11, 11, 13], "metric_key": ["A", "B", "A"], "source_flags": [1, 3, 4]})
    np.testing.assert_array_equal(check_offsets(owners, negative), [0, 2, 2, 3])
    with pytest.raises(ValueError, match="exact owner ranges"):
        check_offsets(owners, negative.with_columns(pl.Series("qid", [11, 12, 13])))
    with pytest.raises(ValueError, match="proposal source"):
        check_offsets(owners, negative.with_columns(pl.Series("source_flags", [1, 3, 8])))


def test_current_model_mining_uses_each_source_and_keeps_distinct_rivals():
    scores = torch.tensor([[0., 8., 7., 6., 5., 4., 9., 3.]])
    positive = torch.tensor([[True, False, False, False, False, False, False, False]])
    valid = torch.tensor([[True, True, True, True, True, True, False, True]])
    # Positions 1 and 3 are present in two proposal pools.
    sources = torch.tensor([[0, 3, 1, 6, 2, 4, 7, 4]])
    selected = mine_candidates(scores, positive, valid, sources, (1, 1, 1))
    assert selected.tolist() == [[True, True, False, True, False, False, False, False]]
    scores[0, 5] = 10.
    refreshed = mine_candidates(scores, positive, valid, sources, (1, 1, 1))
    assert refreshed.tolist() == [[True, True, False, False, False, True, False, False]]


def test_grouped_fragment_attention_keeps_all_origins():
    key = torch.tensor([[1., 2.], [4., 1.], [3., 3.], [100., 100.]])
    value = torch.tensor([[.5, 1.], [1., 0.], [0., .5], [1., 1.]])
    group = torch.tensor([0, 1, 0, 2])
    actual = fragment_moments(key, value, group, 2)
    expected = torch.stack([
        torch.cat((key[group == i].sum(0), (key * value)[group == i].sum(0)))
        for i in range(2)
    ])
    torch.testing.assert_close(actual, expected)


def test_annotation_pool_is_mass_weighted_and_padding_is_inert():
    counts = torch.tensor([[1, 0], [3, 2], [-100, -100]])
    peak = torch.tensor([0, 0, 1])
    error = torch.tensor([0., 1., torch.nan])
    result = annotation_moments(counts, peak, error, torch.tensor([True, True, False]), 3)
    assert result.isfinite().all()
    assert result[1:].count_nonzero() == 0
    assert torch.log(torch.tensor(2.)) < result[0, 0] < torch.log(torch.tensor(4.))


def test_listwise_loss_uses_exact_targets_and_uniform_wrong_logits():
    score = torch.tensor([[0., 2., 1.], [10., 5., 99.]], requires_grad=True)
    target = torch.tensor([[False, True, False], [True, False, True]])
    valid = torch.tensor([[True, True, True], [True, True, False]])
    base = (-score[0].log_softmax(0)[1] - score[1, :2].log_softmax(0)[0]) / 2
    wrong = torch.tensor([[2., 2., 2.], [3., 3., float('nan')]], requires_grad=True)
    actual = listwise_loss(score, target, valid, wrong=wrong)
    torch.testing.assert_close(actual, base)
    actual.backward()
    assert score.grad[1, 2] == 0
    assert score.grad[0, 1] < 0
    assert wrong.grad.isfinite().all()


def test_native_reader_gradients_and_padding(packed):  # noqa: F811
    store, spectra = packed
    spec = PackedSpectra.build(spectra, max_peaks=64, features=True)
    items = [(0, [0, 1]), (1, [3]), (2, [6])]
    base = replace(_shape(store, spectra, items), peak_feats=N_PEAK_FEATURES)
    shape = ragged_of(base, store, spec, items)
    qualified = ProfileShape(shape, 1, 4, 16, shape.peaks * ITEMS * 16, with_source_flags=True)
    layout, size = qualified.layout()
    assert all(layout[name] == field for name, field in shape.layout()[0].items())
    staged = qualified.views(torch.zeros(size, dtype=torch.uint8))
    staged["source_flags"][0] = torch.tensor([0, 1, 2, 4], dtype=torch.uint8)
    assert staged["source_flags"].tolist() == [[0, 1, 2, 4]]
    buf = RaggedCollator(store, spec, shape)(np.array([0, 0, 1, 2]), np.array([0, 1, 3, 6]))["buf"]
    raw = shape.views(buf)
    peaks = int(raw["s_peaks"].sum())
    raw["p_feat"][peaks:] = torch.nan
    annotations = torch.zeros(shape.upeaks, 2 * len(ELEMENTS) + 1)
    annotations[peaks:] = torch.nan
    model = FragmentReader(ForwardConfig(d_model=32, n_layers=1, n_heads=4, library=False))
    scores, counters = model(raw, shape, annotations, hits=16)
    assert counters["edges"] > 0
    assert counters["edge_overflow"] == counters["hit_overflow"] == 0
    assert scores[4:].count_nonzero() == 0
    assert scores[:4].isfinite().all()
    scores[:4].sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())

    with torch.no_grad():
        raw["s_lib"].fill_(127)
        raw["s_domain"].fill_(127)
        unseen_source, sparse = model(raw, shape, annotations, hits=16, window_capacity=shape.peaks * ITEMS * 16)
    assert sparse["edges"] == counters["edges"]
    assert sparse["edge_overflow"] == sparse["hit_overflow"] == 0
    torch.testing.assert_close(scores, unseen_source, atol=0., rtol=0.)


def test_validation_reciprocal_ranks_match_the_metric_tie_policy():
    from casmi.metric import grouped_rr
    from casmi.specworld.fragment_reader import reciprocal_ranks

    scores = torch.tensor([[3., 5., 3., 1.], [2., 2., 2., 0.], [1., 4., 0., 0.], [9., 0., 0., 0.]])
    positive = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 0]], dtype=torch.bool)
    valid = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 1, 0], [1, 0, 0, 0]], dtype=torch.bool)
    rr, competitive = reciprocal_ranks(scores, positive, valid)
    assert competitive.tolist() == [True, True, True, False]
    for row in range(3):
        keep = valid[row].numpy()
        expected = grouped_rr(np.array([0]), positive[row].numpy()[keep], scores[row].numpy()[keep])
        assert rr[row].item() == pytest.approx(float(expected[0]))
