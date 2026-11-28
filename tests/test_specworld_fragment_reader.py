from dataclasses import replace

import numpy as np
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
)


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
