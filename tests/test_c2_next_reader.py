import torch
from test_e2s_kpack import packed, ragged_of, setup  # noqa: F401

from casmi.c2_next.reader import DecisionHead, decision_loss
from casmi.forward.data import N_PEAK_FEATURES
from casmi.spectra import MAX_CE_VALUES


def test_correct_crossed_order_reduces_objective():
    anchor = torch.tensor([[0., 1.], [0., 1.]])
    truth = torch.tensor([[True, False], [True, False]])
    donor_truth = torch.tensor([[False, True], [False, False]])
    valid = torch.ones_like(truth)
    right = torch.tensor([[2., -1.], [2., -1.]])
    correct = torch.tensor([[-2., 2.], [0., 0.]])
    wrong = torch.tensor([[2., -2.], [2., -2.]])
    loss = decision_loss(right, correct, anchor, truth, valid, valid, donor_truth)
    assert loss < decision_loss(right, wrong, anchor, truth, valid, valid, donor_truth)
    torch.testing.assert_close(loss, decision_loss(right, correct + 7., anchor, truth, valid, valid, donor_truth))


def test_uncompetitive_and_padded_lists_have_zero_gradient():
    right = torch.zeros((2, 2), requires_grad=True)
    wrong = torch.zeros_like(right, requires_grad=True)
    valid = torch.tensor([[True, False], [False, False]])
    none = torch.zeros_like(valid)
    out = decision_loss(right, wrong, torch.zeros_like(right), valid, valid, none, none)
    out.backward()
    assert out.item() == 0.
    assert right.grad.eq(0.).all()
    assert wrong.grad.eq(0.).all()


def test_scan_readout_starts_at_incumbent_and_preserves_peak_permutation():
    torch.manual_seed(12)
    model = DecisionHead(8)
    peak = torch.rand((5, N_PEAK_FEATURES + 6))
    scan = torch.rand((3, 2 * MAX_CE_VALUES + 4))
    acquisition = torch.tensor([0, 0, 1, 1, 2])
    weight = torch.rand(5)
    valid = torch.tensor([True, True, False])
    args = (peak, scan, acquisition, weight, valid)
    assert model(*args).eq(0.).all()
    model(*args).sum().backward()
    assert model.scan_readout[-1].weight.grad.ne(0.).any()
    with torch.no_grad():
        model.scan_readout[-1].weight.fill_(.25)
    order = torch.tensor([2, 4, 0, 3, 1])
    result = model(*args)
    torch.testing.assert_close(result, model(peak[order], scan, acquisition[order], weight[order], valid))
    assert result[2] == 0.
    assert not torch.isclose(result[0], result[1])


def test_wrong_acquisitions_use_the_donors_own_physical_rows_and_restore_domains():

    import numpy as np
    import polars as pl

    from casmi.e2s.kpack import PackedSpectra
    from scripts.c2_next.fit import physical_donors
    from scripts.specworld.prepare_fragment_reader_acquisitions import PreparedAcquisitions

    spectra = PackedSpectra(**{
        field: np.zeros(4, np.int64) for field in PackedSpectra.__dataclass_fields__
    })
    owners = pl.DataFrame({"qid": [10, 11], "donor_qid": [11, 10], "donor_key": ["b", "a"]})
    members = pl.DataFrame({"qid": [10, 11], "spectra": [[3, 1], [2]]})
    scans = pl.DataFrame({
        "qid": [10, 10, 10, 11, 11, 11], "scan_qid": [10, 10, 11, 11, 10, 10],
        "scan": [1, 3, 2, 2, 1, 3], "role": ["right", "right", "wrong", "right", "wrong", "wrong"],
    })
    bank = PreparedAcquisitions(
        spectra=spectra, annotations=np.empty(0), qids=owners["qid"].to_numpy(),
        right_offsets=np.array([0, 2, 3]), right_scans=np.array([2, 0, 1]),
        wrong_offsets=np.array([0, 1, 2]), wrong_scans=np.array([3, 3]),
        donor_keys=np.array(["b", "a"]), donor_qids=np.array([11, 10]), binding={},
    )
    result = physical_donors(bank, members, owners, scans, np.array([False, False]), np.array([0, 7, 6, 5]))
    np.testing.assert_array_equal(result.wrong_scans, [1, 0, 2])
    np.testing.assert_array_equal(result.wrong_offsets, [0, 1, 3])
    np.testing.assert_array_equal(result.spectra.domain_id, [7, 6, 5, 0])
    barred = physical_donors(bank, members, owners, scans, np.array([False, True]), np.array([0, 7, 6, 5]))
    assert not len(barred.wrong_scans)

def test_pathway_evidence_native_batch_preserves_padding_and_gradients(packed):  # noqa: F811
    from dataclasses import replace

    import numpy as np
    from test_forward import _shape

    from casmi.c2_next.reader import PathwayEvidence
    from casmi.e2s.kpack import PackedSpectra, RaggedCollator
    from casmi.forward.model import ForwardConfig, ForwardModel

    store, spectra = packed
    native = PackedSpectra.build(spectra, max_peaks=64, features=True)
    items = [(0, [0, 1]), (1, [3]), (2, [6])]
    shape = ragged_of(replace(_shape(store, spectra, items), peak_feats=N_PEAK_FEATURES), store, native, items)
    buf = RaggedCollator(store, native, shape)(np.array([0, 0, 1, 2]), np.array([0, 1, 3, 6]))["buf"]
    views = shape.views(buf)
    views["p_feat"][int(views["s_peaks"].sum()):] = torch.nan
    forward = ForwardModel(ForwardConfig(
        d_model=32, d_pair=32, n_layers=1, n_heads=4, library=False, noise_gate="peak",
    ))
    evidence = PathwayEvidence(forward)
    peak, scan, acquisition, weight, valid = evidence(views, shape, hits=16)
    recovered, overflow = evidence.measure(views, shape, hits=32)
    assert overflow.item() == 0
    for checked, unasserted in zip((peak, scan, acquisition, weight, valid), recovered, strict=True):
        torch.testing.assert_close(checked, unasserted)
    assert valid.sum() == 4
    assert peak.isfinite().all() and scan.isfinite().all()
    output = DecisionHead(8)(peak, scan, acquisition, weight, valid)
    assert output.eq(0.).all()
    output.sum().backward()
    assert all(parameter.grad is None for parameter in evidence.parameters())


def test_z_np_reorder_only_uses_top_formula_occupied_slots():
    import polars as pl

    from scripts.c2_next.z_np import rerank

    draws = pl.DataFrame({"qid": [7, 7, 7], "ik14": ["a", "b", "c"], "formula_rank": [1, 2, 1],
                          "drawing_rank": [1, 2, 3], "log_joint": [-1., -2., -3.]})
    score = pl.DataFrame({"qid": [7, 7], "ik14": ["a", "c"], "q_delta": [0., 3.]})
    assert rerank(draws, score, 1.)["arm_rank"].to_list() == [3, 2, 1]


def test_held_panel_sums_raw_scan_scores_and_converts_only_supported_rows(monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    import polars as pl

    from scripts.c2_next import score

    candidate = pl.DataFrame({
        "qid": [7, 7, 7], "ik14": ["a", "b", "c"], "smiles": ["a", "b", "c"], "prior": [1., 2., None],
    })
    queries = pl.DataFrame({"qid": [7], "spectra": [[5, 11]]})
    drawings = (candidate["smiles"], np.array([[0, 0], [0, 1], [-1, -1]]))
    raw = object()
    monkeypatch.setattr(score, "full_spectra", lambda source, physical: physical if source is raw else None)

    def read(_store, physical, _annotations, rows, scans):
        np.testing.assert_array_equal(physical, [5, 11])
        np.testing.assert_array_equal(rows, [0, 0, 1, 1])
        np.testing.assert_array_equal(scans, [0, 1, 0, 1])
        return rows + scans, {"tiles": 1}

    model = SimpleNamespace(score=read)
    weights = SimpleNamespace(names=("q_gap", "pmi_gap"), coef=(.5, -.25))
    q, report = score.score_panel("lane-0", candidate, queries, raw, [object()], drawings, model, weights)
    assert q["ik14"].to_list() == ["a", "b"]
    np.testing.assert_allclose(q["q_delta"].to_numpy(), [-4., 4.])
    assert (report["scored"], report["physical_scans"]) == (2, 2)
