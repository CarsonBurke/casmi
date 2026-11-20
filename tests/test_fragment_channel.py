import json

import numpy as np
import polars as pl
import pytest
import torch

from casmi.e2s.explain import PEAK_WIDTH
from casmi.e2s.fragment_channel import (
    FRAGMENT_WIDTH, ION_WIDTH, FragmentBank, FragmentChannel, PeakAxisChannel, expand_fragments,
)
from casmi.forward.data import ITEMS, N_CARRIER, N_LOSS
from casmi.receipt import file_digest
from scripts.physics.fragment_bank import bind_views, extend_peak_basis, reusable_views


def bank():
    return FragmentBank(
        pair_off=np.array([0, 1, 3, 4, 4]),
        pair_view=np.array([0, 0, -1, 1]),
        view_scan=np.array([0, 0]),
        view_quality=np.array([1., 2 / 3]),
        scan_off=np.array([0, 2]),
        query=np.array([[.2] * PEAK_WIDTH, [.7] * PEAK_WIDTH]),
        weight=np.array([.7, .3]),
        edge_off=np.array([0, 2, 2]),
        edge_peak=np.array([0, 1]),
        edge_fragment=np.array([0, 0]),
        ion=np.array([[0.] * ION_WIDTH, [1.] * ION_WIDTH]),
        fragment=np.array([[.3] * FRAGMENT_WIDTH]),
    )


def test_molecule_control_uses_bound_graph_features_without_hidden_state():
    from scripts.physics.joint_judge import MOLECULE_WIDTH, MoleculeFragmentChannel

    channel = MoleculeFragmentChannel(width=10)
    features = np.arange(3 * MOLECULE_WIDTH, dtype=np.float32).reshape(3, MOLECULE_WIDTH) / MOLECULE_WIDTH
    channel.use_features(features)
    out = channel(torch.tensor([2, 0, 2]), torch.zeros(3, 128))
    assert out.shape == (3, 10)
    torch.testing.assert_close(out[0], out[2])
    torch.testing.assert_close(channel(torch.tensor([0, 2]), torch.ones(2, 128)), out[[1, 0]])
    assert "features" not in channel.state_dict()


def test_fragment_channel_shares_a_physical_view_and_exposes_missingness():
    channel = FragmentChannel(bank(), d=8, heads=2)
    got = channel(torch.tensor([3, 1, 0, 2]), torch.zeros(4, 5))
    assert got.shape == (4, 10)
    torch.testing.assert_close(got[0], torch.zeros(10))
    torch.testing.assert_close(got[1, :-2], got[2, :-2])
    torch.testing.assert_close(got[1, -2:], torch.tensor([.5, 1.]))
    torch.testing.assert_close(got[3, :-2], torch.zeros(8), atol=1e-7, rtol=0)
    torch.testing.assert_close(got[3, -2:], torch.tensor([1., 2 / 3]))
    got[:, :-2].square().sum().backward()
    assert channel.node[-1].weight.grad.abs().sum() > 0


def test_extend_peak_basis_matches_repeated_coordinates_and_rejects_loss():
    shared, added = extend_peak_basis(np.array([10., 20., 20., 30.]),
                                      np.array([5., 10., 20., 20., 20., 30., 40.]))
    np.testing.assert_array_equal(shared, [1, 2, 3, 5])
    np.testing.assert_array_equal(added, [0, 4, 6])
    with pytest.raises(ValueError, match="lost a cached physical peak"):
        extend_peak_basis(np.array([10., 20., 20.]), np.array([10., 20., 30.]))


def test_reusable_views_match_exact_drawings_and_scans_in_requested_order(tmp_path, monkeypatch):
    views = pl.DataFrame({"row": [8, 9], "spectrum_row": [12, 12], "view": [0, 1]})
    views.write_parquet(tmp_path / "views.parquet")
    np.save(tmp_path / "peak_mz.npy", [100.])
    stamps = {"mz.npy": (1, 2, 3, 4, 5)}
    receipt = {
        "spectra_source": {"stamps": stamps},
        "fragment_generation": "main", "overflow_generation": "extra", "overflow_rows": 2,
        "peak_basis": {name: file_digest(tmp_path / name) for name in ("views.parquet", "peak_mz.npy")},
    }
    (tmp_path / "build.json").write_text(json.dumps(receipt))
    original = bank()
    monkeypatch.setattr(FragmentBank, "open", lambda path: original)
    requests = pl.DataFrame({"row": [9, 8, 8, 10], "spectrum_row": [12, 13, 12, 12]})
    stored, match = reusable_views(tmp_path, requests, stamps, ("main", "extra", 2))
    assert stored is original
    np.testing.assert_array_equal(match, [1, -1, 0, -1])
    with pytest.raises(ValueError, match="generations"):
        reusable_views(tmp_path, requests, stamps, ("main", "different", 2))


def test_peak_cap_remaps_edges_without_changing_physical_indices_or_weights():
    b = bank()
    b.weight = np.array([.001, .009])
    b.view_spectrum_row = np.array([90, 90])
    b.peak_mz = np.array([100., 200.])
    packet = b.gather(np.array([0, 1, 2]), peak_keys=True, peak_mask=b.peak_mask(1))
    np.testing.assert_array_equal(packet["peak_index"], [1, 1])
    np.testing.assert_array_equal(packet["peak_mz"], [200., 200.])
    np.testing.assert_array_equal(packet["weight"], [.009, .009])
    np.testing.assert_array_equal(packet["edge_peak"], [0])
    np.testing.assert_array_equal(packet["ion"], np.ones((1, ION_WIDTH)))
    np.testing.assert_array_equal(packet["view_pair"], [0, 0, 1])
    np.testing.assert_array_equal(packet["requested"], [1, 2, 1])


def test_channel_cap_applies_to_pooled_and_peak_outputs_after_bank_switch():
    full = bank()
    full.view_spectrum_row = np.array([90, 90])
    capped = FragmentChannel(full, d=8, heads=2, max_peaks=1)
    complete = FragmentChannel(full, d=8, heads=2, max_peaks=2)
    complete.load_state_dict(capped.state_dict())
    ids, hidden = torch.tensor([0]), torch.zeros(1, 128)
    assert capped(ids, hidden).shape == (1, 10)
    assert not torch.equal(capped(ids, hidden), complete(ids, hidden))
    assert capped.peak_features(ids, hidden).peak_index.tolist() == [0]
    assert complete.peak_features(ids, hidden).peak_index.tolist() == [0, 1]

    swapped = bank()
    swapped.view_spectrum_row = full.view_spectrum_row
    swapped.weight = full.weight[::-1].copy()
    capped.use_bank(swapped, np.array([0]))
    features = capped.peak_features(ids, hidden)
    assert features.peak_index.tolist() == [1]
    assert features.pair.tolist() == [0]
    assert features.view_pair.tolist() == features.peak_view.tolist() == [0]


def test_peak_axis_mixes_candidates_within_physical_peaks_and_lists():
    b = bank()
    b.pair_qid = np.array([7, 7, 7, 8])
    axial = PeakAxisChannel(b, d=8, heads=2, across_candidates=True)
    pooled = PeakAxisChannel(b, d=8, heads=2)
    pooled.load_state_dict(axial.state_dict())
    ids, hidden = torch.arange(4), torch.zeros(4, 3)
    result = axial(ids, hidden)
    # An observed, unexplained candidate sees its peers; an unavailable view
    # has no cells and contributes no support or context.
    assert result[2, :-2].abs().sum() > 0
    torch.testing.assert_close(pooled(ids, hidden)[2, :-2], torch.zeros(8))
    torch.testing.assert_close(result[3], torch.zeros(10))
    perm = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(axial(ids[perm], hidden[perm]), result[perm])
    result.square().sum().backward()
    assert axial.axis_key.weight.grad.abs().sum() > 0
    b.pair_qid = np.array([7, 7, 8, 8])
    torch.testing.assert_close(axial(ids, hidden)[2, :-2], torch.zeros(8))
    torch.testing.assert_close(axial(ids[3:], hidden[3:]), torch.zeros(1, 10))


def test_peak_axis_keeps_unexplained_groups_neutral():
    channel = PeakAxisChannel(bank(), d=8, heads=2, across_candidates=True)
    hidden = torch.randn(4, 8)
    result = channel.peer_cells(hidden, torch.zeros(4, dtype=torch.bool), torch.tensor([0, 0, 1, 1]), 2)
    torch.testing.assert_close(result, torch.zeros_like(hidden))


def test_peak_axis_rejects_duplicate_physical_scan_cells():
    import pytest

    b = bank()
    b.pair_qid = np.array([7, 7, 7, 8])
    b.pair_view[2] = b.pair_view[1]
    with pytest.raises(ValueError, match="same physical scan"):
        b.gather(np.array([1]), candidate_cells=True)


def test_control_ranks_average_ties_and_require_complete_scored_lists():
    import pytest

    from scripts.physics.read_control import ranks

    roster = pl.DataFrame({"qid": [0, 0, 1, 1], "drawing_id": [0, 1, 0, 1],
                           "bag_id": ["a", "a", "b", "b"], "is_true": [True, False] * 2})
    scores = roster.select("qid", "drawing_id").head(2).with_columns(score=pl.lit(0.))
    assert ranks(roster, scores).select("bag_id", "rr", "top1").rows() == [("a", .75, .5)]
    with pytest.raises(ValueError, match="Partially scored"):
        ranks(roster, scores.head(1))


def test_native_peak_match_expands_every_registered_fragment_for_the_ion():
    h0 = 3 * N_CARRIER * N_LOSS
    peak, frag, attrs = expand_fragments(
        np.array([0, 2]), np.array([h0, ITEMS + h0 + 2]), np.zeros(2),
        np.array([100., 150., 200.]), np.array([0, 2, 3]), np.array([3, 8, 4]),
    )
    np.testing.assert_array_equal(peak, [0, 0, 2])
    np.testing.assert_array_equal(frag, [3, 8, 4])
    np.testing.assert_array_equal(attrs[:, 1], [0., 0., .5])


def test_fragment_bank_keeps_truncated_records_and_preserves_pair_order():
    roster = pl.DataFrame({"qid": [2, 1, 1, 3], "drawing_id": [3, 1, 2, 3],
                           "row": [8, 7, None, 8], "fragment_status": [1, 0, -1, -1],
                           "spectrum_rows": [[3, 2], [2], [2, 3], [3]]})
    views, offs, index = bind_views(roster)
    assert views.select("row", "spectrum_row").rows() == [(7, 2), (8, 2), (8, 3)]
    np.testing.assert_array_equal(offs, [0, 2, 3, 5, 6])
    np.testing.assert_array_equal(index, [2, 1, 0, -1, -1, -1])


def test_simulated_peaks_merge_duplicate_masses_without_reapplying_intensity_power():
    from casmi.e2s.simulated_peaks import ion_peaks

    mz, weight = ion_peaks(np.array([200., 100., 200., 90.]), np.log([.25, .25, .5, .0], where=[1, 1, 1, 0], out=np.full(4, -np.inf)))
    np.testing.assert_array_equal(mz, [100., 200.])
    np.testing.assert_allclose(weight, [.25, .75])


def test_synthetic_roster_draws_distinct_same_formula_alternatives():
    from scripts.physics.synthetic_roster import make_lists

    rows = pl.DataFrame({"prior_row": [1, 4, 3, 2], "row": [10, 13, 11, 12],
                         "formula": ["A", "A", "A", "B"], "metric_key": ["D", "D", "E", "J"],
                         "fragment_status": [0, 0, 1, 0]})
    simulated = np.array([[0, 0], [0, 1], [1, 0], [0, 0], [1, 0]], dtype=bool)
    got = make_lists(rows, simulated, 2, 2)
    assert got["row"].to_list() == [10, 11]
    assert got["is_true"].to_list() == [True, False]
    assert got["spectrum_rows"].to_list() == [[3], [3]]


def test_joint_batching_preserves_lists_under_sparse_edge_budget():
    import pytest

    from scripts.physics.train_joint import pack_lists, pair_cells, pair_cost

    channel = FragmentChannel(bank(), d=8, heads=2)
    np.testing.assert_array_equal(pair_cost(channel), [2, 2, 0, 0])
    groups = [[0, 2], [1, 3]]
    assert list(pack_lists(groups, pair_cost(channel), 4, 3, 2)) == [[[0, 2]], [[1, 3]]]
    np.testing.assert_array_equal(pair_cells(channel), [2, 2, 2, 0])
    assert list(pack_lists(groups, pair_cost(channel), 4, 9, 2,
                           cells=pair_cells(channel), cell_budget=5)) == [[[0, 2]], [[1, 3]]]
    with pytest.raises(ValueError, match="priced batch budget"):
        list(pack_lists(groups, pair_cost(channel), 4, 1, 2))
    with pytest.raises(ValueError, match="candidate-peak cells"):
        list(pack_lists(groups, pair_cost(channel), 4, 9, 2, cells=pair_cells(channel), cell_budget=3))


def test_fragment_sham_preserves_views_fragments_and_ion_relations():
    b = bank()
    real = b.gather(np.array([1, 0, 2]))
    sham = b.gather(np.array([1, 0, 2]), shuffle_alignment=True)
    np.testing.assert_array_equal(real["edge_peak"], [0, 1])
    np.testing.assert_array_equal(sham["edge_peak"], [1, 0])
    for key in real.keys() - {"edge_peak"}:
        np.testing.assert_array_equal(sham[key], real[key])


def test_factored_attention_matches_dense_edges_and_gradients():
    channel = FragmentChannel(bank(), d=8, heads=2)
    q = torch.randn(3, 8, requires_grad=True)
    fragments = torch.randn(3, FRAGMENT_WIDTH, requires_grad=True)
    ion = torch.randn(5, ION_WIDTH, requires_grad=True)
    peak = torch.tensor([0, 0, 1, 1, 1])
    frag = torch.tensor([0, 1, 1, 2, 2])
    k, v = (channel.node(fragments)[frag] + channel.edge(ion)).chunk(2, -1)
    raw = (q[peak].reshape(-1, 2, 4) * k.reshape(-1, 2, 4)).sum(-1) / 2
    expected = []
    for pos in range(len(q)):
        select = peak == pos
        mass = torch.cat([raw[select], raw.new_zeros(1, 2)]).softmax(dim=0)[:-1]
        expected.append((mass[:, :, None] * v[select].reshape(-1, 2, 4)).sum(0).flatten())
    dense = torch.stack(expected)
    actual = channel.attend(q, fragments, ion, peak, frag)
    torch.testing.assert_close(actual, dense)
    wrt = (q, fragments, ion, channel.edge.weight, channel.node[-1].weight)
    for new, old in zip(torch.autograd.grad(actual.square().sum(), wrt),
                        torch.autograd.grad(dense.square().sum(), wrt), strict=True):
        torch.testing.assert_close(new, old, atol=1e-6, rtol=1e-5)


def test_pretraining_limits_are_nested_complete_lists(tmp_path):
    from scripts.physics.train_joint import frame_of

    p = tmp_path / "roster.parquet"
    pl.DataFrame({"qid": [4, 4, 5, 5, 6, 6], "drawing_id": [0, 1] * 3, "is_true": [1, 0] * 3}).write_parquet(p)
    stage = {"roster": str(p)}
    first, second, all_rows = (frame_of(stage, k) for k in (1, 2, None))
    assert set(first["qid"]) < set(second["qid"]) < set(all_rows["qid"])
    assert first.height == 2 and second.height == 4


def test_peak_channel_retains_identity_and_joint_gradients_without_scalar_aggregation():
    b = bank()
    b.view_spectrum_row = np.array([41, 41])
    b.peak_mz = np.array([112.3456789, 220.3456789])
    channel = FragmentChannel(b, d=8, heads=2)
    ids = torch.tensor([3, 2, 0, 1])
    hidden = torch.zeros(4, 5)
    output = channel.peak_features(ids, hidden)
    assert output.hidden.shape == (4, 8)
    assert output.hidden.requires_grad
    assert output.pair.tolist() == [1, 2, 3]
    assert output.view_pair.tolist() == [1, 0, 0]
    assert output.peak_view.tolist() == [0, 0, 1, 1]
    assert output.peak_index.tolist() == [0, 1, 0, 1]
    assert output.spectrum_row.tolist() == [41, 41]
    assert output.peak_mz.dtype == torch.float64
    old = channel(ids, hidden)
    pooled = torch.zeros(2, 8).index_add_(0, output.peak_view, output.hidden * output.weight[:, None])
    torch.testing.assert_close(old[output.pair, :-2], pooled[output.view_pair])
    output.hidden.square().sum().backward()
    assert channel.node[-1].weight.grad.abs().sum() > 0
    empty = channel.peak_features(torch.tensor([3]), hidden[:1])
    assert empty.hidden.shape == (0, 8) and empty.requested.tolist() == [0]


def test_overflow_contains_only_complete_third_depth():
    from casmi.e2s.fragment_overflow import missing_depth_three
    from casmi.fragments import enumerate_fragments

    bonds = np.array([[0, 1], [0, 2], [0, 3], [0, 4]])
    atoms = np.zeros((5, 9), dtype=np.int8)
    atoms[:, 0] = 1
    a = missing_depth_three(atoms, bonds)
    lo, hi, depth, cuts, capped = enumerate_fragments(5, bonds[:, 0], bonds[:, 1], 3, 4096)
    assert not capped
    wanted = depth == 3
    for name, values in (("frag_lo", lo), ("frag_hi", hi), ("frag_cuts", depth), ("frag_cut_bonds", cuts)):
        np.testing.assert_array_equal(a[name], values[wanted])
