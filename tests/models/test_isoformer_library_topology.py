import pytest
import torch

from casmi.models.isoformer.library_topology import marginal_site_fractions


def test_native_words_and_global_node_are_aligned():
    membership = torch.zeros((1, 1, 2, 130))
    membership[0, 0, 0, [0, 64, 65, 66, 129]] = torch.tensor([1., .6, .3, .1, 1.])
    membership[0, 0, 1, 66] = float("nan")
    core = torch.tensor([[[[-(1 << 63), 0], [0, 1]]]], dtype=torch.int64)
    edit = torch.tensor([[[[0, 1], [-(1 << 63), 0]]]], dtype=torch.int64)
    got = marginal_site_fractions(membership, core, edit, torch.tensor([[[True, False]]]))
    torch.testing.assert_close(got.core, torch.tensor([[[[.6, 0.], [0., 0.]]]]))
    torch.testing.assert_close(got.modified, torch.tensor([[[[.3, 0.], [0., 0.]]]]))


def test_marginal_projection_backpropagates_to_live_atoms():
    membership = torch.tensor([[[[0., .6, .4]]]], requires_grad=True)
    got = marginal_site_fractions(membership, torch.tensor([[[[1, 0]]]]), torch.tensor([[[[2, 0]]]]),
                                  torch.tensor([[[True]]]))
    assert got.core.item() == pytest.approx(.6)
    got.core.sum().backward()
    torch.testing.assert_close(membership.grad, torch.tensor([[[[0., .4, -.6]]]]))


def test_empty_donor_axis_is_neutral():
    membership = torch.zeros((1, 2, 3, 1))
    words = torch.empty((1, 2, 0, 2), dtype=torch.int64)
    got = marginal_site_fractions(membership, words, words, torch.empty((1, 2, 0), dtype=torch.bool))
    assert got.core.shape == got.modified.shape == (1, 2, 3, 0)


def _evidence(batch: int, candidates: int, peaks: int):
    from casmi.models.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES, LibraryEvidence

    width = 4
    peak = torch.zeros((batch, peaks, width, PEAK_FEATURES))
    peak[:, :, 0, 0] = 0.5
    peak[:, 0, 0, 1] = 0.4
    peak[:, 1, 0, 5] = 0.6
    peak[:, 2, 0, 1] = 0.2
    peak[:, 2, 0, 3] = 0.6
    valid = peak[..., 0] > 0
    pair = torch.zeros((batch, candidates, width, PAIR_FEATURES))
    pair[..., 1] = 1
    exact = torch.zeros((batch, candidates))
    exact[:, 0] = 0.8
    core = torch.zeros((batch, candidates, width, 2), dtype=torch.int64)
    edit = torch.zeros_like(core)
    core[..., 0, 0] = 1
    edit[..., 0, 0] = 2
    pair_ok = core[..., 0] != 0
    key = torch.zeros_like(pair_ok)
    delta = torch.zeros_like(peak[..., 0])
    from casmi.core.chem import ELEMENT_MASSES

    delta[:, 1:3, 0] = float(ELEMENT_MASSES[0])
    return LibraryEvidence(
        peak, valid, peak[..., 1] > 0, torch.zeros((batch, width, DONOR_FEATURES)), pair, key,
        flash_entropy=torch.ones((batch, width)), same_metric_key=key.clone(),
        loss_is_neutral_shift=peak[..., 5] > 0, neutral_delta=delta,
        mcs_core=core, mcs_modified=edit, mcs_valid=pair_ok,
        exact_scan_score=exact, exact_scan_valid=exact > 0,
    )


def test_topology_readout_gates_carriers_formula_and_identity():
    from casmi.models.isoformer.library_topology import LibraryTopologyReadout

    rd = LibraryTopologyReadout()
    ev = _evidence(1, 4, 4)
    ev.same_metric_key[0, 2, 0] = True
    ev.pair[0, 1, 0, 1] = 2
    valid = torch.tensor([[True, True, True, False]])
    membership = torch.zeros((1, 4, 4, 3))
    membership[:, :, 0, 1] = 1
    membership[:, :, 1:3, 2] = 1
    peak_ok = torch.tensor([[True, True, True, False]])
    initial = rd(membership, ev, peak_ok, valid)
    assert not initial.any()
    initial.sum().backward()
    torch.testing.assert_close(rd.sites.weight.grad, torch.tensor([[.4, 0., .3, 0.]]))
    torch.testing.assert_close(rd.exact.weight.grad, torch.tensor([[.8]]))
    with torch.no_grad():
        rd.sites.weight.copy_(torch.tensor([[1., -1., 2., -2.]]))
        rd.exact.weight.fill_(0.25)
    torch.testing.assert_close(rd(membership, ev, peak_ok, valid), torch.tensor([[1., .2, 0., 0.]]))
    unqualified = ev._replace(loss_is_neutral_shift=torch.zeros_like(ev.loss_is_neutral_shift))
    torch.testing.assert_close(rd(membership, unqualified, peak_ok, valid), torch.tensor([[.4, .2, 0., 0.]]))
    with pytest.raises(ValueError, match="complete Flash and topology"):
        rd(membership, ev._replace(neutral_delta=None), peak_ok, valid)


def test_native_e2e_topology_preserves_absent_logit_and_score_accounting():
    from dataclasses import replace

    from casmi.models.isoformer.model import IsoFormer
    from tests.models.test_isoformer import _tiny_cfg, _toy_inputs

    cfg = replace(_tiny_cfg(comparative=True), use_absent_head=True, use_fit_summary=True, library_analog=True,
                  library_donor_readout=True, library_flash_analog=True)
    torch.manual_seed(83)
    legacy = IsoFormer(cfg).eval()
    torch.manual_seed(83)
    treatment = IsoFormer(replace(cfg, library_topology=True)).eval()
    missing, extra = treatment.load_stage2_weights(legacy.state_dict())
    assert set(missing) == {"library_topology.sites.weight", "library_topology.exact.weight"}
    assert not extra
    bb, bag = _toy_inputs(B_q=2, K=4, P=4)
    evidence = _evidence(2, 4, 4)
    evidence.exact_scan_valid[:, 0] = bag.cand_valid[:, 0]
    scores = legacy(bb, bag, library_features=evidence)
    initial = treatment(bb, bag, library_features=evidence)
    torch.testing.assert_close(initial.score, scores.score, atol=0, rtol=0)
    torch.testing.assert_close(initial.z_absent, scores.z_absent, atol=0, rtol=0)
    with torch.no_grad():
        treatment.library_topology.exact.weight.fill_(0.5)
    after = treatment(bb, bag, library_features=evidence)
    expected_delta = evidence.exact_scan_score * evidence.exact_scan_valid * .5
    torch.testing.assert_close(after.r_iso - scores.r_iso, expected_delta)
    torch.testing.assert_close(after.score, after.ll_weighted + after.r_iso)
    torch.testing.assert_close(after.z_absent, scores.z_absent, atol=0, rtol=0)


def test_sparse_topology_matches_prefix_readout_at_physical_tail_slot():
    from casmi.models.isoformer.library_topology import LibraryTopologyReadout

    rd = LibraryTopologyReadout()
    ev = _evidence(1, 2, 4)
    valid = torch.tensor([[True, True]])
    peak_valid = torch.tensor([[True, True, True, False]])
    membership = torch.zeros((1, 2, 4, 3))
    membership[:, :, 0, 1] = 1
    membership[:, :, 1:3, 2] = 1
    with torch.no_grad():
        rd.sites.weight.copy_(torch.tensor([[1., -1., 2., -2.]]))
        rd.exact.weight.fill_(.25)
    prefix = rd(membership, ev, peak_valid, valid)

    rank = 24
    ion = torch.zeros((1, 4, 25, 3))
    ion[0, 0, rank, 0] = .2
    ion[0, 1, rank, 1:] = torch.tensor([.3, ev.neutral_delta[0, 1, 0]])
    pair = ev.pair.new_zeros((1, 2, 25, ev.pair.shape[-1]))
    pair[..., rank, :] = ev.pair[..., 0, :]
    wide = ev._replace(
        pair=pair, flash_entropy=torch.ones((1, 25)), same_metric_key=torch.zeros((1, 2, 25), dtype=torch.bool),
        mcs_core=ev.mcs_core[:, :, :1], mcs_modified=ev.mcs_modified[:, :, :1],
        mcs_valid=ev.mcs_valid[:, :, :1], mcs_slot=torch.full((1, 2, 1), rank), topology_ion=ion,
        loss_is_neutral_shift=None, neutral_delta=None,
    )
    torch.testing.assert_close(rd(membership, wide, peak_valid, valid), prefix, atol=0, rtol=0)
    occupied = wide.same_metric_key.clone()
    occupied[..., rank] = True
    wide = wide._replace(same_metric_key=occupied)
    torch.testing.assert_close(rd(membership, wide, peak_valid, valid), torch.tensor([[.2, 0.]]))
