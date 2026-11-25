from dataclasses import replace

import torch
from test_isoformer import _randomize_zero_inits, _tiny_cfg, _toy_inputs

from casmi.chem import ELEMENTS
from casmi.isoformer.carrier_product import peer_contrast, product_posterior, retention_correction
from casmi.isoformer.model import IsoFormer
from casmi.omni.contracts import EdgeTable


def test_retention_odds_and_noise_normalized_product_posterior():
    # A retained and a transferred hypothesis compete at the first peak. The second peak can
    # be explained only by one transfer hypothesis or noise. No hypothesis explains peak two.
    raw = torch.log(torch.tensor([2.0, 3.0, 4.0, float("nan")]))
    peaks = torch.tensor([0, 0, 1, 3])
    real = torch.tensor([True, True, True, False])
    retain = torch.tensor([True, False, False, False])
    transfer = ~retain & real
    null = product_posterior(raw, torch.zeros_like(raw), peaks, real, retain, transfer, 3)
    torch.testing.assert_close(null, torch.tensor([[0, 5 / 6, 2 / 6, 3 / 6], [0, 4 / 5, 0, 4 / 5], [0, 0, 0, 0]]))
    odds = torch.zeros(4, requires_grad=True)
    initial = retention_correction(odds, retain, real)
    assert torch.equal(initial, torch.zeros(4))
    initial.sum().backward()
    assert torch.equal(odds.grad, torch.tensor([0.5, -0.5, -0.5, 0.0]))
    assert torch.isfinite(retention_correction(torch.full((4,), -1000.0), retain, real)).all()

    # p(retains)=3/4 shifts the matching ion odds by factors of 1.5 and .5,
    # preserving the unit default scale across both states.
    delta = retention_correction(torch.log(torch.tensor([3.0, 3.0, 3.0, 3.0])), retain, real)
    torch.testing.assert_close(delta.exp(), torch.tensor([1.5, 0.5, 0.5, 1.0]))
    result = product_posterior(raw, delta, peaks, real, retain, transfer, 3)
    torch.testing.assert_close(result[0], torch.tensor([torch.log(torch.tensor(5.5 / 6)), 4.5 / 5.5, 3 / 5.5, 1.5 / 5.5]))
    torch.testing.assert_close(result[1], torch.tensor([torch.log(torch.tensor(3 / 5)), 2 / 3, 0, 2 / 3]))


def test_comparative_product_evidence_uses_only_other_same_formula_context_candidates():
    starts = torch.tensor([1.0, 3.0, 7.0, 9.0, float("nan")])
    evidence = starts[None, :, None, None].expand(1, 5, 2, 4)
    formula = torch.ones(1, 5, len(ELEMENTS), dtype=torch.int16)
    formula[:, 2, 1] = 257  # Must remain distinct from H1 after packing.
    ctx_mask = torch.tensor([[True, True, True, False, True]])
    cand_valid = torch.tensor([[True, True, True, True, False]])
    valid = cand_valid[..., None].expand(1, 5, 2).clone()
    valid[:, 1, 1] = False
    contrast, has = peer_contrast(evidence, formula, cand_valid, ctx_mask, valid)
    torch.testing.assert_close(contrast[..., 0], torch.tensor([[[-2.0, 0.0], [2.0, 0.0], [0., 0.], [7., 8.], [0., 0.]]]))
    assert torch.equal(has, torch.tensor([[[True, False], [True, False], [False, False], [True, True], [False, False]]]))


def _physical_edge_fixture():
    bb, bag = _toy_inputs(B_q=1, K=3, P=4)
    r = bb.row_state.shape[0]
    u, p = bb.u_valid.numel(), bb.up_valid.numel()
    edges = EdgeTable(
        peak=torch.tensor([0, 4, bb.peak_u.shape[0]]),
        table_row=torch.tensor([0, 1, r]),
        iso=torch.tensor([1, 0, -1]),
        col=torch.tensor([7, 6, -1]),
        dmz=torch.tensor([0.2, 0.1, float("nan")]),
        ppm=torch.tensor([0.7, -0.9, float("nan")]),
        gate=torch.tensor([0.0, 0.0, float("nan")]),
        log_share=torch.tensor([-2.0, -3.0, float("nan")]),
        n=torch.tensor(2),
    )
    bb = bb._replace(
        table=edges,
        formula_vec=torch.ones(r, len(ELEMENTS)),
        formula_valid=torch.ones(r, dtype=torch.bool),
        formula_mol=torch.zeros(r, dtype=torch.long),
        mol_formula_vec=torch.full((bb.glob.shape[0], len(ELEMENTS)), 2, dtype=torch.int16),
        cut_counts=torch.nn.functional.one_hot(torch.ones(r, dtype=torch.long), 4).float(),
        carrier_scan=torch.zeros(u, 8),
        carrier_adduct=torch.ones(u, dtype=torch.long),
        carrier_enabled=torch.ones(u, dtype=torch.bool),
        peak_evidence_offset=torch.full((p,), 6.0),
    )
    return bb, bag


def test_carrier_product_zero_init_checkpoint_parity_first_gradient_and_equivariance():
    cfg = _tiny_cfg(comparative=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        baseline = IsoFormer(cfg).eval()
        initial_stream = torch.get_rng_state()
        torch.manual_seed(7)
        treated = IsoFormer(replace(cfg, use_carrier_product=True)).eval()
        assert torch.equal(torch.get_rng_state(), initial_stream)
    _randomize_zero_inits(baseline)
    missing, unexpected = treated.load_stage2_weights(baseline.state_dict())
    assert missing and all(name.startswith("carrier_product.") for name in missing)
    assert not unexpected
    bb, bag = _physical_edge_fixture()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, control = treated(bb, bag, edge_limit=3), baseline(bb, bag, edge_limit=3)
    for name in ("ll_weighted", "w_eff", "r_iso", "score"):
        assert torch.equal(getattr(out, name), getattr(control, name))

    learned = treated.carrier_product
    (out.r_iso[0, 0] - out.r_iso[0, 1]).backward()
    assert learned.cut.weight.grad.abs().sum() > 0
    assert learned.retention.bias.grad.abs().sum() > 0
    assert torch.isfinite(learned.out.weight.grad).all()
    with torch.no_grad():
        learned.cut.weight.add_(learned.cut.weight.grad)
        learned.retention.bias.add_(learned.retention.bias.grad)
        scores = treated(bb, bag, edge_limit=3)
        assert not torch.equal(scores.r_iso, baseline(bb, bag, edge_limit=3).r_iso)
        reloaded = IsoFormer(treated.cfg).eval()
        reloaded.load_state_dict(treated.state_dict())
        assert torch.equal(scores.score, reloaded(bb, bag, edge_limit=3).score)

        order = torch.tensor([1, 2, 0])
        shuffled = bag._replace(
            inst_peak=bag.inst_peak[:, order], all_scan_ll=bag.all_scan_ll[:, order], cand_mol=bag.cand_mol[:, order],
            cand_valid=bag.cand_valid[:, order], ctx_mask=bag.ctx_mask[:, order],
        )
        torch.testing.assert_close(scores.score[:, order], treated(bb, shuffled, edge_limit=3).score, atol=1e-5, rtol=0)


def test_trained_carrier_is_part_of_the_stage3_warm_start_trunk():
    cfg = replace(_tiny_cfg(comparative=True), use_carrier_product=True)
    source = IsoFormer(cfg)
    stage3 = IsoFormer(replace(cfg, use_absent_head=True))
    stage3.load_stage2_weights(source.state_dict(), anchor_trunk=True)
    new = {id(p) for p in stage3.stage3_head_parameters()}
    assert all(id(p) not in new for p in stage3.carrier_product.parameters())
    assert "carrier_product.cut.weight" in stage3._trunk_anchors
    with torch.no_grad():
        stage3.carrier_product.cut.weight.add_(0.5)
    assert stage3.trunk_l2_sp_loss() > 0
