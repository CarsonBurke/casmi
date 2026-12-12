"""Intensity forward and adjoint against ordinary indexed reads."""

import pytest
import torch

from casmi.isoformer import intensity
from casmi.omni.readout import responsibilities
from tests.models.test_isoformer import _toy_inputs


@pytest.mark.parametrize("native_order", (False, True))
def test_intensity_gathers_keep_repeated_reads_and_padding(monkeypatch, native_order):
    bb, bag = _toy_inputs(B_q=2, K=4, P=6)
    inst = torch.arange(bb.peak_w.numel()) % 3
    offset = torch.linspace(-1., 1., bb.gate.numel()).requires_grad_()
    if native_order:
        inst = inst.sort().values
        bb = bb._replace(instance_ordered_peaks=True)
    bb = bb._replace(peak_evidence_offset=offset, peak_spec=inst)
    table = bb.table._replace(log_share=bb.table.log_share.requires_grad_())
    raw = torch.linspace(.02, .09, inst.numel()).requires_grad_()
    explained = torch.linspace(.2, .8, inst.numel()).requires_grad_()
    inst_peak = bag.inst_peak % 7
    valid = bag.cand_valid[..., None].expand_as(inst_peak)
    scan_ids = torch.arange(bag.all_scan_ll.numel()).view_as(bag.all_scan_ll) % 3

    def read():
        rp = responsibilities(table, bb.peak_w.numel(), bb.row_state.shape[0])
        log_p, _, odds, p_expl = intensity.compute_inst_peak_arrays(bb, table, rp)
        has = (rp.n_edges[inst_peak] > 0) & valid
        peak = intensity.compute_peak_physics_features(
            log_p, odds, p_expl, inst_peak, bag.w, bag.scan_idx,
            bag.scan_valid.shape[-1], has, valid, bag.ctx_mask,
        )
        scan, absent = intensity.compute_scan_distribution_stats(
            bb, raw, explained, scan_ids, bag.all_scan_valid, bag.all_scan_ll,
            bag.all_scan_valid.float(), bag.cand_valid, bag.ctx_mask,
        )
        outputs = (peak, scan, absent)
        grads = torch.autograd.grad(sum(x.square().sum() for x in outputs), (offset, table.log_share, raw, explained))
        return outputs, grads

    actual, actual_grad = read()
    monkeypatch.setattr(intensity, "gather", lambda values, index, **_: values[index])
    expected, expected_grad = read()
    for out, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(out, reference, rtol=0, atol=0)
    for grad, reference in zip(actual_grad, expected_grad, strict=True):
        assert torch.isfinite(reference).all() and reference.ne(0).any()
        torch.testing.assert_close(grad, reference, rtol=1e-5, atol=1e-6)


def test_tight_backbone_expansion_preserves_native_input_layout():
    from dataclasses import replace
    from types import SimpleNamespace

    from casmi.isoformer.train_s3 import _tight_expansion
    from casmi.omni.contracts import OmniShape

    caps = dict(mols=32, tokens=1024, atoms=1024, bonds=768, formulas=2048, frags=4096, codes=16384,
                uspectra=16, upeaks=8192, spectra=64, item_rows=32768, pairs=131072, peaks=16384, edges=32768)
    shape = OmniShape.from_caps(caps, row_len=256, chunk_len=256)
    counts = SimpleNamespace(native_row_count=9137, native_pair_count=52300, native_peak_count=4096, edge_limit=9983)
    tight = _tight_expansion(shape, counts)
    assert tight.layout() == shape.layout()
    assert counts.native_row_count < tight.item_rows < shape.item_rows
    assert counts.native_pair_count < tight.pairs < shape.pairs
    assert counts.native_peak_count < tight.peaks < shape.peaks
    assert counts.edge_limit <= tight.edges < shape.edges
    lattice = replace(shape, lattice=64)
    assert _tight_expansion(lattice, counts) is lattice
