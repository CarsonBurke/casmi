"""Unit tests for SpecUni In-Context Library & Rank-4 Co-Variation Pair Bias."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

from casmi.isoformer.library import (
    DONOR_FEATURES,
    PAIR_FEATURES,
    PEAK_FEATURES,
    LibraryEvidence,
)
from casmi.specuni import SpecUni
from casmi.specuni.data import assemble_perm_library_evidence

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_specuni import _make_synthetic_inputs, _tiny_cfg  # noqa: E402


def _make_library(
    B_q: int = 2,
    C: int = 5,
    P: int = 12,
    R: int = 4,
    *,
    seed: int = 19,
    donor_valid_val: bool = True,
) -> LibraryEvidence:
    g = torch.Generator().manual_seed(seed)
    peak = torch.rand((B_q, P, R, PEAK_FEATURES), generator=g) * 0.6 + 0.1
    # Ensure residuals can be signed
    peak[..., 2] = (torch.rand((B_q, P, R), generator=g) - 0.5) * 0.5
    peak[..., 4] = (torch.rand((B_q, P, R), generator=g) - 0.5) * 0.5
    peak[..., 6] = (torch.rand((B_q, P, R), generator=g) - 0.5) * 0.5
    peak_valid = torch.ones((B_q, P, R), dtype=torch.bool)
    direct = torch.ones((B_q, P, R), dtype=torch.bool)
    donor = torch.rand((B_q, R, DONOR_FEATURES), generator=g) * 0.8
    pair = torch.rand((B_q, C, R, PAIR_FEATURES), generator=g)
    pair[..., 1:] = (pair[..., 1:] - 0.5) * 4.0
    same_key = torch.zeros((B_q, C, R), dtype=torch.bool)
    same_metric_key = torch.zeros((B_q, C, R), dtype=torch.bool)
    donor_valid = torch.full((B_q, R), donor_valid_val, dtype=torch.bool)
    return LibraryEvidence(
        peak=peak,
        peak_valid=peak_valid,
        direct=direct,
        donor=donor,
        pair=pair,
        same_key=same_key,
        donor_valid=donor_valid,
        same_metric_key=same_metric_key,
    )


def test_backward_compatibility_flag_false():
    """use_in_context_library=False adds zero parameters and is bit-identical to baseline SpecUni."""
    cfg_off = _tiny_cfg()
    assert cfg_off.use_in_context_library is False
    torch.manual_seed(0)
    model = SpecUni(cfg_off).eval()
    assert model.in_ctx_fusion is None
    assert model.in_ctx_cov_proj is None
    inp = _make_synthetic_inputs(cfg_off, B_q=2, C=5, P=12)
    lib = _make_library(B_q=2, C=5, P=12, R=4)
    with torch.no_grad():
        out_none = model.forward_unified(**inp, library=None)
        out_lib = model.forward_unified(**inp, library=lib)
    assert torch.equal(out_none.r_cross, out_lib.r_cross)
    assert torch.equal(out_none.score, out_lib.score)


def test_norag_parity_library_none_and_donor_valid_false():
    """Exact NoRAG parity when library=None or donor_valid=False even with non-zero in-context weights."""
    cfg = _tiny_cfg()
    cfg.use_in_context_library = True
    torch.manual_seed(1)
    model = SpecUni(cfg).eval()
    assert model.in_ctx_fusion is not None and model.in_ctx_cov_proj is not None
    nn.init.normal_(model.cross_score_head.weight, std=0.2)
    nn.init.normal_(model.in_ctx_fusion.out.weight, std=0.2)
    nn.init.normal_(model.in_ctx_cov_proj.weight, std=0.2)

    inp = _make_synthetic_inputs(cfg, B_q=2, C=5, P=12)
    lib_false = _make_library(B_q=2, C=5, P=12, R=4, donor_valid_val=False)
    lib_true = _make_library(B_q=2, C=5, P=12, R=4, donor_valid_val=True)

    with torch.no_grad():
        out_none = model.forward_unified(**inp, library=None)
        out_dv_false = model.forward_unified(**inp, library=lib_false)
        out_dv_true = model.forward_unified(**inp, library=lib_true)

    assert torch.allclose(out_none.r_cross, out_dv_false.r_cross, atol=1e-6)
    assert torch.allclose(out_none.score, out_dv_false.score, atol=1e-6)
    # Active library with non-zero weights MUST change r_cross!
    assert (out_dv_true.r_cross - out_none.r_cross).abs().max().item() > 1e-4


def test_step0_zero_init_parity_and_gradient_flow():
    """Step-0 zero-init gives exact NoRAG parity AND non-zero gradients flow through fusion + cov bias."""
    cfg = _tiny_cfg()
    cfg.use_in_context_library = True
    cfg.in_ctx_drop_prob = 0.0
    torch.manual_seed(2)
    model = SpecUni(cfg)
    assert model.in_ctx_fusion is not None and model.in_ctx_cov_proj is not None
    nn.init.normal_(model.cross_score_head.weight, std=0.2)

    inp = _make_synthetic_inputs(cfg, B_q=2, C=4, P=12)
    lib = _make_library(B_q=2, C=4, P=12, R=4)
    lib.same_key[0, 0, 0] = True  # authorize one exact hit to test direct_value grad

    # 1. Step-0 exact parity (out.weight == 0 and in_ctx_cov_proj.weight == 0)
    model.eval()
    with torch.no_grad():
        out_nr = model.forward_unified(**inp, library=None)
        out_rg = model.forward_unified(**inp, library=lib)
    assert torch.allclose(out_nr.r_cross, out_rg.r_cross, atol=1e-6)
    assert torch.allclose(out_nr.score, out_rg.score, atol=1e-6)

    # 2. Step-0 gradient into zero-init projections
    model.train()
    out_s0 = model.forward_unified(**inp, library=lib)
    (out_s0.r_cross.square().sum()).backward()
    assert model.in_ctx_fusion.out.weight.grad is not None
    assert model.in_ctx_fusion.out.weight.grad.abs().max().item() > 0.0
    assert model.in_ctx_cov_proj.weight.grad is not None
    assert model.in_ctx_cov_proj.weight.grad.abs().max().item() > 0.0

    # 3. After one step (non-zero out.weight), gradient flows through all fusion sub-params
    model.zero_grad()
    nn.init.normal_(model.in_ctx_fusion.out.weight, std=0.1)
    nn.init.normal_(model.in_ctx_cov_proj.weight, std=0.1)
    out_s1 = model.forward_unified(**inp, library=lib)
    (out_s1.r_cross.square().sum()).backward()
    for name in ("query", "peak_kv", "donor_bias", "pair_bias", "direct_value", "out"):
        w = getattr(model.in_ctx_fusion, name).weight
        assert w.grad is not None and w.grad.abs().max().item() > 0.0, f"Zero grad on in_ctx_fusion.{name}"
    assert model.in_ctx_fusion.alignment_bias is not None
    assert model.in_ctx_fusion.alignment_bias.grad is not None
    assert model.in_ctx_fusion.alignment_bias.grad.abs().max().item() > 0.0
    assert model.in_ctx_cov_proj.weight.grad.abs().max().item() > 0.0


def test_candidate_permutation_equivariance_with_library():
    """Active In-Context Library + Rank-4 Co-Variation preserves exact candidate permutation equivariance."""
    cfg = _tiny_cfg()
    cfg.use_in_context_library = True
    torch.manual_seed(3)
    model = SpecUni(cfg).eval()
    assert model.in_ctx_fusion is not None and model.in_ctx_cov_proj is not None
    nn.init.normal_(model.cross_score_head.weight, std=0.2)
    nn.init.normal_(model.duel_head.duel_mlp[-1].weight, std=0.2)
    nn.init.normal_(model.in_ctx_fusion.out.weight, std=0.2)
    nn.init.normal_(model.in_ctx_cov_proj.weight, std=0.2)

    inp = _make_synthetic_inputs(cfg, B_q=2, C=5, P=12)
    lib = _make_library(B_q=2, C=5, P=12, R=4)
    lib.same_key[0, 1, 0] = True
    lib.same_metric_key[1, 3, 2] = True

    with torch.no_grad():
        out1 = model.forward_unified(**inp, library=lib)

    perm = torch.tensor([3, 0, 4, 1, 2], dtype=torch.long)
    inp_p = dict(inp)
    for k in ("cand_mol", "cand_valid", "cand_formula_id", "frag_code", "frag_stat", "frag_atoms", "u_atom_cand", "grid_peak_idx", "group_inst", "group_valid", "gp_idx"):
        inp_p[k] = inp[k][:, perm]
    inv_perm = torch.argsort(perm)
    itc = inp["inst_to_cand"].clone()
    itc[inp["inst_valid"]] = inv_perm[itc[inp["inst_valid"]]]
    inp_p["inst_to_cand"] = itc

    lib_p = LibraryEvidence(
        peak=lib.peak,
        peak_valid=lib.peak_valid,
        direct=lib.direct,
        donor=lib.donor,
        pair=lib.pair[:, perm],
        same_key=lib.same_key[:, perm],
        donor_valid=lib.donor_valid,
        same_metric_key=lib.same_metric_key[:, perm],
    )

    with torch.no_grad():
        out2 = model.forward_unified(**inp_p, library=lib_p)

    assert torch.allclose(out2.r_cross, out1.r_cross[:, perm], atol=1e-4)
    assert torch.allclose(out2.s_duel, out1.s_duel[:, perm], atol=1e-4)
    assert torch.allclose(out2.score, out1.score[:, perm], atol=1e-4)


def test_strict_same_metric_key_masking_and_conditioning_dropout():
    """Unauthorized same_metric_key is completely masked; conditioning dropout=1.0 gives exact NoRAG parity."""
    cfg = _tiny_cfg()
    cfg.use_in_context_library = True
    cfg.in_ctx_drop_prob = 1.0
    torch.manual_seed(4)
    model = SpecUni(cfg)
    assert model.in_ctx_fusion is not None and model.in_ctx_cov_proj is not None
    nn.init.normal_(model.cross_score_head.weight, std=0.2)
    nn.init.normal_(model.in_ctx_fusion.out.weight, std=0.3)
    nn.init.normal_(model.in_ctx_cov_proj.weight, std=0.3)

    inp = _make_synthetic_inputs(cfg, B_q=2, C=4, P=12)
    lib1 = _make_library(B_q=2, C=4, P=12, R=4)
    # Mark (b=0, c=0, r=0) as unauthorized literal self-match (same_metric_key=True, same_key=False)
    lib1.same_metric_key[0, 0, 0] = True
    lib1.same_key[0, 0, 0] = False

    lib2 = LibraryEvidence(
        peak=lib1.peak.clone(),
        peak_valid=lib1.peak_valid.clone(),
        direct=lib1.direct.clone(),
        donor=lib1.donor.clone(),
        pair=lib1.pair.clone(),
        same_key=lib1.same_key.clone(),
        donor_valid=lib1.donor_valid.clone(),
        same_metric_key=lib1.same_metric_key.clone(),
    )
    # Perturb pair features on the masked (b=0, c=0, r=0) cell wildly!
    lib2.pair[0, 0, 0, :] = 999.0

    model.eval()
    with torch.no_grad():
        out1 = model.forward_unified(**inp, library=lib1)
        out2 = model.forward_unified(**inp, library=lib2)
    assert torch.allclose(out1.r_cross, out2.r_cross, atol=1e-6), "same_metric_key leaked into analog branch!"

    # Now verify that authorized exact hit (same_key=True) DOES change output via direct branch
    lib3 = LibraryEvidence(
        peak=lib1.peak.clone(),
        peak_valid=lib1.peak_valid.clone(),
        direct=lib1.direct.clone(),
        donor=lib1.donor.clone(),
        pair=lib1.pair.clone(),
        same_key=lib1.same_key.clone(),
        donor_valid=lib1.donor_valid.clone(),
        same_metric_key=lib1.same_metric_key.clone(),
    )
    lib3.same_key[0, 0, 0] = True
    with torch.no_grad():
        out3 = model.forward_unified(**inp, library=lib3)
    assert (out3.r_cross[0, 0] - out1.r_cross[0, 0]).abs().item() > 1e-4

    # Conditioning dropout p=1.0 in train mode -> exact NoRAG parity!
    model.train()
    with torch.no_grad():
        out_nr_tr = model.forward_unified(**inp, library=None)
        out_drop_tr = model.forward_unified(**inp, library=lib3)
    assert torch.allclose(out_nr_tr.r_cross, out_drop_tr.r_cross, atol=1e-6)


def test_assemble_perm_library_evidence():
    """50% perm bags get shifted peak/donor + bag i's pair with same_key=False; 50% get zeroed NoRAG."""
    lib_r = _make_library(B_q=4, C=5, P=12, R=4)
    lib_r.same_key[:] = True
    lib_r.same_metric_key[:] = True
    lib_all = assemble_perm_library_evidence(lib_r, b_p=4)

    assert lib_all.peak.shape[0] == 8
    # Perm bag 0 (even -> shifted bag 1 peak/donor + bag 0 pair, same_key=False)
    assert torch.equal(lib_all.peak[4], lib_r.peak[1])
    assert torch.equal(lib_all.donor[4], lib_r.donor[1])
    assert torch.equal(lib_all.pair[4], lib_r.pair[0])
    assert not lib_all.same_key[4].any()
    assert not lib_all.same_metric_key[4].any()
    assert lib_all.donor_valid[4].all()
    # Perm bag 1 (odd -> zeroed NoRAG)
    assert not lib_all.peak_valid[5].any()
    assert not lib_all.donor_valid[5].any()
    assert (lib_all.pair[5] == 0).all()
