from __future__ import annotations

import numpy as np
import torch

from casmi.core.molgraph import reset_graphs
from casmi.core.molstore import N_ATOM_FEAT
from casmi.models.inverse.annotate import N_ANN
from casmi.models.inverse.bag.molecules import WORDS_COUNT
from casmi.models.inverse.bag.spectra import KIND_BAG, KIND_PEAK, KIND_SCAN, MAX_SCANS, UnitShape
from casmi.models.inverse.fragments import N_FRAGMENT_STATS
from casmi.models.listwise.data import ListwiseShape
from casmi.models.listwise.model import ListwiseConfig, ListwiseMolSpecReranker, within_group_mask


def _tiny_cfg() -> ListwiseConfig:
    return ListwiseConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        ffn_mult=2,
        d_embed=64,
        dropout=0.0,
        bit_dropout=0.0,
        graph_d=64,
        graph_layers=2,
        graph_heads=4,
        graph_fp_dropout=0.0,
        cross_layers=2,
        cross_heads=4,
        cross_peaks=12,
        fragment_cuts=3,
        n_pool_queries=0,
        bit_mlp_hidden=64,
        peak_rival_d=32,
        peak_rival_heads=4,
        peak_rival_layers=(0, 1),
        set_layers=2,
        set_heads=4,
        mcs_d=16,
        mcs_rivals=4,
        mcs_sinkhorn_iters=2,
        use_bits_aux=False,
        use_formula_aux=False,
    )


def _synth_batch(
    u_n: int,
    k_n: int,
    *,
    a_eff: int = 16,
    cross_peaks: int = 12,
    seed: int = 0,
    formulas: np.ndarray | None = None,
    cand_valid: np.ndarray | None = None,
    pad_elem_val: int = 0,
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    p_tot = u_n * k_n
    m_tot = p_tot + 1
    q1 = cross_peaks + 1

    r_len = 32
    u_sh = UnitShape(u_n, u_n, r_len, cross_peaks=cross_peaks)
    sh = ListwiseShape(
        units=u_sh,
        mols=m_tot,
        entries=p_tot * 4,
        graph_rows=m_tot,
        cands=k_n,
        words=WORDS_COUNT,
        cross_peaks=cross_peaks,
    )
    buf = sh.empty()
    arrs = sh.views(buf)

    for u in range(u_n):
        b = u * r_len
        arrs["u_tok"][u] = b
        arrs["u_valid"][u] = True
        arrs["u_mass"][u] = 300.0
        arrs["u_scans"][u] = 1.0
        arrs["tok_kind"][b] = KIND_BAG
        arrs["tok_unit"][b] = u
        arrs["tok_scan"][b] = -1
        sc_i = u * MAX_SCANS
        arrs["sc_tok"][sc_i] = b + 1
        arrs["sc_valid"][sc_i] = True
        arrs["sc_prec"][sc_i] = 300.0
        arrs["sc_adduct"][sc_i] = 0
        arrs["sc_ce"][sc_i, 0] = 30.0
        arrs["tok_kind"][b + 1] = KIND_SCAN
        arrs["tok_unit"][b + 1] = u
        arrs["tok_scan"][b + 1] = sc_i
        arrs["x_tok"][u, 0] = b
        arrs["x_len"][u] = 8
        for p in range(1, 8):
            idx = b + 1 + p
            arrs["tok_kind"][idx] = KIND_PEAK
            arrs["tok_unit"][idx] = u
            arrs["tok_scan"][idx] = sc_i
            arrs["tok_mz"][idx] = 80.0 + 20.0 * p + float(rng.uniform(-1, 1))
            arrs["tok_int"][idx] = float(rng.uniform(0.1, 1.0))
            arrs["x_tok"][u, p] = idx

    g_rlen = arrs["g_feat"].shape[0] // m_tot
    reset_graphs(arrs, m_tot - 1)
    for m in range(p_tot):
        base = m * g_rlen
        arrs["g_mol_tok"][m] = base
        arrs["g_kind"][base] = 1
        arrs["g_mol"][base] = m
        arrs["g_feat"][base, 0] = pad_elem_val
        na = int(rng.integers(5, min(a_eff - 1, 10)))
        arrs["g_len"][m] = na
        arrs["g_tok"][m, :] = base
        arrs["g_tok"][m, 0] = base
        for a in range(na):
            ti = base + 1 + a
            arrs["g_kind"][ti] = 2
            arrs["g_mol"][ti] = m
            arrs["g_feat"][ti, 0] = int(rng.integers(0, 4))
            arrs["g_feat"][ti, 1:] = rng.integers(0, 3, size=N_ATOM_FEAT - 1)
            arrs["g_tok"][m, 1 + a] = ti
            if a > 0 and (a - 1) < arrs["g_bond_pos"].shape[1]:
                arrs["g_bond_pos"][m, a - 1] = a
                arrs["g_bond"][m, a - 1] = 1

    arrs["fp_idx"][:] = rng.integers(0, 2048, size=p_tot * 4, dtype=np.int16)
    arrs["fp_val"][:] = rng.integers(1, 5, size=p_tot * 4, dtype=np.uint8)
    arrs["fp_row"][:] = np.repeat(np.arange(p_tot, dtype=np.int32), 4)
    arrs["mol_valid"][:] = True
    arrs["words"][:] = rng.integers(0, 1 << 30, size=(m_tot, WORDS_COUNT), dtype=np.int64)
    if formulas is None:
        formulas = np.zeros((u_n, k_n, 16), dtype=np.int16)
        formulas[:, :, 0] = 10
        formulas[:, :, 1] = 14
        formulas[:, :, 2] = 2
    if cand_valid is None:
        cand_valid = np.ones((u_n, k_n), dtype=np.bool_)
    arrs["cand_valid"][:] = cand_valid
    arrs["cand_formula"][:] = formulas
    arrs["x_ann"][:] = np.zeros((p_tot, q1, N_ANN), dtype=np.int16)
    xf = rng.integers(0, 10, size=(p_tot, q1), dtype=np.uint8)
    xf[:, 0] = 0
    arrs["x_frag"][:] = xf
    arrs["x_fstat"][:] = rng.uniform(-1, 1, size=(p_tot, q1, N_FRAGMENT_STATS)).astype(np.float16)
    xm = rng.integers(1, 31, size=(p_tot, q1, 2), dtype=np.int64)
    arrs["x_fmask"][:] = xm
    arrs["x_fcore"][:] = xm & 7
    return {k: torch.from_numpy(val.copy()) for k, val in arrs.items()}


def test_listwise_permutation_equivariance() -> None:
    torch.manual_seed(0)
    model = ListwiseMolSpecReranker(_tiny_cfg()).eval()
    v = _synth_batch(2, 6, seed=7)
    with torch.no_grad():
        s0 = model(v, a_eff=16)["s_list"]

    perm = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.long)
    vp = dict(v)
    u_n, k_n = 2, 6
    p_idx = (torch.arange(u_n)[:, None] * k_n + perm[None, :]).reshape(-1)
    for key in ("cand_valid", "cand_formula"):
        vp[key] = v[key][:, perm]
    for key in ("x_ann", "x_frag", "x_fstat", "x_fmask", "x_fcore"):
        vp[key] = v[key][p_idx]
    for key in ("words", "g_mol_tok", "g_tok", "g_len"):
        t = v[key].clone()
        t[: u_n * k_n] = v[key][p_idx]
        vp[key] = t
    inv_map = torch.arange(u_n * k_n + 1, dtype=torch.long)
    inv_map[p_idx] = torch.arange(u_n * k_n, dtype=torch.long)
    vp["fp_row"] = inv_map[v["fp_row"].long()].to(torch.int32)
    vp["g_mol"] = inv_map[v["g_mol"].long()].to(torch.int32)

    with torch.no_grad():
        s1 = model(vp, a_eff=16)["s_list"]
    assert torch.allclose(s1, s0[:, perm], atol=1e-4, rtol=1e-4)


def test_listwise_swapguard_formula_invariance() -> None:
    torch.manual_seed(1)
    model = ListwiseMolSpecReranker(_tiny_cfg()).eval()
    f = np.zeros((1, 8, 16), dtype=np.int16)
    f[0, :3, 0] = 10
    f[0, 3:, 0] = 12
    v_full = _synth_batch(1, 8, seed=11, formulas=f)
    valid_drop = np.ones((1, 8), dtype=np.bool_)
    valid_drop[0, 4:] = False
    v_drop = _synth_batch(1, 8, seed=11, formulas=f, cand_valid=valid_drop)

    with torch.no_grad():
        o1 = model(v_full, a_eff=16)
        o2 = model(v_drop, a_eff=16)

    assert torch.allclose(o1["s_list"][0, :3], o2["s_list"][0, :3], atol=1e-5)

    base = torch.tensor([[2.0, 1.5, 0.5, 3.0, -1.0, 0.0, -0.5, 1.0]])
    fused = within_group_mask(base, o1["s_list"], o1["same_f"], v_full["cand_valid"])
    lse_a_before = torch.logsumexp(base[0, :3], dim=0)
    lse_a_after = torch.logsumexp(fused[0, :3], dim=0)
    lse_b_before = torch.logsumexp(base[0, 3:], dim=0)
    lse_b_after = torch.logsumexp(fused[0, 3:], dim=0)
    assert torch.allclose(lse_a_before, lse_a_after, atol=1e-5)
    assert torch.allclose(lse_b_before, lse_b_after, atol=1e-5)


def test_listwise_gfeat_padding_carbon_isolation_and_nan_freedom() -> None:
    torch.manual_seed(2)
    model = ListwiseMolSpecReranker(_tiny_cfg())
    f = np.zeros((2, 6, 16), dtype=np.int16)
    f[0, :4, 0] = 10
    f[0, 4, 0] = 11
    f[0, 5, 0] = 12
    f[1, :, 0] = np.arange(6, dtype=np.int16) + 20
    cv = np.ones((2, 6), dtype=np.bool_)
    cv[0, 5] = False
    cv[1, 3:] = False

    v_a = _synth_batch(2, 6, seed=19, formulas=f, cand_valid=cv, pad_elem_val=0)
    v_b = _synth_batch(2, 6, seed=19, formulas=f, cand_valid=cv, pad_elem_val=9)
    model.eval()
    with torch.no_grad():
        sa = model(v_a, a_eff=16)["s_list"]
        sb = model(v_b, a_eff=16)["s_list"]
    assert torch.isfinite(sa).all()
    assert torch.allclose(sa, sb, atol=1e-5)

    model.train()
    out = model(v_a, a_eff=16)
    loss = out["s_list"].sum() + out["s_mid"].sum()
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"


def test_listwise_large_k_serve_scaling() -> None:
    torch.manual_seed(3)
    model = ListwiseMolSpecReranker(_tiny_cfg()).eval()
    v = _synth_batch(1, 64, a_eff=32, seed=23)
    with torch.no_grad():
        out = model(v, a_eff=32)
    assert out["s_list"].shape == (1, 64)
    assert torch.isfinite(out["s_list"]).all()


def test_listwise_softmcs_a_eff_invariance() -> None:
    torch.manual_seed(4)
    model = ListwiseMolSpecReranker(_tiny_cfg()).eval()
    v = _synth_batch(2, 6, a_eff=16, seed=31)
    with torch.no_grad():
        s16 = model(v, a_eff=16)["s_list"]
        s64 = model(v, a_eff=64)["s_list"]
        s128 = model(v, a_eff=128)["s_list"]
    assert torch.allclose(s16, s64, atol=1e-5, rtol=1e-5)
    assert torch.allclose(s16, s128, atol=1e-5, rtol=1e-5)


def test_listwise_identical_rivals_finite_backward() -> None:
    torch.manual_seed(5)
    model = ListwiseMolSpecReranker(_tiny_cfg())
    v = _synth_batch(1, 4, a_eff=16, seed=37)
    for k in ("x_ann", "x_frag", "x_fstat", "x_fmask", "x_fcore"):
        v[k][1] = v[k][0]
    v["words"][1] = v["words"][0]
    v["g_len"][1] = v["g_len"][0]
    v["g_tok"][1] = v["g_tok"][0]
    v["g_mol_tok"][1] = v["g_mol_tok"][0]
    out = model(v, a_eff=16)
    assert torch.isfinite(out["s_list"]).all()
    loss = out["s_list"].sum() + out["s_mid"].sum()
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"


def test_listwise_within_group_mask_invalid_and_extreme() -> None:
    base = torch.tensor([[2.0, 1.0, -500.0, float("-inf")]])
    delta = torch.tensor([[1.5, -0.5, -20.0, -20.0]])
    same_f = torch.ones((1, 4, 4), dtype=torch.bool)
    valid = torch.tensor([[True, True, False, False]])
    fused = within_group_mask(base, delta, same_f, valid)
    assert torch.isfinite(fused[0, :3]).all()
    assert fused[0, 2].item() == -500.0
    assert fused[0, 3].item() == float("-inf")
    assert torch.allclose(torch.logsumexp(base[0, :2], 0), torch.logsumexp(fused[0, :2], 0), atol=1e-5)
