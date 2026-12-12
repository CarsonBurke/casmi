"""Unit tests for SpecUni v10-graphformer (`MolGraphormer`, `AtomGraphormerBlock`, GPU SPD + aromatic pair bias)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.specuni import SpecUni, SpecUniConfig
from casmi.specuni.model import MolGraphormer, compute_mol_spd_and_arom

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_specuni_v7_arch import _make_synthetic_batch, _tiny_cfg  # noqa: E402


def _make_chain_and_ring_adj(a_max: int = 10) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 4 graphs:
    0: 6-atom linear chain 0-1-2-3-4-5 (single bonds)
    1: 6-atom aromatic ring 0-1-2-3-4-5-0 (aromatic bonds, code 4)
    2: 8-atom linear chain 0-1-2-3-4-5-6-7 (tests clamp at 7 for dist(0,7)=7)
    3: disconnected 2+2 atoms (0-1 and 2-3) + padded molecule slot test
    """
    adj = torch.zeros((5, a_max, a_max), dtype=torch.long)
    valid = torch.zeros((5, a_max), dtype=torch.bool)
    hetero = torch.zeros((5, a_max), dtype=torch.bool)

    # Mol 0: 6-atom chain
    valid[0, :6] = True
    for i in range(6):
        adj[0, i, i] = 5
    for i in range(5):
        adj[0, i, i + 1] = 1
        adj[0, i + 1, i] = 1
    hetero[0, 0] = True
    hetero[0, 5] = True

    # Mol 1: 6-atom aromatic ring
    valid[1, :6] = True
    for i in range(6):
        adj[1, i, i] = 5
        j = (i + 1) % 6
        adj[1, i, j] = 4
        adj[1, j, i] = 4
    hetero[1, 0] = True

    # Mol 2: 8-atom chain
    valid[2, :8] = True
    for i in range(8):
        adj[2, i, i] = 5
    for i in range(7):
        adj[2, i, i + 1] = 1
        adj[2, i + 1, i] = 1

    # Mol 3: disconnected 0-1 and 2-3
    valid[3, :4] = True
    for i in range(4):
        adj[3, i, i] = 5
    adj[3, 0, 1] = adj[3, 1, 0] = 2
    adj[3, 2, 3] = adj[3, 3, 2] = 1

    # Mol 4: completely padded (0 valid atoms)
    return adj, valid, hetero


def _make_tiny_mol_batch(cfg: SpecUniConfig, n_mols: int = 3, seed: int = 7):
    """Build a minimal packed mol_batch for `SpecUni.encode_molecules_once`."""
    g = torch.Generator().manual_seed(seed)
    atoms_per_mol = [6, 5, 4][:n_mols]
    # Pack each molecule as [glob, atom_0, ..., atom_{n-1}] in 1 row of length L
    L = 32
    tok_kind = torch.zeros((1, L), dtype=torch.long)
    tok_feat = torch.zeros((1, L, 9), dtype=torch.long)
    pair_code = torch.zeros((1, L, L), dtype=torch.long)
    tok_mol = torch.zeros((L,), dtype=torch.long)
    mol_tok = torch.zeros((n_mols,), dtype=torch.long)
    mol_atoms = torch.tensor(atoms_per_mol, dtype=torch.long)

    mol_bond_adj = torch.zeros((n_mols, cfg.a_max, cfg.a_max), dtype=torch.long)
    mol_is_hetero = torch.zeros((n_mols, cfg.a_max), dtype=torch.bool)

    bond_tok_list = []
    bond_u_list = []
    bond_feat_list = []
    pos = 0
    for m, na in enumerate(atoms_per_mol):
        mol_tok[m] = pos
        tok_kind[0, pos] = 1  # global
        tok_mol[pos] = m
        pos += 1
        for a in range(na):
            tok_kind[0, pos + a] = 2  # heavy atom
            tok_mol[pos + a] = m
            tok_feat[0, pos + a, 0] = 0 if a > 0 else 1  # atom 0 hetero
            mol_is_hetero[m, a] = a == 0
            mol_bond_adj[m, a, a] = 5
        # Chain bonds + ring closure on mol 0
        edges = [(i, i + 1, 4 if m == 0 else 1) for i in range(na - 1)]
        if m == 0:
            edges.append((na - 1, 0, 4))
        for u, v, bt in edges:
            mol_bond_adj[m, u, v] = bt
            mol_bond_adj[m, v, u] = bt
            pair_code[0, pos + u, pos + v] = bt
            pair_code[0, pos + v, pos + u] = bt
            bond_tok_list.append([pos + u, pos + v])
            bond_u_list.append(u)
            bond_feat_list.append([bt, 0, 0])
        pos += na

    n_frags = n_mols * 2
    frag_mol = torch.tensor([m for m in range(n_mols) for _ in range(2)], dtype=torch.long)
    frag_lo = torch.tensor(
        [(1 << atoms_per_mol[m]) - 1 if k == 0 else (1 << (atoms_per_mol[m] // 2)) - 1 for m in range(n_mols) for k in range(2)],
        dtype=torch.long,
    )
    frag_hi = torch.zeros((n_frags,), dtype=torch.long)
    frag_base = torch.tensor([mol_tok[m].item() + 1 for m in range(n_mols) for _ in range(2)], dtype=torch.long)
    frag_cuts = torch.tensor([0 if k == 0 else 1 for _ in range(n_mols) for k in range(2)], dtype=torch.long)
    frag_cut_bonds = torch.full((n_frags, 2), -1, dtype=torch.long)
    frag_cut_bonds[1::2, 0] = 0
    frag_formula = torch.arange(n_frags, dtype=torch.long)
    formula_vec = torch.randint(0, 5, (n_frags, 16), generator=g, dtype=torch.long)

    mol_batch = {
        "tok_feat": tok_feat.view(L, 9),
        "tok_kind": tok_kind.view(L),
        "pair_code": pair_code,
        "mol_tok": mol_tok,
        "mol_atoms": mol_atoms,
        "tok_mol": tok_mol,
        "frag_lo": frag_lo,
        "frag_hi": frag_hi,
        "frag_base": frag_base,
        "frag_mol": frag_mol,
        "frag_cuts": frag_cuts,
        "frag_cut_bonds": frag_cut_bonds,
        "frag_formula": frag_formula,
        "formula_vec": formula_vec,
        "chunk_row": torch.zeros((1,), dtype=torch.long),
        "bond_tok": torch.tensor(bond_tok_list, dtype=torch.long),
        "bond_u": torch.tensor(bond_u_list, dtype=torch.long),
        "bond_feat": torch.tensor(bond_feat_list, dtype=torch.long),
        # Fragment context fields
        "frag_row_mol": torch.arange(n_mols, dtype=torch.long),
        "frag_slot": torch.arange(n_frags, dtype=torch.long),
        "frag_valid": torch.ones((n_mols, 2), dtype=torch.bool),
    }
    physchem = torch.randn((n_mols, cfg.n_physchem), generator=g)
    return mol_batch, physchem, mol_bond_adj, mol_is_hetero


def test_spd_and_arom_exact_correctness() -> None:
    adj, valid, _ = _make_chain_and_ring_adj(a_max=10)
    spd, same_arom = compute_mol_spd_and_arom(adj, valid)

    # Mol 0: 6-atom chain -> spd[i, j] == |i - j| for i, j < 6, 7 for padding
    for i in range(6):
        for j in range(6):
            assert int(spd[0, i, j]) == abs(i - j), f"chain ({i},{j}) got {spd[0, i, j]}"
    assert (spd[0, 6:, :] == 7).all()
    assert (spd[0, :, 6:] == 7).all()
    assert not same_arom[0].any()

    # Mol 1: 6-atom aromatic ring -> spd[i, j] == min(|i-j|, 6-|i-j|)
    for i in range(6):
        for j in range(6):
            exp = min(abs(i - j), 6 - abs(i - j))
            assert int(spd[1, i, j]) == exp, f"ring ({i},{j}) got {spd[1, i, j]}"
            if i != j:
                assert bool(same_arom[1, i, j]) is True
            else:
                assert bool(same_arom[1, i, j]) is False
    assert not same_arom[1, 6:, :].any()

    # Mol 2: 8-atom chain -> dist(0, 6) == 6, dist(0, 7) == 7 (clamped)
    assert int(spd[2, 0, 6]) == 6
    assert int(spd[2, 0, 7]) == 7
    assert int(spd[2, 7, 0]) == 7

    # Mol 3: disconnected 0-1 and 2-3 -> unreachable pairs have spd == 7
    assert int(spd[3, 0, 1]) == 1
    assert int(spd[3, 2, 3]) == 1
    assert int(spd[3, 0, 2]) == 7
    assert int(spd[3, 1, 3]) == 7

    # Mol 4: completely padded -> all 7, no aromatic
    assert (spd[4] == 7).all()
    assert not same_arom[4].any()


def test_backward_compat_flag_off() -> None:
    cfg_def = SpecUniConfig()
    assert cfg_def.use_mol_graphormer is False
    assert cfg_def.mol_graphormer_layers == 2

    cfg = _tiny_cfg(use_real_frag_atoms=True, use_nl_pair_bias=True, use_nl_triangle=True, use_attn_pooling=True)
    m = SpecUni(cfg).eval()
    assert m.mol_graphormer is None
    assert not any(k.startswith("mol_graphormer.") for k in m.state_dict())


def test_step0_exact_parity_warm_start() -> None:
    """Warm-starting a v7-arch model with `use_mol_graphormer=True` must be bit-exact (max_abs_diff == 0.0) at step 0."""
    torch.manual_seed(42)
    cfg_base = _tiny_cfg(
        frag_layers=1,
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_mol_graphormer=False,
    )
    cfg_gf = _tiny_cfg(
        frag_layers=1,
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_mol_graphormer=True,
        mol_graphormer_layers=2,
    )
    m_base = SpecUni(cfg_base).eval()
    m_gf = SpecUni(cfg_gf).eval()
    missing, unexpected = m_gf.load_state_dict(m_base.state_dict(), strict=False)
    assert unexpected == []
    assert len(missing) > 0 and all(k.startswith("mol_graphormer.") for k in missing)

    mol_batch, physchem, mol_bond_adj, mol_is_hetero = _make_tiny_mol_batch(cfg_base, n_mols=3)
    with torch.no_grad():
        out_base = m_base.encode_molecules_once(mol_batch, physchem)
        out_gf = m_gf.encode_molecules_once(
            mol_batch, physchem, mol_bond_adj=mol_bond_adj, mol_is_hetero=mol_is_hetero
        )
    assert float((out_gf.atom_states - out_base.atom_states).abs().max()) == 0.0
    assert float((out_gf.projected - out_base.projected).abs().max()) == 0.0
    assert float((out_gf.theta_ion - out_base.theta_ion).abs().max()) == 0.0


def test_gradient_flow_all_graphormer_params() -> None:
    """Verify gradients flow into every MolGraphormer parameter (including SPD/bond/hetero/arom bias and qkv)."""
    torch.manual_seed(13)
    cfg = _tiny_cfg(frag_layers=1, use_mol_graphormer=True, mol_graphormer_layers=2)
    m = SpecUni(cfg).train()
    mol_batch, physchem, mol_bond_adj, mol_is_hetero = _make_tiny_mol_batch(cfg, n_mols=3)

    # Step 0: output projections receive immediate non-zero grads
    out0 = m.encode_molecules_once(mol_batch, physchem, mol_bond_adj=mol_bond_adj, mol_is_hetero=mol_is_hetero)
    loss0 = out0.atom_states.pow(2).mean() + out0.projected.pow(2).mean()
    loss0.backward()
    for i, lay in enumerate(m.mol_graphormer.layers):
        assert lay.out_proj.weight.grad is not None and lay.out_proj.weight.grad.abs().sum() > 0, f"layer {i} out_proj"
        assert lay.w3.weight.grad is not None and lay.w3.weight.grad.abs().sum() > 0, f"layer {i} w3"

    # Simulate 1 optimizer step so out_proj/w3 become non-zero -> EVERY param gets finite non-zero grad
    with torch.no_grad():
        for p in m.mol_graphormer.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-0.1)
    m.zero_grad()

    out1 = m.encode_molecules_once(mol_batch, physchem, mol_bond_adj=mol_bond_adj, mol_is_hetero=mol_is_hetero)
    loss1 = out1.atom_states.pow(2).mean() + out1.projected.pow(2).mean()
    loss1.backward()
    for name, p in m.mol_graphormer.named_parameters():
        assert p.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"
        assert float(p.grad.abs().sum()) > 0.0, f"zero grad on {name}"


def test_permutation_equivariance_and_fp16_finiteness() -> None:
    """Verify molecule/candidate permutation equivariance and FP16/BF16 finiteness including 0-atom padded mols."""
    torch.manual_seed(99)
    adj, valid, hetero = _make_chain_and_ring_adj(a_max=10)
    gf = MolGraphormer(d_model=32, n_layers=2, n_heads=4, ffn_mult=2, dropout=0.0).eval()
    # Non-zero init on output projections so layers actually transform representations
    with torch.no_grad():
        for lay in gf.layers:
            lay.out_proj.weight.normal_(std=0.05)
            lay.w3.weight.normal_(std=0.05)

    x = torch.randn((5, 10, 32)) * valid[..., None].float()
    with torch.no_grad():
        y = gf(x, valid, adj, hetero)
        assert torch.isfinite(y).all()
        assert float(y[4].abs().max()) == 0.0  # completely padded molecule remains exact zero

        # Molecule permutation equivariance
        perm = torch.tensor([3, 0, 4, 1, 2])
        y_perm = gf(x[perm], valid[perm], adj[perm], hetero[perm])
        assert float((y_perm - y[perm]).abs().max()) < 1e-5

    # Candidate permutation equivariance through full SpecUni.forward_unified with Graphormer-enriched atoms
    cfg = _tiny_cfg(
        a_max=10,
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_mol_graphormer=True,
    )
    m = SpecUni(cfg).eval()
    kw = _make_synthetic_batch(cfg, B_q=2, C=4, P=12, S_scans=3, seed=21)
    with torch.no_grad():
        out_a = m.forward_unified(**kw)
        p_c = torch.tensor([2, 0, 3, 1])
        kw_p = dict(kw)
        kw_p["cand_mol"] = kw["cand_mol"][:, p_c]
        kw_p["cand_valid"] = kw["cand_valid"][:, p_c]
        kw_p["cand_formula_id"] = kw["cand_formula_id"][:, p_c]
        kw_p["frag_code"] = kw["frag_code"][:, p_c]
        kw_p["frag_stat"] = kw["frag_stat"][:, p_c]
        kw_p["frag_atoms"] = kw["frag_atoms"][:, p_c]
        kw_p["u_atom_cand"] = kw["u_atom_cand"][:, p_c]
        kw_p["grid_peak_idx"] = kw["grid_peak_idx"][:, p_c]
        kw_p["group_inst"] = kw["group_inst"][:, p_c]
        kw_p["group_valid"] = kw["group_valid"][:, p_c]
        kw_p["gp_idx"] = kw["gp_idx"][:, p_c]
        inv = torch.argsort(p_c)
        kw_p["inst_to_cand"] = inv[kw["inst_to_cand"]]
        out_b = m.forward_unified(**kw_p)
    assert float((out_b.score - out_a.score[:, p_c]).abs().max()) < 1e-4

    # FP16 & BF16 finiteness (CPU bfloat16 + optional CUDA float16)
    with torch.no_grad():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y_bf16 = gf(x, valid, adj, hetero)
        assert torch.isfinite(y_bf16).all()
        if torch.cuda.is_available():
            gf_c = gf.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                y_fp16 = gf_c(x.cuda(), valid.cuda(), adj.cuda(), hetero.cuda())
            assert torch.isfinite(y_fp16).all()
