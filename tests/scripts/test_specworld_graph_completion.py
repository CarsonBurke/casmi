"""Comprehensive unit tests for BondFrontierState and GraphCompletionDecoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from casmi.chem import ELEMENTS, metric_key, parse_formula
from casmi.specworld.bond_frontier import (
    _H_MASS,
    _MASS_BY_Z,
    CERTIFIED_VALENCE_TABLE,
    ORGANIC_MAX_VALENCE_TABLE,
    compute_observed_partial_features,
)
from casmi.specworld.discrete_generator import (
    ADDUCT_TO_ID,
    MASK_CHARGE,
    BondFrontierState,
    GraphCompletionConfig,
    GraphCompletionDecoder,
    SoftFragmentCrossAttention,
    formula_to_heavy_inventory,
    kekulize_drawn_bonds,
)
from casmi.specworld.graph_completion_data import corrupt_and_align_graph, extract_wl2_mcs_core

# 55 diverse NP & drug-like formulas spanning small, medium, heteroatoms (N, O, S, P, F, Cl, Br, I, B, Si),
# aromatics, polycycles, zwitterions, and heavy >=500 Da NPs (up to 72 heavy atoms / 1024 Da).
DIVERSE_NP_FORMULAS: tuple[str, ...] = (
    # Small & heteroaromatic
    "C6H6",
    "C7H8O",
    "C5H5N",
    "C4H4S",
    "C6H5NO2",
    "C8H10N4O2",       # caffeine
    "C9H8O4",          # aspirin
    "C3H7O6P",         # glyceraldehyde-3-P-like
    "C6H12O6",         # glucose
    "C7H6FNO2",        # fluoronitrobenzene-like
    "C6H7BO2",         # phenylboronic acid
    "C6H16OSi",        # organosilicon
    "C8H9ClO2",
    "C9H10BrNO",
    "C7H5IO3",
    # Medium NPs (200 - 500 Da)
    "C15H22O4",
    "C15H10O7",        # quercetin
    "C15H12O5",        # naringenin
    "C20H30O2",        # abietic acid
    "C21H22N2O2",      # strychnine
    "C17H21NO4",       # cocaine
    "C27H46O",         # cholesterol
    "C16H18N2O4S",     # penicillin G
    "C14H10Cl4",
    "C12H11BrO3",
    "C15H11I4NO4",     # thyroxine (heavy halogen!)
    "C20H24N2O2",      # quinine
    "C19H28O2",        # testosterone
    "C18H22O2",        # estrone
    "C22H28O5",
    "C18H16O8",        # rosmarinic acid
    "C16H20N2O3S",
    "C12H22O11",       # sucrose
    "C17H19NO3",       # morphine
    "C24H30N2O5",
    "C20H28O3",
    "C21H26O5",
    "C23H32O6",
    "C30H48O3",        # ursolic acid
    "C30H48O4",
    # Heavy >= 500 Da NPs (40 - 72 heavy atoms!)
    "C27H30O16",       # rutin (610 Da, 43 heavy)
    "C35H52O14",       # 696 Da, 49 heavy
    "C41H64O13",       # digitoxin (764 Da, 54 heavy)
    "C42H62O16",       # glycyrrhizin (822 Da, 58 heavy)
    "C47H51NO14",      # paclitaxel (853 Da, 62 heavy)
    "C43H58N4O12",     # rifampicin (822 Da, 59 heavy)
    "C38H44N2O6",      # 624 Da, 46 heavy
    "C34H32N4O4",      # protoporphyrin IX (562 Da, 42 heavy)
    "C32H38N2O8",      # 578 Da, 42 heavy
    "C36H62O11",       # 670 Da, 47 heavy
    "C40H56",          # beta-carotene (536 Da, 40 heavy)
    "C40H56O2",        # lutein (568 Da, 42 heavy)
    "C45H74O17",       # 886 Da, 62 heavy
    "C50H72N4O5",      # 808 Da, 59 heavy
    "C44H69NO12S",     # 835 Da, 58 heavy
    "C39H54N5O11P",    # 799 Da, 56 heavy
    "C48H76O19",       # 956 Da, 67 heavy
    "C52H80O20",       # 1024 Da, 72 heavy
)


def _mol_to_kekule_arrays(smiles: str) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    Chem.RemoveStereochemistry(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    n = mol.GetNumAtoms()
    elems = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int16)
    charges = np.array([a.GetFormalCharge() for a in mol.GetAtoms()], dtype=np.int8)
    hs = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], dtype=np.int16)
    bonds = np.zeros((n, n), dtype=np.int8)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        o = int(round(b.GetBondTypeAsDouble()))
        bonds[u, v] = bonds[v, u] = o
    form = rdMolDescriptors.CalcMolFormula(mol)
    return form, elems, charges, hs, bonds


def test_frontier_100_percent_validity_across_55_diverse_np_formulas():
    """Verify 100% exact-formula connected RDKit-sanitizable validity under worst-case random logits."""
    rng = np.random.default_rng(20261204)
    n_valid = 0
    for formula in DIVERSE_NP_FORMULAS:
        st = BondFrontierState.from_formula(formula)
        n = st.n_atoms
        assert st.h_bounds[0] == st.h_target <= st.h_bounds[1]
        scores = rng.standard_normal((n, n, 4)).astype(np.float32)
        scores = 0.5 * (scores + np.swapaxes(scores, 0, 1))
        attach = rng.standard_normal(n).astype(np.float32)
        st.complete(scores, attach)
        assert st.is_complete, f"Failed to complete {formula}: e_rem={st.e_rem}, comps={st.n_components}"
        smi, ik14, mk = st.render(compute_metric_key=False)
        assert smi and ik14 and mk, f"RDKit certification failed for {formula}"
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        assert len(Chem.GetMolFrags(mol)) == 1
        assert all(a.GetNumRadicalElectrons() == 0 for a in mol.GetAtoms())
        got = parse_formula(rdMolDescriptors.CalcMolFormula(mol))
        want = parse_formula(formula)
        assert got == want, f"Formula mismatch for {formula}: got {got}"
        n_valid += 1
    assert n_valid == len(DIVERSE_NP_FORMULAS)


@pytest.mark.parametrize(
    "smiles",
    [
        "c1ccccc1",                                                              # benzene (aromatic)
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",                                            # caffeine
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",                            # quercetin
        "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",                            # penicillin G (S + beta-lactam)
        "COc1ccc(C(=O)O[C@H]2CC[C@@]3(C)C(=CC[C@H]4[C@@H]3CC[C@]3(C)[C@@H](C)CCC[C@@H]43)C2)cc1",  # heavy steroid ester >=500Da
    ],
)
def test_empty_start_and_partial_donor_exact_roundtrip(smiles: str):
    """Oracle logits reconstruct exact canonical SMILES & metric_key in BOTH empty-start and partial-donor modes."""
    form, elems, charges, hs, bonds = _mol_to_kekule_arrays(smiles)
    n = len(elems)
    want_key = metric_key(smiles)
    vals = bonds.sum(axis=1) + hs

    # 1. Empty-start round-trip (reordered to formula heavy inventory order!)
    order = np.argsort(elems, kind="stable")
    e_ord = elems[order]
    q_ord = charges[order]
    v_ord = vals[order]
    b_ord = bonds[np.ix_(order, order)]

    c_logits = np.full((n, 5), -10.0, dtype=np.float32)
    v_logits = np.full((n, 7), -10.0, dtype=np.float32)
    b_logits = np.full((n, n, 4), -10.0, dtype=np.float32)
    for i in range(n):
        c_logits[i, int(q_ord[i]) + 2] = 10.0
        v_logits[i, int(v_ord[i])] = 10.0
        for j in range(n):
            b_logits[i, j, int(b_ord[i, j])] = 10.0

    st_empty = BondFrontierState.from_formula(form, charge_logits=c_logits, valence_logits=v_logits)
    assert np.array_equal(st_empty.atoms, e_ord)
    st_empty.complete(b_logits, prefer_frontier=False)
    smi_e, _, mk_e = st_empty.render(compute_metric_key=True)
    assert smi_e and mk_e == want_key

    # 2. Partial-donor round-trip (keep first ~50% connected BFS subgraph as donor, reconstruct missing half!)
    m = max(2, n // 2)
    visited = [0]
    seen = {0}
    for u in visited:
        for nb in np.flatnonzero(bonds[u]):
            if int(nb) not in seen and len(visited) < m:
                seen.add(int(nb))
                visited.append(int(nb))
    rest = [i for i in range(n) if i not in seen]
    rest.sort(key=lambda idx: int(elems[idx]))
    perm = np.array(visited + rest, dtype=np.int64)
    d_atoms = elems[visited]
    d_bonds = bonds[np.ix_(visited, visited)]
    d_charges = charges[visited]
    assert BondFrontierState.can_seed(form, d_atoms, d_bonds, d_charges)

    b_p = bonds[np.ix_(perm, perm)]
    q_p = charges[perm]
    v_p = vals[perm]
    c_log_p = np.full((n, 5), -10.0, dtype=np.float32)
    v_log_p = np.full((n, 7), -10.0, dtype=np.float32)
    b_log_p = np.full((n, n, 4), -10.0, dtype=np.float32)
    for i in range(n):
        c_log_p[i, int(q_p[i]) + 2] = 10.0
        v_log_p[i, int(v_p[i])] = 10.0
        for j in range(n):
            b_log_p[i, j, int(b_p[i, j])] = 10.0

    st_part = BondFrontierState.from_formula(
        form,
        charge_logits=c_log_p,
        valence_logits=v_log_p,
        donor_atoms=d_atoms,
        donor_bonds=d_bonds,
        donor_charges=d_charges,
    )
    assert st_part.donor_mask[: len(visited)].all()
    assert not st_part.donor_mask[len(visited) :].any()
    st_part.complete(b_log_p, prefer_frontier=False)
    smi_p, _, mk_p = st_part.render(compute_metric_key=True)
    assert smi_p and mk_p == want_key


def test_frontier_rejects_infeasible_donor_and_checks_step_invariants():
    """A benzene donor (DBE=4) cannot seed an alkane C10H22 (DBE=0); illegal steps raise ValueError."""
    _, benz_e, benz_q, _, benz_b = _mol_to_kekule_arrays("c1ccccc1")
    assert not BondFrontierState.can_seed("C10H22", benz_e, benz_b, benz_q)
    assert BondFrontierState.can_seed("C10H14", benz_e, benz_b, benz_q)

    # Check step-by-step legal_mask prevents disconnecting components on C3H8
    st = BondFrontierState.from_formula("C3H8")
    mask = st.legal_mask()
    assert mask[0, 1, 1] and not mask[0, 1, 2]  # C3H8 only has 2 single bonds total (DBE=0)!
    st.step(0, 1, 1)
    mask2 = st.legal_mask()
    assert not mask2[0, 1, 1]  # cannot double-bond (0,1) and leave atom 2 isolated!
    assert mask2[1, 2, 1] and mask2[0, 2, 1]
    st.step(1, 2, 1)
    assert st.is_complete
    smi, _, _ = st.render(compute_metric_key=False)
    assert smi == "CCC"


def test_kekulize_drawn_bonds_roundtrip():
    """Verify aromatic code-4 bond matrix converts cleanly to Kekule 1/2 + aromatic mask."""
    mol = Chem.MolFromSmiles("c1ccc2c(c1)cc[nH]2")  # indole
    n = mol.GetNumAtoms()
    elems = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int16)
    charges = np.array([a.GetFormalCharge() for a in mol.GetAtoms()], dtype=np.int8)
    hs = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], dtype=np.int16)
    bmat = np.zeros((n, n), dtype=np.int8)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        code = 4 if b.GetIsAromatic() else int(round(b.GetBondTypeAsDouble()))
        bmat[u, v] = bmat[v, u] = code
    kek, arom = kekulize_drawn_bonds(elems, charges, hs, bmat)
    assert arom.any()
    assert kek.max() == 2 and not (kek == 4).any()
    # Verify exact valence conservation on every atom
    assert np.all(kek.sum(axis=1) + hs == np.array([a.GetTotalValence() for a in mol.GetAtoms()]))


def _make_dummy_batch(b: int = 2, n: int = 12, p: int = 24, device: str = "cpu"):
    rng = np.random.default_rng(7)
    formulas = ["C8H10O2", "C10H14N2"][:b]
    el = torch.zeros((b, n), dtype=torch.long, device=device)
    fvec = torch.zeros((b, len(ELEMENTS)), dtype=torch.float32, device=device)
    pmass = torch.zeros((b,), dtype=torch.float32, device=device)
    for i, f in enumerate(formulas):
        atoms, vec = formula_to_heavy_inventory(f)
        el[i, : len(atoms)] = torch.tensor(atoms, dtype=torch.long, device=device)
        fvec[i] = torch.tensor(vec, dtype=torch.float32, device=device)
        pmass[i] = 150.0 + 12.0 * i
    cur_bonds = torch.zeros((b, n, n), dtype=torch.long, device=device)
    cur_charges = torch.full((b, n), MASK_CHARGE, dtype=torch.long, device=device)
    cur_rem = torch.where(el > 0, torch.full_like(el, 3), torch.full_like(el, 7))
    cur_max_rem = torch.where(el > 0, torch.full_like(el, 3), torch.full_like(el, 7))
    dmask = torch.zeros((b, n), dtype=torch.bool, device=device)
    dpair = torch.zeros((b, n, n), dtype=torch.long, device=device)
    cmass = torch.where(el > 0, torch.full((b, n), 14.0, device=device), torch.zeros((b, n), device=device))
    prog = torch.tensor([[1.0, 1.0, 1.2, 0.3]] * b, dtype=torch.float32, device=device)

    peak_mz = torch.from_numpy(rng.uniform(50.0, 180.0, (b, p)).astype(np.float32)).to(device)
    peak_nl = (pmass[:, None] + 1.007276 - peak_mz).clamp(min=0.0)
    peak_int = torch.from_numpy(rng.uniform(0.05, 1.0, (b, p)).astype(np.float32)).to(device)
    peak_adduct = torch.zeros((b, p), dtype=torch.long, device=device)
    peak_ce = torch.full((b, p), 0.4, dtype=torch.float32, device=device)
    peak_has_ce = torch.ones((b, p), dtype=torch.float32, device=device)
    peak_pol = torch.ones((b, p), dtype=torch.long, device=device)
    peak_mask = torch.ones((b, p), dtype=torch.bool, device=device)
    # Test zero-peak edge case on row 1 when b >= 2!
    if b >= 2:
        peak_mask[1, :] = False
    return (
        formulas,
        el,
        cur_bonds,
        cur_charges,
        cur_rem,
        cur_max_rem,
        dmask,
        dpair,
        cmass,
        prog,
        peak_mz,
        peak_nl,
        peak_int,
        peak_adduct,
        peak_ce,
        peak_has_ce,
        peak_pol,
        peak_mask,
        pmass,
        fvec,
    )


def test_graph_completion_decoder_6block_192_forward_backward_and_fp16_parity():
    """Verify default 6-block width-192 v2 architecture, Morgan2 head, mid-stack frag attn, and FP16 parity."""
    cfg = GraphCompletionConfig(d_model=192, d_pair=192, n_layers=6, n_heads=6, triangle_rank=32, spec_layers=2)
    model = GraphCompletionDecoder(cfg)
    assert len(model.blocks) == 6
    assert model.frag_attn_mid is not None
    assert model.pair_bond_emb.weight[0].abs().sum().item() == 0.0
    assert model.pair_donor_emb.weight[0].abs().sum().item() == 0.0

    (
        _forms, el, cb, cq, cr, cmr, dm, dp, cm, prog,
        pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec,
    ) = _make_dummy_batch(b=2, n=12, p=20)

    out = model(el, cb, cq, cr, cmr, dm, dp, cm, prog, pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec)
    assert out.bond_logits.shape == (2, 12, 12, 5)
    assert out.attach_logits.shape == (2, 12)
    assert out.charge_logits.shape == (2, 12, 5)
    assert out.h_logits.shape == (2, 12, 5)
    assert out.valence_logits.shape == (2, 12, 7)
    assert out.fp_logits.shape == (2, 2048)
    for t in out:
        assert torch.isfinite(t).all()
    torch.testing.assert_close(out.bond_logits, out.bond_logits.transpose(1, 2))

    # Targets & backward gradient check across all modules including Morgan2 head & mid-stack frag attn
    tb = torch.zeros_like(cb)
    tb[0, 0, 1] = tb[0, 1, 0] = 2
    tb[0, 1, 2] = tb[0, 2, 1] = 1
    tb[1, 0, 1] = tb[1, 1, 0] = 1
    ta = torch.zeros((2, 12, 12), dtype=torch.bool)
    ta[0, 0, 1] = ta[0, 1, 0] = True
    tq = torch.full((2, 12), 2, dtype=torch.long)
    th = torch.full((2, 12), 1, dtype=torch.long)
    tv = torch.full((2, 12), 4, dtype=torch.long)
    tfp = torch.zeros((2, 2048), dtype=torch.float32)
    tfp[0, [3, 42, 512]] = 1.0
    tfp[1, [7, 100]] = 1.0
    has_fp = torch.ones((2,), dtype=torch.bool)

    loss, metrics = model.compute_loss(out, el, cb, dm, tb, ta, tq, th, tv, tfp, has_fp)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in metrics.values())
    assert metrics["loss_fp"].item() > 0.0
    loss.backward()
    assert model.spec_enc.peak_proj[0].weight.grad.abs().sum() > 0
    assert model.frag_attn.cofrag_proj.weight.grad.abs().sum() > 0
    assert model.frag_attn.resp_dustbin.weight.grad.abs().sum() > 0
    assert model.frag_attn_mid.cofrag_proj.weight.grad.abs().sum() > 0
    assert model.fp_head[-1].weight.grad.abs().sum() > 0
    assert model.blocks[0].tri_in.weight.grad.abs().sum() > 0
    assert model.blocks[-1].tri_in.weight.grad.abs().sum() > 0
    assert model.attach_head[-1].weight.grad.abs().sum() > 0

    # Pure FP16 & BF16 parity check (0 NaNs even on 0-peak & padded rows!)
    model.eval()
    with torch.inference_mode():
        ref = model(el, cb, cq, cr, cmr, dm, dp, cm, prog, pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec)
        for low_dtype, tol in ((torch.bfloat16, 0.12), (torch.float16, 0.02)):
            dev = torch.device("cpu")
            m_low = GraphCompletionDecoder(cfg).to(device=dev, dtype=low_dtype).eval()
            m_low.load_state_dict(model.state_dict())
            out_low = m_low(
                el.to(dev), cb.to(dev), cq.to(dev), cr.to(dev), cmr.to(dev), dm.to(dev), dp.to(dev),
                cm.to(dev), prog.to(device=dev, dtype=low_dtype),
                pmz.to(dev), pnl.to(dev), pint.to(device=dev, dtype=low_dtype),
                padd.to(dev), pce.to(device=dev, dtype=low_dtype), phce.to(device=dev, dtype=low_dtype),
                ppol.to(dev), pmask.to(dev), pmass.to(dev), fvec.to(device=dev, dtype=low_dtype),
            )
            for t_low, t32 in zip(out_low, ref, strict=True):
                assert torch.isfinite(t_low).all(), f"NaN/Inf detected in pure {low_dtype} forward!"
                max_diff = (t_low.float().cpu() - t32.float()).abs().max().item()
                assert max_diff < tol, f"{low_dtype} vs FP32 parity drift too large: {max_diff}"


def test_sample_complete_empty_and_partial_modes_100_percent_valid():
    """End-to-end multi-round sampling produces 100% valid exact-formula connected graphs in both modes."""
    cfg = GraphCompletionConfig(d_model=48, d_pair=48, n_layers=2, n_heads=4, triangle_rank=8, spec_layers=1, spec_heads=4)
    model = GraphCompletionDecoder(cfg).eval()
    (
        forms, _el, _cb, _cq, _cr, _cmr, _dm, _dp, _cm, _prog,
        pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec,
    ) = _make_dummy_batch(b=2, n=12, p=16)

    res_empty = model.sample_complete(
        forms, pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec,
        draws=4, rounds=4, seed=42, compute_metric_key=False,
    )
    assert len(res_empty) == 2
    for qi, row in enumerate(res_empty):
        assert len(row) == 4
        want = parse_formula(forms[qi])
        for smi, ik14, mk, sc in row:
            assert smi and ik14 and mk and np.isfinite(sc)
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None and len(Chem.GetMolFrags(mol)) == 1
            assert parse_formula(rdMolDescriptors.CalcMolFormula(mol)) == want

    _, benz_e, benz_q, _, benz_b = _mol_to_kekule_arrays("c1ccccc1")
    res_part = model.sample_complete(
        forms, pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec,
        donor_subgraphs=[(benz_e, benz_b, benz_q), None],
        draws=4, rounds=4, seed=99, compute_metric_key=False,
    )
    for qi, row in enumerate(res_part):
        want = parse_formula(forms[qi])
        for smi, ik14, mk, sc in row:
            assert smi and ik14 and mk and np.isfinite(sc)
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None and len(Chem.GetMolFrags(mol)) == 1
            assert parse_formula(rdMolDescriptors.CalcMolFormula(mol)) == want
            if qi == 0:
                assert mol.HasSubstructMatch(Chem.MolFromSmarts("c1ccccc1"))


def test_zero_target_valence_leak_identical_partial_features():
    """Fix #1: Two distinct target completions (sulfonate S(V=6) vs thiol-triol S(V=2)) sharing the
    same formula and observed partial graph MUST yield bit-identical model input features!"""
    # Molecule A: butanesulfonic acid CCCCS(=O)(=O)O (C4H10O3S, S has valence 6!)
    # Molecule B: 4-mercaptobutane-1,2,3-triol SCC(O)C(O)CO (C4H10O3S, S has valence 2!)
    f_a, e_a, q_a, h_a, b_a = _mol_to_kekule_arrays("CCCCS(=O)(=O)O")
    f_b, e_b, q_b, h_b, b_b = _mol_to_kekule_arrays("SCC(O)C(O)CO")
    assert f_a == f_b == "C4H10O3S"

    def _to_uv(bmat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        us, vs = np.nonzero(np.triu(bmat, 1))
        uv = np.stack((us, vs), axis=-1).astype(np.uint8)
        bo = bmat[us, vs].astype(np.uint8)
        bf = np.zeros(len(us), dtype=np.uint8)
        return uv, bo, bf

    uv_a, bo_a, bf_a = _to_uv(b_a)
    uv_b, bo_b, bf_b = _to_uv(b_b)
    v_a = (b_a.sum(axis=1) + h_a).astype(np.uint8)
    v_b = (b_b.sum(axis=1) + h_b).astype(np.uint8)
    assert int(v_a[e_a == 16][0]) == 6 and int(v_b[e_b == 16][0]) == 2

    # Empty-start: identical observed partial graph -> ALL observed inputs MUST be bit-identical!
    g_a = corrupt_and_align_graph(
        e_a, q_a, h_a, v_a, np.zeros(len(e_a), dtype=np.uint8), uv_a, bo_a, bf_a,
        np.random.default_rng(1), force_mode="empty", allow_perturb=False,
    )
    g_b = corrupt_and_align_graph(
        e_b, q_b, h_b, v_b, np.zeros(len(e_b), dtype=np.uint8), uv_b, bo_b, bf_b,
        np.random.default_rng(1), force_mode="empty", allow_perturb=False,
    )
    for k in ("elements_z", "cur_bonds", "cur_charges", "cur_rem", "cur_max_rem", "donor_atom_mask", "donor_pair_state", "comp_mass", "progress"):
        assert np.array_equal(g_a[k], g_b[k]), f"Target-valence leak detected in feature {k}!"
    # Also verify S atom shows cur_rem=2 and cur_max_rem=6 (observable hypervalent headroom)
    s_idx = int(np.flatnonzero(g_a["elements_z"] == 16)[0])
    assert int(g_a["cur_rem"][s_idx]) == 2 and int(g_a["cur_max_rem"][s_idx]) == 6

    # Partial-graph check: identical 4-carbon chain donor + isolated S and 3 O's
    ez_part = np.array([6, 6, 6, 6, 8, 8, 8, 16], dtype=np.int16)
    pb = np.zeros((8, 8), dtype=np.int8)
    pb[0, 1] = pb[1, 0] = pb[1, 2] = pb[2, 1] = pb[2, 3] = pb[3, 2] = 1
    dmask = np.array([True, True, True, True, False, False, False, False], dtype=np.bool_)
    dq = np.zeros(8, dtype=np.int8)
    res1 = compute_observed_partial_features(
        ez_part, pb, dmask, dq, 10, CERTIFIED_VALENCE_TABLE, ORGANIC_MAX_VALENCE_TABLE, _MASS_BY_Z, _H_MASS
    )
    # Changing target valence is impossible here because the function doesn't even accept target valence!
    assert int(res1[0][7]) == 2 and int(res1[1][7]) == 6


def test_dynamic_hypervalent_sulfonate_and_phosphate_expansion():
    """Fix #3a: BondFrontierState dynamically expands S(2->4->6) and P(3->5) preserving 100% validity."""
    # Start butanesulfonic acid C4H10O3S at default S(V=2), then expand S: 2 -> 4 -> 6!
    st = BondFrontierState.from_formula("C4H10O3S")
    s_idx = int(np.flatnonzero(st.atoms == 16)[0])
    assert int(st.valences[s_idx]) == 2
    e0 = st.e_rem
    assert st.try_adjust_hypervalent(s_idx, +2)
    assert int(st.valences[s_idx]) == 4 and st.e_rem == e0 + 1
    assert st.try_adjust_hypervalent(s_idx, +2)
    assert int(st.valences[s_idx]) == 6 and st.e_rem == e0 + 2
    # Contract back 6 -> 4 -> 6 cleanly
    assert st.try_adjust_hypervalent(s_idx, -2)
    assert int(st.valences[s_idx]) == 4 and st.e_rem == e0 + 1
    assert st.try_adjust_hypervalent(s_idx, +2)
    assert int(st.valences[s_idx]) == 6 and st.e_rem == e0 + 2

    # Complete with random logits after hypervalent S(V=6) expansion -> 100% valid exact formula!
    rng = np.random.default_rng(123)
    sc = rng.standard_normal((st.n_atoms, st.n_atoms, 4)).astype(np.float32)
    sc = 0.5 * (sc + np.swapaxes(sc, 0, 1))
    st.complete(sc)
    assert st.is_complete
    smi, ik14, _ = st.render(compute_metric_key=False)
    assert smi and ik14
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None and parse_formula(rdMolDescriptors.CalcMolFormula(mol)) == parse_formula("C4H10O3S")

    # Organophosphate C3H9O4P: expand P(3 -> 5) and complete cleanly!
    st_p = BondFrontierState.from_formula("C3H9O4P")
    p_idx = int(np.flatnonzero(st_p.atoms == 15)[0])
    assert int(st_p.valences[p_idx]) == 3
    assert st_p.try_adjust_hypervalent(p_idx, +2)
    assert int(st_p.valences[p_idx]) == 5
    sc_p = rng.standard_normal((st_p.n_atoms, st_p.n_atoms, 4)).astype(np.float32)
    sc_p = 0.5 * (sc_p + np.swapaxes(sc_p, 0, 1))
    st_p.complete(sc_p)
    assert st_p.is_complete
    smi_p, ik14_p, _ = st_p.render(compute_metric_key=False)
    assert smi_p and ik14_p
    assert parse_formula(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smi_p))) == parse_formula("C3H9O4P")


def test_signed_adduct_and_dustbin_soft_fragment_attention():
    """Fix #2: Verify negative-mode [M-H]- & carrier [M+Na]+ exact mass alignment and dustbin suppression."""
    torch.manual_seed(0)
    attn = SoftFragmentCrossAttention(d_model=24, d_pair=16, n_heads=4).eval()
    # Set mass_bias weights strongly positive on exact-match channels (0=carrier 0.05Da, 3=pol 0.05Da)
    with torch.no_grad():
        attn.mass_bias.weight.zero_()
        attn.mass_bias.weight[:, 0] = 6.0
        attn.mass_bias.weight[:, 3] = 6.0
        attn.atom_q.weight.zero_()
        attn.resp_peak_q.weight.zero_()
        attn.resp_dustbin.weight.zero_()
        attn.resp_dustbin.bias.fill_(2.0)

    # Atom 0 has neutral comp_mass = 100.0 Da, Atom 1 has 200.0 Da.
    # Negative-mode [M-H]- peak at 98.9927235 (= 100.0 - 1.0072765) must match Atom 0, NOT Atom 1!
    atom = torch.zeros(1, 2, 24)
    atom_mask = torch.ones(1, 2, dtype=torch.bool)
    comp_mass = torch.tensor([[100.0, 200.0]], dtype=torch.float32)
    h_peak = torch.ones(1, 2, 24)
    # Peak 0: exact [M-H]- for 100.0 Da; Peak 1: exact [M+Na]+ for 200.0 Da (222.989218)
    peak_mz = torch.tensor([[100.0 - 1.00727647, 200.0 + 22.989218]], dtype=torch.float32)
    peak_nl = torch.tensor([[300.0, 300.0]], dtype=torch.float32)
    peak_int = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
    peak_adduct = torch.tensor([[ADDUCT_TO_ID["[M-H]-"], ADDUCT_TO_ID["[M+Na]+"]]], dtype=torch.long)
    peak_pol = torch.tensor([[2, 1]], dtype=torch.long)
    peak_mask = torch.ones(1, 2, dtype=torch.bool)

    a_out, p_ev = attn(atom, atom_mask, comp_mass, h_peak, peak_mz, peak_nl, peak_int, peak_adduct, peak_pol, peak_mask)
    assert torch.isfinite(a_out).all() and torch.isfinite(p_ev).all()

    # Now push resp_dustbin high (+20) -> noise peak responsibility must collapse toward 0!
    with torch.no_grad():
        attn.resp_dustbin.bias.fill_(20.0)
    _, p_ev_suppressed = attn(
        atom, atom_mask, comp_mass, h_peak,
        torch.tensor([[555.5, 666.6]], dtype=torch.float32), peak_nl, peak_int, peak_adduct, peak_pol, peak_mask,
    )
    assert p_ev_suppressed.abs().max().item() < 1e-4


def _mol_csr(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    Chem.RemoveStereochemistry(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    n = mol.GetNumAtoms()
    az = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.uint8)
    aq = np.array([a.GetFormalCharge() for a in mol.GetAtoms()], dtype=np.int8)
    ah = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], dtype=np.uint8)
    ar = np.array([int(a.IsInRing()) for a in mol.GetAtoms()], dtype=np.uint8)
    uv = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()], dtype=np.uint8)
    bo = np.array([int(round(b.GetBondTypeAsDouble())) for b in mol.GetBonds()], dtype=np.uint8)
    bf = np.zeros(len(bo), dtype=np.uint8)
    deg = np.zeros(n, dtype=np.int16)
    for (u, v), o in zip(uv.tolist(), bo.tolist(), strict=True):
        deg[u] += o
        deg[v] += o
    av = (deg + ah).astype(np.uint8)
    return az, aq, ah, av, ar, uv, bo, bf


def test_wl2_mcs_core_homologous_pair():
    """WL-2 MCS extractor finds a large connected proper core between cross-formula homologous NPs."""
    # Quercetin (C15H10O7, 22 heavy) vs Kaempferol (C15H10O6, 21 heavy) — differ by 1 phenolic OH!
    t = _mol_csr("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12")
    d = _mol_csr("O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12")
    core = extract_wl2_mcs_core(t[0], t[1], t[4], t[5], t[6], d[0], d[1], d[4], d[5], d[6])
    assert 15 <= len(core) < len(t[0]), f"Expected large proper core (15..21), got {len(core)}"
    assert len(np.unique(core)) == len(core)


def test_v3_curriculum_xform_mcs_and_low_keep_zero_leak():
    """v3 curriculum supports `xform_mcs` (with boundary perturbation) and `low_keep` (10%-40%) cleanly."""
    t = _mol_csr("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12")
    d = _mol_csr("O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12")
    core = extract_wl2_mcs_core(t[0], t[1], t[4], t[5], t[6], d[0], d[1], d[4], d[5], d[6])
    rng = np.random.default_rng(42)

    g_xf = corrupt_and_align_graph(
        t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7],
        rng, force_mode="xform_mcs", allow_perturb=True, external_core=core, curriculum="v3",
    )
    assert int(g_xf["donor_atom_mask"].sum()) >= 2
    assert int(g_xf["donor_atom_mask"].sum()) < len(t[0])
    assert np.all(g_xf["cur_rem"] >= 0) and np.all(g_xf["cur_max_rem"] >= g_xf["cur_rem"])

    g_lk = corrupt_and_align_graph(
        t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7],
        rng, force_mode="low_keep", allow_perturb=False, curriculum="v3",
    )
    m_lk = int(g_lk["donor_atom_mask"].sum())
    assert 2 <= m_lk <= int(round(len(t[0]) * 0.45)), f"low_keep m={m_lk} outside expected 10%-40% range"


def test_sample_complete_graphs_cross_query_batched_parity():
    """Cross-query batched `sample_complete_graphs` + `render_graph_payload` yields 100% valid graphs (incl. sulfonate!)."""
    torch.manual_seed(0)
    cfg = GraphCompletionConfig(d_model=48, d_pair=48, n_layers=2, n_heads=4, triangle_rank=8, spec_layers=1, spec_heads=4, fp_bits=64)
    model = GraphCompletionDecoder(cfg).eval()
    # 2 distinct queries, 3 jobs sharing those 2 queries with heterogeneous draws_per_job!
    forms = ["C8H10N4O2", "C4H10O3S", "C8H10N4O2"]
    q_idx = [0, 1, 0]
    draws_per_job = [3, 4, 2]
    b_q = 2
    pmz = torch.full((b_q, 8), 100.0)
    pnl = torch.full((b_q, 8), 50.0)
    pint = torch.full((b_q, 8), 0.5)
    padd = torch.zeros((b_q, 8), dtype=torch.long)
    pce = torch.full((b_q, 8), 0.4)
    phce = torch.ones((b_q, 8))
    ppol = torch.ones((b_q, 8), dtype=torch.long)
    pmask = torch.ones((b_q, 8), dtype=torch.bool)
    pmass = torch.tensor([194.08, 138.03])
    fvec = torch.zeros((b_q, len(ELEMENTS)))
    fvec[0, 0], fvec[0, 1], fvec[0, 2], fvec[0, 3] = 8, 10, 4, 2
    fvec[1, 0], fvec[1, 1], fvec[1, 3], fvec[1, 5] = 4, 10, 3, 1

    graphs = model.sample_complete_graphs(
        forms, pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec,
        query_indices=q_idx, draws_per_job=draws_per_job, rounds=4, seed=123,
    )
    assert [len(r) for r in graphs] == draws_per_job
    for form, row in zip(forms, graphs, strict=True):
        for payload in row:
            assert payload is not None
            smi, ik14, _mk, sc = model.render_graph_payload(payload, compute_metric_key=False)
            assert smi and ik14 and np.isfinite(sc)
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None and len(Chem.GetMolFrags(mol)) == 1
            assert parse_formula(rdMolDescriptors.CalcMolFormula(mol)) == parse_formula(form)


def test_cosine_gated_donor_builder_v3():
    """Verify cosine gate (`>=0.70`) blocks noisy cross-formula donors and boosts draw budget for strong homologs."""
    import sys
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.specworld.eval_graph_completion_v3 import build_partial_donors_v3

    target_form = "C15H10O7"  # quercetin (22 heavy)
    seed_smi = ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"]
    kaempferol = "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"  # 21 heavy

    # 1. Weak cosine (<0.70): must produce 0 boosted cross-formula draws (all base_draws=8 from same-formula)
    d_weak = build_partial_donors_v3(
        seed_smi, target_form, cross_formula_donors=[(kaempferol, 0.55, "lib")],
        cos_gate=0.70, max_donors=8, base_draws=8,
    )
    assert all(dr == 8 for _, dr in d_weak)

    # 2. Strong cosine (0.84 >= 0.78): cross-formula homolog enters with boosted draws (12) and len < 22!
    d_strong = build_partial_donors_v3(
        seed_smi, target_form, cross_formula_donors=[(kaempferol, 0.84, "distill")],
        cos_gate=0.70, max_donors=10, base_draws=8,
    )
    assert any(dr == 12 for _, dr in d_strong)
    assert all(len(sub[0]) < 22 for sub, _ in d_strong)

    # 3. fh[1] tight budget (`max_donors=4`) MUST still reserve cross-formula slots AND round-robin Donor #2!
    luteolin = "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"  # C15H10O6, 21 heavy, distinct from kaempferol
    d_fh2 = build_partial_donors_v3(
        seed_smi, target_form,
        cross_formula_donors=[(kaempferol, 0.85, "lib"), (luteolin, 0.80, "distill")],
        cos_gate=0.70, max_donors=4, base_draws=8,
    )
    assert len(d_fh2) == 4
    assert sum(1 for _, dr in d_fh2 if dr == 12) >= 2, "fh[1] max_donors=4 must reserve >=2 cross-formula slots"


def test_p1_fp16_autocast_padded_graphs_and_nonfinite_logit_guard() -> None:
    """P1 regression: (1) full FP32-weight decoder under FP16/BF16 autocast AND explicit FP16 pair-block on
    padded graphs produces finite, valid outputs (zero `-1e9` FP16 overflow!); (2) non-finite active logits
    fail closed BEFORE frontier selection; (3) `summarize_fp16_graph_draws` counts `None` draws explicitly."""
    from casmi.specworld.discrete_generator import (
        GraphCompletionConfig,
        GraphCompletionDecoder,
        GraphCompletionOutputs,
        _GraphCompletionPairBlock,
    )
    from scripts.specworld.eval_graph_completion_v3 import summarize_fp16_graph_draws

    torch.manual_seed(7)
    # 1a. Explicit FP16 `_GraphCompletionPairBlock` with FP32 `atom` entering while `q/k/v/bias` are FP16
    # (exact dtype pattern created by `torch.autocast(..., dtype=torch.float16)` on FP32 weights!)
    blk = _GraphCompletionPairBlock(d_model=32, d_pair=16, n_heads=4, tri_rank=8, dropout=0.0).eval()
    atom_mask = torch.tensor([[True, True, True, True, False, False], [True, True, True, False, False, False]])
    pair_valid = (atom_mask[:, :, None] & atom_mask[:, None, :]) & (~torch.eye(6, dtype=torch.bool)[None])

    # Run with FP16 weights & inputs on CPU (directly tests `bias.dtype == torch.float16` masked_fill path!)
    blk_fp16 = _GraphCompletionPairBlock(d_model=32, d_pair=16, n_heads=4, tri_rank=8, dropout=0.0).half().eval()
    with torch.no_grad():
        a_out, p_out = blk_fp16(
            torch.randn(2, 6, 32, dtype=torch.float16),
            torch.randn(2, 6, 6, 16, dtype=torch.float16),
            atom_mask,
            pair_valid,
        )
    assert torch.isfinite(a_out).all() and torch.isfinite(p_out).all()

    # Simulate FP32 `atom` + FP16 `q/k/v/bias` (exact autocast mismatch where `atom.dtype=fp32` & `bias.dtype=fp16`)
    orig_qkv = blk.qkv
    orig_pb = blk.pair_bias
    orig_out = blk.atom_out

    class _CastHalfLinear(torch.nn.Module):
        def __init__(self, lin: torch.nn.Linear) -> None:
            super().__init__()
            self.lin = lin

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x.float()).half()

    class _CastFloatLinear(torch.nn.Module):
        def __init__(self, lin: torch.nn.Linear) -> None:
            super().__init__()
            self.lin = lin

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x.float())

    blk.qkv = _CastHalfLinear(orig_qkv)  # type: ignore[assignment]
    blk.pair_bias = _CastHalfLinear(orig_pb)  # type: ignore[assignment]
    blk.atom_out = _CastFloatLinear(orig_out)  # type: ignore[assignment]
    with torch.no_grad():
        a_ac, p_ac = blk(
            torch.randn(2, 6, 32, dtype=torch.float32),
            torch.randn(2, 6, 6, 16, dtype=torch.float32),
            atom_mask,
            pair_valid,
        )
    assert torch.isfinite(a_ac).all() and torch.isfinite(p_ac).all()

    # 1b. Full decoder with FP32 weights on padded heterogeneous graphs (C2H6O=3 atoms, C6H6=6 atoms -> padded!)
    cfg = GraphCompletionConfig(
        d_model=32, d_pair=16, n_heads=4, n_layers=2, triangle_rank=8,
        spec_layers=1, spec_heads=4, max_atoms=16, fp_bits=32, dropout=0.0,
    )
    model = GraphCompletionDecoder(cfg).eval()
    bsz, p_len = 2, 8
    pmz = torch.rand(bsz, p_len) * 100.0 + 40.0
    pnl = torch.rand(bsz, p_len) * 40.0
    pint = torch.rand(bsz, p_len)
    padd = torch.zeros(bsz, p_len, dtype=torch.long)
    pce = torch.full((bsz, p_len), 0.2)
    phce = torch.ones(bsz, p_len)
    ppol = torch.ones(bsz, p_len, dtype=torch.long)
    pmask = torch.ones(bsz, p_len, dtype=torch.bool)
    pmass = torch.tensor([46.0419, 78.0470], dtype=torch.float32)
    fvec = torch.zeros(bsz, 16, dtype=torch.float32)
    fvec[0, 0], fvec[0, 1], fvec[0, 3] = 2.0, 6.0, 1.0
    fvec[1, 0], fvec[1, 1] = 6.0, 6.0

    for ac_dtype in (torch.float16, torch.bfloat16):
        with torch.autocast("cpu", dtype=ac_dtype):
            graphs = model.sample_complete_graphs(
                ["C2H6O", "C6H6"],
                pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec,
                draws=2, rounds=4, seed=42,
            )
        assert len(graphs) == 2 and all(len(row) == 2 for row in graphs)
        summary_ok = summarize_fp16_graph_draws(graphs)
        assert summary_ok["draws"] == 4
        assert summary_ok["nonfinite_scores"] == 0
        assert summary_ok["valid"] == 4 and summary_ok["failed_none"] == 0

    # 2. Non-finite active logits MUST raise BEFORE frontier selection
    model_cpu = model
    orig_decode = model_cpu.decode_step

    def _nan_decode(*args, **kwargs):
        res = orig_decode(*args, **kwargs)
        bad_bond = res.bond_logits.clone()
        bad_bond[0, 0, 1, 1] = float("nan")
        return GraphCompletionOutputs(
            bad_bond, res.attach_logits, res.charge_logits, res.h_logits, res.valence_logits, res.fp_logits
        )

    model_cpu.decode_step = _nan_decode  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Non-finite active logits"):
        model_cpu.sample_complete_graphs(
            ["C2H6O"], pmz[:1], pnl[:1], pint[:1], padd[:1], pce[:1], phce[:1],
            ppol[:1], pmask[:1], pmass[:1], fvec[:1], draws=1, rounds=2, seed=0,
        )

    # 3. `summarize_fp16_graph_draws` explicitly counts `None` & non-finite draws (NEVER hides them!)
    bad_summary = summarize_fp16_graph_draws([[None, None], [graphs[0][0], (graphs[0][0][:8] + (float("nan"),))]])
    assert bad_summary["draws"] == 4
    assert bad_summary["failed_none"] == 2
    assert bad_summary["nonfinite_scores"] == 1
    assert bad_summary["failed_or_nonfinite"] == 3
    assert bad_summary["valid"] == 1


def test_p1_h2_embargo_mask_alignment_and_polarity_manifest_verification(tmp_path: Path) -> None:
    """P1 regression: H2 mask verifies `library_structures_sha256` & length before masking; distill bank
    verifies single `polarity_manifest_sha256` binding ordered keys + all6/pos/neg on load."""
    import hashlib
    import json

    import polars as pl

    from scripts.specworld.build_specembed_v3_distill_index import (
        build_distill_polarity_manifest,
        load_verified_h2_library_embargo_mask,
        verify_distill_polarity_manifest,
    )

    # 1. H2 embargo mask alignment verification
    st_p = tmp_path / "structures.parquet"
    pl.DataFrame({"key": ["KEYAAAAAAAAAAA", "KEYBBBBBBBBBBB", "KEYCCCCCCCCCCC"]}).write_parquet(st_p)
    st_sha = hashlib.file_digest(st_p.open("rb"), "sha256").hexdigest()
    mask_p = tmp_path / "h2_mask.npy"
    np.save(mask_p, np.array([False, True, False], dtype=np.bool_))
    mask_sha = hashlib.file_digest(mask_p.open("rb"), "sha256").hexdigest()
    meta_p = tmp_path / "h2_mask.json"
    meta_p.write_text(
        json.dumps(
            {
                "mask_sha256": mask_sha,
                "library_structures_sha256": st_sha,
                "n_library_rows": 3,
                "n_keep": 2,
            }
        )
    )

    m_ok, info_ok = load_verified_h2_library_embargo_mask(mask_p, meta_p, st_p, expected_mask_sha256=mask_sha)
    assert m_ok.tolist() == [False, True, False]
    assert info_ok["library_structures_sha256"] == st_sha

    # Tamper structures.parquet (same row count = 3, different order/hash!) -> MUST fail closed!
    pl.DataFrame({"key": ["KEYCCCCCCCCCCC", "KEYBBBBBBBBBBB", "KEYAAAAAAAAAAA"]}).write_parquet(st_p)
    with pytest.raises(RuntimeError, match="library_structures_sha256 mismatch"):
        load_verified_h2_library_embargo_mask(mask_p, meta_p, st_p, expected_mask_sha256=mask_sha)

    # Restore structures.parquet, tamper mask length -> MUST fail closed!
    pl.DataFrame({"key": ["KEYAAAAAAAAAAA", "KEYBBBBBBBBBBB", "KEYCCCCCCCCCCC"]}).write_parquet(st_p)
    np.save(mask_p, np.array([False, True], dtype=np.bool_))
    bad_m_sha = hashlib.file_digest(mask_p.open("rb"), "sha256").hexdigest()
    meta_p.write_text(
        json.dumps(
            {
                "mask_sha256": bad_m_sha,
                "library_structures_sha256": st_sha,
                "n_library_rows": 3,
                "n_keep": 2,
            }
        )
    )
    with pytest.raises(RuntimeError, match="length mismatch"):
        load_verified_h2_library_embargo_mask(mask_p, meta_p, st_p, expected_mask_sha256=bad_m_sha)

    # 2. Polarity manifest SHA-256 verification
    dc = tmp_path / "distill_cache"
    dc.mkdir()
    k_p = dc / "keys.parquet"
    pl.DataFrame({"key": ["KEYAAAAAAAAAAA", "KEYBBBBBBBBBBB"], "smiles": ["CCO", "CCC"], "n_heavy": [3, 3]}).write_parquet(k_p)
    np.save(dc / "embeddings.npy", np.ones((2, 8), dtype=np.float16))
    np.save(dc / "embeddings_pos.npy", np.full((2, 8), 2.0, dtype=np.float16))
    np.save(dc / "embeddings_neg.npy", np.full((2, 8), 3.0, dtype=np.float16))

    pol_man = build_distill_polarity_manifest(dc)
    (dc / "polarity_manifest.json").write_text(json.dumps(pol_man))
    (dc / "meta.json").write_text(
        json.dumps({"keys": pol_man["keys"], "embeddings": pol_man["embeddings"]})
    )
    ver_ok = verify_distill_polarity_manifest(dc, require_polarity=True)
    assert ver_ok["polarity_manifest_sha256"] == pol_man["polarity_manifest_sha256"]

    # Tamper `embeddings_pos.npy` (same shape!) -> MUST fail closed!
    np.save(dc / "embeddings_pos.npy", np.full((2, 8), 9.0, dtype=np.float16))
    with pytest.raises(ValueError, match="embeddings_pos SHA-256 mismatch"):
        verify_distill_polarity_manifest(dc, require_polarity=True)

    # Restore pos, remove polarity_manifest.json -> MUST fail closed!
    np.save(dc / "embeddings_pos.npy", np.full((2, 8), 2.0, dtype=np.float16))
    (dc / "polarity_manifest.json").unlink()
    with pytest.raises(ValueError, match="missing recorded `polarity_manifest_sha256`"):
        verify_distill_polarity_manifest(dc, require_polarity=True)


def test_p1_strict_eval_donor_embargo_and_empty_roster_unresolved() -> None:
    """P1 regression: (1) original `seed_smiles` AND `cross_formula_donors` are filtered against donor embargo
    BEFORE graph construction; (2) blind queries with empty candidate rosters are marked unresolved and NEVER
    inherit `truth_formula`."""
    from casmi.chem import metric_key
    from scripts.specworld.eval_graph_completion_v3 import (
        build_partial_donors_v3,
        resolve_query_formula_menu,
    )

    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"  # C15H10O7
    kaempferol = "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"   # C15H10O6
    mk_q = (metric_key(quercetin) or "")[:14]
    mk_k = (metric_key(kaempferol) or "")[:14]
    assert mk_q and mk_k

    # Leak path 1: embargoed seed & embargoed cross-formula donor MUST be stripped BEFORE subgraph extraction!
    donors_clean = build_partial_donors_v3(
        [quercetin], "C15H10O7", cross_formula_donors=[(kaempferol, 0.90, "lib")],
        cos_gate=0.70, max_donors=8, base_draws=8, donor_forbid=None,
    )
    assert len(donors_clean) > 0

    donors_blocked = build_partial_donors_v3(
        [quercetin], "C15H10O7", cross_formula_donors=[(kaempferol, 0.90, "lib")],
        cos_gate=0.70, max_donors=8, base_draws=8, donor_forbid={mk_q, mk_k},
    )
    assert donors_blocked == [], "Embargoed original seed & cross donor must produce zero partial donor subgraphs"

    # Leak path 2: blind query with empty candidate roster MUST be unresolved (NEVER inherit `truth_formula`!)
    rec_empty_roster = {
        "qid": 432,
        "truth_formula": "C51H79NO13",
        "blind_formula": "C51H79NO13",  # prep fallback inherited truth!
        "seed_smiles": [],
        "seed_mks": [],
    }
    f_menu, quotas, unresolved = resolve_query_formula_menu(
        rec_empty_roster, formula_field="blind_formula", fh_top2_map=None
    )
    assert unresolved is True and f_menu == [] and quotas == []

    # Same empty-roster query when missing from `fh_top2_map` MUST also be unresolved!
    f_menu2, quotas2, unresolved2 = resolve_query_formula_menu(
        rec_empty_roster, formula_field="blind_formula", fh_top2_map={999: [("C10H10O2", 0.9)]}
    )
    assert unresolved2 is True and f_menu2 == [] and quotas2 == []

    # Explicit `fh_top2_map` entry (independent blind FormulaHead) resolves cleanly without touching truth_formula
    f_menu3, quotas3, unresolved3 = resolve_query_formula_menu(
        rec_empty_roster, formula_field="blind_formula", fh_top2_map={432: [("C50H77NO13", 0.90), ("C49H75NO14", 0.10)]}
    )
    assert unresolved3 is False and f_menu3[0][0] == "C50H77NO13" and quotas3 == [20, 12]

    # Explicit oracle arm (`formula_field='truth_formula'`) still resolves `truth_formula`
    f_menu_or, quotas_or, unres_or = resolve_query_formula_menu(
        rec_empty_roster, formula_field="truth_formula", fh_top2_map=None
    )
    assert unres_or is False and f_menu_or == [("C51H79NO13", 1.0)] and quotas_or == [32]


def test_p1_xform_neighbor_digest_binding_and_train_split_invariant(tmp_path: Path) -> None:
    """P1 regression: `verify_xform_neighbor_store` binds ordered molecule + split digests and enforces
    `split[nbr_idx] == 0` for all loaded training neighbors (fail closed on staleness or val leak)."""
    import hashlib
    import json

    from casmi.specworld.graph_completion_data import (
        compute_prep_molecule_split_digests,
        verify_xform_neighbor_store,
    )

    prep = tmp_path / "prep"
    prep.mkdir()
    n_mols = 4
    # 3 train molecules (0, 1, 2) and 1 held-val molecule (3)
    np.save(prep / "mol_formula.npy", np.arange(n_mols * 16, dtype=np.int16).reshape(n_mols, 16))
    np.save(prep / "mol_mass.npy", np.array([100.0, 110.0, 120.0, 130.0], dtype=np.float32))
    np.save(prep / "mol_n_heavy.npy", np.array([6, 7, 8, 9], dtype=np.int16))
    np.save(prep / "mol_source.npy", np.array([0, 0, 1, 0], dtype=np.uint8))
    np.save(prep / "mol_real_idx.npy", np.array([0, 1, -1, 2], dtype=np.int32))
    np.save(prep / "mol_dist_idx.npy", np.array([-1, -1, 0, -1], dtype=np.int32))
    np.save(prep / "mol_atom_off.npy", np.array([0, 6, 13, 21, 30], dtype=np.int64))
    np.save(prep / "mol_bond_off.npy", np.array([0, 6, 13, 21, 30], dtype=np.int64))
    # Graph payload arrays + ordered structure keys (bound into neighbor digest!)
    atom_z_orig = np.full(30, 6, dtype=np.uint8)
    np.save(prep / "mol_atom_z.npy", atom_z_orig)
    np.save(prep / "mol_atom_q.npy", np.zeros(30, dtype=np.int8))
    np.save(prep / "mol_atom_h.npy", np.full(30, 2, dtype=np.uint8))
    np.save(prep / "mol_atom_v.npy", np.full(30, 4, dtype=np.uint8))
    np.save(prep / "mol_atom_ring.npy", np.zeros(30, dtype=np.uint8))
    bond_uv_orig = np.stack([np.arange(30, dtype=np.uint8) % 6, (np.arange(30, dtype=np.uint8) + 1) % 6], axis=-1)
    np.save(prep / "mol_bond_uv.npy", bond_uv_orig)
    np.save(prep / "mol_bond_order.npy", np.ones(30, dtype=np.uint8))
    np.save(prep / "mol_bond_flags.npy", np.zeros(30, dtype=np.uint8))
    mol_keys_orig = np.array(["KEYAAAAAAAAAAA", "KEYBBBBBBBBBBB", "KEYCCCCCCCCCCC", "KEYDDDDDDDDDDD"], dtype="U14")
    np.save(prep / "mol_key.npy", mol_keys_orig)
    split = np.array([0, 0, 0, 1], dtype=np.uint8)
    np.save(prep / "mol_split.npy", split)

    xd = tmp_path / "xform_nbrs"
    xd.mkdir()

    def _write_nbrs(
        idx_arr: np.ndarray,
        cnt_arr: np.ndarray,
        *,
        include_digests: bool = True,
        include_cnt_sha: bool = True,
    ) -> None:
        np.save(xd / "xform_nbr_idx.npy", idx_arr.astype(np.int32))
        np.save(xd / "xform_nbr_cnt.npy", cnt_arr.astype(np.uint8))
        man: dict[str, object] = {
            "idx_sha256": hashlib.file_digest((xd / "xform_nbr_idx.npy").open("rb"), "sha256").hexdigest(),
        }
        if include_cnt_sha:
            man["cnt_sha256"] = hashlib.file_digest((xd / "xform_nbr_cnt.npy").open("rb"), "sha256").hexdigest()
        if include_digests:
            man.update(compute_prep_molecule_split_digests(prep))
        (xd / "manifest.json").write_text(json.dumps(man))

    # Clean train-only neighbors pass verification
    clean_idx = np.array([[1, 2], [0, -1], [1, -1], [-1, -1]], dtype=np.int32)
    clean_cnt = np.array([2, 1, 1, 0], dtype=np.uint8)
    _write_nbrs(clean_idx, clean_cnt)
    li, lc = verify_xform_neighbor_store(prep, xd, split, n_mols)
    assert li.shape == (4, 2) and lc.tolist() == [2, 1, 1, 0]

    # Same-size graph payload substitution (identical formula, mass, offsets, keys!) -> MUST fail closed!
    bond_uv_tampered = bond_uv_orig.copy()
    bond_uv_tampered[0, 1] = 2
    np.save(prep / "mol_bond_uv.npy", bond_uv_tampered)
    with pytest.raises(ValueError, match="prep_mol_order_sha256|prep_graph_payload_sha256"):
        verify_xform_neighbor_store(prep, xd, split, n_mols)
    np.save(prep / "mol_bond_uv.npy", bond_uv_orig)

    # Ordered structure key substitution (same count & payloads!) -> MUST fail closed!
    np.save(
        prep / "mol_key.npy",
        np.array(["KEYBBBBBBBBBBB", "KEYAAAAAAAAAAA", "KEYCCCCCCCCCCC", "KEYDDDDDDDDDDD"], dtype="U14"),
    )
    with pytest.raises(ValueError, match="prep_mol_order_sha256|prep_keys_sha256"):
        verify_xform_neighbor_store(prep, xd, split, n_mols)
    np.save(prep / "mol_key.npy", mol_keys_orig)

    # Missing `cnt_sha256` in manifest -> MUST fail closed!
    _write_nbrs(clean_idx, clean_cnt, include_cnt_sha=False)
    with pytest.raises(ValueError, match="xform_nbr_cnt.npy SHA-256 missing or mismatch"):
        verify_xform_neighbor_store(prep, xd, split, n_mols)
    _write_nbrs(clean_idx, clean_cnt, include_cnt_sha=True)

    # Reorder molecules in prep (same count, stale indices!) -> MUST fail closed on `prep_mol_order_sha256`!
    np.save(prep / "mol_mass.npy", np.array([110.0, 100.0, 120.0, 130.0], dtype=np.float32))
    with pytest.raises(ValueError, match="prep_mol_order_sha256 mismatch"):
        verify_xform_neighbor_store(prep, xd, split, n_mols)
    np.save(prep / "mol_mass.npy", np.array([100.0, 110.0, 120.0, 130.0], dtype=np.float32))

    # Mutate split -> MUST fail closed on `prep_split_sha256`!
    split_bad = np.array([0, 1, 0, 1], dtype=np.uint8)
    np.save(prep / "mol_split.npy", split_bad)
    with pytest.raises(ValueError, match="prep_split_sha256 mismatch"):
        verify_xform_neighbor_store(prep, xd, split_bad, n_mols)
    np.save(prep / "mol_split.npy", split)

    # Neighbor pointing to held-val molecule (index 3, split=1) -> MUST fail closed even with fresh digests!
    val_leak_idx = np.array([[1, 3], [0, -1], [1, -1], [-1, -1]], dtype=np.int32)
    _write_nbrs(val_leak_idx, clean_cnt)
    with pytest.raises(ValueError, match="non-train"):
        verify_xform_neighbor_store(prep, xd, split, n_mols)

    # Missing digests in manifest -> MUST fail closed!
    _write_nbrs(clean_idx, clean_cnt, include_digests=False)
    with pytest.raises(ValueError, match="missing required digest"):
        verify_xform_neighbor_store(prep, xd, split, n_mols)


def test_p2_oversized_decode_job_split_and_sampler_cap_enforcement() -> None:
    """P2 regression: oversized single decode jobs are split to `<= max_draws_per_bucket` BEFORE allocation,
    and `sample_complete_graphs(..., max_total_draws=...)` enforces the cap at the sampler boundary."""
    from casmi.specworld.discrete_generator import GraphCompletionConfig, GraphCompletionDecoder
    from scripts.specworld.eval_graph_completion_v3 import DECODE_BUCKETS, plan_bucket_decode_batches

    # 1. `plan_bucket_decode_batches` splits an oversized 200-draw job on heavy bucket (cap=80) into [80, 80, 40]
    heavy_form = "C55H80O20"  # 75 heavy atoms -> bucket 4 (cap=80)
    jobs_meta = [
        (0, 0, 32, 0, heavy_form, None, 200),
        (1, 0, 32, 1, heavy_form, None, 30),
    ]
    planned = plan_bucket_decode_batches(jobs_meta, buckets=DECODE_BUCKETS)
    assert len(planned) >= 3
    total_by_q = {0: 0, 1: 0}
    offsets_q0: list[int] = []
    for bi, cap, batch_jobs in planned:
        assert cap == DECODE_BUCKETS[bi][1] == 80
        batch_sum = sum(jb[6] for jb in batch_jobs)
        assert 1 <= batch_sum <= cap, f"Batch exceeded bucket cap: {batch_sum} > {cap}"
        for jb in batch_jobs:
            total_by_q[jb[0]] += jb[6]
            if jb[0] == 0:
                offsets_q0.append(jb[7])
    assert total_by_q == {0: 200, 1: 30}
    assert offsets_q0 == [0, 80, 160]

    # 2. `sample_complete_graphs` enforces `max_total_draws=3` at the sampler boundary even for a single 10-draw job
    torch.manual_seed(11)
    cfg = GraphCompletionConfig(
        d_model=32, d_pair=16, n_heads=4, n_layers=1, triangle_rank=8,
        spec_layers=1, spec_heads=4, max_atoms=16, fp_bits=32, dropout=0.0,
    )
    model = GraphCompletionDecoder(cfg).eval()
    seen_batch_sizes: list[int] = []
    orig_decode = model.decode_step

    def _spy_decode(elements_z, *args, **kwargs):
        seen_batch_sizes.append(int(elements_z.shape[0]))
        return orig_decode(elements_z, *args, **kwargs)

    model.decode_step = _spy_decode  # type: ignore[method-assign]
    pmz = torch.rand(1, 4) * 50.0 + 30.0
    pnl = torch.rand(1, 4) * 20.0
    pint = torch.rand(1, 4)
    padd = torch.zeros(1, 4, dtype=torch.long)
    pce = torch.full((1, 4), 0.2)
    phce = torch.ones(1, 4)
    ppol = torch.ones(1, 4, dtype=torch.long)
    pmask = torch.ones(1, 4, dtype=torch.bool)
    pmass = torch.tensor([46.0419], dtype=torch.float32)
    fvec = torch.zeros(1, 16, dtype=torch.float32)
    fvec[0, 0], fvec[0, 1], fvec[0, 3] = 2.0, 6.0, 1.0

    out = model.sample_complete_graphs(
        ["C2H6O"], pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec,
        draws_per_job=[10], rounds=2, seed=5, max_total_draws=3,
    )
    assert len(out) == 1 and len(out[0]) == 10
    assert seen_batch_sizes and max(seen_batch_sizes) <= 3, f"Sampler exceeded cap: {seen_batch_sizes}"


def test_v4_core_rewrite_ring_opening_bridge_break_and_regioisomer_shift():
    """GC v4: `BondFrontierState.break_bond` unlocks donor single/double ring & bridge breaks (even at e_rem==0!),
    reconstructing exact target regioisomer from a contaminated donor core with 100% invariant preservation."""
    # Exact QID 215456 regioisomer shift: isoindolinone with =O on WRONG carbon (seed) -> TRUE carbon (truth)!
    truth_smi = "Cc1c(O)c(O)c(O)c2c1CN(C(CC(C)C)C(=O)O)C2=O"
    seed_smi = "Cc1c(O)c(O)c(O)c2c1C(=O)N(C(CC(C)C)C(=O)O)C2"
    f_t, e_t, q_t, h_t, b_t = _mol_to_kekule_arrays(truth_smi)
    f_s, e_s, q_s, h_s, b_s = _mol_to_kekule_arrays(seed_smi)
    assert f_t == f_s

    # Initialize BondFrontierState from the COMPLETE same-formula wrong regioisomer (`e_rem == 0`!)
    st = BondFrontierState.from_formula(f_t, donor_atoms=e_s, donor_bonds=b_s, donor_charges=q_s)
    assert st.e_rem == 0 and st.n_components == 1

    # 1. Find the wrong carbonyl C=O inside the 5-membered ring (a bridge double bond!) and break it 2 -> 0
    deg_s = b_s.sum(axis=1)
    n_s = len(e_s)
    c_wrong = -1
    o_wrong = -1
    c_ch2 = -1
    for i in range(n_s):
        if int(e_s[i]) == 8 and int(deg_s[i]) == 2:
            nbs = np.flatnonzero(b_s[i] == 2)
            if len(nbs) == 1:
                # Check if neighbor carbon is bonded to N (isoindolinone carbonyl vs carboxylic acid!)
                c_nb = int(nbs[0])
                if any(int(e_s[k]) == 7 for k in np.flatnonzero(b_s[c_nb] > 0)):
                    c_wrong, o_wrong = c_nb, i
                    break
    assert c_wrong >= 0 and o_wrong >= 0
    # Find the CH2 carbon bonded to the same N (where the true =O belongs!)
    n_atom = next(int(k) for k in np.flatnonzero(b_s[c_wrong] > 0) if int(e_s[k]) == 7)
    for k in np.flatnonzero(b_s[n_atom] > 0):
        if int(k) != c_wrong and int(e_s[k]) == 6 and int(h_s[k]) == 2:
            c_ch2 = int(k)
            break
    assert c_ch2 >= 0

    # Break the donor bridge double bond (c_wrong, o_wrong) -> e_rem becomes 2, n_components becomes 2!
    st.break_bond(c_wrong, o_wrong, delta=2)
    assert st.e_rem == 2 and st.n_components == 2
    assert int(st.rem[c_wrong]) == 2 and int(st.rem[o_wrong]) == 2
    assert int(st.rem.sum()) == st.h_target + 2 * st.e_rem

    # Also test ring-opening a donor ring single bond (c_wrong, n_atom) and immediately re-closing it!
    st.break_bond(c_wrong, n_atom, delta=1)
    assert st.e_rem == 3 and st.n_components == 2
    st.step(c_wrong, n_atom, 1)
    assert st.e_rem == 2 and st.n_components == 2

    # Now re-attach the detached oxygen onto the TRUE carbon c_ch2 as C=O -> exact truth metric_key!
    st.step(c_ch2, o_wrong, 2)
    assert st.is_complete
    smi_out, ik14_out, mk_out = st.render(compute_metric_key=True)
    assert smi_out and ik14_out and mk_out == metric_key(truth_smi)


def test_v4_core_rewrite_100_percent_validity_stress_diverse_nps():
    """GC v4: Aggressive unlocked core-rewrite (ring openings + bridge detaches + donor single breaks)
    preserves 100.00% exact-formula connected zero-radical RDKit-sanitizable validity across diverse & heavy NPs."""
    from casmi.specworld.bond_frontier import advance_frontier_batch, try_core_rewrite_batch

    seed_smis = [
        "c1ccccc1C(=O)O",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",
        "Cc1c(O)c(O)c(O)c2c1C(=O)N(C(CC(C)C)C(=O)O)C2",
        "COc1ccc(C(=O)O[C@H]2CC[C@@]3(C)C(=CC[C@H]4[C@@H]3CC[C@]3(C)[C@@H](C)CCC[C@@H]43)C2)cc1",
    ]
    rng = np.random.default_rng(20261205)
    n_tested = 0
    n_broken_total = 0

    for smi in seed_smis:
        form, elems, charges, _hs, bonds = _mol_to_kekule_arrays(smi)
        n = len(elems)
        b_sz = 24
        st = BondFrontierState.from_formula(form, donor_atoms=elems, donor_bonds=bonds, donor_charges=charges)
        az = np.broadcast_to(st.atoms[None, :], (b_sz, n)).copy()
        bm = np.broadcast_to(st.bonds[None, :, :], (b_sz, n, n)).copy()
        chg = np.broadcast_to(st.charges[None, :], (b_sz, n)).copy()
        dchg = chg.copy()
        vals = np.broadcast_to(st.valences[None, :], (b_sz, n)).copy()
        rem = np.broadcast_to(st.rem[None, :], (b_sz, n)).copy()
        roots = np.broadcast_to(st.roots[None, :], (b_sz, n)).copy()
        crem = np.broadcast_to(st.comp_rem[None, :], (b_sz, n)).copy()
        nc = np.full(b_sz, st.n_components, dtype=np.int32)
        er = np.full(b_sz, st.e_rem, dtype=np.int32)
        ht = np.full(b_sz, st.h_target, dtype=np.int32)
        na = np.full(b_sz, n, dtype=np.int32)
        dmask = np.ones((b_sz, n), dtype=np.bool_)
        dp = np.where(bm > 0, 1, 2).astype(np.int8)
        for i in range(n):
            dp[:, i, i] = 0
        forb = np.zeros((b_sz, n, n), dtype=np.bool_)
        bmask = np.zeros((b_sz, n, n), dtype=np.bool_)

        # Random logits strongly favoring bond=0 on some existing donor edges so breaks ALWAYS fire!
        scores = rng.standard_normal((b_sz, n, n, 4)).astype(np.float32)
        scores = 0.5 * (scores + np.swapaxes(scores, 1, 2))
        scores[..., 0] += 2.0
        rw_th = np.full(b_sz, 0.2, dtype=np.float32)
        mb = np.full(b_sz, 5, dtype=np.int32)
        temps = np.full(b_sz, 0.6, dtype=np.float32)

        n_br = try_core_rewrite_batch(
            bm, rem, roots, crem, nc, er, ht, na, dmask, dchg, dp, forb,
            scores, rw_th, mb, bmask, True, True, temps, 77,
        )
        n_broken_total += int(n_br.sum())
        assert int(n_br.sum()) > 0, f"Expected core-rewrite breaks to fire on {smi}"

        # Complete all broken states back to connected exact-formula molecules!
        att = rng.standard_normal((b_sz, n)).astype(np.float32)
        lp_s = np.zeros(b_sz, dtype=np.float64)
        st_c = np.zeros(b_sz, dtype=np.int32)
        advance_frontier_batch(
            az, dmask, bm, rem, roots, crem, nc, er, ht, na, scores, att, forb,
            er.copy(), lp_s, st_c, 0.15, True, temps, 8, 99,
        )
        want = parse_formula(form)
        for bi in range(b_sz):
            assert int(er[bi]) == 0 and int(nc[bi]) == 1
            st_out = BondFrontierState(
                atoms=az[bi], formula=st.formula, h_target=st.h_target, q_target=st.q_target,
                charges=chg[bi], valences=vals[bi], bonds=bm[bi], rem=rem[bi],
                roots=roots[bi], comp_rem=crem[bi], n_components=int(nc[bi]), e_rem=int(er[bi]),
                donor_mask=dmask[bi], forbidden_pairs=forb[bi],
            )
            smi_o, ik_o, _ = st_out.render(compute_metric_key=False)
            assert smi_o and ik_o
            mol = Chem.MolFromSmiles(smi_o)
            assert mol is not None and len(Chem.GetMolFrags(mol)) == 1
            assert all(a.GetNumRadicalElectrons() == 0 for a in mol.GetAtoms())
            assert parse_formula(rdMolDescriptors.CalcMolFormula(mol)) == want
            n_tested += 1
    assert n_tested == len(seed_smis) * 24 and n_broken_total >= 200


def test_v4_incompatible_donor_alignment_and_wrong_core_synth():
    """GC v4: `align_incompatible_donor_core` injects real donor wrong bonds & `wrong_core_synth` injects
    regioisomer/wrong-ring edits with zero target-valence leak and finite `loss_wrong_bond` gradients."""
    from casmi.specworld.graph_completion_data import align_incompatible_donor_core

    # Flavone (Quercetin) vs Isoflavone (Genistein, B-ring shifted C2 -> C3: genuine incompatible core!)
    t = _mol_csr("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12")  # quercetin (22 heavy)
    d = _mol_csr("O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12")       # genistein (20 heavy, incompatible ring attachment!)
    t_ord, d_bm, d_qv = align_incompatible_donor_core(
        t[0], t[1], t[4], t[5], t[6], d[0], d[1], d[4], d[5], d[6], 0.95, False
    )
    assert 12 <= len(t_ord) < len(t[0])
    rng = np.random.default_rng(17)
    g_inc = corrupt_and_align_graph(
        t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7],
        rng, force_mode="xform_incompat", external_incompat=(t_ord, d_bm, d_qv), curriculum="v4",
    )
    wrong_existing = (g_inc["cur_bonds"] > 0) & (g_inc["target_bonds"] == 0)
    assert int(wrong_existing.sum()) > 0, "Expected real incompatible donor bonds to differ from target_bonds!"
    assert np.all(g_inc["cur_rem"] >= 0) and np.all(g_inc["cur_max_rem"] >= g_inc["cur_rem"])

    # Synthetic wrong-core mode (used in both training & held real validation)
    g_wc = corrupt_and_align_graph(
        t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7],
        rng, force_mode="wrong_core_synth", curriculum="v4",
    )
    assert int(((g_wc["cur_bonds"] > 0) & (g_wc["target_bonds"] == 0)).sum()) > 0


def test_v4_sample_complete_graphs_core_rewrite_and_cfg_fp16_zero_nans():
    """GC v4: End-to-end `allow_core_rewrite=True` + `cfg_scale=0.8` produces 100% valid exact-formula graphs
    and 0 NaNs even in pure FP16 with a 0-peak row and a contaminated donor core!"""
    torch.manual_seed(42)
    cfg = GraphCompletionConfig(
        d_model=48, d_pair=48, n_layers=2, n_heads=4, triangle_rank=8, spec_layers=1, spec_heads=4, fp_bits=64,
    )
    model = GraphCompletionDecoder(cfg).eval()
    (
        forms, _el, _cb, _cq, _cr, _cmr, _dm, _dp, _cm, _prog,
        pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec,
    ) = _make_dummy_batch(b=2, n=12, p=16)
    _, benz_e, benz_q, _, benz_b = _mol_to_kekule_arrays("c1ccccc1")

    # FP32 check with core-rewrite + CFG
    g32 = model.sample_complete_graphs(
        forms, pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec,
        donor_subgraphs=[(benz_e, benz_b, benz_q), None],
        draws=4, rounds=5, allow_core_rewrite=True, rewrite_thresholds=(1e9, 0.5, 0.2, 0.0),
        cfg_scale=0.8, seed=123,
    )
    for form, row in zip(forms, g32, strict=True):
        want = parse_formula(form)
        for item in row:
            assert item is not None
            smi, ik14, _, sc = model.render_graph_payload(item, compute_metric_key=False)
            assert smi and ik14 and np.isfinite(sc)
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None and len(Chem.GetMolFrags(mol)) == 1
            assert parse_formula(rdMolDescriptors.CalcMolFormula(mol)) == want

    # Pure FP16 check (0 NaNs on both active + 0-peak row + CFG + core-rewrite!)
    m16 = GraphCompletionDecoder(cfg).to(dtype=torch.float16).eval()
    m16.load_state_dict(model.state_dict())
    g16 = m16.sample_complete_graphs(
        forms, pmz, pnl, pint.half(), padd, pce.half(), phce.half(), ppol, pmask, pmass, fvec.half(),
        donor_subgraphs=[(benz_e, benz_b, benz_q), None],
        draws=4, rounds=5, allow_core_rewrite=True, rewrite_thresholds=(1e9, 0.5, 0.2, 0.0),
        cfg_scale=0.8, seed=123,
    )
    for form, row in zip(forms, g16, strict=True):
        want = parse_formula(form)
        for item in row:
            assert item is not None
            smi, ik14, _, sc = m16.render_graph_payload(item, compute_metric_key=False)
            assert smi and ik14 and np.isfinite(sc)
            assert parse_formula(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smi))) == want


def test_retainer_p1_batch_composition_independence_c3h6_vs_c8h18() -> None:
    """Retainer P1 #1: Completed GCv4 draws freeze permanently on their own per-draw stopping horizon
    so batch peers (e.g. an unrelated C8H18 job) NEVER trigger extra rewrites or alter scores."""
    from casmi.specworld.discrete_generator import GraphCompletionOutputs

    cfg = GraphCompletionConfig(
        d_model=24, d_pair=24, n_layers=1, n_heads=2, triangle_rank=4,
        spec_layers=1, spec_heads=2, max_atoms=16, fp_bits=16, dropout=0.0,
    )
    model = GraphCompletionDecoder(cfg).eval()

    # C3H6 cyclopropane donor (m == n == 3, e_rem == 0): 3 single bonds (0,1), (1,2), (0,2).
    # Fixed logits strongly prefer breaking (0,2) -> 0 AND double-bonding (0,1) -> 2 (propene),
    # while ALSO scoring (1,2) -> 0 high enough that a second rewrite round would re-break the completed propene!
    c3_atoms = np.array([6, 6, 6], dtype=np.int16)
    c3_bonds = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.int8)
    c3_charges = np.zeros(3, dtype=np.int8)

    def _fixed_decode(elements_z, cur_bonds, *args, **kwargs):
        bsz, n_pad = elements_z.shape
        bond_logits = torch.zeros((bsz, n_pad, n_pad, 5), dtype=torch.float32)
        attach_logits = torch.zeros((bsz, n_pad), dtype=torch.float32)
        charge_logits = torch.full((bsz, n_pad, 5), -10.0, dtype=torch.float32)
        charge_logits[..., 2] = 10.0  # neutral
        h_logits = torch.zeros((bsz, n_pad, 5), dtype=torch.float32)
        valence_logits = torch.full((bsz, n_pad, 7), -10.0, dtype=torch.float32)
        valence_logits[..., 4] = 10.0  # carbon valence 4
        fp_logits = torch.zeros((bsz, cfg.fp_bits), dtype=torch.float32)

        for bi in range(bsz):
            n_real = int(elements_z[bi].ne(0).sum().item())
            if n_real == 3:
                # If cyclopropane (all 3 single bonds present): strongly prefer breaking (0,2) -> 0
                # If propene (0,1)=2, (1,2)=1: ALSO strongly prefer breaking (0,1) -> 1 and adding (0,2)=1
                # (so if a completed draw were re-entered on round 1 while C8H18 runs, it would flip back to cyclopropane!)
                if int(cur_bonds[bi, 0, 2].item()) == 1 and int(cur_bonds[bi, 0, 1].item()) == 1:
                    bond_logits[bi, 0, 2, :] = torch.tensor([8.0, -4.0, -8.0, -8.0, 0.0])
                    bond_logits[bi, 2, 0, :] = bond_logits[bi, 0, 2, :]
                    bond_logits[bi, 0, 1, :] = torch.tensor([-4.0, 1.0, 6.0, -8.0, 0.0])
                    bond_logits[bi, 1, 0, :] = bond_logits[bi, 0, 1, :]
                    bond_logits[bi, 1, 2, :] = torch.tensor([-4.0, 5.0, -4.0, -8.0, 0.0])
                    bond_logits[bi, 2, 1, :] = bond_logits[bi, 1, 2, :]
                elif int(cur_bonds[bi, 0, 2].item()) == 0 and int(cur_bonds[bi, 0, 1].item()) == 1:
                    # Opened C3H6 after Round-0 break: close into propene (0,1)=2
                    bond_logits[bi, 0, 1, :] = torch.tensor([-6.0, 0.0, 9.0, -8.0, 0.0])
                    bond_logits[bi, 1, 0, :] = bond_logits[bi, 0, 1, :]
                    bond_logits[bi, 0, 2, :] = torch.tensor([6.0, -5.0, -8.0, -8.0, 0.0])
                    bond_logits[bi, 2, 0, :] = bond_logits[bi, 0, 2, :]
                    bond_logits[bi, 1, 2, :] = torch.tensor([-4.0, 6.0, -4.0, -8.0, 0.0])
                    bond_logits[bi, 2, 1, :] = bond_logits[bi, 1, 2, :]
                else:
                    # Completed propene (0,1)=2, (1,2)=1: adversarial round-1 logits trying to rewrite it back to cyclopropane!
                    bond_logits[bi, 0, 1, :] = torch.tensor([-8.0, 9.0, -6.0, -8.0, 0.0])
                    bond_logits[bi, 1, 0, :] = bond_logits[bi, 0, 1, :]
                    bond_logits[bi, 0, 2, :] = torch.tensor([-6.0, 9.0, -8.0, -8.0, 0.0])
                    bond_logits[bi, 2, 0, :] = bond_logits[bi, 0, 2, :]
                    bond_logits[bi, 1, 2, :] = torch.tensor([-6.0, 6.0, -8.0, -8.0, 0.0])
                    bond_logits[bi, 2, 1, :] = bond_logits[bi, 1, 2, :]
            else:
                # C8H18: chain-favoring logits
                for i in range(n_real - 1):
                    bond_logits[bi, i, i + 1, 1] = 4.0
                    bond_logits[bi, i + 1, i, 1] = 4.0
        return GraphCompletionOutputs(bond_logits, attach_logits, charge_logits, h_logits, valence_logits, fp_logits)

    model.decode_step = _fixed_decode  # type: ignore[method-assign]

    def _spec_tensors(n_q: int):
        pmz = torch.full((n_q, 4), 42.0)
        pnl = torch.full((n_q, 4), 10.0)
        pint = torch.ones((n_q, 4))
        padd = torch.zeros((n_q, 4), dtype=torch.long)
        pce = torch.full((n_q, 4), 0.3)
        phce = torch.ones((n_q, 4))
        ppol = torch.ones((n_q, 4), dtype=torch.long)
        pmask = torch.ones((n_q, 4), dtype=torch.bool)
        pmass = torch.full((n_q,), 42.0)
        fvec = torch.zeros((n_q, len(ELEMENTS)))
        fvec[:, 0] = 3.0
        fvec[:, 1] = 6.0
        return pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec

    c3_donor = (c3_atoms, c3_bonds, c3_charges)
    kw = dict(
        draws=1,
        rounds=6,
        temperatures=(0.0,),
        allow_core_rewrite=True,
        rewrite_thresholds=(0.5,),
        max_round0_breaks=1,
        max_mid_breaks=1,
        seed=7,
    )

    out_alone = model.sample_complete_graphs(["C3H6"], *_spec_tensors(1), donor_subgraphs=[c3_donor], **kw)[0][0]
    out_first = model.sample_complete_graphs(
        ["C3H6", "C8H18"], *_spec_tensors(2), donor_subgraphs=[c3_donor, None], **kw
    )[0][0]
    out_second = model.sample_complete_graphs(
        ["C8H18", "C3H6"], *_spec_tensors(2), donor_subgraphs=[None, c3_donor], **kw
    )[1][0]

    assert out_alone is not None and out_first is not None and out_second is not None
    smi_a, _, _, sc_a = model.render_graph_payload(out_alone, compute_metric_key=False)
    smi_f, _, _, sc_f = model.render_graph_payload(out_first, compute_metric_key=False)
    smi_s, _, _, sc_s = model.render_graph_payload(out_second, compute_metric_key=False)
    assert smi_a == "C=CC", f"Expected propene C=CC, got {smi_a}"
    assert smi_f == smi_a and smi_s == smi_a
    assert sc_f == sc_a and sc_s == sc_a
    for arr_idx in range(5):
        assert np.array_equal(out_first[arr_idx], out_alone[arr_idx])
        assert np.array_equal(out_second[arr_idx], out_alone[arr_idx])


def test_retainer_p1_gc_serve_checkpoint_metadata_binding_v4_vs_v3(tmp_path: Path) -> None:
    """Retainer P1 #2: `gc_serve.py` explicitly binds donor policy, core-rewrite, and 0.5|0.0 split-budget CFG
    to checkpoint metadata (activating v4 for v4 checkpoints, keeping v3 checkpoints v3, and failing closed on mismatch)."""
    from unittest import mock

    import polars as pl

    from casmi.specworld.gc_serve import (
        GraphCompletionServeConfig,
        detect_gc_checkpoint_version,
        resolve_gc_serve_policy,
        sample_graph_completion_gpu_only,
    )

    mcfg = GraphCompletionConfig(
        d_model=24, d_pair=24, n_layers=1, n_heads=2, triangle_rank=4,
        spec_layers=1, spec_heads=2, max_atoms=32, max_peaks=16, fp_bits=16,
    )
    tiny_model = GraphCompletionDecoder(mcfg).eval()
    v4_ckpt = tmp_path / "gc_v4.pt"
    v3_ckpt = tmp_path / "gc_v3.pt"
    torch.save({"config": mcfg.to_dict(), "curriculum": "v4", "model": tiny_model.state_dict()}, v4_ckpt)
    torch.save({"config": mcfg.to_dict(), "curriculum": "v3", "model": tiny_model.state_dict()}, v3_ckpt)

    assert detect_gc_checkpoint_version({"curriculum": "v4"}) == "v4"
    assert detect_gc_checkpoint_version({"enable_core_rewrite": True}) == "v4"
    assert detect_gc_checkpoint_version({"cfg_drop_prob": 0.1}) == "v4"
    assert detect_gc_checkpoint_version({"version": "v4"}) == "v4"
    assert detect_gc_checkpoint_version({"curriculum": "v3"}) == "v3"
    assert detect_gc_checkpoint_version({}) == "v2"

    # Also verify real v4 checkpoint on disk (if present) is auto-detected as v4 without editing the .pt file!
    real_v4_p = Path(__file__).resolve().parents[2] / "runs/specworld/gc_real_distill_v4/best.pt"
    if not real_v4_p.is_file():
        real_v4_p = Path(__file__).resolve().parents[3] / "runs/specworld/gc_real_distill_v4/best.pt"
    if real_v4_p.is_file():
        real_ck = torch.load(real_v4_p, map_location="cpu", weights_only=False)
        real_pol = resolve_gc_serve_policy(real_ck, GraphCompletionServeConfig())
        assert real_pol.ckpt_version == "v4" and real_pol.donor_policy == "v4"
        assert real_pol.allow_core_rewrite is True and real_pol.cfg_scales == (0.5, 0.0)

    class _FakeAdducts:
        names = ["[M+H]+"]

    class _FakeSpecStore:
        adducts = _FakeAdducts()
        adduct_id = np.array([0], dtype=np.int32)
        precursor_mz = np.array([95.049], dtype=np.float64)
        ce = np.array([[20.0]], dtype=np.float32)

        def __len__(self) -> int:
            return 1

        def peaks(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
            return np.array([65.039, 95.049], dtype=np.float64), np.array([0.4, 1.0], dtype=np.float32)

    q_df = pl.DataFrame({"qid": [1], "spectra": [[0]]})
    base_cfg = GraphCompletionServeConfig(max_donors=6, draws_per_donor=8, draws_empty=16, rounds=4)
    # Seed is C6H6O (7 heavy atoms) + one cross-formula analog with sim=0.65 (passes v4 fallback 0.62, fails v3 0.70!)
    seeds = {1: ["Oc1ccccc1"]}
    cross = {1: [("COc1ccccc1", 0.65, "lib")]}

    def _run_spy(ckpt_path: Path, cfg_use: GraphCompletionServeConfig):
        calls: list[dict] = []

        def _fake_sample(self_m, formulas, *args, **kwargs):
            calls.append({"n_jobs": len(formulas), **kwargs})
            return [[None] * d for d in (kwargs.get("draws_per_job") or [1] * len(formulas))]

        with mock.patch.object(GraphCompletionDecoder, "sample_complete_graphs", _fake_sample):
            bundle, tel = sample_graph_completion_gpu_only(
                gc_ckpt=ckpt_path,
                gated_qids=[1],
                queries_df=q_df,
                query_store=_FakeSpecStore(),  # type: ignore[arg-type]
                fh_top2_by_qid={1: [("C6H6O", 0.99)]},
                seed_smiles_by_qid=seeds,
                cross_donors_by_qid=cross,
                device=torch.device("cpu"),
                cfg=cfg_use,
                force_fp16=False,
            )
        return calls, bundle, tel

    # 1. v4 checkpoint auto-activates v4 donor policy (full m==n seed + 0.62 fallback) + core rewrite + 0.5|0.0 split CFG!
    v4_calls, _, v4_tel = _run_spy(v4_ckpt, base_cfg)
    assert v4_tel["serve_policy"]["ckpt_version"] == "v4"
    assert v4_tel["serve_policy"]["donor_policy"] == "v4"
    assert v4_tel["serve_policy"]["allow_core_rewrite"] is True
    assert v4_tel["serve_policy"]["cfg_scales"] == [0.5, 0.0]
    assert len(v4_calls) == 2
    assert [c["cfg_scale"] for c in v4_calls] == [0.5, 0.0]
    assert all(c["allow_core_rewrite"] is True for c in v4_calls)
    assert v4_calls[0]["precomputed_null_spec"] is not None
    assert v4_calls[1]["precomputed_null_spec"] is None
    # One fixed draw budget split evenly: each donor's 8 draws -> 4 + 4; empty's 16 draws -> 8 + 8!
    assert v4_calls[0]["draws_per_job"] == v4_calls[1]["draws_per_job"]
    assert v4_calls[0]["draws_per_job"][-1] == 8  # half of draws_empty=16
    # v4 donor builder MUST include the full m==n=7 regioisomer seed!
    v4_donor_sizes = [len(d[0]) for d in v4_calls[0]["donor_subgraphs"] if d is not None]
    assert 7 in v4_donor_sizes, f"Expected full m==n=7 seed in v4 donors, got sizes {v4_donor_sizes}"

    # 2. v3 checkpoint stays v3: NO core rewrite, single cfg=0.0 call, NO m==n full seed!
    v3_calls, _, v3_tel = _run_spy(v3_ckpt, base_cfg)
    assert v3_tel["serve_policy"]["ckpt_version"] == "v3"
    assert v3_tel["serve_policy"]["donor_policy"] == "v3"
    assert v3_tel["serve_policy"]["allow_core_rewrite"] is False
    assert v3_tel["serve_policy"]["cfg_scales"] == [0.0]
    assert len(v3_calls) == 1
    assert v3_calls[0]["allow_core_rewrite"] is False
    assert v3_calls[0]["cfg_scale"] == 0.0
    assert v3_calls[0]["precomputed_null_spec"] is None
    v3_donor_sizes = [len(d[0]) for d in v3_calls[0]["donor_subgraphs"] if d is not None]
    assert 7 not in v3_donor_sizes, f"v3 must NOT emit full m==n=7 donor, got sizes {v3_donor_sizes}"

    # 3. Fail-closed on mismatched explicit serve_mode / flags!
    with pytest.raises(ValueError, match="serve_mode='v3'"):
        _run_spy(v4_ckpt, GraphCompletionServeConfig(serve_mode="v3"))
    with pytest.raises(ValueError, match="allow_core_rewrite=False"):
        _run_spy(v4_ckpt, GraphCompletionServeConfig(allow_core_rewrite=False))
    with pytest.raises(ValueError, match="serve_mode='v4'"):
        _run_spy(v3_ckpt, GraphCompletionServeConfig(serve_mode="v4"))


def test_retainer_p2_bond_frontier_double_bridge_and_donor_pair_state_cleanup() -> None:
    """Retainer P2 #4: On a 3-carbon C0-C1=C2 fixture:
    (a) `allow_bridge=False` tests connectivity after the FULL proposed bond decrement (blocking double-bond bridge deletion in BOTH Numba and Python);
    (b) releasing a detached neutral donor atom clears its entire incident `donor_pair_state` row & column."""
    from casmi.specworld.bond_frontier import try_core_rewrite_batch

    # 3-carbon propene: C0-C1=C2 (bonds[0,1]=1, bonds[1,2]=2; donor_pair_state[0,2]=2 donor-nonbond!)
    elems = np.array([6, 6, 6], dtype=np.int16)
    bmat = np.array([[0, 1, 0], [1, 0, 2], [0, 2, 0]], dtype=np.int8)
    chg = np.zeros(3, dtype=np.int8)

    # 4a-Python: `break_bond(1, 2, delta=2, allow_bridge=False)` MUST raise ValueError (double bond is a bridge!)
    st_py = BondFrontierState.from_formula("C3H6", donor_atoms=elems, donor_bonds=bmat, donor_charges=chg)
    with pytest.raises(ValueError, match="allow_bridge=False"):
        st_py.break_bond(1, 2, delta=2, allow_bridge=False)
    assert int(st_py.bonds[1, 2]) == 2 and st_py.n_components == 1
    # Decrementing by 1 stays connected -> allowed even with allow_bridge=False!
    st_py.break_bond(1, 2, delta=1, allow_bridge=False)
    assert int(st_py.bonds[1, 2]) == 1 and st_py.n_components == 1

    # 4a-Numba: `try_core_rewrite_batch(..., allow_bridge=False)` MUST NOT delete double-bond bridge (1,2) to 0!
    st = BondFrontierState.from_formula("C3H6", donor_atoms=elems, donor_bonds=bmat, donor_charges=chg)
    bm = st.bonds[None].copy()
    rem = st.rem[None].copy()
    roots = st.roots[None].copy()
    crem = st.comp_rem[None].copy()
    nc = np.array([st.n_components], dtype=np.int32)
    er = np.array([st.e_rem], dtype=np.int32)
    ht = np.array([st.h_target], dtype=np.int32)
    na = np.array([3], dtype=np.int32)
    dmask = np.array([[True, True, True]], dtype=np.bool_)
    dchg = np.zeros((1, 3), dtype=np.int8)
    dp = np.array([[[0, 1, 2], [1, 0, 1], [2, 1, 0]]], dtype=np.int8)
    forb = np.zeros((1, 3, 3), dtype=np.bool_)
    bmask = np.zeros((1, 3, 3), dtype=np.bool_)
    # Logits strongly favor breaking (1,2) all the way to 0 (`s_zero > s_dec + 0.5` -> cand_delta=2!)
    scores = np.zeros((1, 3, 3, 4), dtype=np.float32)
    scores[0, 1, 2] = scores[0, 2, 1] = np.array([10.0, 0.0, -5.0, -5.0], dtype=np.float32)
    scores[0, 0, 1] = scores[0, 1, 0] = np.array([-5.0, 10.0, -5.0, -5.0], dtype=np.float32)

    n_br_nobridge = try_core_rewrite_batch(
        bm, rem, roots, crem, nc, er, ht, na, dmask, dchg, dp, forb,
        scores, np.array([0.5], dtype=np.float32), np.array([1], dtype=np.int32),
        bmask, True, False, None, 0,
    )
    assert int(n_br_nobridge[0]) == 0, "allow_bridge=False MUST reject full deletion of bridging double bond (1,2)!"
    assert int(bm[0, 1, 2]) == 2 and int(nc[0]) == 1

    # 4b-Numba: With `allow_bridge=True`, breaking (1,2) -> 0 detaches neutral donor atom 2 AND clears its
    # ENTIRE incident `donor_pair_state` row & column (including stale donor-nonbond `(0,2)` == 2 -> 0)!
    n_br_ok = try_core_rewrite_batch(
        bm, rem, roots, crem, nc, er, ht, na, dmask, dchg, dp, forb,
        scores, np.array([0.5], dtype=np.float32), np.array([1], dtype=np.int32),
        bmask, True, True, None, 0,
    )
    assert int(n_br_ok[0]) == 1
    assert int(bm[0, 1, 2]) == 0 and int(nc[0]) == 2
    assert bool(dmask[0, 2]) is False
    assert np.all(dp[0, 2, :] == 0) and np.all(dp[0, :, 2] == 0), f"Stale donor_pair_state left on detached atom 2: {dp[0]}"
    # Remaining connected donor bond (0,1) stays intact
    assert bool(dmask[0, 0]) and bool(dmask[0, 1]) and int(dp[0, 0, 1]) == 1


def test_retainer_p2_wrong_core_rejects_unchanged_pentane_hexane_and_disconnected_synth() -> None:
    """Retainer P2 #5: Wrong-core donor admission rejects unchanged pentane->hexane, and synthetic
    wrong-core edits reject disconnected cores and unchanged cores."""
    from casmi.specworld.graph_completion_data import (
        _is_connected_bmat,
        align_incompatible_donor_core,
        apply_synthetic_wrong_core_edits,
    )

    # 5a. Pentane (donor) -> Hexane (target): pentane is an exact unchanged subgraph -> MUST be rejected!
    t_hex = _mol_csr("CCCCCC")
    d_pent = _mol_csr("CCCCC")
    t_ord, d_bm, d_qv = align_incompatible_donor_core(
        t_hex[0], t_hex[1], t_hex[4], t_hex[5], t_hex[6],
        d_pent[0], d_pent[1], d_pent[4], d_pent[5], d_pent[6],
        0.95, False,
    )
    assert len(t_ord) == 0 and d_bm.size == 0 and d_qv.size == 0, "Unchanged pentane->hexane must be rejected!"

    # Passing an unchanged or disconnected `external_incompat` to `corrupt_and_align_graph` must NOT admit it!
    rng = np.random.default_rng(123)
    unchanged_bm = np.zeros((5, 5), dtype=np.int8)
    for i in range(4):
        unchanged_bm[i, i + 1] = unchanged_bm[i + 1, i] = 1
    g_fb = corrupt_and_align_graph(
        t_hex[0], t_hex[1], t_hex[2], t_hex[3], t_hex[4], t_hex[5], t_hex[6], t_hex[7],
        rng, force_mode="xform_incompat",
        external_incompat=(np.arange(5, dtype=np.int64), unchanged_bm, np.zeros(5, dtype=np.int8)),
        curriculum="v4",
    )
    m_fb = int(g_fb["donor_atom_mask"].sum())
    assert m_fb >= 3
    cb_sub = g_fb["cur_bonds"][:m_fb, :m_fb].astype(np.int8)
    tb_sub = g_fb["target_bonds"][:m_fb, :m_fb].astype(np.int8)
    assert _is_connected_bmat(cb_sub, m_fb)
    assert not np.array_equal(cb_sub, tb_sub)

    # 5b. Synthetic edit: CF4 has NO chemically valid connected edit -> MUST return ok=False (never unchanged!)
    ez_cf4 = np.array([6, 9, 9, 9, 9], dtype=np.int64)
    aq_cf4 = np.zeros(5, dtype=np.int8)
    bm_cf4 = np.zeros((5, 5), dtype=np.int8)
    for j in range(1, 5):
        bm_cf4[0, j] = bm_cf4[j, 0] = 1
    _, ok_cf4 = apply_synthetic_wrong_core_edits(bm_cf4, bm_cf4, ez_cf4, aq_cf4, np.random.default_rng(0))
    assert ok_cf4 is False, "Uneditable CF4 core must return ok=False instead of unchanged core"

    # Synthetic edit on branched alkane across 60 seeds: EVERY edit must stay strictly connected AND genuinely changed!
    t_br = _mol_csr("CCC(C)CCC")
    for s in range(60):
        g_wc = corrupt_and_align_graph(
            t_br[0], t_br[1], t_br[2], t_br[3], t_br[4], t_br[5], t_br[6], t_br[7],
            np.random.default_rng(s), force_mode="wrong_core_synth", allow_perturb=False, curriculum="v4",
        )
        m_wc = int(g_wc["donor_atom_mask"].sum())
        assert m_wc >= 3
        cb_w = g_wc["cur_bonds"][:m_wc, :m_wc].astype(np.int8)
        tb_w = g_wc["target_bonds"][:m_wc, :m_wc].astype(np.int8)
        assert _is_connected_bmat(cb_w, m_wc), f"Disconnected synthetic wrong-core at seed={s}!"
        assert not np.array_equal(cb_w, tb_w), f"Unchanged synthetic wrong-core at seed={s}!"


def test_retainer_p1_p2_eval_v4_formula_guard_fp2_keying_provenance_and_full_copy_audit() -> None:
    """Retainer P1 #3 & P2 #7:
    (a) Guarded formula resolver never falls back to oracle `blind_formula` on empty roster;
    (b) Formula #2 candidates are scored with `(qid, formula_2)`'s FP (never formula #1's FP!);
    (c) Donor vs empty-start provenance is preserved and attributed cleanly;
    (d) Forensic copy audit inspects ALL admitted donor jobs across both channels & misses, not just z_np hits."""
    from scripts.specworld.eval_graph_completion_v3 import resolve_query_formula_menu
    from scripts.specworld.eval_graph_completion_v4 import (
        audit_admitted_donor_jobs,
        dedup_and_score_query_refs,
        summarize_hit_provenance,
    )

    # (a) Guarded formula resolver: empty roster + missing from fh_map -> MUST be unresolved (never inherit blind_formula!)
    rec_empty = {
        "qid": 777,
        "truth_formula": "C40H60O12",
        "blind_formula": "C40H60O12",
        "seed_smiles": [],
        "seed_mks": [],
    }
    fm, qts, unres = resolve_query_formula_menu(rec_empty, formula_field="blind_formula", fh_top2_map={})
    assert unres is True and fm == [] and qts == []

    # (b) & (c): Key fingerprints by `(qid, formula)` + preserve donor vs empty-start provenance
    fp_bits_a = np.zeros(2048, dtype=np.uint8)
    fp_bits_a[:64] = 1
    fp_bits_b = np.zeros(2048, dtype=np.uint8)
    fp_bits_b[64:128] = 1
    packed_a = np.packbits(fp_bits_a)
    packed_b = np.packbits(fp_bits_b)

    # Formula #1 FP prefers Candidate A; Formula #2 FP prefers Candidate B!
    pred_fp_by_q_form = {
        (100, "C6H10O2"): fp_bits_a.astype(np.float16),
        (100, "C6H12O2"): fp_bits_b.astype(np.float16),
    }
    rendered = {
        0: ("SMIA", "IKAAAAAAAAAAAA", "MKAAAAAAAAAAAA", packed_a),
        1: ("SMIB", "IKBBBBBBBBBBBB", "MKBBBBBBBBBBBB", packed_b),
    }
    # Both candidates belong to fi=1, formula="C6H12O2" with equal raw decode score -1.0!
    refs_q = [
        (1, 12, "C6H12O2", 0, -1.0, "empty_start"),
        (1, 12, "C6H12O2", 1, -1.0, "donor_full_regio"),
        (1, 12, "C6H12O2", 1, -1.2, "donor_partial_cross"),
    ]
    by_fi_mk, pre_provs, valid_cnt = dedup_and_score_query_refs(100, refs_q, rendered, pred_fp_by_q_form, set())
    assert valid_cnt == 3
    d_fi1 = by_fi_mk[1][1]
    sc_a = d_fi1["MKAAAAAAAAAAAA"][1]
    sc_b = d_fi1["MKBBBBBBBBBBBB"][1]
    assert sc_b > sc_a + 1.0, f"Formula #2 must use (100, 'C6H12O2') FP favoring B, got sc_b={sc_b} <= sc_a={sc_a}"
    assert d_fi1["MKBBBBBBBBBBBB"][3] == {"donor_full_regio", "donor_partial_cross"}
    assert pre_provs["MKAAAAAAAAAAAA"] == {"empty_start"}

    prov_sum = summarize_hit_provenance(
        [100, 101, 102],
        {
            100: {"donor_full_regio", "donor_partial_cross"},
            101: {"empty_start"},
            102: {"donor_partial_same", "empty_start"},
        },
    )
    assert prov_sum["donor_only"] == 1
    assert prov_sum["empty_only"] == 1
    assert prov_sum["both_donor_and_empty"] == 1
    assert prov_sum["any_donor"] == 2
    assert prov_sum["donor_full_regio"] == 1

    # (d) Forensic copy audit catches leaks on MISSED queries across BOTH same_seed and cross_analog + embargo!
    phenol = "Oc1ccccc1"
    anisole = "COc1ccccc1"
    mk_phenol = (metric_key(phenol) or "")[:14]
    mk_anisole = (metric_key(anisole) or "")[:14]
    recs_audit = [
        {"qid": 201, "truth_key": mk_phenol, "truth_ik14": mk_phenol},
        {"qid": 202, "truth_key": "ZZZZZZZZZZZZZZ", "truth_ik14": "ZZZZZZZZZZZZZZ"},
    ]
    admitted = [
        [
            {"provenance": "donor_full_regio", "source_smiles": phenol, "source_channel": "same_seed_full", "full_subgraph_mk14": mk_phenol, "full_subgraph_ik14": mk_phenol},
            {"provenance": "empty_start", "source_smiles": "", "source_channel": "empty", "full_subgraph_mk14": "", "full_subgraph_ik14": ""},
        ],
        [
            {"provenance": "donor_partial_cross", "source_smiles": anisole, "source_channel": "cross_distill", "full_subgraph_mk14": "", "full_subgraph_ik14": ""},
        ],
    ]
    aud = audit_admitted_donor_jobs(recs_audit, admitted, global_embargo_keys={mk_anisole})
    assert aud["n_admitted_donor_jobs"] == 2
    assert aud["n_empty_start_jobs"] == 1
    assert aud["truth_copy_source_leaks"] == 1
    assert aud["truth_copy_full_subgraph_leaks"] == 1
    assert aud["embargo_leaks"] == 1
    assert aud["leaked_qids"] == [201]
    assert aud["embargo_leaked_qids"] == [202]

    # (e) Realistic capped-donor timing probe runs donor + empty workload under live autocast with max_total_draws cap
    from scripts.specworld.eval_graph_completion_v3 import summarize_fp16_graph_draws
    from scripts.specworld.eval_graph_completion_v4 import _run_real_capped_autocast_fp16_timing_probe

    mcfg_p = GraphCompletionConfig(
        d_model=24, d_pair=24, n_layers=1, n_heads=2, triangle_rank=4,
        spec_layers=1, spec_heads=2, max_atoms=16, max_peaks=128, fp_bits=16, dropout=0.0,
    )
    m_probe = GraphCompletionDecoder(mcfg_p).eval()

    class _ProbeAdducts:
        names = ["[M+H]+"]

    class _ProbeSpecStore:
        adducts = _ProbeAdducts()
        adduct_id = np.array([0], dtype=np.int32)
        precursor_mz = np.array([95.049], dtype=np.float64)
        ce = np.array([[20.0]], dtype=np.float32)

        def __len__(self) -> int:
            return 1

        def peaks(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
            return np.array([65.039, 95.049], dtype=np.float64), np.array([0.4, 1.0], dtype=np.float32)

    _, phe_e, phe_q, _, phe_b = _mol_to_kekule_arrays("Oc1ccccc1")
    probe_pre = {
        "probe_qids": [10],
        "probe_unresolved_skipped": 1,
        "donor_build_wall_s": 0.05,
        "probe_jobs": [
            (0, 0, 32, "C6H6O", (phe_e, phe_b, phe_q), 2, "donor_full_regio"),
            (0, 0, 32, "C6H6O", None, 2, "empty_start"),
        ],
    }
    probe_out = _run_real_capped_autocast_fp16_timing_probe(
        m_probe,
        [{"qid": 10, "raw_spectra": [0]}],
        _ProbeSpecStore(),  # type: ignore[arg-type]
        np.array([0, 10], dtype=np.int64),
        np.array([1, 1], dtype=np.int64),
        torch.device("cpu"),
        probe_pre,
        rounds=3,
        allow_core_rewrite=True,
        rewrite_thresholds=(1e9, 0.8),
        max_round0_breaks=2,
        max_mid_breaks=1,
        cfg_scales=(0.5, 0.0),
        seed=11,
    )
    assert probe_out["workload"] == "real_capped_gc_serve_v4_unified_autocast_fp16"
    assert probe_out["n_probe_donor_jobs"] == 1 and probe_out["n_probe_empty_jobs"] == 1
    assert probe_out["probe_unresolved_skipped"] == 1
    stats_p = summarize_fp16_graph_draws(probe_out["graphs"])
    assert stats_p["draws"] == 4 and stats_p["valid"] == 4 and stats_p["nans"] == 0


def test_retainer_p1_stochastic_batch_order_and_draw_cap_invariance() -> None:
    """Retainer P1-1: Stochastic draws (`temp > 0`) MUST be 100% bit-identical across batch order
    (`C6H14` alone vs prepended/appended with `C8H18`) AND across `max_total_draws` chunk caps!"""
    from casmi.specworld.discrete_generator import GraphCompletionOutputs

    cfg = GraphCompletionConfig(
        d_model=24, d_pair=24, n_layers=1, n_heads=2, triangle_rank=4,
        spec_layers=1, spec_heads=2, max_atoms=16, fp_bits=16, dropout=0.0,
    )
    model = GraphCompletionDecoder(cfg).eval()

    # Deterministic fixed logits with near-tied legal C-C moves on C6H14 so stochastic Top-K sampling
    # produces diverse isomers (methylpentane vs hexane etc.) and genuinely exercises the RNG!
    def _fixed_decode(elements_z, cur_bonds, *args, **kwargs):
        bsz, n_pad = elements_z.shape
        bond_logits = torch.full((bsz, n_pad, n_pad, 5), -2.0, dtype=torch.float32)
        bond_logits[..., 0] = 0.0
        for i in range(n_pad):
            for j in range(i + 1, n_pad):
                # Mildly varied single-bond logits creating non-degenerate Top-K competition
                val = 1.8 - 0.08 * ((i + 2 * j) % 5)
                bond_logits[:, i, j, 1] = val
                bond_logits[:, j, i, 1] = val
        attach_logits = torch.zeros((bsz, n_pad), dtype=torch.float32)
        charge_logits = torch.full((bsz, n_pad, 5), -10.0, dtype=torch.float32)
        charge_logits[..., 2] = 10.0
        h_logits = torch.zeros((bsz, n_pad, 5), dtype=torch.float32)
        valence_logits = torch.full((bsz, n_pad, 7), -10.0, dtype=torch.float32)
        valence_logits[..., 4] = 10.0
        fp_logits = torch.zeros((bsz, cfg.fp_bits), dtype=torch.float32)
        return GraphCompletionOutputs(bond_logits, attach_logits, charge_logits, h_logits, valence_logits, fp_logits)

    model.decode_step = _fixed_decode  # type: ignore[method-assign]

    def _spec_tensors(n_q: int):
        pmz = torch.full((n_q, 4), 86.0)
        pnl = torch.full((n_q, 4), 10.0)
        pint = torch.ones((n_q, 4))
        padd = torch.zeros((n_q, 4), dtype=torch.long)
        pce = torch.full((n_q, 4), 0.3)
        phce = torch.ones((n_q, 4))
        ppol = torch.ones((n_q, 4), dtype=torch.long)
        pmask = torch.ones((n_q, 4), dtype=torch.bool)
        pmass = torch.full((n_q,), 86.0)
        fvec = torch.zeros((n_q, len(ELEMENTS)))
        fvec[:, 0] = 6.0
        fvec[:, 1] = 14.0
        return pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec

    kw = dict(
        draws=6,
        rounds=5,
        temperatures=(0.25, 0.70, 0.95, 1.15),
        allow_core_rewrite=True,
        rewrite_thresholds=(1e9, 1.2, 0.8, 0.5),
        seed=20261205,
    )

    ref = model.sample_complete_graphs(["C6H14"], *_spec_tensors(1), max_total_draws=None, **kw)[0]
    prepended = model.sample_complete_graphs(["C8H18", "C6H14"], *_spec_tensors(2), max_total_draws=None, **kw)[1]
    appended = model.sample_complete_graphs(["C6H14", "C8H18"], *_spec_tensors(2), max_total_draws=None, **kw)[0]
    capped_pair = model.sample_complete_graphs(["C8H18", "C6H14"], *_spec_tensors(2), max_total_draws=2, **kw)[1]
    capped_one = model.sample_complete_graphs(["C6H14"], *_spec_tensors(1), max_total_draws=1, **kw)[0]

    assert len(ref) == 6 and all(x is not None for x in ref)
    ref_smis = [model.render_graph_payload(x, compute_metric_key=False)[0] for x in ref]
    assert len(set(ref_smis)) >= 2, f"Expected stochastic draws to produce >=2 distinct C6H14 isomers, got {ref_smis}"

    for label, cand in (
        ("prepended_C8H18", prepended),
        ("appended_C8H18", appended),
        ("capped_max_total_draws_2", capped_pair),
        ("capped_max_total_draws_1", capped_one),
    ):
        assert len(cand) == len(ref), f"{label}: length mismatch"
        for di, (a, b) in enumerate(zip(ref, cand, strict=True)):
            assert a is not None and b is not None
            for arr_i in range(5):
                assert np.array_equal(a[arr_i], b[arr_i]), f"{label} draw {di} array[{arr_i}] drifted!"
            assert a[8] == b[8], f"{label} draw {di} score drifted: {a[8]} != {b[8]}"


def test_retainer_p1_checkpoint_version_explicit_only_and_conflict_fail_closed() -> None:
    """Retainer P1-2: Explicit v2/v3 checkpoints with trainer-emitted `val_mean_v4` / `wrong_core_loss`
    MUST resolve strictly to v2/v3 (NEVER v4!), and conflicting version/curriculum/flag metadata MUST raise ValueError."""
    from casmi.specworld.gc_serve import (
        GraphCompletionServeConfig,
        detect_gc_checkpoint_version,
        resolve_gc_serve_policy,
    )

    trainer_val = {"val_mean": 1.0, "val_mean_v3": 1.05, "val_mean_v4": 1.15, "wrong_core_loss": 1.4}
    ck_v2 = {
        "version": "v2",
        "curriculum": "v2",
        "enable_core_rewrite": False,
        "cfg_drop_prob": 0.0,
        "val": trainer_val,
    }
    ck_v3 = {
        "version": "v3",
        "curriculum": "v3",
        "enable_core_rewrite": False,
        "cfg_drop_prob": 0.0,
        "val": trainer_val,
    }
    ck_legacy = {"val": trainer_val}

    assert detect_gc_checkpoint_version(ck_v2) == "v2"
    assert detect_gc_checkpoint_version(ck_v3) == "v3"
    assert detect_gc_checkpoint_version(ck_legacy) == "v2"

    for ck in (ck_v2, ck_v3, ck_legacy):
        pol = resolve_gc_serve_policy(ck, GraphCompletionServeConfig())
        assert pol.donor_policy == "v3"
        assert pol.allow_core_rewrite is False
        assert pol.cfg_scales == (0.0,)

    # Conflicting metadata MUST fail closed!
    for bad_ck in (
        {"version": "v3", "curriculum": "v4"},
        {"version": "v2", "config": {"version": "v4"}},
        {"curriculum": "v3", "enable_core_rewrite": True},
        {"curriculum": "v2", "cfg_drop_prob": 0.1},
        {"curriculum": "v4", "enable_core_rewrite": False},
        {"version": "v99"},
    ):
        with pytest.raises(ValueError):
            detect_gc_checkpoint_version(bad_ck)


def test_retainer_p1_eval_v4_legacy_and_unaudited_cache_fail_closed() -> None:
    """Retainer P1-3: Legacy cached jobs without versioned prep receipts or missing audit fields MUST fail closed
    (never bypass formula guard or default missing audit counters to 0)."""
    from casmi.specworld.gc_serve import GraphCompletionServeConfig
    from scripts.specworld.eval_graph_completion_v4 import (
        REQUIRED_REGIME_AUDIT_POOLS,
        _normalize_job_tuple,
        build_prep_receipt,
        validate_prebuilt_arm_cache,
        validate_regime_donor_audits,
        validate_timing_probe_cache,
    )

    serve_cfg = GraphCompletionServeConfig()
    recs = [
        {"qid": 10, "raw_spectra": [101], "blind_formula": "C6H6O", "seed_smiles": ["Oc1ccccc1"]},
        {"qid": 20, "raw_spectra": [202], "blind_formula": "C8H10O", "seed_smiles": []},
    ]
    fh_map = {10: [("C6H6O", 1.0)]}
    good_jobs = [(0, 0, 24, "C6H6O", None, 16, "empty_start")]
    good_audit = {
        "n_queries_audited": 2,
        "n_admitted_donor_jobs": 0,
        "n_empty_start_jobs": 1,
        "truth_copy_source_leaks": 0,
        "truth_copy_full_subgraph_leaks": 0,
        "embargo_leaks": 0,
    }
    good_receipt = build_prep_receipt(
        regime="v4clean",
        panel="z_np",
        ret_tag="Rret",
        spec_field="raw_spectra",
        records=recs,
        formula_entries=[(10, ["C6H6O"], False), (20, [], True)],
        unresolved_qids=[20],
        jobs=good_jobs,
        donor_copy_audit=good_audit,
        serve_cfg=serve_cfg,
    )
    good_cache = {
        "prep_receipt": good_receipt,
        "jobs": good_jobs,
        "unresolved_formula_queries": 1,
        "unresolved_formula_qids": [20],
        "donor_copy_audit": good_audit,
    }
    assert validate_prebuilt_arm_cache(
        good_cache, recs, regime="v4clean", panel="z_np", ret_tag="Rret",
        spec_field="raw_spectra", fh_top2_map=fh_map, serve_cfg=serve_cfg,
    )["format"]

    # 1. Legacy cache missing `prep_receipt` -> fail closed!
    with pytest.raises(ValueError, match="prep_receipt"):
        validate_prebuilt_arm_cache({"jobs": []}, recs, regime="v4clean", panel="z_np", ret_tag="Rret", fh_top2_map=fh_map)

    # 2. Reordered query IDs -> ordered_qids_sha256 mismatch -> fail closed!
    with pytest.raises(ValueError, match="ordered_qids_sha256"):
        validate_prebuilt_arm_cache(good_cache, [recs[1], recs[0]], regime="v4clean", panel="z_np", ret_tag="Rret", fh_top2_map=fh_map)

    # 3. Missing `donor_copy_audit` or missing leak counter -> fail closed (NEVER default to 0)!
    bad_no_audit = dict(good_cache, donor_copy_audit=None)
    with pytest.raises(ValueError, match="donor_copy_audit"):
        validate_prebuilt_arm_cache(bad_no_audit, recs, regime="v4clean", panel="z_np", ret_tag="Rret", fh_top2_map=fh_map)

    bad_partial_audit = dict(good_audit)
    del bad_partial_audit["truth_copy_source_leaks"]
    with pytest.raises(ValueError, match="truth_copy_source_leaks"):
        validate_prebuilt_arm_cache(dict(good_cache, donor_copy_audit=bad_partial_audit), recs, regime="v4clean", panel="z_np", ret_tag="Rret", fh_top2_map=fh_map)

    # 4. Regime audit aggregation fails closed if ANY of the 4 pools is missing!
    partial_pools = {k: good_audit for k in REQUIRED_REGIME_AUDIT_POOLS[:-1]}
    with pytest.raises(ValueError, match="Missing mandatory donor_copy_audit pool"):
        validate_regime_donor_audits(partial_pools, regime="v4clean")

    # 5. Legacy 6-tuple job without provenance -> fail closed!
    with pytest.raises(ValueError, match="provenance"):
        _normalize_job_tuple((0, 0, 32, "C6H6O", None, 8))

    # 6. Timing probe missing prep_receipt -> fail closed!
    with pytest.raises(ValueError, match="prep_receipt"):
        validate_timing_probe_cache({"probe_qids": [10], "probe_jobs": []}, recs, regime="v4clean", fh_top2_map=fh_map)


def test_retainer_p1_gc_serve_and_eval_v4_unified_donor_planner_parity(tmp_path: Path) -> None:
    """Retainer P1-4: Live `gc_serve.py` and `eval_graph_completion_v4.py` (including the FP16 timing probe)
    MUST share ONE identical donor builder & draw planner producing bit-identical job lists and draw budgets."""
    from unittest import mock

    import polars as pl

    from casmi.specworld.gc_serve import (
        GraphCompletionServeConfig,
        _split_jobs_across_cfg_scales,
        plan_gc_query_jobs,
        sample_graph_completion_gpu_only,
    )
    from scripts.specworld.eval_graph_completion_v4 import _build_v4_jobs_worker

    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"  # C15H10O7
    kaempferol = "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"   # C15H10O6
    morin = "O=c1c(O)c(-c2ccc(O)cc2O)oc2cc(O)cc(O)c12"       # C15H10O7 isomer
    f_menu = [("C15H10O7", 0.72), ("C15H12O7", 0.28)]
    cross_donors = [(kaempferol, 0.66, "distill")]  # triggers v4 fallback gate 0.62!
    forbid = {(metric_key(quercetin) or "")[:14]}
    serve_cfg = GraphCompletionServeConfig(
        k_per_query=32, k_empty_db=32, max_donors=10, draws_per_donor=8, draws_empty=16, rounds=4
    )

    # 1. Direct parity between `gc_serve.plan_gc_query_jobs` and `eval_v4._build_v4_jobs_worker`
    f_use, qts, serve_jobs = plan_gc_query_jobs(
        f_menu=f_menu,
        seed_smiles=[quercetin, morin],
        cross_donors=cross_donors,
        donor_policy="v4",
        k_cap=32,
        cfg=serve_cfg,
        exclude_keys=forbid,
    )
    eval_res = _build_v4_jobs_worker(
        {
            "qi": 0,
            "f_menu": f_menu,
            "seed_smiles": [quercetin, morin],
            "seed_mks": [],
            "donor_forbid": forbid,
            "cross_donors": cross_donors,
            "serve_cfg": serve_cfg,
            "k_cap": 32,
        }
    )
    assert eval_res["f_menu_use"] == f_use and eval_res["quotas"] == qts
    assert len(eval_res["jobs"]) == len(serve_jobs) and len(serve_jobs) > 2
    for pj, ej in zip(serve_jobs, eval_res["jobs"], strict=True):
        _qi, e_fi, e_q, e_form, e_sub, e_dr, e_prov = ej
        assert (pj.fi, pj.quota, pj.formula, pj.n_draws, pj.provenance) == (e_fi, e_q, e_form, e_dr, e_prov)
        if pj.donor_subgraph is None:
            assert e_sub is None
        else:
            assert e_sub is not None
            for ai in range(3):
                assert np.array_equal(pj.donor_subgraph[ai], e_sub[ai])

    # 2. End-to-end parity: `sample_graph_completion_gpu_only` passes exact same donor subgraphs & split draws!
    mcfg = GraphCompletionConfig(
        d_model=24, d_pair=24, n_layers=1, n_heads=2, triangle_rank=4,
        spec_layers=1, spec_heads=2, max_atoms=32, max_peaks=16, fp_bits=16,
    )
    v4_ckpt = tmp_path / "gc_v4_parity.pt"
    torch.save({"config": mcfg.to_dict(), "curriculum": "v4", "model": GraphCompletionDecoder(mcfg).state_dict()}, v4_ckpt)

    class _FakeAdducts:
        names = ["[M+H]+"]

    class _FakeSpecStore:
        adducts = _FakeAdducts()
        adduct_id = np.array([0], dtype=np.int32)
        precursor_mz = np.array([303.05], dtype=np.float64)
        ce = np.array([[20.0]], dtype=np.float32)

        def __len__(self) -> int:
            return 1

        def peaks(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
            return np.array([153.02, 303.05], dtype=np.float64), np.array([0.5, 1.0], dtype=np.float32)

    seen_calls: list[dict] = []

    def _spy_sample(self_m, formulas, *args, **kwargs):
        seen_calls.append({"formulas": list(formulas), **kwargs})
        return [[None] * d for d in kwargs["draws_per_job"]]

    with mock.patch.object(GraphCompletionDecoder, "sample_complete_graphs", _spy_sample):
        sample_graph_completion_gpu_only(
            gc_ckpt=v4_ckpt,
            gated_qids=[42],
            queries_df=pl.DataFrame({"qid": [42], "spectra": [[0]]}),
            query_store=_FakeSpecStore(),  # type: ignore[arg-type]
            fh_top2_by_qid={42: f_menu},
            seed_smiles_by_qid={42: [quercetin, morin]},
            cross_donors_by_qid={42: cross_donors},
            donor_exclude_keys_by_qid={42: forbid},
            device=torch.device("cpu"),
            cfg=serve_cfg,
            force_fp16=False,
        )

    # 2 formulas x 2 CFG scales (0.5, 0.0) = 4 calls, matching eval_v4's planned jobs split across (0.5, 0.0)!
    assert len(seen_calls) == 4
    expected_calls = []
    for fi in (0, 1):
        fi_jobs = [(ej[4], ej[5]) for ej in eval_res["jobs"] if ej[1] == fi]
        for cfg_s, s_dons, s_drs in _split_jobs_across_cfg_scales(fi_jobs, (0.5, 0.0)):
            expected_calls.append((cfg_s, s_dons, s_drs))
    for got_c, (exp_cfg, exp_dons, exp_drs) in zip(seen_calls, expected_calls, strict=True):
        assert got_c["cfg_scale"] == exp_cfg
        assert got_c["draws_per_job"] == exp_drs
        assert got_c["query_ids"] == [42] * len(exp_drs)
        assert len(got_c["donor_subgraphs"]) == len(exp_dons)
        for gd, ed in zip(got_c["donor_subgraphs"], exp_dons, strict=True):
            if ed is None:
                assert gd is None
            else:
                assert gd is not None and all(np.array_equal(gd[i], ed[i]) for i in range(3))


def test_retainer_r3_p1_raw_seed_mks_cannot_bypass_canonical_embargo() -> None:
    """Retainer Round-3 P1-1: Raw InChIKey hints (`seed_mks`) MUST NEVER skip canonical tautomerization
    (`metric_key`) during donor exclusion (acetone embargo rejects enol WITH or WITHOUT raw hint!), and
    `v4clean` audit validation fails closed immediately on any embargo leak."""
    from rdkit import Chem

    from casmi.specworld.gc_serve import (
        GraphCompletionServeConfig,
        filter_gc_excluded_smiles,
    )
    from scripts.specworld.eval_graph_completion_v4 import (
        _build_v4_jobs_worker,
        validate_donor_copy_audit,
    )

    acetone = "CC(=O)C"
    enol = "C=C(O)C"
    acetone_mk = (metric_key(acetone) or "")[:14]
    enol_mk = (metric_key(enol) or "")[:14]
    enol_raw_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(enol))[:14]
    assert acetone_mk == enol_mk and enol_raw_ik != acetone_mk, (
        f"Expected acetone/enol tautomer split: canonical={acetone_mk}, raw_enol={enol_raw_ik}"
    )

    forbid = {acetone_mk}
    # 1. Without hints, with raw_key_map, AND even with legacy key_map -> enol MUST be rejected!
    assert filter_gc_excluded_smiles([enol], forbid) == []
    assert filter_gc_excluded_smiles([enol], forbid, raw_key_map={enol: enol_raw_ik}) == []
    assert filter_gc_excluded_smiles([enol], forbid, key_map={enol: enol_raw_ik}) == []

    # 2. `_build_v4_jobs_worker` passing W1 raw `seed_mks` MUST still reject enol under acetone embargo!
    res = _build_v4_jobs_worker(
        {
            "qi": 0,
            "f_menu": [("C3H6O", 1.0)],
            "seed_smiles": [enol],
            "seed_mks": [enol_raw_ik],
            "has_db_incumbents": True,
            "donor_forbid": forbid,
            "cross_donors": [],
            "serve_cfg": GraphCompletionServeConfig(),
        }
    )
    assert all(j[6] == "empty_start" for j in res["jobs"]), (
        f"Raw seed_mks bypassed acetone embargo and admitted enol donor: {res['admitted_meta']}"
    )

    # 3. `v4clean` audit validator MUST fail closed on any embargo leak!
    leaked_audit = {
        "n_queries_audited": 1,
        "n_admitted_donor_jobs": 1,
        "n_empty_start_jobs": 1,
        "truth_copy_source_leaks": 0,
        "truth_copy_full_subgraph_leaks": 0,
        "embargo_leaks": 1,
        "embargo_leaked_qids": [0],
    }
    with pytest.raises(ValueError, match="embargo leak"):
        validate_donor_copy_audit(leaked_audit, expected_n_queries=1, fail_on_embargo_leak=True, context="v4clean/test")


def test_retainer_r3_p1_prep_receipts_reject_formula_job_audit_and_retrieval_mismatches() -> None:
    """Retainer Round-3 P1-2: Receipts MUST bind ordered `(qid, scan_ids)`, current guarded formulas,
    planner config, exact serialized job payloads, and exact per-pool audit counts — rejecting the
    `C2H6` receipt + `C3H8` donor job + zero-donor audit + `C4H10` runtime formula mismatch AND
    positional retrieval joins."""
    from casmi.specworld.gc_serve import GraphCompletionServeConfig
    from scripts.specworld.eval_graph_completion_v4 import (
        build_prep_receipt,
        build_raw_retrieval_pool,
        validate_prebuilt_arm_cache,
        validate_raw_retrieval_pool,
    )

    serve_cfg = GraphCompletionServeConfig()
    donor_c3 = (
        np.array([6, 6, 6], dtype=np.int16),
        np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.int8),
        np.zeros(3, dtype=np.int8),
    )

    # 1. Exact `C2H6` receipt + `C3H8` donor job + zero-donor audit + `C4H10` current formula -> ALL fail closed!
    recs_c2 = [{"qid": 1, "raw_spectra": [11], "blind_formula": "C2H6", "seed_smiles": ["CC"]}]
    fh_c2 = {1: [("C2H6", 1.0)]}
    fh_c4 = {1: [("C4H10", 1.0)]}
    zero_audit = {
        "n_queries_audited": 1,
        "n_admitted_donor_jobs": 0,
        "n_empty_start_jobs": 0,
        "truth_copy_source_leaks": 0,
        "truth_copy_full_subgraph_leaks": 0,
        "embargo_leaks": 0,
    }
    bad_jobs_c3 = [(0, 0, 24, "C3H8", donor_c3, 8, "donor_partial_same")]
    rec_c2_signed = build_prep_receipt(
        regime="v4clean",
        panel="z_np",
        ret_tag="Rret",
        spec_field="raw_spectra",
        records=recs_c2,
        formula_entries=[(1, ["C2H6"], False)],
        unresolved_qids=[],
        jobs=bad_jobs_c3,
        donor_copy_audit=zero_audit,
        serve_cfg=serve_cfg,
    )
    bad_cache = {
        "prep_receipt": rec_c2_signed,
        "jobs": bad_jobs_c3,
        "unresolved_formula_queries": 0,
        "unresolved_formula_qids": [],
        "donor_copy_audit": zero_audit,
    }
    # Fails when current formula is C4H10 (formula_provenance_sha256 mismatch)
    with pytest.raises(ValueError, match="formula_provenance_sha256"):
        validate_prebuilt_arm_cache(
            bad_cache, recs_c2, regime="v4clean", panel="z_np", ret_tag="Rret",
            spec_field="raw_spectra", fh_top2_map=fh_c4, serve_cfg=serve_cfg,
        )
    # Fails EVEN when current formula matches C2H6 (C3H8 job != C2H6 guarded formula!)
    with pytest.raises(ValueError, match="Job formula mismatch"):
        validate_prebuilt_arm_cache(
            bad_cache, recs_c2, regime="v4clean", panel="z_np", ret_tag="Rret",
            spec_field="raw_spectra", fh_top2_map=fh_c2, serve_cfg=serve_cfg,
        )

    # Even with matching formula C3H8, donor job + zero-donor audit MUST fail closed!
    recs_c3 = [{"qid": 1, "raw_spectra": [11], "blind_formula": "C3H8", "seed_smiles": ["CCC"]}]
    fh_c3 = {1: [("C3H8", 1.0)]}
    rec_c3_zero_audit = build_prep_receipt(
        regime="v4clean",
        panel="z_np",
        ret_tag="Rret",
        spec_field="raw_spectra",
        records=recs_c3,
        formula_entries=[(1, ["C3H8"], False)],
        unresolved_qids=[],
        jobs=bad_jobs_c3,
        donor_copy_audit=zero_audit,
        serve_cfg=serve_cfg,
    )
    with pytest.raises(ValueError, match="donor job count mismatch"):
        validate_prebuilt_arm_cache(
            {
                "prep_receipt": rec_c3_zero_audit,
                "jobs": bad_jobs_c3,
                "unresolved_formula_queries": 0,
                "unresolved_formula_qids": [],
                "donor_copy_audit": zero_audit,
            },
            recs_c3,
            regime="v4clean",
            panel="z_np",
            ret_tag="Rret",
            spec_field="raw_spectra",
            fh_top2_map=fh_c3,
            serve_cfg=serve_cfg,
        )

    # Valid cache passes, then fails on scan-id change, planner cap change, or tampered donor graph!
    one_audit = dict(zero_audit, n_admitted_donor_jobs=1)
    good_rec = build_prep_receipt(
        regime="v4clean",
        panel="z_np",
        ret_tag="Rret",
        spec_field="raw_spectra",
        records=recs_c3,
        formula_entries=[(1, ["C3H8"], False)],
        unresolved_qids=[],
        jobs=bad_jobs_c3,
        donor_copy_audit=one_audit,
        serve_cfg=serve_cfg,
    )
    good_cache = {
        "prep_receipt": good_rec,
        "jobs": bad_jobs_c3,
        "unresolved_formula_queries": 0,
        "unresolved_formula_qids": [],
        "donor_copy_audit": one_audit,
    }
    assert validate_prebuilt_arm_cache(
        good_cache, recs_c3, regime="v4clean", panel="z_np", ret_tag="Rret",
        spec_field="raw_spectra", fh_top2_map=fh_c3, serve_cfg=serve_cfg,
    )
    # Scan identity change -> fail closed!
    recs_c3_diff_scan = [{"qid": 1, "raw_spectra": [99], "blind_formula": "C3H8", "seed_smiles": ["CCC"]}]
    with pytest.raises(ValueError, match="panel_scan_identity_sha256"):
        validate_prebuilt_arm_cache(
            good_cache, recs_c3_diff_scan, regime="v4clean", panel="z_np", ret_tag="Rret",
            spec_field="raw_spectra", fh_top2_map=fh_c3, serve_cfg=serve_cfg,
        )
    # Planner cap change (`k_per_query=32` vs `24`) -> fail closed!
    with pytest.raises(ValueError, match="planner_config_sha256"):
        validate_prebuilt_arm_cache(
            good_cache, recs_c3, regime="v4clean", panel="z_np", ret_tag="Rret",
            spec_field="raw_spectra", fh_top2_map=fh_c3,
            serve_cfg=GraphCompletionServeConfig(k_per_query=32),
        )
    # Swapped donor graph payload of identical shape -> jobs_payload_sha256 fails closed!
    donor_c3_alt = (
        np.array([6, 6, 6], dtype=np.int16),
        np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.int8),
        np.zeros(3, dtype=np.int8),
    )
    with pytest.raises(ValueError, match="jobs_payload_sha256"):
        validate_prebuilt_arm_cache(
            dict(good_cache, jobs=[(0, 0, 24, "C3H8", donor_c3_alt, 8, "donor_partial_same")]),
            recs_c3, regime="v4clean", panel="z_np", ret_tag="Rret",
            spec_field="raw_spectra", fh_top2_map=fh_c3, serve_cfg=serve_cfg,
        )

    # 2. Positional retrieval list vs keyed receipted retrieval pool!
    recs_pair = [
        {"qid": 10, "raw_spectra": [101]},
        {"qid": 20, "raw_spectra": [202]},
    ]
    # Bare positional list MUST fail closed!
    with pytest.raises(ValueError, match="positional retrieval pool"):
        validate_raw_retrieval_pool(
            [[("CCC", 0.8, "lib")], [("CCCC", 0.8, "lib")]],
            recs_pair, regime="v4clean", panel="z_np", ret_tag="Rret", spec_field="raw_spectra",
        )
    pool = build_raw_retrieval_pool(
        recs_pair, [[("CCC", 0.8, "lib")], [("CCCC", 0.8, "lib")]],
        regime="v4clean", panel="z_np", ret_tag="Rret", spec_field="raw_spectra",
    )
    by_qid = validate_raw_retrieval_pool(
        pool, recs_pair, regime="v4clean", panel="z_np", ret_tag="Rret", spec_field="raw_spectra",
    )
    assert by_qid[10] == [("CCC", 0.8, "lib")] and by_qid[20] == [("CCCC", 0.8, "lib")]
    # Reordered panel OR altered scan IDs -> fail closed!
    with pytest.raises(ValueError, match="ordered_qids_sha256"):
        validate_raw_retrieval_pool(
            pool, [recs_pair[1], recs_pair[0]],
            regime="v4clean", panel="z_np", ret_tag="Rret", spec_field="raw_spectra",
        )
    with pytest.raises(ValueError, match="panel_scan_identity_sha256"):
        validate_raw_retrieval_pool(
            pool, [{"qid": 10, "raw_spectra": [999]}, {"qid": 20, "raw_spectra": [202]}],
            regime="v4clean", panel="z_np", ret_tag="Rret", spec_field="raw_spectra",
        )


def test_retainer_r3_p1_eval_v4_matches_live_cap_quotas_policy_and_fp16_dtype() -> None:
    """Retainer Round-3 P1-3: `eval_graph_completion_v4.py` MUST match live `gc_serve.py` in per-query
    DB-incumbent cap (`24` -> `[16, 8]` with DB incumbents; `32` -> `[21, 11]` when empty DB),
    checkpoint-resolved v4 policy, and default `torch.float16` autocast dtype."""
    import argparse
    import inspect

    from casmi.specworld.gc_serve import (
        GraphCompletionServeConfig,
        plan_gc_query_jobs,
        resolve_gc_amp_dtype,
        resolve_gc_query_cap,
        resolve_gc_serve_policy,
    )
    from scripts.specworld.eval_graph_completion_v4 import (
        _build_v4_jobs_worker,
        _decode_v4_arm,
        _run_real_capped_autocast_fp16_timing_probe,
        build_eval_serve_config,
    )

    live_cfg = GraphCompletionServeConfig()
    eval_cfg = build_eval_serve_config(argparse.Namespace())
    assert eval_cfg.k_per_query == live_cfg.k_per_query == 24
    assert eval_cfg.k_empty_db == live_cfg.k_empty_db == 32
    assert eval_cfg.draws_empty == live_cfg.draws_empty == 16
    assert eval_cfg.cfg_scales is None and eval_cfg.allow_core_rewrite is None

    # Checkpoint policy resolution matches live serving (`split (0.5, 0.0)`, `allow_core_rewrite=True`)
    pol_live = resolve_gc_serve_policy({"curriculum": "v4"}, live_cfg)
    pol_eval = resolve_gc_serve_policy({"curriculum": "v4"}, eval_cfg)
    assert pol_eval == pol_live and pol_eval.cfg_scales == (0.5, 0.0) and pol_eval.allow_core_rewrite is True

    # Default autocast dtype matches live `gc_serve` (`torch.float16`) in BOTH decode and timing probe!
    assert resolve_gc_amp_dtype(force_fp16=True) == torch.float16
    assert inspect.signature(_decode_v4_arm).parameters["amp_dtype"].default == torch.float16
    assert inspect.signature(_run_real_capped_autocast_fp16_timing_probe).parameters["amp_dtype"].default == torch.float16

    # Exact cap & quota parity: DB incumbents -> cap 24 -> [16, 8]; empty DB -> cap 32 -> [21, 11]!
    f_menu = [("C15H10O7", 0.72), ("C15H12O7", 0.28)]
    morin = "O=c1c(O)c(-c2ccc(O)cc2O)oc2cc(O)cc(O)c12"
    kaempferol = "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"

    for has_inc, exp_cap, exp_quotas in ((True, 24, [16, 8]), (False, 32, [21, 11])):
        assert resolve_gc_query_cap(has_db_incumbents=has_inc, cfg=live_cfg) == exp_cap
        seeds = [morin] if has_inc else []
        _fm_s, qts_s, jobs_s = plan_gc_query_jobs(
            f_menu=f_menu,
            seed_smiles=seeds,
            cross_donors=[(kaempferol, 0.72, "lib")],
            donor_policy="v4",
            has_db_incumbents=has_inc,
            cfg=live_cfg,
        )
        res_e = _build_v4_jobs_worker(
            {
                "qi": 0,
                "f_menu": f_menu,
                "seed_smiles": seeds,
                "seed_mks": [],
                "has_db_incumbents": has_inc,
                "donor_forbid": set(),
                "cross_donors": [(kaempferol, 0.72, "lib")],
                "serve_cfg": eval_cfg,
            }
        )
        assert qts_s == exp_quotas and res_e["quotas"] == exp_quotas
        assert [(j.fi, j.quota, j.formula, j.n_draws, j.provenance) for j in jobs_s] == [
            (ej[1], ej[2], ej[3], ej[5], ej[6]) for ej in res_e["jobs"]
        ]


def test_retainer_r4_p1_prep_receipt_binds_quotas_and_db_incumbents() -> None:
    """Retainer Round-4 P1-1: Prep receipt MUST bind resolved formula quotas AND DB-incumbent state,
    rejecting stale `[19, 5]` quotas when the current planner returns `[16, 8]` and rejecting flips in
    `has_db_incumbents`."""
    from casmi.specworld.gc_serve import GraphCompletionServeConfig
    from scripts.specworld.eval_graph_completion_v4 import (
        build_prep_receipt,
        validate_prebuilt_arm_cache,
    )

    serve_cfg = GraphCompletionServeConfig()
    recs_inc = [{"qid": 7, "raw_spectra": [70], "blind_formula": "C15H10O7", "seed_smiles": [], "has_db_incumbents": True}]
    # p2 = 0.28 >= 0.05 with cap=24 -> current planner returns quotas [16, 8] (NOT [19, 5]!)
    fh_map = {7: [("C15H10O7", 0.72), ("C15H12O7", 0.28)]}
    audit_empty2 = {
        "n_queries_audited": 1,
        "n_admitted_donor_jobs": 0,
        "n_empty_start_jobs": 2,
        "truth_copy_source_leaks": 0,
        "truth_copy_full_subgraph_leaks": 0,
        "embargo_leaks": 0,
    }
    good_jobs = [
        (0, 0, 16, "C15H10O7", None, 11, "empty_start"),
        (0, 1, 8, "C15H12O7", None, 8, "empty_start"),
    ]
    good_plan = [(7, True, 24, [("C15H10O7", 16), ("C15H12O7", 8)], False)]
    good_rec = build_prep_receipt(
        regime="v4clean",
        panel="z_np",
        ret_tag="Rret",
        spec_field="raw_spectra",
        records=recs_inc,
        formula_entries=[(7, ["C15H10O7", "C15H12O7"], False)],
        plan_entries=good_plan,
        unresolved_qids=[],
        jobs=good_jobs,
        donor_copy_audit=audit_empty2,
        serve_cfg=serve_cfg,
    )
    good_cache = {
        "prep_receipt": good_rec,
        "jobs": good_jobs,
        "unresolved_formula_queries": 0,
        "unresolved_formula_qids": [],
        "donor_copy_audit": audit_empty2,
    }
    assert validate_prebuilt_arm_cache(
        good_cache, recs_inc, regime="v4clean", panel="z_np", ret_tag="Rret",
        spec_field="raw_spectra", fh_top2_map=fh_map, serve_cfg=serve_cfg,
    )

    # 1. Stale [19, 5] quotas signed in receipt -> formula_quota_plan_sha256 fails closed!
    stale_jobs = [
        (0, 0, 19, "C15H10O7", None, 13, "empty_start"),
        (0, 1, 5, "C15H12O7", None, 8, "empty_start"),
    ]
    stale_plan = [(7, True, 24, [("C15H10O7", 19), ("C15H12O7", 5)], False)]
    stale_rec = build_prep_receipt(
        regime="v4clean",
        panel="z_np",
        ret_tag="Rret",
        spec_field="raw_spectra",
        records=recs_inc,
        formula_entries=[(7, ["C15H10O7", "C15H12O7"], False)],
        plan_entries=stale_plan,
        unresolved_qids=[],
        jobs=stale_jobs,
        donor_copy_audit=audit_empty2,
        serve_cfg=serve_cfg,
    )
    with pytest.raises(ValueError, match="formula_quota_plan_sha256"):
        validate_prebuilt_arm_cache(
            dict(good_cache, prep_receipt=stale_rec, jobs=stale_jobs),
            recs_inc, regime="v4clean", panel="z_np", ret_tag="Rret",
            spec_field="raw_spectra", fh_top2_map=fh_map, serve_cfg=serve_cfg,
        )

    # 2. Even if receipt header claims [16, 8], stale [19, 5] cached jobs fail closed on per-job quota check!
    forged_rec = build_prep_receipt(
        regime="v4clean",
        panel="z_np",
        ret_tag="Rret",
        spec_field="raw_spectra",
        records=recs_inc,
        formula_entries=[(7, ["C15H10O7", "C15H12O7"], False)],
        plan_entries=good_plan,
        unresolved_qids=[],
        jobs=stale_jobs,
        donor_copy_audit=audit_empty2,
        serve_cfg=serve_cfg,
    )
    with pytest.raises(ValueError, match="Job quota mismatch"):
        validate_prebuilt_arm_cache(
            dict(good_cache, prep_receipt=forged_rec, jobs=stale_jobs),
            recs_inc, regime="v4clean", panel="z_np", ret_tag="Rret",
            spec_field="raw_spectra", fh_top2_map=fh_map, serve_cfg=serve_cfg,
        )

    # 3. Flipping DB-incumbent state (`True -> False`, changing cap 24->32 / [16,8]->[21,11]) fails closed!
    recs_empty_db = [dict(recs_inc[0], has_db_incumbents=False)]
    with pytest.raises(ValueError, match="formula_quota_plan_sha256"):
        validate_prebuilt_arm_cache(
            good_cache, recs_empty_db, regime="v4clean", panel="z_np", ret_tag="Rret",
            spec_field="raw_spectra", fh_top2_map=fh_map, serve_cfg=serve_cfg,
        )


def test_retainer_r4_p1_render_and_rerank_handoffs_validate_identity_and_join_by_qid() -> None:
    """Retainer Round-4 P1-2: Decode->render (`q_refs_by_qid`) and render->rerank (`dedup_by_qid`)
    handoffs MUST validate ordered `(qid, scan_ids)` and join strictly by `qid` (rejecting positional lists)."""
    from scripts.specworld.eval_graph_completion_v4 import (
        build_arm_handoff_receipt,
        validate_arm_handoff_cache,
    )

    recs = [
        {"qid": 101, "raw_spectra": [1, 2]},
        {"qid": 202, "raw_spectra": [3, 4]},
    ]
    for data_key, sample_val in (
        ("q_refs_by_qid", {101: [("refA",)], 202: [("refB",)]}),
        ("dedup_by_qid", {101: {0: (24, {})}, 202: {0: (24, {})}}),
    ):
        receipt = build_arm_handoff_receipt(
            recs, regime="v4clean", panel="z_np", arm_name="z_np_Rret_Rdec", spec_field="raw_spectra"
        )
        good_arm = {"handoff_receipt": receipt, data_key: sample_val}
        out_by_qid = validate_arm_handoff_cache(
            good_arm, recs, data_key=data_key, regime="v4clean",
            panel="z_np", arm_name="z_np_Rret_Rdec", spec_field="raw_spectra",
        )
        assert out_by_qid[101] == sample_val[101] and out_by_qid[202] == sample_val[202]

        # 1. Missing handoff_receipt -> fail closed!
        with pytest.raises(ValueError, match="handoff_receipt"):
            validate_arm_handoff_cache(
                {data_key: sample_val}, recs, data_key=data_key, regime="v4clean",
                panel="z_np", arm_name="z_np_Rret_Rdec", spec_field="raw_spectra",
            )
        # 2. Bare positional list -> fail closed!
        with pytest.raises(ValueError, match="positional handoff"):
            validate_arm_handoff_cache(
                {"handoff_receipt": receipt, data_key: [sample_val[101], sample_val[202]]},
                recs, data_key=data_key, regime="v4clean",
                panel="z_np", arm_name="z_np_Rret_Rdec", spec_field="raw_spectra",
            )
        # 3. Reordered query IDs -> ordered_qids_sha256 fails closed!
        with pytest.raises(ValueError, match="ordered_qids_sha256"):
            validate_arm_handoff_cache(
                good_arm, [recs[1], recs[0]], data_key=data_key, regime="v4clean",
                panel="z_np", arm_name="z_np_Rret_Rdec", spec_field="raw_spectra",
            )
        # 4. Altered scan IDs -> panel_scan_identity_sha256 fails closed!
        with pytest.raises(ValueError, match="panel_scan_identity_sha256"):
            validate_arm_handoff_cache(
                good_arm, [{"qid": 101, "raw_spectra": [1, 999]}, recs[1]], data_key=data_key,
                regime="v4clean", panel="z_np", arm_name="z_np_Rret_Rdec", spec_field="raw_spectra",
            )
        # 5. Missing qid key in mapping -> fail closed!
        with pytest.raises(ValueError, match="do not match current panel qids"):
            validate_arm_handoff_cache(
                {"handoff_receipt": receipt, data_key: {101: sample_val[101]}},
                recs, data_key=data_key, regime="v4clean",
                panel="z_np", arm_name="z_np_Rret_Rdec", spec_field="raw_spectra",
            )


def test_retainer_r4_p1_db_incumbents_independent_of_usable_donors_eval_and_probe() -> None:
    """Retainer Round-4 P1-3: Actual DB-incumbent presence (`has_db_incumbents=True`) with ZERO
    usable donor seeds (`seed_smiles=[]`, `seed_mks=[]`) MUST STILL resolve cap=24 (`[16, 8]`) in
    BOTH quality eval (`_build_v4_jobs_worker`) AND timing probe (`build_timing_probe_items`),
    matching `serve_pass2_v14.py:232`."""
    from casmi.specworld.gc_serve import GraphCompletionServeConfig
    from scripts.specworld.eval_graph_completion_v4 import (
        _build_v4_jobs_worker,
        build_timing_probe_items,
        record_has_db_incumbents,
    )

    serve_cfg = GraphCompletionServeConfig()
    f_menu = [("C15H10O7", 0.72), ("C15H12O7", 0.28)]

    rec_db_no_seeds = {
        "qid": 432,
        "is_heavy_500": True,
        "raw_spectra": [501],
        "blind_formula": "C15H10O7",
        "truth_key": "AAAAAAAAAAAAAA",
        "truth_ik14": "AAAAAAAAAAAAAA",
        "seed_smiles": [],
        "seed_mks": [],
        "has_db_incumbents": True,
    }
    rec_empty_db = dict(rec_db_no_seeds, qid=433, has_db_incumbents=False)
    assert record_has_db_incumbents(rec_db_no_seeds) is True
    assert record_has_db_incumbents(rec_empty_db) is False
    assert record_has_db_incumbents({"seed_smiles": [], "n_db_cands": 3}) is True
    assert record_has_db_incumbents({"seed_smiles": [], "n_db_cands": 0}) is False

    # 1. Quality eval worker: has DB incumbents + 0 usable seeds -> cap 24 -> [16, 8]!
    res_eval_inc = _build_v4_jobs_worker(
        {
            "qi": 0,
            "f_menu": f_menu,
            "seed_smiles": [],
            "seed_mks": [],
            "has_db_incumbents": record_has_db_incumbents(rec_db_no_seeds),
            "donor_forbid": set(),
            "cross_donors": [],
            "serve_cfg": serve_cfg,
        }
    )
    assert res_eval_inc["quotas"] == [16, 8]
    assert [j[2] for j in res_eval_inc["jobs"]] == [16, 8]

    res_eval_empty = _build_v4_jobs_worker(
        {
            "qi": 1,
            "f_menu": f_menu,
            "seed_smiles": [],
            "seed_mks": [],
            "has_db_incumbents": record_has_db_incumbents(rec_empty_db),
            "donor_forbid": set(),
            "cross_donors": [],
            "serve_cfg": serve_cfg,
        }
    )
    assert res_eval_empty["quotas"] == [21, 11]
    assert [j[2] for j in res_eval_empty["jobs"]] == [21, 11]

    # 2. Timing probe builder: identical DB-incumbent cap 24 ([16, 8]) vs empty-DB cap 32 ([21, 11])!
    probe_items, probe_qids, _probe_recs, _p_fe, probe_plan, _skip = build_timing_probe_items(
        [rec_db_no_seeds, rec_empty_db],
        {432: f_menu, 433: f_menu},
        {432: [], 433: []},
        forbid_base=None,
        serve_cfg=serve_cfg,
        max_queries=16,
    )
    assert probe_qids == [432, 433]
    assert probe_plan[0][1:4] == (True, 24, [("C15H10O7", 16), ("C15H12O7", 8)])
    assert probe_plan[1][1:4] == (False, 32, [("C15H10O7", 21), ("C15H12O7", 11)])
    probe_res = [_build_v4_jobs_worker(it) for it in probe_items]
    assert probe_res[0]["quotas"] == [16, 8] and [j[2] for j in probe_res[0]["jobs"]] == [16, 8]
    assert probe_res[1]["quotas"] == [21, 11] and [j[2] for j in probe_res[1]["jobs"]] == [21, 11]


def test_gc_v6_checkpoint_version_policy_and_wrong_bond_weight() -> None:
    """GC v6 checkpoints resolve to v6 core-rewrite + CFG policy and fail closed on v3 mode."""
    from casmi.specworld.gc_serve import (
        GraphCompletionServeConfig,
        detect_gc_checkpoint_version,
        resolve_gc_serve_policy,
    )

    ck_v6 = {
        "version": "v6",
        "curriculum": "v6",
        "enable_core_rewrite": True,
        "cfg_drop_prob": 0.12,
        "config": GraphCompletionConfig(
            d_model=256,
            d_pair=256,
            n_layers=8,
            n_heads=8,
            triangle_rank=48,
            spec_layers=6,
            spec_heads=8,
            wrong_bond_weight=6.0,
        ).to_dict(),
    }
    assert detect_gc_checkpoint_version(ck_v6) == "v6"
    pol = resolve_gc_serve_policy(ck_v6, GraphCompletionServeConfig())
    assert pol.ckpt_version == "v6"
    assert pol.donor_policy == "v4"
    assert pol.allow_core_rewrite is True
    assert pol.cfg_scales == (0.5, 0.0)
    assert pol.fallback_cos_gate == 0.62

    with pytest.raises(ValueError, match="serve_mode='v3'"):
        resolve_gc_serve_policy(ck_v6, GraphCompletionServeConfig(serve_mode="v3"))
    with pytest.raises(ValueError, match="allow_core_rewrite=False"):
        resolve_gc_serve_policy(ck_v6, GraphCompletionServeConfig(allow_core_rewrite=False))

    # Conflicting v6 metadata fails closed
    bad_ck = dict(ck_v6, enable_core_rewrite=False)
    with pytest.raises(ValueError, match="Conflicting"):
        detect_gc_checkpoint_version(bad_ck)

    # Config roundtrip preserves wrong_bond_weight=6.0
    cfg_rt = GraphCompletionConfig.from_dict(ck_v6["config"])
    assert cfg_rt.wrong_bond_weight == 6.0
    assert cfg_rt.d_model == 256 and cfg_rt.n_layers == 8


def test_gc_v6_same_form_neighbor_store_fail_closed(tmp_path: Path) -> None:
    """verify_same_form_neighbor_store rejects stale digests, bad SHA-256, and split!=0 leaks."""
    import hashlib
    import json

    from casmi.specworld.graph_completion_data import (
        compute_prep_molecule_split_digests,
        verify_same_form_neighbor_store,
    )

    prep = tmp_path / "prep"
    prep.mkdir()
    n = 4
    split = np.asarray([0, 0, 0, 1], dtype=np.uint8)
    np.save(prep / "mol_split.npy", split)
    np.save(prep / "mol_formula.npy", np.zeros((n, 16), dtype=np.int16))
    np.save(prep / "mol_mass.npy", np.full((n,), 100.0, dtype=np.float32))
    np.save(prep / "mol_n_heavy.npy", np.full((n,), 6, dtype=np.uint8))
    np.save(prep / "mol_source.npy", np.zeros((n,), dtype=np.uint8))
    np.save(prep / "mol_is_np.npy", np.ones((n,), dtype=np.bool_))
    np.save(prep / "mol_real_idx.npy", np.arange(n, dtype=np.int32))
    np.save(prep / "mol_dist_idx.npy", np.full((n,), -1, dtype=np.int32))
    np.save(prep / "mol_key.npy", np.asarray(["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"], dtype="U14"))
    np.save(prep / "mol_atom_off.npy", np.asarray([0, 2, 4, 6, 8], dtype=np.int64))
    np.save(prep / "mol_atom_z.npy", np.full((8,), 6, dtype=np.uint8))
    np.save(prep / "mol_atom_q.npy", np.zeros((8,), dtype=np.int8))
    np.save(prep / "mol_atom_h.npy", np.full((8,), 3, dtype=np.uint8))
    np.save(prep / "mol_atom_v.npy", np.full((8,), 4, dtype=np.uint8))
    np.save(prep / "mol_atom_ring.npy", np.zeros((8,), dtype=np.uint8))
    np.save(prep / "mol_bond_off.npy", np.asarray([0, 1, 2, 3, 4], dtype=np.int64))
    np.save(prep / "mol_bond_uv.npy", np.asarray([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=np.uint8))
    np.save(prep / "mol_bond_order.npy", np.ones((4,), dtype=np.uint8))
    np.save(prep / "mol_bond_flags.npy", np.zeros((4,), dtype=np.uint8))

    sf_dir = tmp_path / "same_form"
    sf_dir.mkdir()
    idx = np.asarray([[1, -1], [0, -1], [-1, -1], [-1, -1]], dtype=np.int32)
    cnt = np.asarray([1, 1, 0, 0], dtype=np.uint8)
    np.save(sf_dir / "same_form_nbr_idx.npy", idx)
    np.save(sf_dir / "same_form_nbr_cnt.npy", cnt)
    digs = compute_prep_molecule_split_digests(prep)
    man = {
        **digs,
        "idx_sha256": hashlib.file_digest((sf_dir / "same_form_nbr_idx.npy").open("rb"), "sha256").hexdigest(),
        "cnt_sha256": hashlib.file_digest((sf_dir / "same_form_nbr_cnt.npy").open("rb"), "sha256").hexdigest(),
    }
    (sf_dir / "manifest.json").write_text(json.dumps(man))

    # Clean store loads
    r_idx, r_cnt = verify_same_form_neighbor_store(prep, sf_dir, split, n)
    assert int(r_cnt[0]) == 1 and int(r_idx[0, 0]) == 1

    # Leak: pointing a train row to split==1 row fails closed
    bad_idx = idx.copy()
    bad_idx[0, 0] = 3
    np.save(sf_dir / "same_form_nbr_idx.npy", bad_idx)
    man["idx_sha256"] = hashlib.file_digest((sf_dir / "same_form_nbr_idx.npy").open("rb"), "sha256").hexdigest()
    (sf_dir / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(ValueError, match="leaks"):
        verify_same_form_neighbor_store(prep, sf_dir, split, n)
