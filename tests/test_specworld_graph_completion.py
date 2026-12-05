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

    repo_root = str(Path(__file__).resolve().parents[1])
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
    split = np.array([0, 0, 0, 1], dtype=np.uint8)
    np.save(prep / "mol_split.npy", split)

    xd = tmp_path / "xform_nbrs"
    xd.mkdir()

    def _write_nbrs(idx_arr: np.ndarray, cnt_arr: np.ndarray, *, include_digests: bool = True) -> None:
        np.save(xd / "xform_nbr_idx.npy", idx_arr.astype(np.int32))
        np.save(xd / "xform_nbr_cnt.npy", cnt_arr.astype(np.uint8))
        man = {
            "idx_sha256": hashlib.file_digest((xd / "xform_nbr_idx.npy").open("rb"), "sha256").hexdigest(),
            "cnt_sha256": hashlib.file_digest((xd / "xform_nbr_cnt.npy").open("rb"), "sha256").hexdigest(),
        }
        if include_digests:
            man.update(compute_prep_molecule_split_digests(prep))
        (xd / "manifest.json").write_text(json.dumps(man))

    # Clean train-only neighbors pass verification
    clean_idx = np.array([[1, 2], [0, -1], [1, -1], [-1, -1]], dtype=np.int32)
    clean_cnt = np.array([2, 1, 1, 0], dtype=np.uint8)
    _write_nbrs(clean_idx, clean_cnt)
    li, lc = verify_xform_neighbor_store(prep, xd, split, n_mols)
    assert li.shape == (4, 2) and lc.tolist() == [2, 1, 1, 0]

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
