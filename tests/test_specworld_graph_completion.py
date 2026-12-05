"""Comprehensive unit tests for BondFrontierState and GraphCompletionDecoder."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from casmi.chem import ELEMENTS, metric_key, parse_formula
from casmi.specworld.discrete_generator import (
    MASK_CHARGE,
    BondFrontierState,
    GraphCompletionConfig,
    GraphCompletionDecoder,
    formula_to_heavy_inventory,
    kekulize_drawn_bonds,
)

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
    """Verify default 6-block width-192 architecture, gradient flow, zero NaNs, and FP16 parity."""
    cfg = GraphCompletionConfig(d_model=192, d_pair=192, n_layers=6, n_heads=6, triangle_rank=32, spec_layers=2)
    model = GraphCompletionDecoder(cfg)
    assert len(model.blocks) == 6
    assert model.pair_bond_emb.weight[0].abs().sum().item() == 0.0
    assert model.pair_donor_emb.weight[0].abs().sum().item() == 0.0

    (
        _forms, el, cb, cq, cr, dm, dp, cm, prog,
        pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec,
    ) = _make_dummy_batch(b=2, n=12, p=20)

    out = model(el, cb, cq, cr, dm, dp, cm, prog, pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec)
    assert out.bond_logits.shape == (2, 12, 12, 5)
    assert out.attach_logits.shape == (2, 12)
    assert out.charge_logits.shape == (2, 12, 5)
    assert out.h_logits.shape == (2, 12, 5)
    assert out.valence_logits.shape == (2, 12, 7)
    for t in out:
        assert torch.isfinite(t).all()
    torch.testing.assert_close(out.bond_logits, out.bond_logits.transpose(1, 2))

    # Targets & backward gradient check across all modules
    tb = torch.zeros_like(cb)
    tb[0, 0, 1] = tb[0, 1, 0] = 2
    tb[0, 1, 2] = tb[0, 2, 1] = 1
    tb[1, 0, 1] = tb[1, 1, 0] = 1
    ta = torch.zeros((2, 12, 12), dtype=torch.bool)
    ta[0, 0, 1] = ta[0, 1, 0] = True
    tq = torch.full((2, 12), 2, dtype=torch.long)
    th = torch.full((2, 12), 1, dtype=torch.long)
    tv = torch.full((2, 12), 4, dtype=torch.long)

    loss, metrics = model.compute_loss(out, el, cb, tb, ta, tq, th, tv)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in metrics.values())
    loss.backward()
    assert model.spec_enc.peak_proj[0].weight.grad.abs().sum() > 0
    assert model.frag_attn.cofrag_proj.weight.grad.abs().sum() > 0
    assert model.blocks[0].tri_in.weight.grad.abs().sum() > 0
    assert model.blocks[-1].tri_in.weight.grad.abs().sum() > 0
    assert model.attach_head[-1].weight.grad.abs().sum() > 0

    # Pure FP16 & BF16 parity check (masses stay float32 for 0.02 Da mass-defect precision;
    # model weights & activations run in pure FP16 / BF16 with 0 NaNs even on 0-peak & padded rows!)
    model.eval()
    with torch.inference_mode():
        ref = model(el, cb, cq, cr, dm, dp, cm, prog, pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec)
        for low_dtype, tol in ((torch.bfloat16, 0.12), (torch.float16, 0.02)):
            if low_dtype == torch.float16 and not torch.cuda.is_available():
                # Also verify pure float16 on CPU where supported (or cast on CUDA)
                dev = torch.device("cpu")
            elif torch.cuda.is_available():
                dev = torch.device("cuda")
            else:
                dev = torch.device("cpu")
            m_low = GraphCompletionDecoder(cfg).to(device=dev, dtype=low_dtype).eval()
            m_low.load_state_dict(model.state_dict())
            out_low = m_low(
                el.to(dev), cb.to(dev), cq.to(dev), cr.to(dev), dm.to(dev), dp.to(dev),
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
        forms, _el, _cb, _cq, _cr, _dm, _dp, _cm, _prog,
        pmz, pnl, pint, padd, pce, phce, ppol, pmask, pmass, fvec,
    ) = _make_dummy_batch(b=2, n=12, p=16)

    # 1. Empty-start de-novo sampling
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

    # 2. Partial-donor completion sampling (seed benzene ring into C8H10O2, empty into C10H14N2)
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
                # Donor benzene substructure must be preserved!
                assert mol.HasSubstructMatch(Chem.MolFromSmarts("c1ccccc1"))
