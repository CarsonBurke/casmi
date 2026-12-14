from __future__ import annotations

import numpy as np
import pytest
import torch

from casmi.pipeline.crossfit import analog_engine as ae


def test_modified_entropy_exact_unshifted() -> None:
    m = np.array([100.05, 150.08, 200.12, 250.15], dtype=np.float32)
    w = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    sj, su, ss, nu, ns = ae.modified_entropy_pair(m, w, m, w, 0.0, 0.01)
    assert sj == pytest.approx(1.0, abs=1e-6)
    assert su == pytest.approx(1.0, abs=1e-6)
    assert ss == pytest.approx(1.0, abs=1e-6)
    assert nu == 4
    assert ns == 0


def test_modified_entropy_pure_shifted() -> None:
    shift = 14.01565
    m_ref = np.array([100.05, 150.08, 200.12, 250.15], dtype=np.float32)
    m_q = (m_ref + shift).astype(np.float32)
    w = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    sj, su, ss, nu, ns = ae.modified_entropy_pair(m_q, w, m_ref, w, shift, 0.01)
    assert su == pytest.approx(0.0, abs=1e-6)
    assert ss == pytest.approx(1.0, abs=1e-6)
    assert sj == pytest.approx(1.0, abs=1e-6)
    assert nu == 0
    assert ns == 4


def test_modified_entropy_joint_beats_max() -> None:
    shift = 14.01565
    m_ref = np.array([100.05, 150.08, 200.12, 250.15], dtype=np.float32)
    m_q = np.array([100.05, 150.08, 200.12 + shift, 250.15 + shift], dtype=np.float32)
    w = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    sj, su, ss, nu, ns = ae.modified_entropy_pair(m_q, w, m_ref, w, shift, 0.01)
    assert su == pytest.approx(0.5, abs=1e-5)
    assert ss == pytest.approx(0.5, abs=1e-5)
    assert sj == pytest.approx(1.0, abs=1e-5)
    assert sj > max(su, ss) + 0.45
    assert nu == 2
    assert ns == 2


def test_modified_entropy_bipartite_no_double_count() -> None:
    shift = 14.01565
    m_ref = np.array([100.0, 100.0 + shift], dtype=np.float32)
    w_ref = np.array([0.5, 0.5], dtype=np.float32)
    m_q = np.array([100.0 + shift], dtype=np.float32)
    w_q = np.array([1.0], dtype=np.float32)
    sj, _, _, nu, ns = ae.modified_entropy_pair(m_q, w_q, m_ref, w_ref, shift, 0.01)
    assert nu + ns == 1
    assert 0.0 < sj <= 1.0


def test_modified_entropy_empty() -> None:
    empty = np.empty(0, dtype=np.float32)
    m = np.array([100.0], dtype=np.float32)
    w = np.array([1.0], dtype=np.float32)
    assert ae.modified_entropy_pair(empty, empty, m, w, 14.0, 0.01) == (0.0, 0.0, 0.0, 0, 0)
    assert ae.modified_entropy_pair(m, w, empty, empty, 14.0, 0.01) == (0.0, 0.0, 0.0, 0, 0)


def test_match_edit_known_and_unknown() -> None:
    ok_iso, name_iso = ae.match_edit(0.002, 350.0)
    assert ok_iso and name_iso == "isomer"
    ok_me, name_me = ae.match_edit(14.01565, 350.0)
    assert ok_me and name_me.startswith("+")
    ok_dme, name_dme = ae.match_edit(-14.01565, 350.0)
    assert ok_dme and name_dme.startswith("-")
    ok_hex, name_hex = ae.match_edit(162.05282, 500.0)
    assert ok_hex and name_hex.startswith("+")
    ok_bad, name_bad = ae.match_edit(73.333, 350.0)
    assert not ok_bad and name_bad == ""


def test_dual_channel_coo_prefilter_recovers_shifted_and_unshifted() -> None:
    dev = torch.device("cpu")
    shift = 14.01565
    r_mz = np.array([100.05, 150.08, 200.12, 250.15, 310.10, 320.20], dtype=np.float32)
    r_in = np.array([0.25, 0.25, 0.25, 0.25, 0.5, 0.5], dtype=np.float32)
    r_off = np.array([0, 4, 6], dtype=np.int64)
    r_pmz = np.array([300.20, 400.30], dtype=np.float64)

    q_mz = np.array([100.05, 150.08, 200.12 + shift, 250.15 + shift], dtype=np.float32)
    q_in = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    q_off = np.array([0, 4], dtype=np.int64)
    q_pmz = np.array([300.20 + shift], dtype=np.float64)

    coo_f = ae._build_sparse_coo(r_mz, r_in, r_off, r_pmz, neutral_loss=False, device=dev)
    coo_n = ae._build_sparse_coo(r_mz, r_in, r_off, r_pmz, neutral_loss=True, device=dev)
    qf = ae._build_dense_queries(q_mz, q_in, q_off, q_pmz, neutral_loss=False, device=dev)
    qn = ae._build_dense_queries(q_mz, q_in, q_off, q_pmz, neutral_loss=True, device=dev)

    sf = torch.sparse.mm(coo_f, qf).squeeze(1).numpy()
    sn = torch.sparse.mm(coo_n, qn).squeeze(1).numpy()
    assert sf[0] > 0.45
    assert sn[0] > 0.45
    assert sf[1] == pytest.approx(0.0, abs=1e-6)
    assert sn[1] == pytest.approx(0.0, abs=1e-6)


def test_score_candidates_batch_parity() -> None:
    shift = 15.99491
    r_mz = np.array([100.0, 200.0], dtype=np.float32)
    r_in = np.array([0.5, 0.5], dtype=np.float32)
    r_off = np.array([0, 2], dtype=np.int64)
    r_pmz = np.array([300.0], dtype=np.float64)
    r_nm = np.array([299.0], dtype=np.float64)
    q_mz = np.array([100.0, 200.0 + shift], dtype=np.float32)
    q_in = np.array([0.5, 0.5], dtype=np.float32)
    q_off = np.array([0, 2], dtype=np.int64)
    q_pmz = np.array([300.0 + shift], dtype=np.float64)
    q_nm = np.array([299.0 + shift], dtype=np.float64)
    pq = np.array([0], dtype=np.int64)
    pr = np.array([0], dtype=np.int64)
    sj, su, ss, nu, ns = ae.score_candidates_batch(
        q_mz, q_in, q_off, q_pmz, q_nm, r_mz, r_in, r_off, r_pmz, r_nm, pq, pr, 0.01
    )
    assert sj[0] == pytest.approx(1.0, abs=1e-5)
    assert su[0] == pytest.approx(0.5, abs=1e-5)
    assert ss[0] == pytest.approx(0.5, abs=1e-5)
    assert nu[0] == 1 and ns[0] == 1


def test_score_candidates_batch_cross_adduct() -> None:
    dm = 14.01565
    r_mz = np.array([100.0, 200.0], dtype=np.float32)
    r_in = np.array([0.5, 0.5], dtype=np.float32)
    r_off = np.array([0, 2], dtype=np.int64)
    r_nm = np.array([300.0], dtype=np.float64)
    r_pmz = np.array([300.0 + 22.98922], dtype=np.float64)
    q_mz = np.array([100.0, 200.0 + dm], dtype=np.float32)
    q_in = np.array([0.5, 0.5], dtype=np.float32)
    q_off = np.array([0, 2], dtype=np.int64)
    q_nm = np.array([300.0 + dm], dtype=np.float64)
    q_pmz = np.array([300.0 + dm + 1.00728], dtype=np.float64)
    pq = np.array([0], dtype=np.int64)
    pr = np.array([0], dtype=np.int64)
    sj, su, ss, nu, ns = ae.score_candidates_batch(
        q_mz, q_in, q_off, q_pmz, q_nm, r_mz, r_in, r_off, r_pmz, r_nm, pq, pr, 0.01
    )
    assert sj[0] == pytest.approx(1.0, abs=1e-5)
    assert nu[0] == 1 and ns[0] == 1


def test_formula_consistency_zero_row_not_matched() -> None:
    from casmi.pipeline.crossfit import analog_score as asc

    c_f = np.zeros((2, asc.EDIT_FORMULA_DELTAS.shape[1]), dtype=np.int16)
    c_f[1, 0] = 6
    c_f[1, 1] = 6
    mat = asc.formula_consistency_matrix(c_f, c_f.copy())
    assert mat[0, 0] == pytest.approx(0.0)
    assert mat[1, 1] == pytest.approx(1.0)


def test_neighbor_propagation_withhold_own() -> None:
    from casmi.pipeline.crossfit import analog_score as asc

    t_m2 = np.array([[1.0, 0.5], [0.5, 1.0]], dtype=np.float32)
    t_multi = np.array([[1.0, 0.6], [0.6, 1.0]], dtype=np.float32)
    f_cons = np.array([[1.0, 0.92], [0.92, 1.0]], dtype=np.float32)
    keys = ["K_BENZ", "K_TOL"]
    sj = np.array([0.9, 0.6], dtype=np.float32)
    su = np.array([0.9, 0.3], dtype=np.float32)
    ss = np.array([0.0, 0.5], dtype=np.float32)
    nu = np.array([4, 2], dtype=np.int32)
    ns = np.array([0, 2], dtype=np.int32)
    plaus = np.array([True, True], dtype=np.bool_)
    nhits = np.array([2, 1], dtype=np.int32)
    out_keep = asc.neighbor_propagation_scores(
        t_m2, t_multi, f_cons, keys, keys, sj, su, ss, nu, ns, plaus, nhits, withhold_own=False
    )
    out_mask = asc.neighbor_propagation_scores(
        t_m2, t_multi, f_cons, keys, keys, sj, su, ss, nu, ns, plaus, nhits, withhold_own=True
    )
    assert out_keep["exact_lib_sim"][0] > 0.8
    assert out_mask["exact_lib_sim"][0] == pytest.approx(0.0)
    assert out_mask["joint_chem"][0] < out_keep["joint_chem"][0]
    assert out_mask["joint_chem_c1"][0] == pytest.approx(out_mask["joint_chem"][0])


def test_extlib_canon_map_resolves_tautomers(tmp_path) -> None:
    from rdkit import Chem

    from casmi.core.chem import metric_key

    enol = "Oc1ccccn1"
    lactam = "O=c1cccc[nH]1"
    raw_enol = Chem.MolToInchiKey(Chem.MolFromSmiles(enol))[:14]
    raw_lactam = Chem.MolToInchiKey(Chem.MolFromSmiles(lactam))[:14]
    res = ae._resolve_extlib_canon_map(
        {raw_enol: enol, raw_lactam: lactam},
        {},
        cache_path=tmp_path / "ext_canon.parquet",
        workers=1,
    )
    assert res[raw_enol] == metric_key(enol)
    assert res[raw_lactam] == metric_key(lactam)
    assert res[raw_enol] == res[raw_lactam]
