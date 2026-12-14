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


def _naive_single_sparse_coo(
    mz: np.ndarray,
    inten: np.ndarray,
    off: np.ndarray,
    pmz: np.ndarray,
    *,
    neutral_loss: bool,
    device: torch.device,
) -> torch.Tensor:
    n_spec = len(off) - 1
    if n_spec == 0 or len(mz) == 0:
        idx_t = torch.zeros((2, 0), dtype=torch.int64, device=device)
        val_t = torch.zeros(0, dtype=torch.float32, device=device)
        return torch.sparse_coo_tensor(idx_t, val_t, size=(n_spec, ae.N_BINS), device=device, check_invariants=False).coalesce()
    counts = np.diff(off)
    row_idx = np.repeat(np.arange(n_spec, dtype=np.int64), counts)
    mz_f64 = mz.astype(np.float64)
    vals_x = np.repeat(pmz.astype(np.float64), counts) - mz_f64 if neutral_loss else mz_f64
    ok = (vals_x >= 0.0) & (vals_x < ae.MAX_MZ_BIN) & (inten > 0.0)
    if not ok.any():
        idx_t = torch.zeros((2, 0), dtype=torch.int64, device=device)
        val_t = torch.zeros(0, dtype=torch.float32, device=device)
        return torch.sparse_coo_tensor(idx_t, val_t, size=(n_spec, ae.N_BINS), device=device, check_invariants=False).coalesce()
    r0 = row_idx[ok]
    b0 = np.clip(np.floor(vals_x[ok] / ae.BIN_WIDTH + 0.5).astype(np.int64), 0, ae.N_BINS - 1)
    w0 = np.sqrt(inten[ok].astype(np.float32))
    norms = np.zeros(n_spec, dtype=np.float64)
    np.add.at(norms, r0, (w0.astype(np.float64)) ** 2)
    inv_norm = np.divide(1.0, np.sqrt(norms), out=np.zeros_like(norms), where=norms > 1e-12).astype(np.float32)
    wts = w0 * inv_norm[r0]
    idx_t = torch.from_numpy(np.vstack([r0, b0])).to(device)
    val_t = torch.from_numpy(wts).to(device)
    return torch.sparse_coo_tensor(idx_t, val_t, size=(n_spec, ae.N_BINS), device=device, check_invariants=False).coalesce()


def _naive_smoothed_dense_queries(
    mz: np.ndarray,
    inten: np.ndarray,
    off: np.ndarray,
    pmz: np.ndarray,
    *,
    neutral_loss: bool,
    device: torch.device,
) -> torch.Tensor:
    n_spec = len(off) - 1
    out = torch.zeros((ae.N_BINS, n_spec), dtype=torch.float32, device=device)
    if n_spec == 0 or len(mz) == 0:
        return out
    counts = np.diff(off)
    col_idx = np.repeat(np.arange(n_spec, dtype=np.int64), counts)
    mz_f64 = mz.astype(np.float64)
    vals_x = np.repeat(pmz.astype(np.float64), counts) - mz_f64 if neutral_loss else mz_f64
    ok = (vals_x >= 0.0) & (vals_x < ae.MAX_MZ_BIN) & (inten > 0.0)
    if not ok.any():
        return out
    c0 = col_idx[ok]
    b0 = np.clip(np.floor(vals_x[ok] / ae.BIN_WIDTH + 0.5).astype(np.int64), 0, ae.N_BINS - 1)
    w0 = np.sqrt(inten[ok].astype(np.float32))
    norms = np.zeros(n_spec, dtype=np.float64)
    np.add.at(norms, c0, (w0.astype(np.float64)) ** 2)
    inv_norm = np.divide(1.0, np.sqrt(norms), out=np.zeros_like(norms), where=norms > 1e-12).astype(np.float32)
    w0 = w0 * inv_norm[c0]
    cols_list = [c0]
    bins_list = [b0]
    wts_list = [w0]
    m_lo = b0 > 0
    if m_lo.any():
        cols_list.append(c0[m_lo])
        bins_list.append(b0[m_lo] - 1)
        wts_list.append(0.25 * w0[m_lo])
    m_hi = b0 < ae.N_BINS - 1
    if m_hi.any():
        cols_list.append(c0[m_hi])
        bins_list.append(b0[m_hi] + 1)
        wts_list.append(0.25 * w0[m_hi])
    cols_all = np.concatenate(cols_list)
    bins_all = np.concatenate(bins_list)
    wts_all = np.concatenate(wts_list)
    flat_idx = torch.from_numpy(bins_all * n_spec + cols_all).to(device)
    wts_t = torch.from_numpy(wts_all).to(device)
    out.view(-1).scatter_add_(0, flat_idx, wts_t)
    return out


@pytest.mark.parametrize("neutral_loss", [False, True])
def test_unsmoothed_coo_double_smoothed_query_exact_parity(neutral_loss: bool) -> None:
    dev = torch.device("cpu")
    high_mz = float(ae.BIN_WIDTH * (ae.N_BINS - 2) + 0.005)
    r_mzs = [
        np.array([0.005, 0.045, 0.055, 100.01, 100.02, high_mz], dtype=np.float32),
        np.array([high_mz, 0.01, 200.05, 50.02], dtype=np.float32),
        np.array([], dtype=np.float32),
        np.array([0.0, 0.019, 0.02, 0.04, 1499.92, 1499.95], dtype=np.float32),
        np.array([500.0, 1600.0], dtype=np.float32),
    ]
    r_ins = [
        np.array([0.1, 0.2, 0.15, 0.25, 0.1, 0.2], dtype=np.float32),
        np.array([0.4, 0.1, 0.3, 0.2], dtype=np.float32),
        np.array([], dtype=np.float32),
        np.array([0.2, 0.1, 0.2, 0.1, 0.2, 0.2], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float32),
    ]
    r_pmz = np.array([1500.0, 1500.0, 300.0, 1499.95, 600.0], dtype=np.float64)
    r_mz = np.concatenate(r_mzs)
    r_in = np.concatenate(r_ins)
    r_off = np.concatenate([[0], np.cumsum([len(x) for x in r_mzs], dtype=np.int64)])

    q_mzs = [
        np.array([0.008, 0.05, 100.015, high_mz], dtype=np.float32),
        np.array([0.0, 0.02, 1499.92, 1499.93], dtype=np.float32),
        np.array([], dtype=np.float32),
        np.array([200.06, 50.03, 0.015], dtype=np.float32),
    ]
    q_ins = [
        np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32),
        np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
        np.array([], dtype=np.float32),
        np.array([0.5, 0.3, 0.2], dtype=np.float32),
    ]
    q_pmz = np.array([1500.0, 1499.95, 400.0, 1500.0], dtype=np.float64)
    q_mz = np.concatenate(q_mzs)
    q_in = np.concatenate(q_ins)
    q_off = np.concatenate([[0], np.cumsum([len(x) for x in q_mzs], dtype=np.int64)])

    coo_ref = _naive_single_sparse_coo(r_mz, r_in, r_off, r_pmz, neutral_loss=neutral_loss, device=dev)
    q_ref = _naive_smoothed_dense_queries(q_mz, q_in, q_off, q_pmz, neutral_loss=neutral_loss, device=dev)
    expected = torch.sparse.mm(coo_ref, q_ref).numpy()

    coo_new = ae._build_sparse_coo(r_mz, r_in, r_off, r_pmz, neutral_loss=neutral_loss, device=dev)
    q_new = ae._build_dense_queries(q_mz, q_in, q_off, q_pmz, neutral_loss=neutral_loss, device=dev)
    actual = torch.sparse.mm(coo_new, q_new).numpy()

    assert coo_new.is_coalesced()
    assert coo_new._nnz() <= len(r_mz)
    assert coo_new._nnz() == coo_ref._nnz()
    recheck = torch.sparse_coo_tensor(
        coo_new.indices(), coo_new.values(), size=coo_new.size(), check_invariants=True
    ).coalesce()
    assert torch.equal(coo_new.indices(), recheck.indices())
    assert torch.allclose(coo_new.values(), recheck.values(), atol=0.0, rtol=0.0)
    assert np.max(np.abs(actual - expected)) < 1e-5

    empty_f = np.zeros(0, dtype=np.float32)
    empty_d = np.zeros(0, dtype=np.float64)
    empty_off = np.zeros(1, dtype=np.int64)
    coo_empty = ae._build_sparse_coo(empty_f, empty_f, empty_off, empty_d, neutral_loss=neutral_loss, device=dev)
    q_empty = ae._build_dense_queries(empty_f, empty_f, empty_off, empty_d, neutral_loss=neutral_loss, device=dev)
    assert coo_empty.is_coalesced() and coo_empty._nnz() == 0 and coo_empty.shape == (0, ae.N_BINS)
    assert q_empty.shape == (ae.N_BINS, 0)


def test_apply_bin_smooth_symmetry_and_boundary_bins() -> None:
    n = 12
    s_mat = torch.zeros((n, n), dtype=torch.float32)
    for b in range(n):
        s_mat[b, b] = 1.0
        if b > 0:
            s_mat[b - 1, b] = 0.25
        if b < n - 1:
            s_mat[b + 1, b] = 0.25
    assert torch.equal(s_mat, s_mat.T)

    rng = np.random.default_rng(7)
    r_raw = torch.from_numpy(rng.random((5, n), dtype=np.float32))
    q_raw = torch.from_numpy(rng.random((n, 4), dtype=np.float32))
    r_raw[0, 0] = 2.0
    r_raw[1, 1] = 1.5
    r_raw[2, n - 2] = 1.25
    r_raw[3, n - 1] = 3.0
    q_raw[0, 0] = 2.5
    q_raw[1, 1] = 1.75
    q_raw[n - 2, 2] = 1.5
    q_raw[n - 1, 3] = 2.0

    lhs = r_raw @ (s_mat @ q_raw)
    rhs = r_raw @ ae._apply_bin_smooth(q_raw)
    assert float(torch.max(torch.abs(lhs - rhs))) < 1e-5


def test_gather_ragged_f32_parity() -> None:
    rng = np.random.default_rng(19)
    lens = np.array([0, 3, 1, 0, 5, 2], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(lens, dtype=np.int64)])
    vals = rng.random(int(off[-1]), dtype=np.float32)
    for order in (
        np.array([5, 0, 4, 2, 1, 3], dtype=np.int64),
        np.array([4, 4, 0, 1], dtype=np.int64),
        np.array([0, 3], dtype=np.int64),
        np.zeros(0, dtype=np.int64),
    ):
        expected = np.concatenate([vals[off[i] : off[i + 1]] for i in order]) if len(order) else np.zeros(0, np.float32)
        actual = ae._gather_ragged_f32(vals, off, order)
        assert actual.dtype == np.float32
        assert np.array_equal(actual, expected)


def test_preclean_indexed_and_readonly_canon_cache(tmp_path) -> None:
    rng = np.random.default_rng(31)
    spec_mzs = [
        rng.uniform(50.0, 290.0, size=200),
        np.array([100.0, 150.0, 200.0], dtype=np.float64),
        np.array([], dtype=np.float64),
        rng.uniform(40.0, 490.0, size=15),
    ]
    spec_ins = [
        rng.uniform(0.01, 1.0, size=200),
        np.array([0.2, 0.5, 1.0], dtype=np.float64),
        np.array([], dtype=np.float64),
        rng.uniform(0.01, 1.0, size=15),
    ]
    raw_mz = np.concatenate(spec_mzs)
    raw_in = np.concatenate(spec_ins)
    off = np.concatenate([[0], np.cumsum([len(x) for x in spec_mzs], dtype=np.int64)])
    local_idx = np.array([3, 0, 2, 1], dtype=np.int64)
    pmzs = np.array([500.0, 300.0, 250.0, 250.0], dtype=np.float64)

    sub_mz = np.concatenate([raw_mz[off[i] : off[i + 1]].astype(np.float32) for i in local_idx])
    sub_in = np.concatenate([raw_in[off[i] : off[i + 1]].astype(np.float32) for i in local_idx])
    sub_off = np.concatenate([[0], np.cumsum([off[i + 1] - off[i] for i in local_idx], dtype=np.int64)])
    ref_mz, ref_in, ref_off = ae.preclean_batch(sub_mz, sub_in, sub_off, pmzs)
    got_mz, got_in, got_len = ae._preclean_indexed(raw_mz, off, raw_in, off, local_idx, pmzs)
    assert np.array_equal(got_len, np.diff(ref_off).astype(np.int32))
    assert np.array_equal(got_mz, ref_mz)
    assert np.array_equal(got_in, ref_in)

    from rdkit import Chem

    cache_p = tmp_path / "canon_ro.parquet"
    import polars as pl

    pl.DataFrame({"raw_ik14": ["AAAAAAAAAAAAAA"], "canon_key": ["AAAAAAAAAAAAAA"]}).write_parquet(cache_p)
    before_bytes = cache_p.read_bytes()
    enol = "Oc1ccccn1"
    raw_enol = Chem.MolToInchiKey(Chem.MolFromSmiles(enol))[:14]
    shared: dict[str, str] = {}
    res = ae._resolve_extlib_canon_map(
        {raw_enol: enol},
        {},
        cache_path=cache_p,
        workers=1,
        write_cache=False,
        shared_cache=shared,
    )
    assert cache_p.read_bytes() == before_bytes
    assert raw_enol in shared and shared[raw_enol] == res[raw_enol]


def test_polarity_index_prenormalizes_adducts_and_skips_per_pair_calls(monkeypatch) -> None:
    pidx = ae.PolarityIndex(
        pol=1,
        row_ids=np.array([0, 1], dtype=np.int64),
        keys=np.array(["K1", "K2"], dtype=object),
        ik14s=np.array(["K1", "K2"], dtype=object),
        adducts=np.array(["M+H", "[M+Na]+"], dtype=object),
        pmz=np.array([201.1, 223.1], dtype=np.float64),
        nm=np.array([200.1, 200.1], dtype=np.float64),
        mz=np.array([80.0, 120.0, 80.0, 130.0], dtype=np.float32),
        inten=np.array([0.5, 1.0, 0.5, 1.0], dtype=np.float32),
        off=np.array([0, 2, 4], dtype=np.int64),
        coo_frag=None,
        coo_nl=None,
    )
    assert pidx.adducts_norm is not None
    assert pidx.adducts_norm.tolist() == ["[M+H]+", "[M+Na]+"]

    calls: list[object] = []
    real_norm = ae.normalize_adduct_alias

    def _spy_norm(name):
        calls.append(name)
        return real_norm(name)

    monkeypatch.setattr(ae, "normalize_adduct_alias", _spy_norm)
    idx = ae.AnalogIndex.__new__(ae.AnalogIndex)
    idx.device = torch.device("cpu")
    idx.offload_coo = False
    idx.by_pol = {
        1: pidx,
        -1: ae.PolarityIndex(
            pol=-1,
            row_ids=np.zeros(0, dtype=np.int64),
            keys=np.zeros(0, dtype=object),
            ik14s=np.zeros(0, dtype=object),
            adducts=np.zeros(0, dtype=object),
            pmz=np.zeros(0, dtype=np.float64),
            nm=np.zeros(0, dtype=np.float64),
            mz=np.zeros(0, dtype=np.float32),
            inten=np.zeros(0, dtype=np.float32),
            off=np.zeros(1, dtype=np.int64),
            coo_frag=None,
            coo_nl=None,
        ),
    }
    import polars as pl

    q_df = pl.DataFrame({
        "molecule_id": ["Q1"],
        "adduct": ["[M+H]+"],
        "ionization_mode": ["positive"],
        "precursor_mz": [201.1],
        "ms2_mzs": [[80.0, 120.0]],
        "ms2_normalized_intensities": [[0.5, 1.0]],
    })
    rows = idx.search_batch(q_df, np.zeros(0, dtype=np.int64), hidden_electron_shift=False)
    assert len(calls) == 1
    by_k = {r["ref_key"]: r for r in rows}
    assert by_k["K1"]["same_adduct"] == 1
    assert by_k["K2"]["same_adduct"] == 0


def test_neighbor_propagation_withhold_own_vectorized_parity_and_fp16_unpack() -> None:
    from casmi.pipeline.crossfit import analog_score as asc

    rng = np.random.default_rng(17)
    n_c, n_r = 24, 10
    packed_c = rng.integers(0, 256, size=(n_c, asc.FP_TOTAL_BYTES), dtype=np.uint8)
    packed_r = rng.integers(0, 256, size=(n_r, asc.FP_TOTAL_BYTES), dtype=np.uint8)
    dev = torch.device("cpu")
    tm2_np, tmu_np = asc.multi_fp_tanimoto(packed_c, packed_r, device=dev)
    tm2_t, tmu_t = asc.multi_fp_tanimoto(torch.from_numpy(packed_c), torch.from_numpy(packed_r), device=dev)
    assert np.array_equal(tm2_np, tm2_t)
    assert np.array_equal(tmu_np, tmu_t)
    a32 = asc.unpack_fp_slice(packed_c, 0, 256, dev, dtype=torch.float32)
    b32 = asc.unpack_fp_slice(packed_r, 0, 256, dev, dtype=torch.float32)
    a16 = asc.unpack_fp_slice(packed_c, 0, 256, dev, dtype=torch.float16)
    b16 = asc.unpack_fp_slice(packed_r, 0, 256, dev, dtype=torch.float16)
    assert torch.equal(asc.tanimoto_matrix(a32, b32), asc.tanimoto_matrix(a16.float(), b16.float()))
    f_cons = rng.random((n_c, n_r), dtype=np.float32)
    ref_keys = ["K0", "K1", "K2", "K1", "", "K5", "K6", "K7", "K8", "K9"]
    cand_keys = ["K1", "", "OTHER", "K0", "K9"] + [f"C{i}" for i in range(n_c - 5)]
    sj = rng.uniform(0.2, 0.9, size=n_r).astype(np.float32)
    su = rng.uniform(0.1, 0.8, size=n_r).astype(np.float32)
    ss = rng.uniform(0.1, 0.8, size=n_r).astype(np.float32)
    nu = rng.integers(1, 6, size=n_r, dtype=np.int32)
    ns = rng.integers(1, 6, size=n_r, dtype=np.int32)
    pl_a = rng.random(n_r) > 0.5
    nh = rng.integers(1, 4, size=n_r, dtype=np.int32)
    got = asc.neighbor_propagation_scores(
        tm2_np, tmu_np, f_cons, cand_keys, ref_keys, sj, su, ss, nu, ns, pl_a, nh, withhold_own=True
    )
    same_ref = np.array([[ck == rk for rk in ref_keys] for ck in cand_keys], dtype=np.bool_)
    non_self = ~same_ref
    first_j = np.argmax(non_self, axis=1)
    expected_top1 = np.where(non_self.any(axis=1), tmu_np[np.arange(n_c), first_j], 0.0).astype(np.float32)
    assert np.array_equal(got["top1_tanimoto"], expected_top1)
