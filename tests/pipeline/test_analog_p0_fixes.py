from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.core.chem import PROTON, formula_vector, parse_formula
from casmi.models.isophys import analog as iso_analog
from casmi.pipeline.crossfit import analog_engine, analog_score, inference


def test_neural_analog_bypasses_peak_count_clamp():
    t_m2 = np.array([[0.85, 0.85]], dtype=np.float32)
    t_multi = np.array([[0.85, 0.85]], dtype=np.float32)
    f_cons = np.array([[0.95, 0.95]], dtype=np.float32)
    sim_joint = np.array([0.80, 0.80], dtype=np.float32)
    sim_unsh = np.array([0.80, 0.80], dtype=np.float32)
    sim_sh = np.array([0.0, 0.0], dtype=np.float32)
    n_unsh = np.array([2, 2], dtype=np.int32)
    n_sh = np.array([0, 0], dtype=np.int32)
    is_plaus = np.array([True, True], dtype=np.bool_)
    n_spec_hits = np.array([1, 1], dtype=np.int32)

    res_spec = analog_score.neighbor_propagation_scores(
        t_m2[:, :1],
        t_multi[:, :1],
        f_cons[:, :1],
        ["CAND_A"],
        ["REF_1"],
        sim_joint[:1],
        sim_unsh[:1],
        sim_sh[:1],
        n_unsh[:1],
        n_sh[:1],
        is_plaus[:1],
        n_spec_hits[:1],
        is_neural=np.array([False], dtype=np.bool_),
    )
    res_nn = analog_score.neighbor_propagation_scores(
        t_m2[:, :1],
        t_multi[:, :1],
        f_cons[:, :1],
        ["CAND_A"],
        ["REF_1"],
        sim_joint[:1],
        sim_unsh[:1],
        sim_sh[:1],
        n_unsh[:1],
        n_sh[:1],
        is_plaus[:1],
        n_spec_hits[:1],
        is_neural=np.array([True], dtype=np.bool_),
    )
    ratio = float(res_nn["joint_chem"][0] / res_spec["joint_chem"][0])
    expected_ratio = (0.80 / (2.0 / 4.5)) ** 3
    assert ratio == pytest.approx(expected_ratio, rel=1e-4)
    assert res_nn["joint_chem"][0] > res_spec["joint_chem"][0] * 5.5


def test_non_canonical_adduct_nl_prefilter_matches_protonated_ref():
    nm = 300.1500
    ref_pmz = nm + PROTON
    ref_mz = np.array([120.05, 180.08, 240.12], dtype=np.float32)
    ref_in = np.array([0.6, 1.0, 0.8], dtype=np.float32)
    ref_off = np.array([0, 3], dtype=np.int64)

    q_pmz = nm + 22.989218
    q_mz = ref_mz.copy()
    q_in = ref_in.copy()
    q_off = np.array([0, 3], dtype=np.int64)

    dev = torch.device("cpu")
    coo_nl = analog_engine._build_sparse_csr(
        ref_mz,
        ref_in,
        ref_off,
        np.array([ref_pmz], dtype=np.float64),
        neutral_loss=True,
        device=dev,
        nm=np.array([nm], dtype=np.float64),
        pol_sign=1.0,
    )
    qn_old = analog_engine._build_dense_queries(
        q_mz,
        q_in,
        q_off,
        np.array([q_pmz], dtype=np.float64),
        neutral_loss=True,
        device=dev,
    )
    qn_new = analog_engine._build_dense_queries(
        q_mz,
        q_in,
        q_off,
        np.array([q_pmz], dtype=np.float64),
        neutral_loss=True,
        device=dev,
        nm=np.array([nm], dtype=np.float64),
        pol_sign=1.0,
    )
    score_old = float(torch.sparse.mm(coo_nl, qn_old).item())
    score_new = float(torch.sparse.mm(coo_nl, qn_new).item())
    assert score_old < 0.01
    assert score_new > 0.55


def test_isophys_analog_dual_polarity_q_expl_and_hit_s2():
    obs_mz = torch.tensor([[100.0, 150.0, 200.0, 250.0]], dtype=torch.float64)
    obs_w = torch.tensor([[0.25, 0.25, 0.25, 0.25]], dtype=torch.float32)
    obs_charge = torch.tensor([[1, 1, -1, -1]], dtype=torch.int8)
    obs_pmz = torch.tensor([[320.0, 320.0, 318.0, 318.0]], dtype=torch.float64)
    obs_adduct = torch.tensor([[6, 6, 19, 19]], dtype=torch.int32)
    obs_valid = torch.tensor([[True, True, True, True]], dtype=torch.bool)
    obs_frag_lo = torch.zeros((1, 4), dtype=torch.int64)
    obs_frag_hi = torch.zeros((1, 4), dtype=torch.int64)
    obs_has_frag = torch.zeros((1, 4), dtype=torch.bool)

    ref_mz_tbl = torch.zeros((2, 4), dtype=torch.float32)
    ref_w_tbl = torch.zeros((2, 4), dtype=torch.float16)
    ref_mz_tbl[0, :2] = torch.tensor([100.0, 150.0], dtype=torch.float32)
    ref_w_tbl[0, :2] = torch.tensor([0.7071, 0.7071], dtype=torch.float16)
    ref_mz_tbl[1, :2] = torch.tensor([100.0, 130.0], dtype=torch.float32)
    ref_w_tbl[1, :2] = torch.tensor([0.7071, 0.7071], dtype=torch.float16)

    gpu_tables = {
        "ref_mz": ref_mz_tbl,
        "ref_w": ref_w_tbl,
        "ref_pmz": torch.tensor([320.0, 300.0], dtype=torch.float64),
        "ref_mass": torch.tensor([319.0, 305.0], dtype=torch.float64),
        "ref_adduct": torch.tensor([6, 9], dtype=torch.int32),
        "ref_pol": torch.tensor([1, 1], dtype=torch.int8),
    }

    _, tmpl_feat, _, _ = iso_analog.compute_analog_alignment_gpu(
        obs_mz=obs_mz,
        obs_w=obs_w,
        obs_valid=obs_valid,
        obs_is_prec=torch.zeros((1, 4), dtype=torch.float32),
        obs_charge=obs_charge,
        obs_pmz=obs_pmz,
        obs_adduct=obs_adduct,
        obs_frag_lo=obs_frag_lo,
        obs_frag_hi=obs_frag_hi,
        obs_has_frag=obs_has_frag,
        cand_mass=torch.tensor([319.0], dtype=torch.float64),
        tmpl_ref_idx=torch.tensor([[0, 1]], dtype=torch.int32),
        tmpl_tan=torch.tensor([[0.9, 0.9]], dtype=torch.float32),
        tmpl_unmap_lo=torch.zeros((1, 2), dtype=torch.int64),
        tmpl_unmap_hi=torch.zeros((1, 2), dtype=torch.int64),
        tmpl_n_unmap=torch.zeros((1, 2), dtype=torch.int16),
        gpu_tables=gpu_tables,
    )
    q_expl_u_t0 = float(tmpl_feat[0, 0, 4].item())
    assert q_expl_u_t0 == pytest.approx(1.0, abs=1e-5)

    q_expl_s_t1 = float(tmpl_feat[0, 1, 5].item())
    r_expl_s_t1 = float(tmpl_feat[0, 1, 7].item())
    assert q_expl_s_t1 == pytest.approx(0.5, abs=1e-5)
    assert r_expl_s_t1 == pytest.approx(0.5, abs=1e-3)


def test_dual_polarity_corroboration_and_quota():
    dev = torch.device("cpu")
    nm_q = 300.0

    def _make_pidx(pol: int, keys: list[str], peak_sets: list[tuple[list[float], list[float]]]) -> analog_engine.PolarityIndex:
        mz_l: list[np.ndarray] = []
        in_l: list[np.ndarray] = []
        lens: list[int] = []
        pmzs: list[float] = []
        for mzs, ins in peak_sets:
            mz_l.append(np.asarray(mzs, dtype=np.float32))
            in_l.append(np.asarray(ins, dtype=np.float32))
            lens.append(len(mzs))
            pmzs.append(nm_q + (PROTON if pol > 0 else -PROTON))
        n = len(keys)
        return analog_engine.PolarityIndex(
            pol=pol,
            row_ids=np.arange(n, dtype=np.int64),
            keys=np.asarray(keys, dtype=object),
            ik14s=np.asarray(keys, dtype=object),
            adducts=np.asarray(["[M+H]+" if pol > 0 else "[M-H]-"] * n, dtype=object),
            pmz=np.asarray(pmzs, dtype=np.float64),
            nm=np.full(n, nm_q, dtype=np.float64),
            mz=np.concatenate(mz_l),
            inten=np.concatenate(in_l),
            off=np.concatenate([[0], np.cumsum(lens, dtype=np.int64)]),
            coo_frag=None,
            coo_nl=None,
        )

    pos_peaks = [100.0, 130.0, 160.0, 190.0, 220.0]
    neg_peaks = [105.0, 135.0, 165.0, 195.0, 225.0]
    pos_keys = ["BOTH_REF", "POS_ONLY_1", "POS_ONLY_2", "POS_ONLY_3", "POS_ONLY_4"]
    pos_sets = [
        (pos_peaks[:3], [1.0, 1.0, 1.0]),
        (pos_peaks, [1.0, 1.0, 1.0, 1.0, 1.0]),
        (pos_peaks, [1.0, 1.0, 1.0, 1.0, 1.0]),
        (pos_peaks, [1.0, 1.0, 1.0, 1.0, 1.0]),
        (pos_peaks, [1.0, 1.0, 1.0, 1.0, 1.0]),
    ]
    neg_keys = ["BOTH_REF", "NEG_ONLY_1", "NEG_ONLY_2"]
    neg_sets = [
        (neg_peaks[:3], [1.0, 1.0, 1.0]),
        (neg_peaks[:3], [1.0, 0.8, 0.6]),
        (neg_peaks[:2], [1.0, 0.8]),
    ]

    idx = analog_engine.AnalogIndex.__new__(analog_engine.AnalogIndex)
    idx.by_pol = {1: _make_pidx(1, pos_keys, pos_sets), -1: _make_pidx(-1, neg_keys, neg_sets)}
    idx.device = dev
    idx.offload_coo = False
    idx.smiles_by_key = {}
    idx.alt_keys_by_key = {}

    q_df = pl.DataFrame(
        {
            "molecule_id": ["Q1", "Q1"],
            "ionization_mode": ["positive", "negative"],
            "adduct": ["[M+H]+", "[M-H]-"],
            "precursor_mz": [nm_q + PROTON, nm_q - PROTON],
            "ms2_mzs": [pos_peaks, neg_peaks],
            "ms2_normalized_intensities": [[1.0] * 5, [1.0] * 5],
        }
    )
    empty_rem = np.empty(0, dtype=np.int64)
    rows = idx.search_batch(q_df, empty_rem, top_k=4)
    assert len(rows) == 4
    pols_out = [int(r["polarity"]) for r in rows]
    assert -1 in pols_out and 1 in pols_out

    q_pos_only = q_df.filter(pl.col("ionization_mode") == "positive")
    out_pos = idx.search_batch(q_pos_only, empty_rem, top_k=8)
    sim_both_single = float(next(r["sim_joint"] for r in out_pos if r["ref_key"] == "BOTH_REF"))
    out_dual_all = idx.search_batch(q_df, empty_rem, top_k=8)
    sim_both_dual = float(next(r["sim_joint"] for r in out_dual_all if r["ref_key"] == "BOTH_REF"))
    assert sim_both_dual > sim_both_single


def test_formula_consistency_ch3_and_proton_fallback():
    f_ref = np.asarray(formula_vector(parse_formula("C10H12O2")), dtype=np.int16)[None, :]
    f_ch3 = np.asarray(formula_vector(parse_formula("C11H15O2")), dtype=np.int16)[None, :]
    dm_ch3 = np.array([12.0 + 3.0 * 1.007825032], dtype=np.float64)
    fc_ch3 = analog_score.formula_consistency_matrix(f_ch3, f_ref, expected_delta_mass=dm_ch3)
    assert float(fc_ch3[0, 0]) == pytest.approx(0.95, abs=1e-4)

    dm_charged = np.array([14.015650064], dtype=np.float64)
    fc_proton = analog_score.formula_consistency_matrix(f_ch3, f_ref, expected_delta_mass=dm_charged)
    assert float(fc_proton[0, 0]) > 0.90

    dm_wrong = np.array([42.0], dtype=np.float64)
    fc_wrong = analog_score.formula_consistency_matrix(f_ch3, f_ref, expected_delta_mass=dm_wrong)
    assert float(fc_wrong[0, 0]) < 0.25


def test_expand_analog_removed_keys_fallback_parity():
    an_idx = SimpleNamespace(
        alt_keys_by_key={"KEY_CANON": {"KEY_CANON", "KEY_ALIAS_1"}},
        smiles_by_key={"KEY_CANON": "CCO"},
    )
    aliases = {"KEY_ALIAS_1": {"KEY_CANON"}}
    exp = inference._expand_analog_removed_keys(an_idx, {"KEY_ALIAS_1"}, aliases)
    assert exp is not None
    assert "KEY_CANON" in exp
    assert "KEY_ALIAS_1" in exp


def test_build_s2_analog_index_ingests_extra_ms2_parquets(tmp_path, monkeypatch):
    pq_path = tmp_path / "extra_ms2.parquet"
    pl.DataFrame(
        {
            "metric_key": ["EXTKEYPOS00001", "EXTKEYNEG00001", "EXTKEYDIM00001"],
            "inchikey14": ["EXTKEYPOS00001", "EXTKEYNEG00001", "EXTKEYDIM00001"],
            "normalized_smiles": ["CC(=O)Oc1ccccc1C(=O)O", "COc1ccc(C(=O)O)cc1", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"],
            "mass": [180.04226, 152.04734, 206.13068],
            "ionization_mode": ["positive", "negative", "negative"],
            "adduct": ["[M+H]+", "[M-H]-", "[2M-H]-"],
            "precursor_mz": [181.0495, 151.0401, 411.2541],
            "ms2_mzs": [[121.028, 138.031, 163.039], [107.049, 136.016], [161.132, 119.086, 205.123, 350.0]],
            "ms2_normalized_intensities": [[1.0, 0.5, 0.3], [1.0, 0.6], [1.0, 0.7, 0.9, 0.2]],
            "high_res": [True, True, True],
            "admissible": [True, True, True],
            "is_dimer": [False, False, True],
        }
    ).write_parquet(pq_path)

    class _FakeAdducts:
        names = ("[M+H]+", "[M-H]-")
        charge = np.array([1, -1], dtype=np.int8)

    class _FakeSpectra:
        adducts = _FakeAdducts()
        adduct_id = np.zeros(0, dtype=np.int32)
        precursor_mz = np.zeros(0, dtype=np.float64)

    class _FakeStore:
        def __init__(self, _p: Path) -> None:
            pass

    monkeypatch.setattr(iso_analog, "SpectrumStore", lambda _p: _FakeSpectra())
    monkeypatch.setattr(iso_analog, "MolStore", _FakeStore)

    fake_fold = SimpleNamespace(
        fit_bags=np.zeros(0, dtype=np.int64),
        bag_mol=np.zeros(0, dtype=np.int64),
        fit_mol_mask=np.zeros(0, dtype=bool),
        held_mol_mask=np.zeros(0, dtype=bool),
        mol_smiles=[],
        mol_ik14=[],
        mol_skel=np.zeros(0, dtype=np.uint64),
        held_ik14_set=set(),
        held_skel_set=set(),
    )
    out_mmap = tmp_path / "extra_idx.mmap"
    idx = iso_analog.build_s2_analog_index(
        fake_fold,
        out_mmap,
        fit_only=False,
        include_open_lib=False,
        extra_ms2_parquets=[pq_path],
        workers=1,
    )
    assert len(idx.mol_id) == 3
    assert len(idx.pos_indices) == 1
    assert len(idx.neg_indices) == 2
    assert (idx.mol_id < 0).all()
    dim_pos = int(np.flatnonzero(idx.adduct_id == -1)[0])
    assert idx.pmz[dim_pos] == pytest.approx(206.13068 - PROTON, abs=1e-3)
    assert float(idx.ref_mz[dim_pos].max()) < 205.0
    loaded = iso_analog.AnalogIndex.load(out_mmap)
    assert len(loaded.mol_id) == 3
    idx.ensure_mmap(out_mmap, overwrite=True)
    assert len(iso_analog.AnalogIndex.load(out_mmap).mol_id) == 3

    fps_fe, bits_fe, _, wl2_fe = iso_analog._featurise_ext_smiles(["O=C([O-])C.[Fe+2]"], workers=1)
    assert fps_fe.shape == (1, 32)
    assert int(bits_fe[0]) > 0
    assert len(wl2_fe) == 1 and len(wl2_fe[0]) == 0
