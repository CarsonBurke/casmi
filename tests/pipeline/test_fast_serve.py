from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from casmi.core.chem import metric_key
from casmi.core.runtime import mp_context_clean
from casmi.core.structure.skeleton import skeleton_digest
from casmi.models.inverse.bag import serve as bag_serve
from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.models.isophys import score as iso_score
from casmi.pipeline.crossfit import analog_engine, analog_score, c1_gate
from casmi.pipeline.crossfit import inference as cf_inf


def test_mp_context_clean_empty_preload() -> None:
    import multiprocessing.forkserver as _fs

    ctx = mp_context_clean()
    if ctx.get_start_method() == "forkserver":
        assert _fs._forkserver._preload_modules == []


def test_c1_peak_mmap_bit_exact_parity(tmp_path: Path) -> None:
    pq_path = tmp_path / "toy_spectra.parquet"
    df = pl.DataFrame(
        {
            "mzs": [
                [100.05, 150.10, 200.20],
                [],
                None,
                [50.0, 75.5],
                [120.0, 140.0, 160.0],
                [88.88],
            ],
            "intensities": [
                [0.25, 1.0, 0.5],
                [],
                None,
                [0.8],
                [0.1, 0.2, 0.3, 0.4],
                [1.0],
            ],
        },
        schema={"mzs": pl.List(pl.Float64), "intensities": pl.List(pl.Float64)},
    )
    df.write_parquet(pq_path)

    cache_dir = tmp_path / "toy_spectra.peaks_v1"
    store = c1_gate.build_peak_mmap(pq_path, cache_dir, "mzs", "intensities")
    assert store is not None
    assert store.n_rows == 6

    reopened = c1_gate.open_peak_mmap(pq_path, "mzs", "intensities")
    assert reopened is not None
    assert reopened.root == cache_dir

    rows_req = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    ref: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    got: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    orig_env = os.environ.get("CASMI_C1_PEAK_MMAP")
    try:
        os.environ["CASMI_C1_PEAK_MMAP"] = "0"
        c1_gate._read_parquet_rows(pq_path, rows_req, rows_req, "mzs", "intensities", ref)
        os.environ["CASMI_C1_PEAK_MMAP"] = "1"
        c1_gate._read_parquet_rows(pq_path, rows_req, rows_req, "mzs", "intensities", got)
    finally:
        if orig_env is None:
            os.environ.pop("CASMI_C1_PEAK_MMAP", None)
        else:
            os.environ["CASMI_C1_PEAK_MMAP"] = orig_env

    assert set(got.keys()) == set(ref.keys())
    for r in rows_req.tolist():
        mz_r, it_r = ref[r]
        mz_g, it_g = got[r]
        np.testing.assert_array_equal(mz_g, mz_r)
        np.testing.assert_array_equal(it_g, it_r)


def test_c1_peak_mmap_deadline_and_readonly_safety(tmp_path: Path, monkeypatch) -> None:
    pq_path = tmp_path / "ro_spectra.parquet"
    pl.DataFrame(
        {"mzs": [[100.0], [120.0]], "intensities": [[1.0], [0.5]]},
        schema={"mzs": pl.List(pl.Float64), "intensities": pl.List(pl.Float64)},
    ).write_parquet(pq_path)
    monkeypatch.setenv("CASMI_DEADLINE_EPOCH", "9999999999")
    c1_gate._PEAK_MMAP_CACHE.clear()
    got = c1_gate.open_peak_mmap(pq_path, "mzs", "intensities", allow_build=True, min_rows=1)
    assert got is None

    ro_parent = tmp_path / "ro_dir"
    ro_parent.mkdir()
    ro_parent.chmod(0o555)
    try:
        built = c1_gate.build_peak_mmap(pq_path, ro_parent / "sub" / "peaks_v1", "mzs", "intensities")
        assert built is None
    finally:
        ro_parent.chmod(0o755)


def test_analog_index_mmap_cache_bit_exact_parity(tmp_path: Path) -> None:
    train_pq = tmp_path / "train.parquet"
    smis = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CC(=O)Nc1ccc(O)cc1",
        "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34",
        "OC(=O)c1ccccc1O",
    ]
    rows = []
    for idx, smi in enumerate(smis):
        mk = metric_key(smi)
        mk_s = mk.decode("utf-8") if isinstance(mk, bytes) else str(mk)
        nm = 138.03169 + idx * 18.01056
        pmz = nm + 1.007276
        rows.append(
            {
                "normalized_smiles": smi,
                "inchikey": f"{mk_s}-UHFFFAOYSA-N",
                "inchikey14": mk_s,
                "ionization_mode": "positive",
                "adduct": "[M+H]+",
                "precursor_mz": pmz,
                "exact_mass": nm,
                "ms2_mzs": [65.039 + idx * 0.5, 93.034 + idx * 0.5, 121.028 + idx * 0.5],
                "ms2_normalized_intensities": [0.3, 0.8, 1.0],
                "num_peaks": 3,
                "fold": idx % 2,
                "collision_energy_ev": [20.0],
                "instrument_type": "Orbitrap",
            }
        )
    pl.DataFrame(rows).write_parquet(train_pq)

    cache_dir = tmp_path / "analog_cache_v5"
    idx_fresh = analog_engine.AnalogIndex(
        train_pq,
        device="cpu",
        use_own_map=False,
        cache_dir=cache_dir,
    )
    assert (cache_dir / "meta.json").is_file()
    assert (cache_dir / "pos_frag_crow.npy").is_file()

    idx_loaded = analog_engine.AnalogIndex(
        train_pq,
        device="cpu",
        use_own_map=False,
        cache_dir=cache_dir,
    )
    assert idx_loaded.n_ext_reps == idx_fresh.n_ext_reps
    assert idx_loaded.by_pol.keys() == idx_fresh.by_pol.keys()
    for pol in idx_fresh.by_pol:
        a = idx_fresh.by_pol[pol]
        b = idx_loaded.by_pol[pol]
        np.testing.assert_array_equal(b.row_ids, a.row_ids)
        np.testing.assert_array_equal(b.nm, a.nm)
        np.testing.assert_array_equal(b.pmz, a.pmz)
        np.testing.assert_array_equal(b.keys, a.keys)
        np.testing.assert_array_equal(b.ik14s, a.ik14s)
        np.testing.assert_array_equal(b.adducts, a.adducts)
        for t_a, t_b in ((a.coo_frag, b.coo_frag), (a.coo_nl, b.coo_nl)):
            np.testing.assert_array_equal(t_b.crow_indices().numpy(), t_a.crow_indices().numpy())
            np.testing.assert_array_equal(t_b.col_indices().numpy(), t_a.col_indices().numpy())
            np.testing.assert_array_equal(t_b.values().numpy(), t_a.values().numpy())

    q_df = pl.DataFrame(
        {
            "molecule_id": ["q0", "q1"],
            "ionization_mode": ["positive", "positive"],
            "adduct": ["[M+H]+", "[M+H]+"],
            "precursor_mz": [139.03897, 157.04953],
            "ms2_mzs": [[65.039, 93.034, 121.028], [65.539, 93.534, 121.528]],
            "ms2_normalized_intensities": [[0.3, 0.8, 1.0], [0.3, 0.8, 1.0]],
        }
    )
    rem = np.zeros(0, dtype=np.int64)
    res_fresh = idx_fresh.search_batch(q_df, rem, top_k=5)
    res_loaded = idx_loaded.search_batch(q_df, rem, top_k=5)
    assert res_loaded == res_fresh


def test_compute_multi_fp_parity_and_lru() -> None:
    smis = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CC(=O)Nc1ccc(O)cc1",
        "OC(=O)c1ccccc1O",
        "invalid_smiles_xyz",
        "CC(=O)Oc1ccccc1C(=O)O",
    ]
    analog_score._MULTI_FP_CACHE.clear()
    ref_fp, ref_form, ref_ok = analog_score._featurize_chunk(smis)
    got_fp1, got_form1, got_ok1 = analog_score.compute_multi_fp(smis, workers=1)
    np.testing.assert_array_equal(got_fp1, ref_fp)
    np.testing.assert_array_equal(got_form1, ref_form)
    np.testing.assert_array_equal(got_ok1, ref_ok)

    got_fp2, got_form2, got_ok2 = analog_score.compute_multi_fp(smis, workers=2)
    np.testing.assert_array_equal(got_fp2, ref_fp)
    np.testing.assert_array_equal(got_form2, ref_form)
    np.testing.assert_array_equal(got_ok2, ref_ok)


def test_smiles_record_resolver_byte_budget() -> None:
    smis = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CC(=O)Nc1ccc(O)cc1",
        "OC(=O)c1ccccc1O",
        "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34",
    ]
    res = iso_score.SmilesRecordResolver(heavy_3cut=False, max_mem=100, workers=1, use_cache=False)
    res.max_bytes = 25_000
    recs = res.resolve(smis)
    assert len(recs) == len(smis)
    assert all(r is not None for r in recs)
    assert res._mem_bytes <= 25_000
    assert len(res._mem) < len(smis)
    res.clear()
    assert res._mem_bytes == 0
    assert len(res._mem) == 0


def test_lazy_cand_keys_tautomer_collision_parity() -> None:
    taut_a = "OC1=CC=CC=C1C(=O)O"
    taut_b = "O=C1C=CC=CC1C(=O)O"
    keto = "CC(=O)CC(=O)C"
    enol = "CC(O)=CC(=O)C"
    other = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"

    assert skeleton_digest(keto) == skeleton_digest(enol)
    store_smis = [keto, taut_a, other]
    store_skels = np.array([skeleton_digest(s) for s in store_smis], dtype=np.uint64)
    assets = SimpleNamespace(
        store_skel=store_skels,
        store_key_rows=None,
        store_key=None,
        ext_keys=[""],
    )
    rows_list = [np.array([0, 1, 2, 0], dtype=np.int64)]
    is_ext_list = [np.array([False, False, False, True], dtype=np.bool_)]
    smis_list = [[keto, taut_a, other, enol]]

    cf_inf._METRIC_KEY_CACHE.clear()
    eager_keys = cf_inf._decode_row_keys_batch(rows_list, is_ext_list, smis_list, assets, workers=1)

    cf_inf._METRIC_KEY_CACHE.clear()
    lazy_keys, lazy_exact, lazy_skels = cf_inf._decode_row_keys_lazy(
        rows_list, is_ext_list, smis_list, assets, eager=False, workers=1
    )
    assert lazy_exact[0][0] is True
    assert lazy_exact[0][3] is True
    assert lazy_keys[0][0] == eager_keys[0][0]
    assert lazy_keys[0][3] == eager_keys[0][3]
    assert lazy_exact[0][1] is False
    assert lazy_exact[0][2] is False
    assert lazy_keys[0][1].startswith("__row_")

    cf_inf._materialize_by_target_skels(
        {0: {int(skeleton_digest(taut_b))}},
        smis_list,
        lazy_keys,
        lazy_exact,
        lazy_skels,
        workers=1,
    )
    assert lazy_exact[0][1] is True
    assert lazy_keys[0][1] == eager_keys[0][1]
    assert lazy_exact[0][2] is False

    cf_inf._materialize_cand_keys([(0, 2)], smis_list, lazy_keys, lazy_exact, workers=1)
    assert lazy_exact[0][2] is True
    assert lazy_keys[0] == eager_keys[0]


def test_bag_ensemble_shared_mol_packing_parity() -> None:
    torch.manual_seed(0)
    cfg0 = BagConfig(
        n_adducts=2,
        d_model=32,
        n_heads=2,
        n_layers=1,
        d_embed=32,
        cross_layers=1,
        cross_heads=2,
        fragment_cuts=0,
        balanced_cross_pool=False,
        bits=False,
        formula=False,
        use_ret=True,
    )
    cfg1 = BagConfig(
        n_adducts=2,
        d_model=32,
        n_heads=2,
        n_layers=1,
        d_embed=32,
        cross_layers=1,
        cross_heads=2,
        fragment_cuts=0,
        balanced_cross_pool=True,
        bits=False,
        formula=False,
        use_ret=True,
    )
    m0 = BagModel(cfg0).eval()
    m1 = BagModel(cfg1).eval()
    m1.load_state_dict(m0.state_dict())

    assert bag_serve._cross_mol_pack_key(m0) == bag_serve._cross_mol_pack_key(m1)
    assert bag_serve._cross_pack_key(m0) != bag_serve._cross_pack_key(m1)

    df = pl.DataFrame(
        {
            "molecule_id": ["m0", "m0"],
            "precursor_mz": [181.0709, 181.0709],
            "adduct": ["[M+H]+", "[M+H]+"],
            "ionization_mode": ["positive", "positive"],
            "collision_energy_ev": [[20.0], [40.0]],
            "ms2_mzs": [[70.05, 110.08, 150.10], [70.05, 95.06, 130.09]],
            "ms2_normalized_intensities": [[0.4, 1.0, 0.7], [0.9, 0.5, 1.0]],
        }
    )
    spectra, _neu, _mids, scan_groups = bag_serve._pack_test_spectra(df, ["[M+H]+", "[M-H]-"])
    scans = np.full((1, 7), -1, dtype=np.int32)
    scans[0, : len(scan_groups[0])] = scan_groups[0]
    mass = np.array([180.0636], dtype=np.float64)

    class _DummyMols:
        def __init__(self) -> None:
            from casmi.core.molgraph import encode as encode_graph
            from casmi.models.inverse.fingerprint import fingerprint

            smis = ["CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "OC(=O)c1ccccc1O"]
            self.n = len(smis)
            self._fps = [fingerprint(s) for s in smis]
            self._gs = [np.asarray(encode_graph(s), np.uint8) for s in smis]
            self._forms = np.zeros((len(smis), 16), dtype=np.int16)
            self._forms[:, 0] = [9, 8, 7]
            self._masses = np.array([180.0636, 180.0636, 180.0636], dtype=np.float64)
            self._morg = np.zeros((len(smis), 32), dtype=np.uint64)

        def prefetch(self, *args, **kwargs) -> None:
            return None

        def formula(self, ids: np.ndarray) -> np.ndarray:
            return self._forms[np.asarray(ids, dtype=np.int64)]

        def mass(self, ids: np.ndarray) -> np.ndarray:
            return self._masses[np.asarray(ids, dtype=np.int64)]

        def morgan(self, ids: np.ndarray) -> np.ndarray:
            return self._morg[np.asarray(ids, dtype=np.int64)]

        def fingerprints(self, ids: np.ndarray):
            ids = np.asarray(ids, dtype=np.int64)
            ip = [np.asarray(self._fps[i][0], np.uint16) for i in ids.tolist()]
            vp = [np.asarray(self._fps[i][1], np.uint8) for i in ids.tolist()]
            off = np.r_[0, np.cumsum([len(x) for x in ip])]
            return off, np.concatenate(ip), np.concatenate(vp)

        def graphs(self, ids: np.ndarray):
            ids = np.asarray(ids, dtype=np.int64)
            gp = [self._gs[i] for i in ids.tolist()]
            off = np.r_[0, np.cumsum([len(x) for x in gp])]
            return np.concatenate(gp), off

    mols = _DummyMols()
    dev = torch.device("cpu")
    e0 = bag_serve.ServeEngine(m0, mols, spectra, dev, eval_units=4, eval_rows=2, cross_units=2, cross_mols=8, cross_graph_rows=16)
    e1 = bag_serve.ServeEngine(m1, mols, spectra, dev, eval_units=4, eval_rows=2, cross_units=2, cross_mols=8, cross_graph_rows=16)
    try:
        cands = [np.array([0, 1, 2], dtype=np.int64)]
        p0_aux = e0._pack_cross_items(scans, mass, cands, return_aux=True)
        p1_fresh = e1._pack_cross_items(scans, mass, cands, return_aux=False)
        x1_fresh = e1.score_cross_packed(m1, p1_fresh, [3])[0]
        assert e1._repack_cross_units_inplace(p0_aux[0][1], p0_aux[0][5]) is True
        x1_repacked = e1.score_cross_packed(m1, p0_aux, [3])[0]
        np.testing.assert_array_equal(p0_aux[0][1], p1_fresh[0][1])
        np.testing.assert_allclose(x1_repacked, x1_fresh, atol=0.0, rtol=0.0)
    finally:
        e0.close()
        e1.close()


def test_rdkit_worker_chunks_match_chem_and_analog_bit_exact() -> None:
    from casmi.core._rdkit_workers import canon_ik_worker_chunk, metric_keys_worker_chunk

    smis = [
        "C[C@H](N)C(=O)O",
        "C[C@@H](N)C(=O)O",
        "C/C=C/C(=O)O",
        "C/C=C\\C(=O)O",
        "CC(=O)CC(=O)C",
        "CC(O)=CC(=O)C",
        "Oc1ccc(C=O)cc1",
        "",
        "not_a_smiles",
    ]
    ref_mks = [metric_key(s) or s if s else "" for s in smis]
    got_mks = metric_keys_worker_chunk(smis)
    assert got_mks == ref_mks
    assert got_mks[0] == got_mks[1]
    assert got_mks[2] == got_mks[3]

    pairs = [(f"RAWKEY{i:08d}", s) for i, s in enumerate(smis)]
    ref_canon = analog_engine._canon_ik_chunk(pairs)
    got_canon = canon_ik_worker_chunk(pairs)
    assert got_canon == ref_canon


def test_isophys_skel_guard_zero_skel_computes_exact_key(monkeypatch) -> None:
    smi = "CC(=O)Oc1ccccc1C(=O)O"
    sk = int(skeleton_digest(smi))
    dummy_idx = SimpleNamespace(
        skel=np.array([0], dtype=np.uint64),
        to_gpu_tables=lambda dev: {},
    )
    monkeypatch.setattr(
        iso_score,
        "smiles_to_fp_u64",
        lambda smis, **kw: (np.zeros((len(smis), 32), dtype=np.uint64), np.ones(len(smis), dtype=np.float32)),
    )
    monkeypatch.setattr(
        iso_score,
        "retrieve_analogs_for_smiles",
        lambda idx, smis, pol, **kw: (
            np.zeros((len(smis), 1), dtype=np.int64),
            np.ones((len(smis), 1), dtype=np.float32),
        ),
    )
    lookup, _ = iso_score._prepare_eval_analog_lookup(
        dummy_idx,
        [[smi]],
        torch.device("cpu"),
        cand_keys_map={},
        cand_skels_map={smi: sk},
        analog_gpu_tables={},
        workers=1,
    )
    assert lookup is not None
    assert lookup[smi][4] != 0


def test_repack_cross_units_inplace_restores_on_fit_failure(monkeypatch) -> None:
    torch.manual_seed(0)
    cfg = BagConfig(
        n_adducts=2,
        d_model=32,
        n_heads=2,
        n_layers=1,
        d_embed=32,
        cross_layers=1,
        cross_heads=2,
        fragment_cuts=0,
        balanced_cross_pool=False,
        bits=False,
        formula=False,
        use_ret=True,
    )
    m = BagModel(cfg).eval()
    df = pl.DataFrame(
        {
            "molecule_id": ["m0"],
            "precursor_mz": [181.0709],
            "adduct": ["[M+H]+"],
            "ionization_mode": ["positive"],
            "collision_energy_ev": [[20.0]],
            "ms2_mzs": [[70.05, 110.08]],
            "ms2_normalized_intensities": [[0.4, 1.0]],
        }
    )
    spectra, _neu, _mids, scan_groups = bag_serve._pack_test_spectra(df, ["[M+H]+", "[M-H]-"])
    scans = np.full((1, 7), -1, dtype=np.int32)
    scans[0, 0] = scan_groups[0][0]
    mass = np.array([180.0636], dtype=np.float64)

    class _MinMols:
        n = 1

        def prefetch(self, *args, **kwargs) -> None:
            return None

        def formula(self, ids: np.ndarray) -> np.ndarray:
            return np.zeros((len(ids), 16), dtype=np.int16)

        def morgan(self, ids: np.ndarray) -> np.ndarray:
            return np.zeros((len(ids), 32), dtype=np.uint64)

        def fingerprints(self, ids: np.ndarray):
            from casmi.models.inverse.fingerprint import fingerprint

            fi, fv = fingerprint("CC(=O)Oc1ccccc1C(=O)O")
            return np.array([0, len(fi)], dtype=np.int64), np.asarray(fi, np.uint16), np.asarray(fv, np.uint8)

        def graphs(self, ids: np.ndarray):
            from casmi.core.molgraph import encode as encode_graph

            g = np.asarray(encode_graph("CC(=O)Oc1ccccc1C(=O)O"), np.uint8)
            return g, np.array([0, len(g)], dtype=np.int64)

    eng = bag_serve.ServeEngine(
        m, _MinMols(), spectra, torch.device("cpu"), eval_units=4, eval_rows=2, cross_units=2, cross_mols=8, cross_graph_rows=16
    )
    try:
        packed = eng._pack_cross_items(scans, mass, [np.array([0], dtype=np.int64)], return_aux=True)
        buf = packed[0][1]
        aux = packed[0][5]
        before = buf.copy()
        monkeypatch.setattr(bag_serve, "units", lambda *args, **kwargs: {"fit": np.array([False], dtype=np.bool_)})
        assert eng._repack_cross_units_inplace(buf, aux) is False
        np.testing.assert_array_equal(buf, before)
    finally:
        eng.close()


def test_open_peak_mmap_handles_oserror_in_valid(tmp_path: Path, monkeypatch) -> None:
    pq_path = tmp_path / "err_spectra.parquet"
    pl.DataFrame(
        {"mzs": [[100.0]], "intensities": [[1.0]]},
        schema={"mzs": pl.List(pl.Float64), "intensities": pl.List(pl.Float64)},
    ).write_parquet(pq_path)
    c1_gate._PEAK_MMAP_CACHE.clear()

    def _boom(*args, **kwargs):
        raise PermissionError("unreadable cache dir")

    monkeypatch.setattr(c1_gate, "_peak_mmap_valid", _boom)
    assert c1_gate.open_peak_mmap(pq_path, "mzs", "intensities", allow_build=False) is None


def test_c1_symmetric_m_ion_lookup(tmp_path: Path) -> None:
    from casmi.core.chem import PROTON

    train_pq = tmp_path / "train_sym.parquet"
    nm_pos = c1_gate.formula_mass("C9H8O4")
    pmz_pos = nm_pos + PROTON
    nm_neg = c1_gate.formula_mass("C7H6O3")
    pmz_neg = nm_neg - PROTON
    pl.DataFrame(
        [
            {
                "inchikey14": "BSYNRYMUTXBXSQ",
                "normalized_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "molecular_formula": "C9H8O4",
                "precursor_mz": pmz_pos,
                "ionization_mode": "positive",
                "adduct": "[M+H]+",
                "ms2_mzs": [121.028, 138.031, 163.039],
                "ms2_normalized_intensities": [0.8, 1.0, 0.5],
            },
            {
                "inchikey14": "YGSDEFSMJLZEOE",
                "normalized_smiles": "OC(=O)c1ccccc1O",
                "molecular_formula": "C7H6O3",
                "precursor_mz": pmz_neg,
                "ionization_mode": "negative",
                "adduct": "[M-H]-",
                "ms2_mzs": [65.039, 93.034, 137.024],
                "ms2_normalized_intensities": [0.4, 1.0, 0.9],
            },
        ]
    ).write_parquet(train_pq)
    lib = c1_gate.LibraryIndex(train_pq)

    assert c1_gate._is_m_ion_alias_pair("[M]+", "[M+H]+")
    assert c1_gate._is_m_ion_alias_pair("[M+H]+", "[M]+")
    assert c1_gate._is_m_ion_alias_pair("[M]-", "[M-H]-")
    assert c1_gate._is_m_ion_alias_pair("[M-H]-", "[M]-")

    cands_pos = lib.candidates(
        pmz_pos, 1, False, precursor_mz=pmz_pos, include_m_ion=True, query_adduct="[M]+"
    )
    assert 0 in cands_pos.tolist()
    cands_neg = lib.candidates(
        pmz_neg, -1, False, precursor_mz=pmz_neg, include_m_ion=True, query_adduct="[M]-"
    )
    assert 1 in cands_neg.tolist()

    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "q_pos",
                "precursor_mz": pmz_pos,
                "adduct": "[M]+",
                "ionization_mode": "positive",
                "ms2_mzs": [121.028, 138.031, 163.039],
                "ms2_normalized_intensities": [0.8, 1.0, 0.5],
            },
            {
                "molecule_id": "q_neg",
                "precursor_mz": pmz_neg,
                "adduct": "[M]-",
                "ionization_mode": "negative",
                "ms2_mzs": [65.039, 93.034, 137.024],
                "ms2_normalized_intensities": [0.4, 1.0, 0.9],
            },
        ]
    )
    hits = c1_gate.search_library(q_df, lib, hidden_electron_shift=False, rank_mode="v2")
    assert len(hits.get("q_pos", [])) >= 1
    assert hits["q_pos"][0]["key"] == "BSYNRYMUTXBXSQ"
    assert hits["q_pos"][0]["same_adduct"] == 1.0
    assert hits["q_pos"][0]["pmz_err_ppm"] < 1.0
    assert len(hits.get("q_neg", [])) >= 1
    assert hits["q_neg"][0]["key"] == "YGSDEFSMJLZEOE"
    assert hits["q_neg"][0]["same_adduct"] == 1.0
    assert hits["q_neg"][0]["pmz_err_ppm"] < 1.0


def test_analog_index_deadline_skips_write_even_with_cache_dir(tmp_path: Path, monkeypatch) -> None:
    train_pq = tmp_path / "train_dl.parquet"
    smi = "CC(=O)Oc1ccccc1C(=O)O"
    mk_s = str(metric_key(smi))
    pl.DataFrame(
        [
            {
                "normalized_smiles": smi,
                "inchikey": f"{mk_s}-UHFFFAOYSA-N",
                "inchikey14": mk_s,
                "ionization_mode": "positive",
                "adduct": "[M+H]+",
                "precursor_mz": 181.05,
                "exact_mass": 180.042,
                "ms2_mzs": [121.028, 138.031],
                "ms2_normalized_intensities": [0.8, 1.0],
                "num_peaks": 2,
                "fold": 0,
                "collision_energy_ev": [20.0],
                "instrument_type": "Orbitrap",
            }
        ]
    ).write_parquet(train_pq)
    cache_dir = tmp_path / "analog_index_v5.mmap"
    monkeypatch.setenv("CASMI_DEADLINE_EPOCH", "9999999999")
    analog_engine.AnalogIndex(train_pq, device="cpu", use_own_map=False, cache_dir=cache_dir)
    assert not cache_dir.exists()
