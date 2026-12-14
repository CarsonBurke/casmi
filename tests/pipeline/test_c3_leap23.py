from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from casmi.core.chem import ELEMENT_MASSES, PROTON, formula_vector, metric_key, parse_formula
from casmi.core.isotopes import DM_C13, DM_CL37, theoretical_precursor_isotopes
from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.models.inverse.bag.serve import _pack_test_spectra
from casmi.models.inverse.bag.spectra import MAX_SCANS
from casmi.pipeline.crossfit import analog_edits, c3_online, c3_prior, c3_site_score, pipeline_cfg


def _mk(smi: str) -> str:
    val = metric_key(smi)
    return val.decode("utf-8") if isinstance(val, bytes) else str(val)


def _load_eval_script():
    name = "eval_c3_online_bench_f0"
    if name in sys.modules:
        return sys.modules[name]
    repo = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(name, repo / "scripts/crossfit/eval_c3_online_bench_f0.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_formula_selection_uses_mass_term_group_size_and_precursor_isotopes() -> None:
    f_exact = formula_vector(parse_formula("C19H20O2"))
    f_off = formula_vector(parse_formula("C16H24O2S"))
    m_exact = float(f_exact.astype(np.float64) @ ELEMENT_MASSES)
    m_off = float(f_off.astype(np.float64) @ ELEMENT_MASSES)
    qm = m_exact

    class _StubFormulaMod:
        def loglik(self, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
            c_cnt = f[..., 0].float()
            return torch.where(c_cnt == 16.0, torch.full_like(c_cnt, 0.4), torch.zeros_like(c_cnt))

    class _StubMassModel:
        def mass_term(self, ppm: torch.Tensor) -> torch.Tensor:
            return -0.05 * ppm.float().square()

    masses = np.array([m_exact, m_off], dtype=np.float64)
    ord_m = np.argsort(masses)
    forms = np.vstack([f_exact, f_off]).astype(np.int16)
    f_u = torch.zeros(4, dtype=torch.float32)

    sel_no_mass, _ = c3_online._select_candidate_formulas(
        qm,
        f_u,
        _StubFormulaMod(),
        1.0,
        masses[ord_m],
        ord_m,
        forms,
        [],
        torch.device("cpu"),
        top_k=2,
        allow_decomp=False,
    )
    assert np.array_equal(sel_no_mass[0], f_off)

    sel_with_mass, _ = c3_online._select_candidate_formulas(
        qm,
        f_u,
        _StubFormulaMod(),
        1.0,
        masses[ord_m],
        ord_m,
        forms,
        [],
        torch.device("cpu"),
        top_k=2,
        mass_model=_StubMassModel(),
        allow_decomp=False,
    )
    assert np.array_equal(sel_with_mass[0], f_exact)

    f_small_grp = formula_vector(parse_formula("C19H20O2"))
    f_big_grp = formula_vector(parse_formula("C16H24O2S"))
    m_s = float(f_small_grp.astype(np.float64) @ ELEMENT_MASSES)
    m_b = float(f_big_grp.astype(np.float64) @ ELEMENT_MASSES)
    qm_mid = 0.5 * (m_s + m_b)
    ms2 = np.array([m_s, m_b], dtype=np.float64)
    ord2 = np.argsort(ms2)
    fs2 = np.vstack([f_small_grp, f_big_grp]).astype(np.int16)
    gsz = np.array([1.0, 5000.0], dtype=np.float64)
    sel_grp, _ = c3_online._select_candidate_formulas(
        qm_mid,
        None,
        None,
        0.0,
        ms2[ord2],
        ord2,
        fs2,
        [],
        torch.device("cpu"),
        top_k=2,
        group_size=gsz,
        allow_decomp=False,
    )
    assert np.array_equal(sel_grp[0], f_big_grp)

    f_cl = formula_vector(parse_formula("C10H13ClO"))
    f_no_cl = formula_vector(parse_formula("C11H16O2"))
    m_cl = float(f_cl.astype(np.float64) @ ELEMENT_MASSES)
    r1, r2_c13, r2_heavy = theoretical_precursor_isotopes(f_cl, adduct="[M+H]+")
    pmz = m_cl + PROTON
    scan_cl = {
        "precursor_mz": pmz,
        "adduct": "[M+H]+",
        "mz": np.array([pmz, pmz + DM_C13, pmz + DM_CL37, pmz + 2.0 * DM_C13], dtype=np.float64),
        "intensity": np.array([1.0, float(r1), float(r2_heavy), float(r2_c13)], dtype=np.float32),
    }
    ms3 = np.array([m_cl, m_cl], dtype=np.float64)
    fs3 = np.vstack([f_no_cl, f_cl]).astype(np.int16)
    sel_iso, _ = c3_online._select_candidate_formulas(
        m_cl,
        None,
        None,
        0.0,
        ms3,
        np.array([0, 1], dtype=np.int64),
        fs3,
        [],
        torch.device("cpu"),
        top_k=2,
        q_scans=[scan_cl],
        allow_decomp=False,
    )
    assert np.array_equal(sel_iso[0], f_cl)


def test_formula_selection_cap_256_preserves_guided_and_chnops_mass_decomp_fallback() -> None:
    guided_smi = "COc1ccc(C=O)cc1"
    guided_fv = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(guided_smi))))
    qm = float(guided_fv.astype(np.float64) @ ELEMENT_MASSES)
    masses = np.linspace(qm - 0.008, qm + 0.008, 400, dtype=np.float64)
    forms = np.zeros((400, 16), dtype=np.int16)
    forms[:, 0] = np.arange(1, 401, dtype=np.int16)
    forms[:, 3] = 1
    sel_cap, _ = c3_online._select_candidate_formulas(
        qm,
        None,
        None,
        0.0,
        masses,
        np.arange(400, dtype=np.int64),
        forms,
        [guided_smi],
        torch.device("cpu"),
        top_k=300,
        allow_decomp=False,
    )
    assert any(np.array_equal(row, guided_fv) for row in sel_cap)

    for fstr in ("C46H63N11O12", "C47H76N8O20S"):
        target_fv = formula_vector(parse_formula(fstr))
        exact_m = float(target_fv.astype(np.float64) @ ELEMENT_MASSES)
        qm_err = exact_m * (1.0 + 3e-6)

        class _TargetFormulaMod:
            def __init__(self, target: np.ndarray) -> None:
                self._target = target.astype(np.float32)

            def loglik(self, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
                t = torch.from_numpy(self._target).to(f.device)
                return -(f.float() - t).abs().sum(dim=-1)

        class _MassModel:
            def mass_term(self, ppm: torch.Tensor) -> torch.Tensor:
                return -0.02 * ppm.float().square()

        t_mod = _TargetFormulaMod(target_fv)
        t0 = time.perf_counter()
        decomp = c3_online.decompose_mass_chnops(
            qm_err,
            max(0.010, 12e-6 * qm_err),
            max_out=32,
            formula_u=torch.zeros(4, dtype=torch.float32),
            formula_mod=t_mod,
            formula_w=1.0,
            mass_model=_MassModel(),
            device=torch.device("cpu"),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert 1 <= len(decomp) <= 32
        assert elapsed_ms < 250.0
        assert any(np.array_equal(row, target_fv) for row in decomp)

        sel_high, _ = c3_online._select_candidate_formulas(
            qm_err,
            torch.zeros(4, dtype=torch.float32),
            t_mod,
            1.0,
            np.zeros(0, dtype=np.float64),
            None,
            np.zeros((0, 16), dtype=np.int16),
            [],
            torch.device("cpu"),
            top_k=6,
            mass_model=_MassModel(),
        )
        assert np.array_equal(sel_high[0], target_fv)


def test_writer_metadata_pass1_quotas_hygiene_and_rank_bonus() -> None:
    assert pipeline_cfg.PipelineConfig().c3_max_iso_cands == 96
    dummy_assets = SimpleNamespace(device=torch.device("cpu"))
    assert c3_online.OnlineC3Engine(dummy_assets, use_pubchem=False, use_coco=False).max_iso_cands == 96

    norm = c3_online._normalize_extra_candidates(
        [
            {"smiles": "CCO", "route": "c3_writer", "pms3": 0.0, "writer_logp": -3.2, "writer_count": 5},
            {"smiles": "CCCO", "route": "c3_writer", "logp": -4.1, "count": 2},
            "CCCCO",
            ("CCCCCO", "c3_writer", 0.0, -5.0, 4),
        ]
    )
    assert norm[0] == ("CCO", "c3_writer", 0.0, -3.2, 5)
    assert norm[1] == ("CCCO", "c3_writer", 0.0, -4.1, 2)
    assert norm[2] == ("CCCCO", "extra", 0.0, None, 0)
    assert norm[3] == ("CCCCCO", "c3_writer", 0.0, -5.0, 4)

    prefixes = [
        "c3_writer",
        "pms3:a",
        "pc1:a",
        "pc2:a+b",
        "spec:a",
        "dcouple:a",
        "couple:a",
        "exchange:a",
        "coco:a",
        "wref:move:methyl",
    ]
    routes = [p for p in prefixes for _ in range(30)]
    scores = np.zeros(len(routes), dtype=np.float64)
    scores[60:90] = np.linspace(20.0, 10.0, 30)
    scores[0:30] = np.linspace(-10.0, -20.0, 30)
    scores[30:60] = np.linspace(-10.0, -20.0, 30)

    sel96 = c3_site_score.select_stratified_topk(scores, routes, max_gen=96, min_per_group=28)
    assert len(sel96) == 96
    n_wr96 = sum(1 for i in sel96.tolist() if c3_site_score.route_group(routes[i]) == "c3_writer")
    n_pm96 = sum(1 for i in sel96.tolist() if c3_site_score.route_group(routes[i]) == "pms3")
    assert n_wr96 == 24
    assert n_pm96 == 20

    sel48 = c3_site_score.select_stratified_topk(scores, routes, max_gen=48, min_per_group=16)
    assert len(sel48) == 48
    n_wr48 = sum(1 for i in sel48.tolist() if c3_site_score.route_group(routes[i]) == "c3_writer")
    n_pm48 = sum(1 for i in sel48.tolist() if c3_site_score.route_group(routes[i]) == "pms3")
    assert n_wr48 == 16
    assert n_pm48 == 10

    clean_top = "Cc1ccc(O)cc1"
    clean_low = "Cc1cccc(O)c1"
    bad_perox = "Cc1ccc(OO)cc1"
    bad_bredt = "C1=C2CCC1CC2"

    def _extra_fn(_bag_ctx: dict, _seeds_ctx: dict) -> list[dict]:
        return [
            {"smiles": bad_perox, "route": "c3_writer", "writer_logp": -1.0, "writer_count": 3},
            {"smiles": bad_bredt, "route": "c3_writer", "writer_logp": -1.0, "writer_count": 3},
            {"smiles": clean_low, "route": "c3_writer", "writer_logp": -8.0, "writer_count": 1},
            {"smiles": clean_top, "route": "c3_writer", "writer_logp": -1.5, "writer_count": 8},
        ]

    engine = c3_online.OnlineC3Engine(
        dummy_assets,
        use_pubchem=False,
        use_coco=False,
        max_iso_cands=2,
        workers=1,
        extra_candidates_fn=_extra_fn,
    )
    out, _ = engine.generate_and_score(
        ["Q1"],
        {"Q1": []},
        {"Q1": float(Descriptors.ExactMolWt(Chem.MolFromSmiles(clean_top)))},
        cat_top_smis_by_mid={"Q1": []},
        strict=True,
    )
    res_q = out["Q1"]
    assert len(res_q) == 2
    smis_kept = {r["smiles"] for r in res_q}
    assert clean_top in smis_kept
    assert bad_perox not in smis_kept
    assert bad_bredt not in smis_kept
    by_smi = {r["smiles"]: r for r in res_q}
    assert by_smi[clean_top]["writer_count"] == 8
    assert by_smi[clean_top]["writer_logp"] == pytest.approx(-1.5)

    ev = _load_eval_script()
    ranked = ev.rank_c3_candidates(
        [
            {"key": "K_CNT1", "smiles": "CCO", "s1": 1.0, "cross": 0.0, "iso": 1.0, "iso_valid": True, "an": 0.0, "pms3": 0.0, "prior": 0.0, "writer_count": 1},
            {"key": "K_CNT5", "smiles": "CCCO", "s1": 1.0, "cross": 0.0, "iso": 1.0, "iso_valid": True, "an": 0.0, "pms3": 0.0, "prior": 0.0, "writer_count": 5},
        ]
    )
    assert ranked[0]["rank_score"] == pytest.approx(ranked[1]["rank_score"])


def test_c3_prior_relaxes_complex_np_sa_and_penalizes_severe_strain() -> None:
    complex_np = (
        "COC1CCC(OC2C(C)C(C3CCC(C4CCC(C5(C)OC6(OC(CC7OC(O)(C(O)C(=O)O)C(C)C(OC)C7(C)O)"
        "CC(OC)C6C)C(C)C5OC)O4)O3)OC(C)(O)C2C)OC1C"
    )
    limonoid_enol = "CC1(C)OC2CC(=O)OCC23C1=C(O)C(=O)C1(C)C3CCC2(C)C(c3ccoc3)OC(=O)C3OC321"
    tetronic_enol = "COC(=O)C1(Cc2ccc(O)c(CC=C(C)C)c2)OC(=O)C(O)=C1c1ccc(O)cc1"
    synth_high_sa = "Brc1cc(I)c2c(c1)C1(C#N)C3(Cl)C4(F)C(C#N)(C21)C3(Br)C4(Cl)I"
    unconj_enol = "CC=CO"
    anti_bredt = "C1=C2CCC1C2"
    anti_bredt_222 = "C1=C2CCC(CC1)CC2"
    allene = "CC=C=CC"
    tetrahedrane = "C12C3C1C23"
    normal_norbornene = "C1=CC2CCC1C2"
    normal_epoxide_cpr = "CC1OC1C1CC1"
    alpha_pinene = "CC1=CCC2CC1C2(C)C"
    bicyclo222_oct2ene = "C1=CC2CCC1CC2"
    catharanthine = "CCC1=CC2CC3(C1N(C2)CCc1c3[nH]c2ccccc12)C(=O)OC"

    assert c3_prior._has_anti_bredt(Chem.MolFromSmiles(anti_bredt)) is True
    assert c3_prior._has_anti_bredt(Chem.MolFromSmiles(anti_bredt_222)) is True
    assert c3_prior._has_anti_bredt(Chem.MolFromSmiles(alpha_pinene)) is False
    assert c3_prior._has_anti_bredt(Chem.MolFromSmiles(bicyclo222_oct2ene)) is False
    assert c3_prior._has_anti_bredt(Chem.MolFromSmiles(catharanthine)) is False

    smis = [
        complex_np,
        limonoid_enol,
        tetronic_enol,
        synth_high_sa,
        unconj_enol,
        anti_bredt,
        allene,
        tetrahedrane,
        normal_norbornene,
        normal_epoxide_cpr,
        alpha_pinene,
        bicyclo222_oct2ene,
        catharanthine,
        anti_bredt_222,
    ]
    _, nps, hygs = c3_prior.score_chemical_prior(smis, query_np_est=1.0)
    assert nps[0] > 0.3 and hygs[0] == 0.0
    assert hygs[1] == 0.0
    assert hygs[2] == 0.0
    assert nps[3] <= 0.3 and hygs[3] < -0.1
    assert hygs[4] <= -0.75
    assert hygs[5] <= -3.5
    assert hygs[6] <= -3.0
    assert hygs[7] <= -3.5
    assert hygs[8] == 0.0
    assert hygs[9] == 0.0
    assert hygs[10] == 0.0
    assert hygs[11] == 0.0
    assert hygs[12] == 0.0
    assert hygs[13] <= -3.5


def test_round2_writer_edit_refinement_snaps_near_miss_to_exact_truth() -> None:
    assert c3_site_score.route_group("wref:move:methyl") == "c3_writer"
    assert c3_site_score.route_group("wref:switch") == "c3_writer"

    near_miss = "Cc1ccc(O)cc1"
    truth_meta = "Cc1cccc(O)c1"
    truth_k = _mk(truth_meta)
    cat_decoy = "Cc1ccccc1O"
    cat_k = _mk(cat_decoy)
    qm = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(truth_meta)))
    f_c7h8o = formula_vector(parse_formula("C7H8O"))

    assets = SimpleNamespace(
        device=torch.device("cpu"),
        cat=SimpleNamespace(
            group_formula=f_c7h8o[None, :],
            group_mass=np.array([qm], dtype=np.float64),
            group_size=np.array([50.0], dtype=np.float64),
        ),
    )

    def _writer_fn(_bag_ctx: dict, _seeds_ctx: dict) -> list[dict]:
        return [
            {
                "smiles": near_miss,
                "route": "c3_writer",
                "pms3": 0.0,
                "writer_logp": -2.1,
                "writer_count": 4,
            }
        ]

    engine = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        use_coco=False,
        max_iso_cands=32,
        workers=1,
        extra_candidates_fn=_writer_fn,
    )
    out, _ = engine.generate_and_score(
        ["Q_REF"],
        {"Q_REF": []},
        {"Q_REF": qm},
        cat_keys_by_mid={"Q_REF": {cat_k}},
        per_mol_removed_keys={"Q_REF": {truth_k}},
        strict=True,
    )
    cands = out["Q_REF"]
    by_key = {c["key"]: c for c in cands}
    assert truth_k in by_key
    assert by_key[truth_k]["route"].startswith("wref:")
    assert cat_k not in by_key
    n_wref = sum(1 for c in cands if str(c["route"]).startswith("wref:"))
    assert n_wref <= 48


def test_query_fp_probs_passthrough_and_optional_coco_index_leak_safety(tmp_path: Path) -> None:
    torch.manual_seed(17)
    adduct_names = ["[M+H]+", "[M-H]-"]
    bag_cfg = BagConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
        d_embed=16,
        dropout=0.0,
        use_ret=False,
        n_fourier=8,
        n_adducts=len(adduct_names),
        mol_hidden=32,
        graph_d=32,
        graph_layers=1,
        graph_heads=2,
        cross_layers=1,
        cross_heads=2,
        cross_tokens=16,
        fragment_cuts=0,
        bits=True,
        formula=True,
    )
    bag_model = BagModel(bag_cfg).eval()
    target_smi = "Cc1ccc(O)cc1"
    qm = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(target_smi)))
    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_FP",
                "precursor_mz": qm + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [65.039, 77.039, 91.054, 108.057],
                "ms2_normalized_intensities": [0.3, 0.5, 0.8, 1.0],
            }
        ]
    )
    bag_spectra, _neutral, mol_ids_bag, scan_groups = _pack_test_spectra(q_df, adduct_names)
    bag_scans_by_mid: dict[str, np.ndarray] = {}
    for mid_b, grp in zip(mol_ids_bag, scan_groups, strict=True):
        row_s = np.full(MAX_SCANS, -1, dtype=np.int32)
        use = grp[:MAX_SCANS]
        row_s[: len(use)] = use
        bag_scans_by_mid[str(mid_b)] = row_s

    seen_fp_probs: list[np.ndarray | None] = []

    def _spy_writer(bag_ctx: dict, _seeds_ctx: dict) -> list[dict]:
        seen_fp_probs.append(bag_ctx.get("query_fp_probs"))
        return [{"smiles": target_smi, "route": "c3_writer", "writer_logp": -2.0, "writer_count": 2}]

    assets = SimpleNamespace(
        device=torch.device("cpu"),
        bag_model=bag_model,
        isophys_model=None,
        analog_index=None,
        cat=None,
        store_smi=None,
    )
    engine_missing_coco = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        use_coco=True,
        coco_cache_dir=tmp_path / "does_not_exist",
        max_iso_cands=16,
        workers=1,
        extra_candidates_fn=_spy_writer,
    )
    assert engine_missing_coco.coco_index is None
    _, stats_no_coco = engine_missing_coco.generate_and_score(
        ["Q_FP"],
        {"Q_FP": []},
        {"Q_FP": qm},
        bag_spectra=bag_spectra,
        bag_scans_by_mid=bag_scans_by_mid,
        strict=True,
    )
    assert stats_no_coco["has_coco"] is False
    assert len(seen_fp_probs) == 1
    probs = seen_fp_probs[0]
    assert probs is not None
    assert probs.dtype == np.float32
    assert probs.ndim == 1 and probs.shape[0] == bag_model.n_bits
    assert bool(np.all(np.isfinite(probs)))
    assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0

    blocked_seed = "Oc1ccccc1"
    blocked_k = _mk(blocked_seed)
    allowed_seed = "Cc1ccccc1"
    allowed_k = _mk(allowed_seed)
    edit_me = next(e for e in analog_edits.ALL_EDITS if e.name == "attach:methyl")
    edit_oh = next(e for e in analog_edits.ALL_EDITS if e.name == "attach:hydroxyl")

    seen_coco_q: list[torch.Tensor] = []

    class _StubCocoIndex:
        words = np.zeros((2, bag_model.n_bits // 64), dtype=np.int64)
        released = False

        def select_guided_parents(self, q_nm, bit_q, *args, exclude_ik14s=None, **kwargs):
            seen_coco_q.append(bit_q.detach().cpu().clone())
            return [
                (blocked_seed, "ALIAS_NOT_IN_EXCL", edit_me, 10.0, 5.0, 0.0),
                (allowed_seed, allowed_k, edit_oh, 8.0, 4.0, 0.0),
            ]

        def release_gpu(self) -> None:
            self.released = True

    stub_coco = _StubCocoIndex()
    engine_coco = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        coco_index=stub_coco,
        max_iso_cands=32,
        workers=1,
    )
    out_coco, stats_coco = engine_coco.generate_and_score(
        ["Q_FP"],
        {"Q_FP": []},
        {"Q_FP": qm},
        bag_spectra=bag_spectra,
        bag_scans_by_mid=bag_scans_by_mid,
        removed_keys={blocked_k},
        strict=True,
    )
    assert stats_coco["has_coco"] is True
    assert stub_coco.released is True
    assert len(seen_coco_q) == 1
    assert float(torch.linalg.vector_norm(seen_coco_q[0])) == pytest.approx(1.0, abs=1e-4)
    coco_routes = [c for c in out_coco.get("Q_FP", []) if str(c["route"]).startswith("coco:")]
    assert len(coco_routes) > 0
    assert all(c["route"] == "coco:attach:hydroxyl" for c in coco_routes)


def test_refine_writer_candidates_large_existing_smis_and_l2_normalized_q_m2() -> None:
    existing_500 = {f"C{'C' * (i // 25)}c1ccc(C{'C' * (i % 25)}O)cc1" for i in range(500)}
    assert len(existing_500) == 500

    seed_a = "Cc1ccc(O)cc1"
    seed_b = "Cc1ccc(F)cc1"
    seed_c = "Cc1ccc(Cl)cc1"
    seed_d = "Cc1ccc(N)cc1"
    extra_items = [
        (seed_a, "c3_writer", 0.0, -2.0, 5),
        (seed_b, "c3_writer", 0.0, -2.1, 4),
        (seed_c, "c3_writer", 0.0, -2.2, 3),
        (seed_d, "c3_writer", 0.0, -2.3, 2),
    ]
    refined = c3_online._refine_writer_candidates(
        extra_items,
        None,
        [],
        existing_500,
        set(),
        [],
        max_ref_seeds=4,
        max_ref_cands=48,
        time_budget_s=0.10,
    )
    ref_smis = {s for s, _ in refined}
    assert any("F" in s for s in ref_smis)
    assert any("Cl" in s for s in ref_smis)
    assert any("N" in s for s in ref_smis)

    low_seed = "Cc1ccc(F)cc1"
    high_seed = "Cc1ccc(Cl)cc1"
    low_bits = c3_online._M2_GEN.GetFingerprintAsNumPy(Chem.MolFromSmiles(low_seed)).astype(np.float32)
    huge_q_m2 = low_bits * 150.0
    refined_norm = c3_online._refine_writer_candidates(
        [
            (low_seed, "c3_writer", 0.0, -5.0, 1),
            (high_seed, "c3_writer", 0.0, -1.0, 20),
        ],
        huge_q_m2,
        [],
        set(),
        set(),
        [],
        max_ref_seeds=1,
        max_ref_cands=8,
        time_budget_s=0.05,
    )
    assert len(refined_norm) > 0
    assert all("Cl" in s for s, _ in refined_norm)


def test_bag_model_cfg_formula_false_and_bits_false_guards_and_iso_cap() -> None:
    adduct_names = ["[M+H]+", "[M-H]-"]
    target_smi = "Cc1ccc(O)cc1"
    qm = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(target_smi)))
    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_CFG",
                "precursor_mz": qm + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [65.039, 77.039, 91.054, 108.057],
                "ms2_normalized_intensities": [0.3, 0.5, 0.8, 1.0],
            }
        ]
    )
    bag_spectra, _neutral, mol_ids_bag, scan_groups = _pack_test_spectra(q_df, adduct_names)
    bag_scans_by_mid: dict[str, np.ndarray] = {}
    for mid_b, grp in zip(mol_ids_bag, scan_groups, strict=True):
        row_s = np.full(MAX_SCANS, -1, dtype=np.int32)
        use = grp[:MAX_SCANS]
        row_s[: len(use)] = use
        bag_scans_by_mid[str(mid_b)] = row_s

    for formula_flag, bits_flag, ret_flag in ((False, True, False), (True, False, True)):
        torch.manual_seed(23)
        cfg = BagConfig(
            d_model=32,
            n_layers=1,
            n_heads=2,
            ffn_mult=2,
            d_embed=16,
            dropout=0.0,
            use_ret=ret_flag,
            n_fourier=8,
            n_adducts=len(adduct_names),
            mol_hidden=32,
            graph_d=32,
            graph_layers=1,
            graph_heads=2,
            cross_layers=1,
            cross_heads=2,
            cross_tokens=16,
            fragment_cuts=0,
            bits=bits_flag,
            formula=formula_flag,
        )
        bm = BagModel(cfg).eval()
        assets = SimpleNamespace(
            device=torch.device("cpu"),
            bag_model=bm,
            isophys_model=None,
            analog_index=None,
            cat=SimpleNamespace(
                group_formula=formula_vector(parse_formula("C7H8O"))[None, :],
                group_mass=np.array([qm], dtype=np.float64),
                group_size=np.array([10.0], dtype=np.float64),
            ),
            store_smi=None,
        )
        engine = c3_online.OnlineC3Engine(
            assets,
            use_pubchem=False,
            use_coco=False,
            max_iso_cands=16,
            workers=1,
            extra_candidates_fn=lambda _b, _s: [{"smiles": target_smi, "route": "c3_writer", "writer_count": 2}],
        )
        out, _ = engine.generate_and_score(
            ["Q_CFG"],
            {"Q_CFG": []},
            {"Q_CFG": qm},
            bag_spectra=bag_spectra,
            bag_scans_by_mid=bag_scans_by_mid,
            strict=True,
        )
        assert "Q_CFG" in out and len(out["Q_CFG"]) >= 1

    f_cl = formula_vector(parse_formula("C10H13ClO"))
    f_no_cl = formula_vector(parse_formula("C11H16O2"))
    m_cl = float(f_cl.astype(np.float64) @ ELEMENT_MASSES)
    pmz = m_cl + PROTON
    scan_no_m1 = {
        "precursor_mz": pmz,
        "adduct": "[M+H]+",
        "mz": np.array([pmz, pmz + DM_CL37], dtype=np.float64),
        "intensity": np.array([1.0, 0.32], dtype=np.float32),
    }
    obs_no_m1, _ = c3_online._best_query_precursor_isotopes([scan_no_m1])
    assert obs_no_m1 is None

    obs_extreme = np.array([1.0, 0.12, 2.0, 0.0, 0.0, 1.0], dtype=np.float32)
    sc_iso = c3_online._score_formula_candidates(
        m_cl,
        np.vstack([f_no_cl, f_cl]).astype(np.int16),
        np.array([m_cl, m_cl], dtype=np.float64),
        obs_iso=obs_extreme,
        adduct="[M+H]+",
    )
    assert float(sc_iso.min()) >= -3.0 - 1e-6
    assert float(sc_iso.max()) <= 0.0 + 1e-6
