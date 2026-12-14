from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tokenize
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

from casmi.core.chem import PROTON, formula_vector, metric_key, parse_formula
from casmi.pipeline.crossfit import c1_gate, c3_gate, catalogue, lb_calibrate, scorer
from casmi.pipeline.crossfit.inference import InferenceAssets, PredictionResult, predict_dataframe
from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig
from casmi.pipeline.crossfit.serve import _load_smiles_lookup

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, rel_path: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _mk(smi: str) -> str:
    val = metric_key(smi)
    return val.decode("utf-8") if isinstance(val, bytes) else str(val)


def _write_tiny_env(root: Path, smis: list[str], prior_rows: np.ndarray | None = None):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    store = root / "static/casmi-isomers-index"
    cat_dir = root / "static/crossfit/catalogue"
    store.mkdir(parents=True, exist_ok=True)
    cat_dir.mkdir(parents=True, exist_ok=True)

    by_f: dict[tuple[int, ...], list[int]] = {}
    vecs: list[np.ndarray] = []
    masses: list[float] = []
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        assert m is not None
        fv = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(m))).astype(np.int16)
        vecs.append(fv)
        masses.append(float(Descriptors.ExactMolWt(m)))
        by_f.setdefault(tuple(fv.tolist()), []).append(i)

    grouped = sorted(by_f.items(), key=lambda kv: (masses[kv[1][0]], kv[0]))
    ord_rows: list[int] = []
    g_forms: list[np.ndarray] = []
    g_masses: list[float] = []
    g_off = [0]
    for _fk, idxs in grouped:
        ord_rows.extend(idxs)
        g_forms.append(vecs[idxs[0]])
        g_masses.append(masses[idxs[0]])
        g_off.append(len(ord_rows))

    smis_o = [smis[i] for i in ord_rows]
    n = len(smis_o)
    fp_arr = np.vstack(
        [np.packbits(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(np.uint8)).view(np.uint64) for s in smis_o]
    ).astype(np.uint64)
    raw_b = [s.encode("ascii") for s in smis_o]
    np.save(store / "fp.npy", fp_arr)
    np.save(store / "ident.npy", np.arange(n, dtype=np.uint64))
    np.save(store / "group_off.npy", np.asarray(g_off, dtype=np.int64))
    np.save(store / "group_mass.npy", np.asarray(g_masses, dtype=np.float64))
    np.save(store / "group_formula.npy", np.vstack(g_forms).astype(np.int16))
    np.save(store / "smiles_heap.npy", np.frombuffer(b"".join(raw_b), dtype=np.uint8))
    np.save(store / "smiles_off.npy", np.r_[0, np.cumsum([len(x) for x in raw_b])].astype(np.int64))
    (store / "meta.json").write_text(f'{{"build": "tiny", "rows": {n}}}', encoding="utf-8")

    pr = np.zeros((n, len(catalogue.PRIOR)), dtype=np.float16) if prior_rows is None else prior_rows.astype(np.float16)
    np.save(cat_dir / "prior.npy", pr)
    np.save(cat_dir / "ext_fp.npy", np.zeros((0, 32), dtype=np.uint64))
    np.save(cat_dir / "ext_formula.npy", np.zeros((0, 16), dtype=np.int16))
    np.save(cat_dir / "ext_mass.npy", np.zeros((0,), dtype=np.float64))
    np.save(cat_dir / "ext_ok.npy", np.zeros((0,), dtype=bool))
    pl.DataFrame(
        {"metric_key": [], "ik14": [], "smiles": [], "formula": [], "charge": [], "primary_source": []},
        schema={
            "metric_key": pl.String,
            "ik14": pl.String,
            "smiles": pl.String,
            "formula": pl.String,
            "charge": pl.Int64,
            "primary_source": pl.String,
        },
    ).write_parquet(cat_dir / "ext.parquet")
    (cat_dir / "manifest.json").write_text(
        json.dumps(
            {
                "store_build": "tiny",
                "store_rows": n,
                "extension_rows": 0,
                "prior": list(catalogue.PRIOR),
            }
        ),
        encoding="utf-8",
    )

    bundle = root / "bundle"
    art = bundle / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(11)
    sc_cfg = scorer.Config(width=32, layers=1, heads=2, embed=16, candidate_width=32, frequencies=8, dropout=0.0)
    sc_model = scorer.Scorer(sc_cfg)
    torch.save(
        {
            "config": sc_model.describe(),
            "model": sc_model.state_dict(),
            "adduct_vocab": {"[M+H]+": 6, "[M-H]-": 19},
            "prior_names": list(catalogue.PRIOR),
            "prior": scorer.Prior(len(catalogue.PRIOR)).state_dict(),
        },
        art / "scorer.pt",
    )
    return bundle, root / "static", store, cat_dir


def test_predict_dataframe_c3_oof_roundtrip_parity_and_default_noop(tmp_path: Path, monkeypatch) -> None:
    eval_mod = _load_script("eval_unified_bundle_oof_test", "scripts/crossfit/eval_unified_bundle.py")
    fit_mod = _load_script("fit_c3_gate_v2_oof_test", "scripts/crossfit/fit_c3_gate_v2.py")

    cat_smis = ["CCCO", "CC(C)O", "CCOC"]
    novel_a = "CCCCO"
    novel_b = "CC(C)CO"
    novel_a_key = _mk(novel_a)
    novel_b_key = _mk(novel_b)
    bundle, static, _, _ = _write_tiny_env(tmp_path, cat_smis)
    (bundle / "artifacts/isophys.pt").write_bytes(b"stub")

    iso_score_mod = __import__("casmi.models.isophys.score", fromlist=["score"])
    monkeypatch.setattr(
        iso_score_mod,
        "load_isophys_checkpoint",
        lambda path, device, use_ema=True: SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=96)),
    )

    def _spy_iso(model, raw_bags, smis_list, device, **kw):
        out = []
        for bag, smis in zip(raw_bags, smis_list, strict=True):
            mz0 = float(bag[0]["mz"][0]) if len(bag) > 0 and len(bag[0]["mz"]) > 0 else 0.0
            n_s = len(smis)
            if mz0 > 31.0:
                scores = np.array([3.2 if s == "CCCO" else 2.5 for s in smis], dtype=np.float32)
                ll_gen = np.array([1.6 if s == "CCCO" else 0.4 for s in smis], dtype=np.float32)
                valid = np.ones(n_s, dtype=np.bool_)
            elif mz0 > 29.5:
                scores = np.array([2.8 if s == "CC(C)O" else 2.1 for s in smis], dtype=np.float32)
                ll_gen = np.array([1.2 if s == "CC(C)O" else 0.1 for s in smis], dtype=np.float32)
                valid = np.ones(n_s, dtype=np.bool_)
            else:
                scores = np.array(
                    [3.5 if s == novel_a else (1.0 if s == novel_b else 2.4) for s in smis],
                    dtype=np.float32,
                )
                ll_gen = np.array(
                    [1.9 if s == novel_a else (0.5 if s == novel_b else -1.2) for s in smis],
                    dtype=np.float32,
                )
                valid = np.array([s != novel_b for s in smis], dtype=np.bool_)
            out.append({"score": scores, "ll_gen": ll_gen, "valid": valid})
        return out

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _spy_iso)

    gate_params = c3_gate.BayesianInterleaveParams(
        bias=-3.0,
        w_delta_iso=0.5,
        w_c1_prob=12.0,
        w_cat_ll_deficit=1.8,
        w_delta_ll_gen=1.4,
        ll_gen_ref=0.75,
        max_pi=0.88,
        temp_cat=1.0,
        temp_gen=1.0,
    )
    (bundle / "artifacts/c3_gate.json").write_text(
        json.dumps(gate_params.__dict__),
        encoding="utf-8",
    )

    cfg = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=True,
        w_iso=1.0,
        w_bag=0.25,
        alpha_prior=0.1,
        c3_mode="online",
        c3_interleave="bayesian",
        c3_gate_iso_metric="ll_gen",
        c3_gate_ll_gen_max=3.0,
        c3_max_iso_cands=8,
        c3_max_inject=12,
        hidden_electron_shift="false",
    )
    assets = InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
    assert assets.c3_online_engine is not None
    assets.c3_online_engine.extra_candidates_fn = lambda b, s: [
        {"smiles": novel_a, "route": "c3_writer", "pms3": 0.2},
        {"smiles": novel_b, "route": "c3_writer", "pms3": 0.0},
    ]

    prop_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_C1",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [32.05, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "Q_C2",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [30.05, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "Q_C3",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [28.05, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "Q_EMPTY",
                "precursor_mz": 999.5,
                "adduct": "[M+H]+",
                "ms2_mzs": [120.05],
                "ms2_normalized_intensities": [1.0],
            },
        ]
    )

    res_default = predict_dataframe(q_df, assets, cfg, strict=True)
    assert res_default.c3_oof_rows is None

    res_empty_off = predict_dataframe(q_df.head(0), assets, cfg, strict=True)
    assert res_empty_off.c3_oof_rows is None
    res_empty_on = predict_dataframe(q_df.head(0), assets, cfg, strict=True, return_c3_oof=True)
    assert res_empty_on.c3_oof_rows == []

    res_oof = predict_dataframe(q_df, assets, cfg, strict=True, return_c3_oof=True)
    assert res_oof.c3_oof_rows is not None
    assert len(res_oof.c3_oof_rows) == 4
    assert res_oof.ranked_keys == res_default.ranked_keys
    assert res_oof.ranked_smiles == res_default.ranked_smiles

    bags_meta = pl.DataFrame(
        {
            "bag": pl.Series([0, 1, 2, 3], dtype=pl.UInt32),
            "molecule_id": ["Q_C1", "Q_C2", "Q_C3", "Q_EMPTY"],
            "key": [_mk("CCCO"), _mk("CC(C)O"), novel_a_key, "KEY_MISSING"],
            "cluster": pl.Series([10, 20, 30, 40], dtype=pl.UInt32),
            "class": pl.Series([1, 2, 3, 3], dtype=pl.Int8),
            "cell": ["present|np|timstof", "present|np|orbitrap", "absent|np|orbitrap", "absent|other|timstof"],
            "domain": ["timstof", "orbitrap", "orbitrap", "timstof"],
        }
    )
    oof_df, used_fine = eval_mod.c3_oof_rows_to_frame(
        res_oof.c3_oof_rows,
        bags_meta,
        bench="panel",
        arm="class",
        assets=None,
        use_fine=False,
    )
    assert used_fine is False
    oof_path = tmp_path / "c3_oof_roundtrip.parquet"
    oof_df.write_parquet(oof_path)

    loaded = fit_mod.load_oof_queries([oof_path])
    assert len(loaded) == 4
    by_mid = {q.molecule_id: q for q in loaded}
    assert by_mid["Q_C1"].stratum == "c1"
    assert by_mid["Q_C2"].stratum == "c2"
    assert by_mid["Q_C3"].stratum == "c3_np"
    assert by_mid["Q_EMPTY"].stratum == "c3_ot"
    assert by_mid["Q_C3"].truth_key == novel_a_key
    assert by_mid["Q_C3"].cluster == "30"
    assert by_mid["Q_C3"].cat_top1_ll_gen == pytest.approx(-1.2)
    assert by_mid["Q_C3"].cat_anchor_ll_gen == pytest.approx(-1.2)
    assert by_mid["Q_C3"].cat_anchor_iso_joint == pytest.approx(2.4)
    assert by_mid["Q_C3"].has_iso is True
    assert set(by_mid["Q_C3"].gen_keys) == {novel_a_key, novel_b_key}
    inv_pos = by_mid["Q_C3"].gen_keys.index(novel_b_key)
    val_pos = by_mid["Q_C3"].gen_keys.index(novel_a_key)
    assert by_mid["Q_C3"].gen_iso[val_pos] == pytest.approx(3.5)
    assert by_mid["Q_C3"].gen_iso[inv_pos] == pytest.approx(2.5)
    assert by_mid["Q_C3"].gen_ll_gen is not None
    assert np.isnan(by_mid["Q_C3"].gen_ll_gen[inv_pos])
    assert by_mid["Q_C3"].gen_ll_gen[val_pos] == pytest.approx(1.9)

    for q in loaded:
        probs = c3_gate.interleave_c3_bayesian_probs(
            q.cat_keys,
            q.cat_scores,
            q.cat_iso,
            q.gen_keys,
            q.gen_s1,
            q.gen_cross,
            q.gen_iso,
            q.gen_an,
            gen_pms3=q.gen_pms3,
            gen_prior=q.gen_prior,
            c1_prob=q.c1_prob,
            cat_top1_prior=q.cat_top1_prior,
            cat_anchor_iso_joint=q.cat_anchor_iso_joint,
            cat_top1_ll_gen=q.cat_top1_ll_gen,
            gen_ll_gen=q.gen_ll_gen,
            cat_anchor_ll_gen=q.cat_anchor_ll_gen,
            has_iso=q.has_iso,
            max_inject=cfg.c3_max_inject,
            params=gate_params,
        )
        got_keys = [k for k, _ in probs]
        if got_keys:
            assert res_oof.ranked_keys[q.molecule_id][: len(got_keys)] == got_keys

    _, rep = fit_mod.calibrate_c3_gate(
        loaded,
        base_params=gate_params,
        n_folds=2,
        max_inject=cfg.c3_max_inject,
        max_nm_iter=20,
    )
    assert float(rep["parity_max_diff"]) < 1e-6


def test_c1_vetoed_query_still_emits_c1_hits_and_gen_cands(tmp_path: Path, monkeypatch) -> None:
    cat_smis = ["CCCO", "CC(C)O"]
    novel_smi = "CCCCO"
    bundle, static, store_dir, cat_dir = _write_tiny_env(tmp_path, cat_smis)
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)
    sc_ckpt = torch.load(bundle / "artifacts/scorer.pt", map_location="cpu", weights_only=False)
    sc_model = scorer.Scorer(scorer.Config(**sc_ckpt["config"])).eval()
    sc_model.load_state_dict(sc_ckpt["model"])

    d_v3 = len(c1_gate.FEATURE_NAMES_V3)
    gate_hi = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V3,
        mean=(0.0,) * d_v3,
        spread=(1.0,) * d_v3,
        weight=(0.0,) * d_v3,
        bias=5.0,
        min_s1=0.1,
        schema_version=c1_gate.C1_GATE_SCHEMA_V3,
        rank_aware=True,
    )
    cf_inf = __import__("casmi.pipeline.crossfit.inference", fromlist=["_search_c1_masked"])
    monkeypatch.setattr(
        cf_inf,
        "_search_c1_masked",
        lambda *a, **kw: {
            "Q_HI_C1": [
                {
                    "key": _mk("CCCO"),
                    "smiles": "CCCO",
                    "s1": 0.92,
                    "s_noprec": 0.90,
                    "modcos_nl": 0.88,
                    "rank_score": 0.91,
                    "s2": 0.2,
                    "margin": 0.72,
                    "s_noprec_margin": 0.70,
                    "gap_to_best": 0.0,
                    "n_ge50": 1,
                    "n_ge70": 1,
                    "n_ge80": 1,
                    "pmz_err_ppm": 1.2,
                    "same_adduct": 1.0,
                }
            ]
        },
    )

    assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        crossfit_model=sc_model,
        adduct_vocab=sc_ckpt["adduct_vocab"],
        c1_gate_model=gate_hi,
        c1_lib=SimpleNamespace(n_extra=0),
        c3_candidates={
            "Q_HI_C1": [
                {
                    "smiles": novel_smi,
                    "s1": 2.0,
                    "cross": 0.1,
                    "iso": 0.5,
                    "an": 0.0,
                    "pms3": 0.0,
                    "prior": 0.0,
                    "ll_gen": 1.1,
                    "iso_valid": True,
                }
            ]
        },
    )
    cfg = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=False,
        use_c1_gate=True,
        c1_inject_in_slate=False,
        c3_mode="static",
        c3_interleave="bayesian",
        hidden_electron_shift="false",
    )
    prop_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("CCCO")))
    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_HI_C1",
                "precursor_mz": prop_mass + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [31.02, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        ]
    )
    res_off = predict_dataframe(q_df, assets, cfg, strict=True)
    res_on = predict_dataframe(q_df, assets, cfg, strict=True, return_c3_oof=True)
    assert res_off.c3_oof_rows is None
    assert res_on.ranked_keys == res_off.ranked_keys
    assert res_on.c3_oof_rows is not None and len(res_on.c3_oof_rows) == 1
    row = res_on.c3_oof_rows[0]
    assert float(row["c1_prob"]) > 0.9
    hits = json.loads(str(row["c1_hits_json"]))
    assert len(hits) == 1
    assert hits[0]["key"] == _mk("CCCO")
    assert hits[0]["s1"] == pytest.approx(0.92)
    assert hits[0]["prob"] > 0.9
    gc = json.loads(str(row["gen_cands"]))
    assert len(gc) == 1
    assert gc[0]["key"] == _mk(novel_smi)
    assert row["has_iso"] is False


def test_eval_unified_bundle_dump_c3_oof_and_fine_strata(tmp_path: Path) -> None:
    eval_mod = _load_script("eval_unified_bundle_oof_cli", "scripts/crossfit/eval_unified_bundle.py")
    fit_mod = _load_script("fit_c3_gate_v2_oof_cli", "scripts/crossfit/fit_c3_gate_v2.py")

    parser = eval_mod.build_parser()
    assert parser.parse_args(["--bundle", str(tmp_path), "--tag", "t0"]).dump_c3_oof is False
    assert parser.parse_args(["--bundle", str(tmp_path), "--tag", "t0", "--dump-c3-oof"]).dump_c3_oof is True

    smis = ["CCCO", "CC(C)O", "CCOC", "CCCCO", "CC(C)CO", "CCC(C)O"]
    n_p = len(catalogue.PRIOR)
    prior_mat = np.zeros((len(smis), n_p), dtype=np.float32)
    idx_pc = catalogue.PRIOR.index("in_pubchem")
    idx_co = catalogue.PRIOR.index("in_coconut")
    idx_lit = catalogue.PRIOR.index("log1p_pc_literature")
    prior_mat[0, idx_pc] = 1.0
    prior_mat[0, idx_lit] = np.log1p(5000.0)
    prior_mat[1, idx_pc] = 1.0
    prior_mat[1, idx_lit] = np.log1p(250.0)
    prior_mat[2, idx_pc] = 1.0
    prior_mat[2, idx_lit] = np.log1p(2.0)
    prior_mat[3, idx_co] = 1.0
    prior_mat[4, idx_pc] = 1.0
    prior_mat[4, idx_lit] = np.log1p(80.0)
    prior_mat[5, idx_pc] = 1.0
    prior_mat[5, idx_lit] = np.log1p(1.0)
    _, _, store_dir, cat_dir = _write_tiny_env(tmp_path / "env", smis, prior_rows=prior_mat)
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")

    panel_dir = tmp_path / "panel_s2"
    queries_dir = tmp_path / "panel_s2_queries"
    runs_dir = tmp_path / "runs"
    c2_dir = runs_dir / "c2_np_bench_f0"
    ext_dir = runs_dir / "ext_bench_f0"
    for d in (panel_dir, queries_dir / "batch00", c2_dir, ext_dir):
        d.mkdir(parents=True)

    struct_path = tmp_path / "structures.parquet"
    pl.DataFrame(
        {
            "mol_id": pl.Series([1, 2, 3, 4, 5, 6, 7, 8], dtype=pl.UInt32),
            "key": [f"KP_{i}" for i in range(1, 9)],
            "train_ik14s": [[] for _ in range(8)],
        }
    ).write_parquet(struct_path)

    staged = pl.DataFrame(
        {
            "bag": pl.Series([0, 1, 2, 3, 4, 5, 6, 7], dtype=pl.UInt32),
            "mol_id": pl.Series([1, 2, 3, 4, 5, 6, 7, 8], dtype=pl.UInt32),
            "domain": ["timstof", "timstof", "orbitrap", "orbitrap", "orbitrap", "orbitrap", "orbitrap", "timstof"],
            "key": [f"KP_{i}" for i in range(1, 9)],
            "cell": [
                "present|np|timstof",
                "present|other|timstof",
                "present|np|orbitrap",
                "present|np|orbitrap",
                "present|np|orbitrap",
                "present|other|orbitrap",
                "absent|np|orbitrap",
                "absent|other|timstof",
            ],
            "paired": [True, True, False, False, False, False, False, False],
            "stratum": ["0", "1", "2", "3", "np_not_pubchem", "4", "all", "all"],
            "design_weight": [1.0] * 8,
            "population": [None, None, None, None, "np not in PubChem", None, None, None],
            "timstof_bag": pl.Series([0] * 8, dtype=pl.UInt32),
            "molecule_id": [f"m_p_{i}" for i in range(8)],
            "batch": pl.Series([0] * 8, dtype=pl.Int64),
            "cluster": pl.Series([100 + i for i in range(8)], dtype=pl.UInt32),
            "fold": pl.Series([0] * 8, dtype=pl.Int8),
            "buffer": pl.Series([0] * 8, dtype=pl.UInt8),
            "truth_row": pl.Series([0, 5, 1, 2, 3, 4, -1, -1], dtype=pl.Int64),
            "absent": [False, False, False, False, False, False, True, True],
            "ppm": [0.5] * 8,
        }
    )
    staged.write_parquet(panel_dir / "staged_bags.parquet")
    pl.DataFrame(
        {
            "bag": pl.Series([0, 1, 2, 3, 4, 5, 6, 7], dtype=pl.UInt32),
            "class": pl.Series([1, 1, 2, 2, 2, 2, 3, 3], dtype=pl.Int8),
            "molecules": pl.Series([[i + 1] for i in range(8)], dtype=pl.List(pl.UInt32)),
            "copy_molecules": pl.Series([[] for _ in range(8)], dtype=pl.List(pl.UInt32)),
        }
    ).write_parquet(panel_dir / "removal.parquet")
    pl.DataFrame(
        {
            "batch": pl.Series([0], dtype=pl.Int64),
            "remove_rows": pl.Series([[10]], dtype=pl.List(pl.UInt32)),
            "remove_rows_all": pl.Series([[10, 11]], dtype=pl.List(pl.UInt32)),
            "remove_molecules": pl.Series([[3]], dtype=pl.List(pl.UInt32)),
            "remove_molecules_all": pl.Series([[1, 2, 3]], dtype=pl.List(pl.UInt32)),
        }
    ).write_parquet(panel_dir / "removal_by_batch.parquet")
    pl.DataFrame(
        {
            "molecule_id": [f"m_p_{i}" for i in range(8)],
            "spectrum_id": [f"s_p_{i}" for i in range(8)],
            "precursor_mz": [300.1] * 8,
            "adduct": ["[M+H]+"] * 8,
            "ionization_mode": ["positive"] * 8,
            "ms2_mzs": [[100.0]] * 8,
            "ms2_normalized_intensities": [[1.0]] * 8,
        }
    ).write_parquet(queries_dir / "batch00/test.parquet")

    pl.DataFrame(
        {
            "bag": pl.Series([100, 101, 102], dtype=pl.UInt32),
            "molecule_id": ["m_c2_0", "m_c2_1", "m_c2_2"],
            "key": ["KC2_0", "KC2_1", "KC2_2"],
            "cluster": pl.Series([200, 201, 202], dtype=pl.UInt32),
            "lit_bin": ["gt1000", "101_1000", "le10"],
            "domain": ["orbitrap", "qtof", "orbitrap"],
        }
    ).write_parquet(c2_dir / "bags.parquet")
    pl.DataFrame(
        {
            "molecule_id": ["m_c2_0", "m_c2_1", "m_c2_2"],
            "precursor_mz": [310.1, 320.1, 330.1],
            "adduct": ["[M+H]+", "[M+H]+", "[M+H]+"],
            "ionization_mode": ["positive", "positive", "positive"],
            "ms2_mzs": [[101.0], [102.0], [103.0]],
            "ms2_normalized_intensities": [[1.0], [1.0], [1.0]],
        }
    ).write_parquet(c2_dir / "test.parquet")
    np.save(c2_dir / "remove_rows_all.npy", np.array([1], dtype=np.int64))

    pl.DataFrame(
        {
            "bag": pl.Series([200, 201], dtype=pl.UInt32),
            "molecule_id": ["m_ext_0", "m_ext_1"],
            "key": ["KEXT_0", "KEXT_1"],
            "cluster": pl.Series([300, 301], dtype=pl.UInt32),
            "domain": ["timstof", "orbitrap"],
        }
    ).write_parquet(ext_dir / "bags.parquet")
    pl.DataFrame(
        {
            "molecule_id": ["m_ext_0", "m_ext_1"],
            "precursor_mz": [410.1, 420.1],
            "adduct": ["[M+H]+", "[M+H]+"],
            "ionization_mode": ["positive", "positive"],
            "ms2_mzs": [[150.0], [160.0]],
            "ms2_normalized_intensities": [[1.0], [1.0]],
        }
    ).write_parquet(ext_dir / "test.parquet")
    np.save(ext_dir / "remove_rows_all.npy", np.array([2], dtype=np.int64))

    bundle_dir = tmp_path / "bundle"
    (bundle_dir / "artifacts").mkdir(parents=True)
    PipelineConfig(stage1_kind="bag", ppm=10.0).save(bundle_dir / "artifacts" / PIPELINE_CONFIG_NAME)

    key_lookup = {
        **{f"m_p_{i}": f"KP_{i + 1}" for i in range(8)},
        "m_c2_0": "KC2_0",
        "m_c2_1": "KC2_1",
        "m_c2_2": "KC2_2",
        "m_ext_0": "KEXT_0",
        "m_ext_1": "KEXT_1",
    }

    def fake_predict(df, assets, cfg, *, mask=None, strict=True, return_c3_oof=False):
        mids = sorted(df["molecule_id"].unique().to_list())
        rk = {m: [key_lookup[m], f"ALT_{m}"] for m in mids}
        rs = {m: ["CCO", "COC"] for m in mids}
        oof_rows = None
        if return_c3_oof:
            oof_rows = [
                {
                    "molecule_id": m,
                    "cat_keys": [key_lookup[m], f"ALT_{m}"],
                    "cat_scores": [6.0, 4.5],
                    "cat_iso": [1.0, 0.2],
                    "cat_s1": [4.0, 3.0],
                    "cat_cross": [0.5, 0.2],
                    "cat_prior": [0.1, 0.0],
                    "cat_an": [0.0, 0.0],
                    "cat_top1_ll_gen": 1.2 if not m.endswith(("6", "7")) else -1.1,
                    "cat_top1_prior": 0.1,
                    "cat_anchor_iso_joint": 1.0,
                    "cat_anchor_ll_gen": 1.2 if not m.endswith(("6", "7")) else -1.1,
                    "c1_prob": 0.02,
                    "c1_hits_json": "[]",
                    "has_iso": True,
                    "gen_cands": json.dumps(
                        [
                            {
                                "key": f"GEN_{m}",
                                "s1": 5.0,
                                "cross": 0.1,
                                "iso": 1.5,
                                "ll_gen": 1.8 if m.endswith(("6", "7")) else -0.4,
                                "an": 0.05,
                                "pms3": 0.0,
                                "prior": 0.0,
                                "iso_valid": True,
                            }
                        ]
                    ),
                }
                for m in mids
            ]
        return PredictionResult(
            ranked_smiles=rs,
            ranked_keys=rk,
            report={"n_queries": len(mids), "n_fallbacks": 0, "elapsed_s": 0.01},
            c3_oof_rows=oof_rows,
        )

    fake_assets = SimpleNamespace(cat=cat)
    out_off = tmp_path / "out_off"
    out_on = tmp_path / "out_on"
    eval_mod.evaluate_bundle(
        bundle=bundle_dir,
        static_root=tmp_path,
        tag="t_off",
        fold=0,
        benches=("panel", "c2", "ext"),
        arms=("class", "all"),
        out_dir=out_off,
        runs_dir=runs_dir,
        panel_dir=panel_dir,
        queries_dir=queries_dir,
        struct_path=struct_path,
        c2_bench_dir=c2_dir,
        ext_bench_dir=ext_dir,
        assets=fake_assets,
        predict_fn=fake_predict,
        dump_c3_oof=False,
    )
    sum_on = eval_mod.evaluate_bundle(
        bundle=bundle_dir,
        static_root=tmp_path,
        tag="t_on",
        fold=0,
        benches=("panel", "c2", "ext"),
        arms=("class", "all"),
        out_dir=out_on,
        runs_dir=runs_dir,
        panel_dir=panel_dir,
        queries_dir=queries_dir,
        struct_path=struct_path,
        c2_bench_dir=c2_dir,
        ext_bench_dir=ext_dir,
        assets=fake_assets,
        predict_fn=fake_predict,
        dump_c3_oof=True,
    )

    assert not list(out_off.glob("c3_oof_*.parquet"))
    for fname in ("full__class.parquet", "full__all.parquet", "c2_np_bench_f0.parquet", "ext_bench_f0.parquet"):
        assert pl.read_parquet(out_off / fname).equals(pl.read_parquet(out_on / fname))

    oof_files = [
        out_on / "c3_oof_panel_class.parquet",
        out_on / "c3_oof_panel_all.parquet",
        out_on / "c3_oof_c2_all.parquet",
        out_on / "c3_oof_ext_all.parquet",
    ]
    for p in oof_files:
        assert p.is_file(), f"missing {p}"
    assert not (c2_dir / "issued").exists()
    assert not (ext_dir / "issued").exists()
    assert sum_on["runs"]["panel__class"]["c3_oof_path"] == str(oof_files[0])
    assert sum_on["runs"]["panel__all"]["c3_oof_path"] == str(oof_files[1])
    assert sum_on["runs"]["c2_np_bench_f0"]["c3_oof_path"] == str(oof_files[2])
    assert sum_on["runs"]["ext_bench_f0"]["c3_oof_path"] == str(oof_files[3])

    df_cls = pl.read_parquet(oof_files[0])
    cls_strata = dict(zip(df_cls["molecule_id"].to_list(), df_cls["stratum"].to_list(), strict=True))
    assert cls_strata == {
        "m_p_0": "c1_np",
        "m_p_1": "c1_other",
        "m_p_2": "c2_np_modlit",
        "m_p_3": "c2_np_lowlit",
        "m_p_4": "c2_np_not_pc",
        "m_p_5": "c2_other_highlit",
        "m_p_6": "c3_np",
        "m_p_7": "c3_other",
    }

    df_all = pl.read_parquet(oof_files[1])
    all_strata = dict(zip(df_all["molecule_id"].to_list(), df_all["stratum"].to_list(), strict=True))
    assert all_strata["m_p_0"] == "c2_np_highlit"
    assert all_strata["m_p_1"] == "c2_other_lowlit"
    assert all_strata["m_p_6"] == "c3_np"
    assert all_strata["m_p_7"] == "c3_other"

    df_c2 = pl.read_parquet(oof_files[2])
    assert dict(zip(df_c2["molecule_id"].to_list(), df_c2["stratum"].to_list(), strict=True)) == {
        "m_c2_0": "c2_np_highlit",
        "m_c2_1": "c2_np_modlit",
        "m_c2_2": "c2_np_lowlit",
    }
    df_ext = pl.read_parquet(oof_files[3])
    assert set(df_ext["stratum"].to_list()) == {"c2_np_not_pc"}

    all_loaded = fit_mod.load_oof_queries(oof_files)
    assert len(all_loaded) == 8 + 8 + 3 + 2
    assert set(q.stratum for q in all_loaded).issubset(set(lb_calibrate.STRATA))
    _, cal_rep = fit_mod.calibrate_c3_gate(all_loaded, n_folds=2, max_nm_iter=15)
    assert cal_rep["use_fine_strata"] is True
    assert float(cal_rep["parity_max_diff"]) < 1e-6


def test_zero_comments_docstrings_and_no_metrickeys() -> None:
    targets = [
        REPO_ROOT / "src/casmi/pipeline/crossfit/inference.py",
        REPO_ROOT / "scripts/crossfit/eval_unified_bundle.py",
        REPO_ROOT / "tests/pipeline/test_c3_oof_dump.py",
    ]
    for path in targets:
        src = path.read_text(encoding="utf-8")
        with path.open("rb") as fh:
            comments = [tok for tok in tokenize.tokenize(fh.readline) if tok.type == tokenize.COMMENT]
        assert comments == [], f"comments found in {path}: {comments[:5]}"
        tree = ast.parse(src, filename=str(path))
        doc_nodes = []
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and ast.get_docstring(node, clean=False) is not None
            ):
                doc_nodes.append(getattr(node, "name", "<module>"))
        assert doc_nodes == [], f"docstrings found in {path}: {doc_nodes}"

    inf_src = (REPO_ROOT / "src/casmi/pipeline/crossfit/inference.py").read_text(encoding="utf-8")
    assert "MetricKeys(" not in inf_src
