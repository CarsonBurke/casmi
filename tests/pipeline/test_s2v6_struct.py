from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.core.chem import PROTON, metric_key
from casmi.models.s2v6.model import S2V6_SCHEMA, S2V6Config, SpecMolFormerS2V6
from casmi.pipeline.crossfit import c3_gate, c3_online
from casmi.pipeline.crossfit.inference import InferenceAssets, predict_dataframe
from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig
from tests.pipeline.test_c3_oof_dump import _write_tiny_env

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


def test_s2_absent_logit_c3_trigger_and_online_engine() -> None:
    assert c3_online.should_run_c3(0.0, 5.0, cat_top1_ll_gen=2.0, s2_absent_logit=0.5, gate_s2_absent_min=0.0)
    assert not c3_online.should_run_c3(0.0, -5.0, cat_top1_ll_gen=-2.0, s2_absent_logit=-0.5, gate_s2_absent_min=0.0)
    assert not c3_online.should_run_c3(0.90, -5.0, cat_top1_ll_gen=-2.0, s2_absent_logit=4.0, gate_c1_max=0.75, gate_s2_absent_min=0.0)
    assert c3_online.should_run_c3(0.0, 0.0, cat_top1_ll_gen=0.2, s2_absent_logit=None, gate_ll_gen_max=0.75, gate_s2_absent_min=0.0)
    assert not c3_online.should_run_c3(0.0, 0.0, cat_top1_ll_gen=1.2, s2_absent_logit=float("nan"), gate_ll_gen_max=0.75, gate_s2_absent_min=0.0)

    seen_order: list[str] = []
    dummy_assets = SimpleNamespace(device=torch.device("cpu"), bag_models=(), iso_models=(), analog_index=None)
    eng = c3_online.OnlineC3Engine(
        dummy_assets,
        use_pubchem=False,
        use_coco=False,
        gate_c1_max=0.75,
        gate_ll_gen_max=0.75,
        gate_s2_absent_min=0.0,
        max_iso_cands=16,
    )

    def _spy_extra(q_meta: dict, ctx: dict) -> list:
        del ctx
        seen_order.append(str(q_meta["molecule_id"]))
        return []

    _, stats = eng.generate_and_score(
        ["q_low", "q_mid", "q_hi", "q_c1"],
        {"q_low": [], "q_mid": [], "q_hi": [], "q_c1": []},
        {"q_low": 60.0, "q_mid": 60.0, "q_hi": 60.0, "q_c1": 60.0},
        c1_s1_by_mid={"q_low": 0.0, "q_mid": 0.0, "q_hi": 0.0, "q_c1": 0.90},
        cat_top1_ll_gen_by_mid={"q_low": -1.0, "q_mid": 2.0, "q_hi": 2.0, "q_c1": -2.0},
        s2_absent_logit_by_mid={"q_low": -1.5, "q_mid": 0.4, "q_hi": 2.3, "q_c1": 5.0},
        extra_candidates_fn=_spy_extra,
    )
    assert seen_order == ["q_hi", "q_mid"]
    assert stats["n_gated"] == 2
    assert stats["n_skipped_c1"] == 1
    assert stats["n_skipped_iso"] == 1


def test_s2_absent_logit_bayesian_interleave_and_fit_c3_gate_v2(tmp_path: Path) -> None:
    cat_k = ["C1", "C2"]
    cat_s = np.array([4.0, 3.0], dtype=np.float64)
    cat_i = np.array([0.2, 0.0], dtype=np.float64)
    gen_k = ["G1", "G2"]
    gen_s1 = np.array([3.5, 2.0], dtype=np.float64)
    gen_cr = np.array([0.0, 0.0], dtype=np.float64)
    gen_i = np.array([0.3, 0.0], dtype=np.float64)
    gen_an = np.array([0.1, 0.0], dtype=np.float64)

    p_zero = c3_gate.BayesianInterleaveParams(w_s2_absent=0.0)
    r_none = c3_gate.interleave_c3_bayesian_probs(cat_k, cat_s, cat_i, gen_k, gen_s1, gen_cr, gen_i, gen_an, params=p_zero)
    r_hi_0 = c3_gate.interleave_c3_bayesian_probs(
        cat_k, cat_s, cat_i, gen_k, gen_s1, gen_cr, gen_i, gen_an, s2_absent_logit=6.0, params=p_zero
    )
    assert r_none == r_hi_0

    p_mod = c3_gate.BayesianInterleaveParams(bias=-1.0, w_delta_iso=0.0, w_cat_margin=0.0, w_s2_absent=1.5, min_pi=0.01, max_pi=0.95)
    probs_hi = dict(
        c3_gate.interleave_c3_bayesian_probs(
            cat_k, cat_s, cat_i, gen_k, gen_s1, gen_cr, gen_i, gen_an, s2_absent_logit=4.0, params=p_mod
        )
    )
    probs_lo = dict(
        c3_gate.interleave_c3_bayesian_probs(
            cat_k, cat_s, cat_i, gen_k, gen_s1, gen_cr, gen_i, gen_an, s2_absent_logit=-4.0, params=p_mod
        )
    )
    assert probs_hi["G1"] > probs_lo["G1"] + 0.30
    assert c3_gate.scale_bayesian_params(p_mod, w_iso=1.0).w_s2_absent == pytest.approx(1.5)

    fit_mod = _load_script("fit_c3_gate_v2_s2abs_test", "scripts/crossfit/fit_c3_gate_v2.py")
    rows: list[dict[str, object]] = []
    for idx in range(20):
        is_c3 = idx >= 10
        rows.append(
            {
                "molecule_id": f"m_{idx}",
                "truth_key": f"G_{idx}" if is_c3 else f"C0_{idx}",
                "stratum": "c3_np" if is_c3 else "c2_np_lowlit",
                "cluster": f"cl_{idx}",
                "cat_keys": [f"C0_{idx}", f"C1_{idx}"],
                "cat_scores": [4.0, 3.5],
                "cat_iso": [0.5, 0.2],
                "cat_iso_ll_gen": [0.5, 0.2],
                "cat_iso_bilat": [0.5, 0.2],
                "cat_iso_slate": [0.5, 0.2],
                "cat_iso_explained": [0.5, 0.2],
                "cat_s1": [3.0, 2.5],
                "cat_cross": [0.0, 0.0],
                "cat_prior": [0.0, 0.0],
                "cat_an": [0.0, 0.0],
                "cat_top1_ll_gen": 0.5,
                "cat_top1_prior": 0.0,
                "cat_anchor_iso_joint": 0.5,
                "cat_anchor_ll_gen": 0.5,
                "c1_prob": 0.0,
                "c1_hits_json": "[]",
                "s2_absent_logit": 3.5 if is_c3 else -3.5,
                "has_iso": True,
                "gen_cands": json.dumps(
                    [
                        {
                            "key": f"G_{idx}",
                            "s1": 3.0,
                            "cross": 0.0,
                            "iso": 0.5,
                            "ll_gen": 0.5,
                            "an": 0.0,
                            "pms3": 0.0,
                            "prior": 0.0,
                            "iso_valid": True,
                        }
                    ]
                ),
            }
        )
    in_p = tmp_path / "oof_s2abs.parquet"
    pl.DataFrame(rows).write_parquet(in_p)
    out_gate = tmp_path / "c3_gate.json"
    out_trig = tmp_path / "c3_trig.json"
    rep = fit_mod.main(
        [
            "--input",
            str(in_p),
            "--out",
            str(out_gate),
            "--out-trigger-gate",
            str(out_trig),
            "--n-folds",
            "4",
            "--max-nm-iter",
            "40",
        ]
    )
    assert rep["parity_max_diff"] == pytest.approx(0.0, abs=1e-12)
    assert rep["oof_cv"]["delta_c12"] >= -1e-12
    assert rep["oof_cv"]["lb_prb"] > rep["cat_only"]["lb_prb"] + 0.10
    assert rep["final_params"]["w_s2_absent"] > 0.0
    trig = c3_gate.load_c3_trigger_gate(out_trig)
    assert "s2_absent_logit" in trig.features
    assert trig.predict_prob({"s2_absent_logit": 3.5}) > trig.predict_prob({"s2_absent_logit": -3.5})


def test_s2v6_multi_ckpt_ensemble_oof_logging_and_stage_release(tmp_path: Path, monkeypatch) -> None:
    eval_mod = _load_script("eval_unified_bundle_s2ens_test", "scripts/crossfit/eval_unified_bundle.py")
    stage_mod = _load_script("stage_release_s2ens_test", "scripts/kaggle/stage_release.py")

    cat_smis = ["CCCO", "CC(C)O", "CCOC"]
    bundle, static, _, _ = _write_tiny_env(tmp_path, cat_smis)
    art = bundle / "artifacts"

    s2_cfg = S2V6Config(d_model=32, n_heads=2, set_layers=1, d_scan=16, d_peak=16, peak_layers=1, d_sub=16, d_an=16, dropout=0.0)
    m0 = SpecMolFormerS2V6(s2_cfg).eval()
    m1 = SpecMolFormerS2V6(s2_cfg).eval()
    p0 = art / "s2v6_f0.pt"
    p1 = art / "s2v6_f1.pt"
    torch.save({"schema": S2V6_SCHEMA, "config": {"model": s2_cfg.__dict__}, "model": m0.state_dict()}, p0)
    torch.save({"schema": S2V6_SCHEMA, "config": {"model": s2_cfg.__dict__}, "model": m1.state_dict()}, p1)

    s2_serve_mod = __import__("casmi.models.s2v6.serve", fromlist=["serve"])
    load_counter = {"n": 0}

    def _stub_load(path, device, use_ema=True):
        idx = load_counter["n"]
        load_counter["n"] += 1
        return SimpleNamespace(tag=f"m{idx}", name=Path(path).name), {}

    def _stub_score(model, packs, device, **kw):
        out_j = []
        out_s = []
        out_ab = []
        is_m0 = model.name == "s2v6_f0.pt"
        for i, pk in enumerate(packs):
            k = int(pk["cand_x"].shape[0])
            base = np.arange(k, dtype=np.float64)
            out_j.append((base + (1.0 if is_m0 else 3.0)) if i == 0 else (base[::-1] + (2.0 if is_m0 else 4.0)))
            out_s.append(np.zeros(k, dtype=np.float64))
            out_ab.append((1.0 if is_m0 else 3.0) if i == 0 else (-2.0 if is_m0 else -4.0))
        return out_j, out_s, np.asarray(out_ab, dtype=np.float64)

    monkeypatch.setattr(s2_serve_mod, "load_s2v6_checkpoint", _stub_load)
    monkeypatch.setattr(s2_serve_mod, "score_s2v6_packs", _stub_score)

    from rdkit import Chem
    from rdkit.Chem import Descriptors

    m_mol = Chem.MolFromSmiles("CCCO")
    assert m_mol is not None
    pmz = float(Descriptors.ExactMolWt(m_mol)) + PROTON
    df = pl.DataFrame(
        {
            "molecule_id": ["q0", "q1"],
            "precursor_mz": [pmz, pmz],
            "adduct": ["[M+H]+", "[M+H]+"],
            "ionization_mode": ["positive", "positive"],
            "instrument_type": ["timsTOF", "timsTOF"],
            "collision_energy_ev": [[40.0], [40.0]],
            "ms2_mzs": [[31.018, 43.018], [31.018, 43.018]],
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.5]],
        }
    )

    cfg_ens = PipelineConfig(
        stage1_kind="crossfit",
        s2v6_ckpts=("s2v6_f0.pt", "s2v6_f1.pt"),
        c3_mode="off",
        c3_gate_s2_absent_min=0.0,
        hidden_electron_shift="false",
        online_ppm_calibration="off",
    )
    cfg_rt = PipelineConfig.from_dict(cfg_ens.to_dict())
    assert cfg_rt.s2v6_ckpts == ("s2v6_f0.pt", "s2v6_f1.pt")
    assert cfg_rt.effective_s2v6_ckpts() == ("s2v6_f0.pt", "s2v6_f1.pt")
    assert cfg_rt.c3_gate_s2_absent_min == pytest.approx(0.0)

    assets = InferenceAssets.load(bundle, static, cfg_ens, device_name="cpu")
    assert len(assets.effective_s2v6_models()) == 2

    res = predict_dataframe(df, assets, cfg_ens, return_intermediates=True, return_c3_oof=True)
    assert res.report["has_s2v6"] is True
    assert res.report["n_s2v6_models"] == 2
    assert res.intermediates is not None
    assert res.intermediates["q0"]["s2_absent_logit"] == pytest.approx(2.0)
    assert res.intermediates["q1"]["s2_absent_logit"] == pytest.approx(-3.0)
    assert res.c3_oof_rows is not None
    by_mid = {r["molecule_id"]: r for r in res.c3_oof_rows}
    assert by_mid["q0"]["s2_absent_logit"] == pytest.approx(2.0)
    assert by_mid["q1"]["s2_absent_logit"] == pytest.approx(-3.0)
    assert by_mid["q0"]["cat_scores"][0] == pytest.approx(4.0)

    c3_seen: list[str] = []

    class _SpyOnline:
        gate_c1_max = 0.75
        gate_trigger_min = 0.0
        gate_s2_absent_min = 0.0
        gate_iso_max = 2.0
        gate_ll_gen_max = 0.75
        gate_iso_metric = "ll_gen"

        def generate_and_score(self, mol_ids, q_scans, q_mass, **kw):
            ab_map = kw.get("s2_absent_logit_by_mid") or {}
            for m in mol_ids:
                if ab_map.get(m, -1e9) >= self.gate_s2_absent_min:
                    c3_seen.append(m)
            return {}, {"n_gated": len(c3_seen)}

    assets.c3_online_engine = _SpyOnline()
    cfg_c3 = PipelineConfig(
        stage1_kind="crossfit",
        s2v6_ckpts=("s2v6_f0.pt", "s2v6_f1.pt"),
        c3_mode="online",
        c3_gate_s2_absent_min=0.0,
        hidden_electron_shift="false",
        online_ppm_calibration="off",
    )
    predict_dataframe(df, assets, cfg_c3)
    assert c3_seen == ["q0"]

    bags_df = pl.DataFrame(
        {
            "molecule_id": ["q0", "q1"],
            "key": [_mk("CCCO"), _mk("CCOC")],
            "cluster": [1, 2],
            "class": [2, 3],
            "kind": ["np", "np"],
            "tims": [True, True],
            "absent": [False, True],
        }
    )
    oof_frame, _ = eval_mod.c3_oof_rows_to_frame(res.c3_oof_rows, bags_df, bench="panel", arm="class", use_fine=False)
    assert "s2_absent_logit" in oof_frame.columns
    vals = dict(zip(oof_frame["molecule_id"].to_list(), oof_frame["s2_absent_logit"].to_list(), strict=True))
    assert vals["q0"] == pytest.approx(2.0)
    assert vals["q1"] == pytest.approx(-3.0)

    cfg_single = PipelineConfig(
        stage1_kind="crossfit",
        s2v6_ckpt="s2v6_f0.pt",
        hidden_electron_shift="false",
        online_ppm_calibration="off",
    )
    assets_single = InferenceAssets.load(bundle, static, cfg_single, device_name="cpu")
    res_single = predict_dataframe(df, assets_single, cfg_single, return_intermediates=True)
    assert res_single.report["has_s2v6"] is True
    assert res_single.report["n_s2v6_models"] == 1
    assert res_single.intermediates is not None
    assert res_single.intermediates["q0"]["s2_absent_logit"] == pytest.approx(1.0)

    cfg_base = tmp_path / "base_cfg.json"
    PipelineConfig(stage1_kind="crossfit").save(cfg_base)
    with pytest.raises(ValueError, match="not both"):
        stage_mod.stage_release(
            out_dir=tmp_path / "rel_bad",
            name="bad",
            artifacts={"scorer.pt": art / "scorer.pt"},
            pipeline_config=cfg_base,
            s2v6_ckpt=p0,
            s2v6_ckpts=[p0, p1],
            live_tree=True,
        )
    rel_dir = tmp_path / "rel_ok"
    stage_mod.stage_release(
        out_dir=rel_dir,
        name="s2ens",
        artifacts={"scorer.pt": art / "scorer.pt"},
        pipeline_config=cfg_base,
        s2v6_ckpts=[p0, p1],
        pipeline_overrides={"c3_gate_s2_absent_min": -0.5},
        live_tree=True,
    )
    staged_cfg = PipelineConfig.load(rel_dir / "artifacts/pipeline_config.json")
    assert staged_cfg.s2v6_ckpts == ("s2v6_f0.pt", "s2v6_f1.pt")
    assert staged_cfg.s2v6_ckpt == ""
    assert staged_cfg.c3_gate_s2_absent_min == pytest.approx(-0.5)
    assert (rel_dir / "artifacts/s2v6_f0.pt").is_file()
    assert (rel_dir / "artifacts/s2v6_f1.pt").is_file()
