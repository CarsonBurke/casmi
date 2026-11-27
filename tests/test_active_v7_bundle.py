from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

_WRITER_DIR = str(Path(__file__).resolve().parents[1] / "kaggle/writer")
if _WRITER_DIR not in sys.path:
    sys.path.insert(0, _WRITER_DIR)

from c3_v7_pipeline import V7_MANIFEST_FORMAT, verify_v7_bundle  # noqa: E402

from casmi import receipt  # noqa: E402
from casmi.aligned.c3_issuance import issue  # noqa: E402
from casmi.aligned.c3_placement import ACTIONS  # noqa: E402
from casmi.aligned.c3_v7_placement import (  # noqa: E402
    FORMAT,
    V7Placement,
    feature_arrays,
    feature_names,
    model_config,
)
from casmi.stage2_v5.serve import (  # noqa: E402
    REQUIRED_ENGINES,
    Stage2V5Ranker,
    build_engine_registry,
    export_stage2_bundle,
    validate_kaggle_safe_spec,
    verify_engine_registry,
)
from scripts.kaggle.c3_live_placement import fit as fit_placement  # noqa: E402
from scripts.stage2_v5.features import (  # noqa: E402
    FeatureSpec,
    SpreadFloors,
    build_features,
)


def _synthetic_v7_candidates() -> tuple[pl.DataFrame, pl.DataFrame]:
    req = pl.DataFrame({
        "qid": [10, 20, 30],
        "p_absent": [0.85, 0.72, 0.20],
        "admit": [True, True, False],
        "gap_1": [1, 1, 1],
        "gap_2": [2, 2, 2],
        "gap_3": [3, 3, 3],
        "gap_5": [5, 5, 5],
    })
    rows = []
    for q in (10, 20, 30):
        for j in range(1, 5):
            rows.append({
                "qid": q,
                "key": f"KEY{q:02d}{j:09d}"[:14],
                "smiles": ["CCO", "CCC", "CCN", "CCCC"][j - 1],
                "formula": ["C2H6O", "C3H8", "C2H7N", "C4H10"][j - 1],
                "p_absent": 0.85 if q == 10 else (0.72 if q == 20 else 0.20),
                "v5_canon": -2.0 - 1.5 * j,
                "v4_canon": -2.1 - 1.4 * j,
                "v5_pmi": 4.0 - 0.8 * j,
                "v5_gap": 1.5 - 0.9 * j,
                "v4_gap": 1.2 - 0.8 * j,
                "omni": 3.0 - 0.7 * j,
                "e2e": 2.5 - 0.6 * j,
                "r_v4": j,
                "r_v5": j if j <= 3 else 999,
                "r_cd2": 1 if j == 1 else 999,
                "dc_v4": 20 - 3 * j,
                "dc_v5": 18 - 3 * j if j <= 3 else 0,
                "dc_cd2": 10 if j == 1 else 0,
                "draw_count": (20 - 3 * j) + (18 - 3 * j if j <= 3 else 0) + (10 if j == 1 else 0),
            })
    return pl.DataFrame(rows), req


def test_v7_placement_roundtrip_and_issue_contract(tmp_path):
    rows, req = _synthetic_v7_candidates()
    owner = np.searchsorted(req["qid"].to_numpy(), rows["qid"].to_numpy())
    truth = (rows["r_v4"] == 1).to_numpy()
    damage = np.zeros((req.height, len(ACTIONS)), dtype=np.float64)
    damage[:, 1:] = 0.05

    cx, qx = feature_arrays(rows, req, ("omni",))
    fitted = fit_placement(cx, qx, owner, truth, damage, np.ones(req.height, dtype=bool))
    cfg = model_config(fitted, ("omni",), width=48, pool_name="equal_48", risk=1.0)
    p_file = tmp_path / "model.json"
    receipt.write(p_file, cfg)

    mdl = V7Placement.load(p_file)
    assert mdl.width == 48 and mdl.readers == ("omni",) and cfg["format"] == FORMAT
    planned = mdl.plan(rows, req)
    assert planned["qid"].to_list() == [10, 20, 30]
    # Unadmitted query 30 MUST issue 0 keys!
    assert planned.filter(pl.col("qid") == 30)["keys"][0].to_list() == []

    # Check width overflow guard
    small_cfg = model_config(fitted, ("omni",), width=16, pool_name="k16_3eng", risk=1.0)
    big_rows = pl.concat([rows.filter(pl.col("qid") == 10).with_columns(key=pl.lit(f"A{k:013d}")) for k in range(20)]).unique(["qid", "key"])
    with pytest.raises(ValueError, match="exceeds calibrated width"):
        V7Placement(small_cfg).plan(big_rows, req)

    # End-to-end integration with casmi.aligned.c3_issuance.issue()
    plain = pl.DataFrame({"qid": [10, 20, 30], "smiles": [["O=C=O", "N#N"], ["O=C=O"], ["N#N"]]})
    ranked = pl.DataFrame({
        "qid": [10, 10, 20, 30],
        "ik14": ["INC00000000001", "INC00000000002", "INC00000000001", "INC00000000002"],
        "smiles": ["O=C=O", "N#N", "O=C=O", "N#N"],
        "score": [2.0, 1.0, 2.0, 2.0],
    })
    new_ans, actions = issue(plain, ranked, rows.with_columns(pl.col("qid").cast(pl.Int64)), req.select("qid", "p_absent", "admit"), mdl, workers=1)
    assert new_ans["qid"].to_list() == [10, 20, 30]
    assert actions.filter(pl.col("qid") == 30)["keys"][0].to_list() == []


def test_stage2_v52_bans_pc_sids_and_preserves_bitexact_scoring(tmp_path):
    # 1. Runtime rejection of pc_sids
    bad_spec = FeatureSpec(names=("e2e_rag", "cap_pc_sids"), monotone=(0, 1), arm="capped_prior", include_s1=False, include_shelf_flag=False)
    with pytest.raises(ValueError, match="bans pc_sids"):
        validate_kaggle_safe_spec(bad_spec)

    # 2. Export & reload bit-exact scoring on synthetic panel
    rng = np.random.default_rng(7)
    n_q, n_c = 6, 8
    rows = []
    for q in range(n_q):
        for c in range(n_c):
            rows.append({
                "qid": q,
                "ik14": f"IK{q:02d}{c:010d}",
                "formula": "C10H12O2" if c < 4 else "C10H14O2",
                "is_true": c == 0,
                "e2e_rag": float(rng.normal(2.0 if c == 0 else 0.0, 0.5)),
                "e2e_norag": float(rng.normal(1.5 if c == 0 else 0.0, 0.5)),
                "e2e_p_absent": 0.1,
                "fwd_ll": float(rng.normal(-5.0 if c == 0 else -10.0, 1.0)),
                "fwd_explained": 0.8 if c == 0 else 0.3,
                "tc_norag": float(rng.normal(1.0 if c == 0 else 0.0, 0.5)),
                "tc_rag": float(rng.normal(1.2 if c == 0 else 0.0, 0.5)),
                "tc_bi": float(rng.normal(0.8 if c == 0 else 0.0, 0.5)),
                "writer": float(rng.normal(-4.0 if c == 0 else -9.0, 1.0)),
                "writer_pmi": float(rng.normal(3.0 if c == 0 else 0.0, 1.0)),
                "writer_v5": float(rng.normal(-3.8 if c == 0 else -9.2, 1.0)),
                "writer_v5_pmi": float(rng.normal(3.2 if c == 0 else 0.0, 1.0)),
                "physical_neutral_mass": 300.0 + 10 * q,
                "ce_present": 1.0,
                "has_negative": 0.0,
                "has_na": 0.0,
                "has_cl": 0.0,
                "max_two_cut_hit": 1.0 if c == 0 else 0.0,
                "max_forward_explained": 0.8,
                "n_scans": 3.0,
                "median_peaks": 45.0,
                "in_pubchem": 1.0,
                "in_coconut": 1.0 if c < 2 else 0.0,
                "in_lotus": 0.0,
                "in_hmdb": 0.0,
                "in_chebi": 0.0,
                "in_lipidmaps": 0.0,
                "in_npatlas": 0.0,
                "in_library": 0.0,
                "generated": 0.0,
                "np_likeness": 0.5,
                "pc_literature": 10.0 if c == 0 else 1.0,
                "pc_synonyms": 12.0 if c == 0 else 2.0,
                "pc_patents": 4.0,
                "pc_n_cids": 2.0,
                "coconut_organisms": 3.0,
                "lotus_organisms": 1.0,
            })
    df = pl.DataFrame(rows)
    qdf = pl.DataFrame({
        "qid": list(range(n_q)),
        "physical_neutral_mass": [300.0 + 10 * q for q in range(n_q)],
        "ce_present": [1.0] * n_q,
        "has_negative": [0.0] * n_q,
        "has_na": [0.0] * n_q,
        "has_cl": [0.0] * n_q,
        "max_two_cut_hit": [1.0] * n_q,
        "max_forward_explained": [0.8] * n_q,
        "n_scans": [3.0] * n_q,
        "median_peaks": [45.0] * n_q,
    })
    floor_cols = ("e2e_rag", "e2e_norag", "fwd_ll", "tc_norag", "tc_rag", "tc_bi", "writer", "writer_pmi", "writer_v5", "writer_v5_pmi")
    floors = SpreadFloors(
        cols=floor_cols,
        floors=np.full(len(floor_cols), 0.5, dtype=np.float64),
    )
    X, spec = build_features(df, qdf, floors, arm="capped_prior", include_s1=False, include_shelf_flag=False)
    validate_kaggle_safe_spec(spec)
    y = df["is_true"].cast(pl.Int32).to_numpy()
    dtrain = lgb.Dataset(X, label=y, group=[n_c] * n_q, feature_name=list(spec.names))
    booster = lgb.train({"objective": "lambdarank", "num_leaves": 4, "min_child_samples": 2, "verbose": -1, "seed": 0}, dtrain, num_boost_round=5)
    expected = booster.predict(X)

    bdir = tmp_path / "s2_bundle"
    export_stage2_bundle(bdir, booster, spec, floors, tag="test-v5.2")
    ranker = Stage2V5Ranker(bdir)
    got = ranker.score_frame(df, qdf)
    np.testing.assert_allclose(got, expected, rtol=1e-7, atol=1e-7)
    # Invariance to shuffled rows AND shuffled queries (regression test for _query_top_and_entropy)
    perm = rng.permutation(len(df))
    q_perm = rng.permutation(len(qdf))
    got_shuffled = ranker.score_frame(df[perm.tolist()], qdf[q_perm.tolist()])
    np.testing.assert_allclose(got_shuffled, expected[perm], rtol=1e-7, atol=1e-7)
    got_masked = ranker.score_frame(df, qdf, mask_writer=True)
    assert np.isfinite(got_masked).all()


def test_engine_registry_hotswap_and_tamper_detection(tmp_path):
    bundle = tmp_path / "pkg"
    engines = {}
    for role in REQUIRED_ENGINES:
        p = bundle / f"engines/{role}/model.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"weights-{role}-v1".encode())
        engines[role] = {"path": p, "version": f"{role}-v1", "precision": "bf16", "bundle_relpath": f"engines/{role}/model.pt"}

    reg = build_engine_registry(engines, c3_pool="equal_48", c3_width=48)
    receipt.write(bundle / "engines.json", reg)
    verify_engine_registry(bundle)

    # Hot-swap E2E checkpoint -> new SHA-256 passes cleanly
    e2e_v101 = bundle / "engines/e2e/model.pt"
    e2e_v101.write_bytes(b"weights-e2e-v10.1-clean")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_engine_registry(bundle)
    engines["e2e"]["version"] = "e2e-v10.1"
    reg2 = build_engine_registry(engines, c3_pool="equal_48", c3_width=48)
    receipt.write(bundle / "engines.json", reg2)
    verified = verify_engine_registry(bundle)
    assert verified["engines"]["e2e"]["version"] == "e2e-v10.1"

    # Full bundle manifest verification
    rows, req = _synthetic_v7_candidates()
    cx, qx = feature_arrays(rows, req, ("omni",))
    fitted = fit_placement(cx, qx, np.searchsorted(req["qid"].to_numpy(), rows["qid"].to_numpy()),
                           (rows["r_v4"] == 1).to_numpy(), np.zeros((req.height, len(ACTIONS))), np.ones(req.height, dtype=bool))
    pm = bundle / "placement-v7/model.json"
    pm.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(pm, model_config(fitted, ("omni",), width=48, pool_name="equal_48", risk=1.0))
    hashes = {p.relative_to(bundle).as_posix(): receipt.file_digest(p) for p in sorted(bundle.rglob("*")) if p.is_file()}
    receipt.write(bundle / "casmi-c3-v7.json", {
        "format": V7_MANIFEST_FORMAT,
        "c3": {"pool": "equal_48", "width": 48, "placement": "placement-v7/model.json"},
        "files": hashes,
    })
    verify_v7_bundle(bundle)
    # Unbound extra file must be rejected
    (bundle / "rogue.txt").write_text("untracked")
    with pytest.raises(ValueError, match="unbound files"):
        verify_v7_bundle(bundle)
    (bundle / "rogue.txt").unlink()


def test_v7_placement_preserves_nan_gaps_and_checks_p_absent():
    rows, req = _synthetic_v7_candidates()
    rows_nan = rows.with_columns(
        pl.when(pl.col("qid") == 10).then(None).otherwise(pl.col("v5_gap")).alias("v5_gap")
    )
    cx, qx = feature_arrays(rows_nan, req, ("omni",))
    cand_names, q_names = feature_names(("omni",))
    v5_gap_col = cand_names.index("v5_gap_f")
    max_v5_col = q_names.index("max_v5_gap")
    # Missing v5_gap must stay NaN (not 0.0!) so standardize uses its missingness indicator
    assert np.isnan(cx[rows_nan["qid"].to_numpy() == 10, v5_gap_col]).all()
    assert np.isnan(qx[0, max_v5_col])
    # p_absent mismatch must raise
    fitted = fit_placement(cx, qx, np.searchsorted(req["qid"].to_numpy(), rows_nan["qid"].to_numpy()),
                           (rows_nan["r_v4"] == 1).to_numpy(), np.zeros((req.height, len(ACTIONS))), np.ones(req.height, dtype=bool))
    mdl = V7Placement(model_config(fitted, ("omni",), width=48, pool_name="equal_48", risk=1.0))
    bad_rows = rows_nan.with_columns((pl.col("p_absent") + 0.1).alias("p_absent"))
    with pytest.raises(ValueError, match="p_absent disagrees"):
        mdl.plan(bad_rows, req)


def test_transitive_script_closure_covers_v7_imports():
    from scripts.kaggle.c3_stage_v7_bundle import V7_KAGGLE_SCRIPTS, V7_SCRIPT_DEPS, _transitive_local_scripts

    closure = set(_transitive_local_scripts((*V7_KAGGLE_SCRIPTS, *V7_SCRIPT_DEPS, "src/casmi/stage2_v5/serve.py")))
    for required in (
        "kaggle/writer/c3_v7_infer.py",
        "kaggle/writer/c3_v7_pipeline.py",
        "kaggle/writer/v7_handoff.py",
        "kaggle/writer/v7_pipeline.py",
        "kaggle/writer/v7_stage2_infer.py",
        "scripts/aligned/w1_c3_rescue.py",
        "scripts/aligned/eval_core_decorator.py",
        "scripts/aligned/build_synth_v4_clean.py",
        "scripts/editsearch/c3_mixed_pack.py",
        "scripts/omni_np/v4_likelihood.py",
        "scripts/stage2_v5/features.py",
    ):
        assert required in closure, f"missing transitive dependency: {required}"


def test_e2e_table_perm_hard_release_gate(tmp_path):
    from scripts.kaggle.c3_stage_v7_bundle import E2E_TABLE_PERM_MAX, stage_v7

    assert E2E_TABLE_PERM_MAX == 0.100
    # 1. Missing e2e_table_perm MUST fail under release_ready=True
    with pytest.raises(ValueError, match="HARD RELEASE GATE FAILED"):
        stage_v7(out=tmp_path / "pkg1", release_ready=True, e2e_table_perm=None)
    # 2. E2E v10 / v10.1 (0.1067 / 0.1078) MUST fail under release_ready=True
    with pytest.raises(ValueError, match="HARD RELEASE GATE FAILED"):
        stage_v7(out=tmp_path / "pkg2", release_ready=True, e2e_table_perm=0.1067)
    with pytest.raises(ValueError, match="HARD RELEASE GATE FAILED"):
        stage_v7(out=tmp_path / "pkg3", release_ready=True, e2e_table_perm=0.1078)


def test_c3_v7_precomputed_stage2_db_tops_reuse_and_fallback():
    from c3_v7_infer import _extract_precomputed_db_tops

    parent = pl.DataFrame({
        "qid": [1, 1, 1, 2, 2],
        "ik14": ["A", "B", "C", "D", "E"],
        "smiles": ["CCO", "CCC", "CCN", "CCCC", "CCCO"],
        "formula": ["C2H6O", "C3H8", "C2H7N", "C4H10", "C3H8O"],
        "score": [3.0, 2.0, 1.0, 5.0, 4.0],
        "writer_v5": [-5.0, -3.2, -4.1, -6.0, -2.5],
        "writer": [-5.5, -3.8, -4.0, -6.2, -2.9],
    })
    res = _extract_precomputed_db_tops(parent, [1, 2])
    assert res is not None
    by_q = {int(r["qid"]): (r["db_v5_top"], r["db_v4_top"]) for r in res.to_dicts()}
    assert by_q[1] == (-3.2, -3.8)
    assert by_q[2] == (-2.5, -2.9)

    # Missing column -> fallback (returns None)
    assert _extract_precomputed_db_tops(parent.drop("writer_v5"), [1, 2]) is None
    # Incomplete finite values for one query -> fallback (returns None)
    bad = parent.with_columns(pl.when(pl.col("qid") == 2).then(float("nan")).otherwise(pl.col("writer_v5")).alias("writer_v5"))
    assert _extract_precomputed_db_tops(bad, [1, 2]) is None


def test_packed_run_sdpa_bucketed_chunked_exact_parity_and_padding_skip():
    import torch
    import torch.nn.functional as F

    from casmi.forward.cascade import _packed_run_sdpa

    torch.manual_seed(0)
    # Heterogeneous run lengths: small (5, 19), medium (73), large (310), plus a huge padding run (400)
    lens = [5, 19, 73, 310, 400]
    run = torch.cat([torch.full((c,), i, dtype=torch.int32) for i, c in enumerate(lens)])
    valid = run != 4  # last run is pure padding
    N, H, hd = int(run.numel()), 4, 16
    q = torch.randn(1, H, N, hd)
    k = torch.randn(1, H, N, hd)
    v = torch.randn(1, H, N, hd)

    # Dense exact reference
    mask = (run[:, None] == run[None, :])[None, None]
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    # 1. valid=None matches dense reference on EVERY slot (including padding run)
    got_all = _packed_run_sdpa(q, k, v, run)
    torch.testing.assert_close(got_all, ref, atol=1e-5, rtol=1e-5)

    # 2. valid=mask matches dense reference on ALL valid slots and zeroes padding run
    got_valid = _packed_run_sdpa(q, k, v, run, valid=valid)
    torch.testing.assert_close(got_valid[:, :, valid, :], ref[:, :, valid, :], atol=1e-5, rtol=1e-5)
    assert float(got_valid[:, :, ~valid, :].abs().max()) == 0.0

    # 3. Mixed Half/Float dtypes (reproducing T4 FP16 autocast rms_norm mismatch) must stay aligned & finite
    got_mixed = _packed_run_sdpa(q.half(), k.float(), v.half(), run, valid=valid)
    assert got_mixed.dtype == torch.float16
    assert torch.isfinite(got_mixed).all()
    torch.testing.assert_close(got_mixed[:, :, valid, :].float(), ref[:, :, valid, :], atol=5e-3, rtol=5e-3)

    # 4. Cached sdpa_plan built once per batch produces bit-exact identical output across layers
    from casmi.forward.cascade import _build_packed_sdpa_plan

    plan = _build_packed_sdpa_plan(run, valid=valid, h_ref=H)
    got_planned = _packed_run_sdpa(q, k, v, run, valid=valid, plan=plan)
    torch.testing.assert_close(got_planned, got_valid, atol=0.0, rtol=0.0)


def test_extract_two_tier_cores_handles_ez_bond_stereo_cleanly():
    from casmi.aligned.core_edit import extract_two_tier_cores
    from casmi.inverse.annotate import formula_counts

    donors = [
        (0, r"C/C=C/c1ccc(OC)cc1"),
        (1, r"CC(=O)O/C=C\c1ccc(O)c(OC)c1"),
        (2, r"CC1=C/C=C/C(C)=C\C=C\C(C)=C\C(=O)O1"),
    ]
    f_q = formula_counts(["C16H20O4"])[0].astype(np.int16)
    cores = extract_two_tier_cores(donors, f_q, max_cores=8, close_frac=0.40, deep_frac=0.25)
    assert len(cores) > 0
    assert all(isinstance(cs, str) and len(cs) > 0 for cs, _, _, _ in cores)


def test_v7_stage2_preserves_stage1_s1_aliases_before_forward_overwrite():
    from v7_stage2_infer import _attach_stage1_aliases

    proposals = pl.DataFrame({
        "qid": [1, 1],
        "ik14": ["A", "B"],
        "inv_max": [0.9, 0.4],
        "lib_sim_max": [0.8, 0.1],
        "lib_frag_max": [0.7, 0.2],
        "ana_max": [0.6, 0.3],
        "ana_wmean": [0.55, 0.25],
        "fwd_ll": [-12.0, -25.0],
        "fwd_explained": [0.65, 0.20],
    })
    aliased = _attach_stage1_aliases(proposals).drop(["fwd_ll", "fwd_explained"]).with_columns(
        pl.Series("fwd_ll", [-4.0, -18.0]),
        pl.Series("fwd_explained", [0.92, 0.35]),
    )
    assert aliased["s1_inv_max"].to_list() == [0.9, 0.4]
    assert aliased["s1_lib_sim_max"].to_list() == [0.8, 0.1]
    assert aliased["s1_lib_frag_max"].to_list() == [0.7, 0.2]
    assert aliased["s1_ana_max"].to_list() == [0.6, 0.3]
    assert aliased["s1_ana_wmean"].to_list() == [0.55, 0.25]
    # Stage-1 forward values MUST remain distinct from new Forward-v4.5 values!
    assert aliased["s1_fwd_ll"].to_list() == [-12.0, -25.0]
    assert aliased["fwd_ll"].to_list() == [-4.0, -18.0]
    assert aliased["s1_fwd_explained"].to_list() == [0.65, 0.20]
    assert aliased["in_k128"].to_list() == [1.0, 1.0]


def test_v7_pipeline_merge_stage2_parent_and_kernel_contract():
    from v7_pipeline import _merge_stage2_parent

    from scripts.kaggle.stage_arm_c3_v7 import KERNEL_SOURCE, V7_DATASET_SOURCES

    # Kernel compiles cleanly and attaches all 5 required Kaggle datasets
    compile(KERNEL_SOURCE, "casmi_arm_c3_v7.py", "exec")
    assert set(V7_DATASET_SOURCES) == {
        "marvintmb/casmi-assets",
        "marvintmb/casmi-overlay-c3-v5",
        "marvintmb/casmi-torch-site",
        "marvintmb/casmi-isomers-morgan2",
        "marvintmb/casmi-package-v7",
    }

    # Reranked K128 rows must sit strictly above tail rows; queries missing from Stage2 keep legacy order
    all_cands = pl.DataFrame({
        "qid": pl.Series([1, 1, 1, 2, 2], dtype=pl.UInt32),
        "ik14": ["A", "B", "C", "D", "E"],
        "smiles": ["CCO", "CCC", "CCN", "CCCC", "CCCO"],
        "formula": ["C2H6O", "C3H8", "C2H7N", "C4H10", "C3H8O"],
        "score": [10.0, 8.0, 5.0, 7.0, 2.0],
    })
    s2 = pl.DataFrame({
        "qid": pl.Series([1, 1], dtype=pl.Int64),
        "ik14": ["B", "A"],
        "smiles": ["CCC", "CCO"],
        "formula": ["C3H8", "C2H6O"],
        "score": [-1.0, -2.5],
        "writer_v5": [-3.0, -4.0],
        "writer": [-3.5, -4.5],
    })
    merged = _merge_stage2_parent(s2, all_cands)
    q1 = merged.filter(pl.col("qid") == 1)
    assert q1["ik14"].to_list() == ["B", "A", "C"]
    assert q1["score"][0] > q1["score"][1] > q1["score"][2]
    assert q1["writer_v5"].to_list()[:2] == [-3.0, -4.0]
    q2 = merged.filter(pl.col("qid") == 2)
    assert q2["ik14"].to_list() == ["D", "E"]
    assert q2["score"].to_list() == [7.0, 2.0]
