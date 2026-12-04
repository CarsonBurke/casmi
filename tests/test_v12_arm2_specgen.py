"""Unit tests for `v12` Arm1/Arm2 decision layer AND opt-in `SpecGen v4` Kaggle serving wiring."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from casmi.absent import slotfill  # noqa: E402
from casmi.v8_unify.decision import (  # noqa: E402
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    load_bundle,
    score_v11_unify_on_slot_fill,
)
from casmi.v10_native.specgen_serve import inject_c3_gated_written, merge_c3_pass2_scores  # noqa: E402
from casmi.writer.specgen_v4 import SpecEmbedDonorStore  # noqa: E402
from scripts.v10_release.build_kaggle_v10 import (  # noqa: E402
    LIBRARY_STORE_FILES,
    SPECGEN_DONOR_STORE_FILES,
    stage_v10_dataset,
)


def test_score_v11_unify_preserves_db_rescue_and_specgen_written_with_rdkit_formula() -> None:
    """`_append_rescued_slate_rows` must handle BOTH DB-rescued members AND `SpecGen v4` written hypotheses."""
    bundle = load_bundle(REPO_ROOT / "configs/v11_unify_bundle.json")
    names = ("f0_gap", "f0_rank", "a_gap", "q_gap", "pmi_gap", "is_write")
    theta = np.array([0.4, -0.3, 0.3, 0.2, 0.1, -0.1], dtype=np.float64)
    sf_w = slotfill.Weights.of("test-v12", names, theta, np.zeros_like(theta), np.ones_like(theta), 0.1, {"stage": {}})

    # Full Stage-A slot_fill: 2 DB members + 1 edit on qid=1 (no written rows after legacy pruning)
    full_slots = pl.DataFrame(
        {
            "qid": [1, 1, 1],
            "ik14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
            "smiles": ["CCO", "CCC", "CCCO"],
            "formula": ["C2H6O", "C3H8", "C3H8O"],
            "member": [True, True, False],
            "written": [False, False, False],
            "generated": [False, False, True],
            "hyp": [False, False, True],
            "release": [-1.0, -2.0, -3.0],
            "s": [1.0, 0.2, None],
            "s2": [1.0, 0.2, None],
            "q": [0.5, 0.1, None],
            "prior": [-1.0, -1.0, None],
            "pmi": [1.5, 1.1, None],
            "sampled": [None, None, None],
            "w_rank": [None, None, None],
            "f0": [-0.5, -1.0, -0.8],
            "a": [None, None, -1.2],
        }
    )

    # Scored slate adds:
    # - qid=1: 1 DB-rescued member (written=False, "CC(=O)O")
    # - qid=1: 1 SpecGen v4 written row with formula=None ("c1ccccc1" -> RDKit CalcMolFormula = "C6H6") and strong physics!
    # - qid=1: 1 SpecGen v4 written row colliding in ik14 with "CCO" but different smiles ("CC(=O)C") -> disambiguated!
    # - qid=1: 1 duplicate SpecGen v4 written row with same smiles "CCO" -> must be deduplicated!
    # - qid=2: EMPTY-DB query (0 rows in full_slots!) with 2 SpecGen v4 written rows -> must emit cleanly with 0 NaNs!
    scored_slate = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 1, 1, 1, 2, 2],
            "ik14": [
                "AAAAAAAAAAAAAA",
                "BBBBBBBBBBBBBB",
                "CCCCCCCCCCCCCC",
                "DDDDDDDDDDDDDD",
                "EEEEEEEEEEEEEE",
                "AAAAAAAAAAAAAA",
                "FFFFFFFFFFFFFF",
                "GGGGGGGGGGGGGG",
                "HHHHHHHHHHHHHH",
            ],
            "smiles": ["CCO", "CCC", "CCCO", "CC(=O)O", "c1ccccc1", "CC(=O)C", "CCO", "c1ccncc1", "CC(C)O"],
            "formula": ["C2H6O", "C3H8", "C3H8O", "C2H4O2", None, "C3H6O", "C2H6O", None, "C3H8O"],
            "written": [False, False, False, False, True, True, True, True, True],
            "member": [True, True, False, True, False, False, False, False, False],
            "hyp": [False, False, True, False, True, True, True, True, True],
            "w_rank": [None, None, None, None, 1, 2, 3, 1, 2],
            "a": [None, None, -1.2, None, -0.3, -1.5, -2.0, -0.4, -1.1],
            "specuni_rag": [0.2, -0.5, -0.3, 0.5, 3.5, 0.1, -1.0, 2.2, 0.4],
            "specuni_norag": [0.1, -0.4, -0.2, 0.4, 3.2, 0.0, -1.0, 2.0, 0.3],
            "specuni_fwd": [0.1, -0.3, -0.2, 0.3, 2.8, 0.0, -1.0, 1.8, 0.2],
            "phys_e2e_tta": [0.1, -0.5, -0.2, 0.4, 3.8, 0.0, -1.0, 2.5, 0.5],
            "phys_tc_v3_rag": [0.1, -0.4, -0.2, 0.3, 3.1, 0.0, -1.0, 1.9, 0.3],
            "phys_fwd40_bilat": [0.1, -0.4, -0.2, 0.4, 3.6, 0.0, -1.0, 2.3, 0.4],
            "phys_fwd45_tta_ll": [0.1, -0.4, -0.2, 0.4, 3.4, 0.0, -1.0, 2.1, 0.3],
            "fh_logp": [-1.2, -2.0, -1.5, -0.8, -0.05, -1.8, -1.2, -0.1, -1.0],
            "fh_prob": [0.10, 0.05, 0.08, 0.15, 0.85, 0.06, 0.10, 0.80, 0.15],
            "fh_rank": [2, 4, 3, 2, 1, 5, 2, 1, 2],
        }
    )

    top25, scores, diag = score_v11_unify_on_slot_fill(full_slots, scored_slate, bundle, sf_w, k=25, workers=1)
    assert diag["rescued_rows_included"] == 1
    assert diag["written_rows_included"] == 4  # 2 on qid=1 + 2 on empty-DB qid=2
    assert diag["dup_metric_key_qids"] == 0
    assert diag["nan_count"] == 0
    assert np.isfinite(scores).all()
    by_q = {int(q): sm for q, sm in top25.select("qid", "smiles").iter_rows()}
    emitted_q1 = by_q[1]
    assert len(emitted_q1) == 6  # 3 original + 1 DB rescued + 2 unique SpecGen written (duplicate CCO dropped!)
    assert "c1ccccc1" in emitted_q1
    assert "CC(=O)O" in emitted_q1
    assert emitted_q1.index("c1ccccc1") <= 1
    emitted_q2 = by_q[2]
    assert emitted_q2 == ["c1ccncc1", "CC(C)O"]


def test_merge_c3_pass2_scores_anchors_specuni_and_e2e_and_preserves_empty_db() -> None:
    """Pass-1-anchored merge keeps Pass-1 members bit-identical and affine-aligns both SpecUni and E2E."""
    p1 = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2],
            "ik14": ["M1", "M2", "OLDW", "M3"],
            "member": [True, True, False, True],
            "written": [False, False, True, False],
            "hyp": [False, False, True, False],
            "specuni_rag": [2.0, 0.0, -1.0, 1.5],
            "phys_e2e_tta": [4.0, 2.0, 0.5, 3.0],
            "specuni_p_absent": [0.60, 0.60, 0.60, 0.10],
            "e2e_p_absent": [0.55, 0.55, 0.55, 0.08],
        }
    )
    # Pass-2 on gated qid=1 has shifted mean/sd on members (+10 shift, 2x scale) + new written row + empty-DB qid=3
    p2 = pl.DataFrame(
        {
            "qid": [1, 1, 1, 3],
            "ik14": ["M1", "M2", "SGW1", "SGW3"],
            "member": [True, True, False, False],
            "written": [False, False, True, True],
            "hyp": [False, False, True, True],
            "specuni_rag": [14.0, 10.0, 16.0, 2.5],  # member mu2=12, sd2=2*sd1 -> 16 maps to 1 + 0.5*(16-12) = 3.0!
            "phys_e2e_tta": [28.0, 24.0, 30.0, 1.8],  # member mu2=26, sd2=2*sd1 -> 30 maps to 3 + 0.5*(30-26) = 5.0!
            "specuni_p_absent": [0.90, 0.90, 0.90, 0.95],
            "e2e_p_absent": [0.88, 0.88, 0.88, 0.92],
        }
    )
    merged = merge_c3_pass2_scores(p1, p2, gated_qids=[1, 3], drop_legacy_written_ungated=True, anchor_pass1_nonwritten=True)
    # OLDW dropped, M1/M2/M3 untouched, SGW1 affine-aligned to Pass-1, SGW3 (empty-DB) untouched
    assert "OLDW" not in merged["ik14"].to_list()
    m1 = merged.filter((pl.col("qid") == 1) & (pl.col("ik14") == "M1"))
    assert m1["specuni_rag"][0] == pytest.approx(2.0, abs=1e-12)
    assert m1["phys_e2e_tta"][0] == pytest.approx(4.0, abs=1e-12)

    sg1 = merged.filter((pl.col("qid") == 1) & (pl.col("ik14") == "SGW1"))
    assert sg1["specuni_rag"][0] == pytest.approx(3.0, abs=1e-9)
    assert sg1["phys_e2e_tta"][0] == pytest.approx(5.0, abs=1e-9)
    assert sg1["specuni_p_absent"][0] == pytest.approx(0.60, abs=1e-12)
    assert sg1["e2e_p_absent"][0] == pytest.approx(0.55, abs=1e-12)

    sg3 = merged.filter((pl.col("qid") == 3) & (pl.col("ik14") == "SGW3"))
    assert sg3["specuni_rag"][0] == pytest.approx(2.5, abs=1e-12)
    assert sg3["specuni_p_absent"][0] == pytest.approx(0.95, abs=1e-12)


def _create_dummy_donor_store(path: Path, *, include_train_files: bool = True) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "meta.json").write_text(json.dumps({"d_emb": 8, "n_donors": 2, "k_retrieve": 2}))
    np.save(path / "adduct_carrier.npy", np.zeros((4, 3), dtype=np.float32))
    np.save(path / "donor_cc_mz.npy", np.zeros(4, dtype=np.float32))
    np.save(path / "donor_cc_off.npy", np.array([0, 2, 4], dtype=np.int64))
    np.save(path / "donor_cc_w.npy", np.ones(4, dtype=np.float32))
    np.save(path / "donor_emb.npy", np.zeros((2, 8), dtype=np.float32))
    np.save(path / "donor_formula.npy", np.zeros((2, 10), dtype=np.int16))
    pl.DataFrame({"key": ["K1", "K2"]}).write_parquet(path / "donor_keys.parquet")
    np.save(path / "donor_len.npy", np.array([2, 2], dtype=np.int32))
    np.save(path / "donor_mass.npy", np.array([100.0, 200.0], dtype=np.float32))
    np.save(path / "donor_tok.npy", np.array([1, 2, 1, 2], dtype=np.uint8))
    np.save(path / "donor_tok_off.npy", np.array([0, 2, 4], dtype=np.int64))
    if include_train_files:
        np.save(path / "train_nb.npy", np.zeros((2, 2), dtype=np.int32))
        np.save(path / "train_sim.npy", np.zeros((2, 2), dtype=np.float32))
        np.save(path / "train_wpack_to_se.npy", np.zeros(2, dtype=np.int32))


def test_specgen_donor_store_loads_without_train_arrays(tmp_path: Path) -> None:
    """Inference-only staged `SpecEmbedDonorStore` without `train_*.npy` loads cleanly."""
    ds_dir = tmp_path / "donor_infer_only"
    _create_dummy_donor_store(ds_dir, include_train_files=False)
    store = SpecEmbedDonorStore(ds_dir)
    assert store.n_donors == 2
    assert store.train_nb is None
    assert store.train_sim is None
    assert store.train_wpack_to_se is None
    assert store.donor_keys == ["K1", "K2"]


@pytest.mark.slow(reason="runs full src/casmi staging and AST transitive import audit twice")
def test_build_kaggle_v10_specgen_v4_opt_in_and_disabled_default(tmp_path: Path) -> None:
    """`stage_v10_dataset` keeps `specgen_v4.enabled=False` by default and stages cleanly when opted in."""
    su_ckpt = tmp_path / "su_c1rag.pt"
    su_ckpt.write_bytes(b"specuni")
    c1_ckpt = tmp_path / "c1.pt"
    c1_ckpt.write_bytes(b"c1")
    se_ckpt = tmp_path / "se_v2.pt"
    se_ckpt.write_bytes(b"specembed")
    sg_ckpt = tmp_path / "sg_v4.pt"
    sg_ckpt.write_bytes(b"specgen_v4")

    lib_dir = tmp_path / "library_open_v2"
    (lib_dir / "spectra_store").mkdir(parents=True)
    pl.DataFrame({"smiles": ["CCO"], "key": ["K1"]}).write_parquet(lib_dir / "structures.parquet")
    for fn in LIBRARY_STORE_FILES:
        (lib_dir / "spectra_store" / fn).write_bytes(b"x")

    donor_dir = tmp_path / "specgen_v4_donor_store_v4clean"
    _create_dummy_donor_store(donor_dir, include_train_files=True)

    # 1. Default disabled -> exact v11 behavior
    out_off = tmp_path / "stage_off"
    res_off = stage_v10_dataset(
        repo_root=REPO_ROOT,
        arm_name="test-v11-off",
        specuni_ckpts=[("data10x_v1_c1rag", su_ckpt)],
        c1_ckpt=c1_ckpt,
        library_gnps_dir=lib_dir,
        out_dir=out_off,
    )
    assert res_off["missing_imports"] == []
    hdr_off = json.loads((out_off / "casmi-v10-release.json").read_text())
    assert hdr_off["specgen_v4"] == {"enabled": False}
    assert not (out_off / "specgen_v4").exists()

    # 2. Opt-in SpecGen v4 -> stages ckpt + 12 inference-only donor files + reuses matching SpecUni trunk
    out_on = tmp_path / "stage_on"
    res_on = stage_v10_dataset(
        repo_root=REPO_ROOT,
        arm_name="test-v12-specgen",
        specuni_ckpts=[("data10x_v1_c1rag", su_ckpt)],
        c1_ckpt=c1_ckpt,
        library_gnps_dir=lib_dir,
        out_dir=out_on,
        specgen_v4_ckpt=sg_ckpt,
        specgen_v4_donor_store=donor_dir,
        specgen_v4_trunk_ckpt=su_ckpt,
        specgen_v4_specembed_ckpt=se_ckpt,
        specgen_v4_c3_gate_frac=0.25,
    )
    assert res_on["missing_imports"] == []
    hdr_on = json.loads((out_on / "casmi-v10-release.json").read_text())
    sg_hdr = hdr_on["specgen_v4"]
    assert sg_hdr["enabled"] is True
    assert sg_hdr["c3_gate_frac"] == pytest.approx(0.25)
    assert sg_hdr["trunk_relpath"] == hdr_on["specuni_relpaths"][0]  # Zero duplicate trunk weights!
    assert (out_on / sg_hdr["ckpt_relpath"]).is_file()
    assert (out_on / sg_hdr["specembed_relpath"]).is_file()
    staged_donor = out_on / sg_hdr["donor_store_relpath"]
    for fn in SPECGEN_DONOR_STORE_FILES:
        assert (staged_donor / fn).is_file()
    # Training indices must NOT be shipped to Kaggle
    assert not (staged_donor / "train_nb.npy").exists()
    # Must load cleanly into SpecEmbedDonorStore
    store = SpecEmbedDonorStore(staged_donor)
    assert store.n_donors == 2


def _make_synthetic_v12_panel() -> tuple[pl.DataFrame, np.ndarray, pl.DataFrame, slotfill.Weights]:
    rng = np.random.default_rng(12345)
    rows: list[dict] = []
    truth: list[bool] = []
    owners: list[dict] = []
    for q in range(1, 25):
        cls = "C1" if q <= 8 else ("C2" if q <= 16 else "C3")
        owners.append({"qid": q, "cls": cls, "is_disjoint": q % 2 == 0, "family": f"fam_{q % 6}"})
        for j in range(6):
            is_hyp = j >= 4
            is_true = (j == 0 and cls != "C3") or (j == 4 and cls == "C3")
            f = "C6H12O6" if j < 3 or j == 4 else "C6H10O5"
            base = 2.0 if is_true else rng.normal(0.0, 0.5)
            rows.append(
                {
                    "qid": q,
                    "ik14": f"IK{q:04d}{j:08d}",
                    "smiles": "CCO",
                    "formula": f,
                    "member": not is_hyp,
                    "written": False,
                    "generated": is_hyp,
                    "hyp": is_hyp,
                    "release": float(-(j + 1)),
                    "s": float(base + rng.normal(0.0, 0.2)) if not is_hyp else None,
                    "s2": float(base + rng.normal(0.0, 0.2)),
                    "a": float(base + rng.normal(0.0, 0.3)),
                    "q": float(base + rng.normal(0.0, 0.3)) if cls != "C3" else float(rng.normal(0.0, 0.3)),
                    "pmi": float(base + rng.normal(0.0, 0.3)),
                    "f0": float(-0.1 if f == "C6H12O6" else -1.5),
                    "fh_logp": float(-0.2 if f == "C6H12O6" else -2.0),
                    "fh_prob": float(0.8 if f == "C6H12O6" else 0.1),
                    "n_members": 3 if f == "C6H12O6" else 1,
                    "n_listed": 6,
                    "w_rank": None,
                    "prior": 0.0,
                    "sampled": False,
                    "specuni_rag": float(base + rng.normal(0.0, 0.2)),
                    "specuni_norag": float(base + rng.normal(0.0, 0.2)),
                    "specuni_fwd": float(base + rng.normal(0.0, 0.2)),
                    "specuni_p_absent": float(0.75 if cls == "C3" else 0.15),
                    "e2e_score": float(base + rng.normal(0.0, 0.2)),
                    "tc_v3_rag": float(base + rng.normal(0.0, 0.2)),
                    "tc_v3_norag": float(base + rng.normal(0.0, 0.2)),
                    "fwd5_bilat": float(base + rng.normal(0.0, 0.2)),
                    "fwd45_tta_ll": float(base + rng.normal(0.0, 0.2)),
                    "c1_prob": float(0.92 if (cls == "C1" and j == 0) else 0.05),
                }
            )
            truth.append(is_true)
    names = ("f0_gap", "f0_rank", "a_gap", "q_gap", "pmi_gap", "is_write")
    theta = np.array([0.4, -0.3, 0.3, 0.2, 0.1, -0.1], dtype=np.float64)
    sf_w = slotfill.Weights.of("test-v12", names, theta, np.zeros_like(theta), np.ones_like(theta), 0.1, {"stage": {}})
    return pl.DataFrame(rows), np.asarray(truth, dtype=bool), pl.DataFrame(owners), sf_w


def test_v12_arm1_cf_v12_and_wf_anchor_blend_roundtrip_and_zero_nan() -> None:
    """v12 Arm1 (r5_corr + w_pq_ood + cf_v12_mode + OOD-adaptive WF+CF blend) must roundtrip bit-exact."""
    import dataclasses

    slots, truth, owners, sf_w = _make_synthetic_v12_panel()
    phys = PurePhysicsModel(
        engine_cols=("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v11_family"),
        weights=(0.25, 0.25, 0.10, 0.40),
        alpha_bilat=1.0,
        w_su_inv_ortho=0.05,
        formula_local_cols=(),
        align_partial_coverage=True,
    )
    wf_anc = Arm1WithinFormulaModel.fit(
        slots,
        truth,
        owners,
        physics_model=phys,
        slotfill_weights=sf_w,
        extra_plugin_cols=("c1_prob",),
        cross_formula_member=False,
        fit_hyp_upgrade=False,
        null_safe_f0=True,
        additive_phys=True,
        score_written_hyp_phys=True,
    )
    cf12 = Arm1WithinFormulaModel.fit(
        slots,
        truth,
        owners,
        physics_model=phys,
        slotfill_weights=sf_w,
        extra_plugin_cols=("c1_prob",),
        cross_formula_member=True,
        fit_hyp_upgrade=True,
        fit_hyp_fh=True,
        null_safe_f0=True,
        additive_phys=True,
        score_written_hyp_phys=True,
        use_r5_corr_pq_q=True,
        fit_pq_ood=True,
        cf_v12_mode=True,
    )
    blend = dataclasses.replace(cf12, wf_anchor_model=wf_anc.to_dict(), cf_blend_base=0.35, cf_blend_ood=0.50)

    # JSON roundtrip must be bit-exact
    rt = Arm1WithinFormulaModel.from_dict(json.loads(json.dumps(blend.to_dict())))
    assert rt.use_r5_corr_pq_q is True
    assert rt.cf_v12_mode is True
    assert rt.wf_anchor_model is not None
    assert len(rt.gate_weights) == 5

    mod1, sc1, hm1, _ = blend.apply_to_slots(slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
    mod2, sc2, hm2, _ = rt.apply_to_slots(slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
    assert np.allclose(sc1, sc2, atol=1e-12)
    assert np.allclose(np.nan_to_num(hm1), np.nan_to_num(hm2), atol=1e-12)
    assert np.isfinite(sc1).all()
    assert "__g_c2" in mod1.columns
    g_vals = mod1["__g_c2"].to_numpy()
    assert np.all((g_vals >= 0.0) & (g_vals <= 1.0))

    # Empty-slots and written-only-slots edge cases must not crash
    mod_e, sc_e, hm_e, _ = rt.apply_to_slots(slots.head(0), sf_w)
    assert mod_e.is_empty() and len(sc_e) == 0 and "__g_c2" in mod_e.columns
    written_only = slots.head(2).with_columns(pl.lit(True).alias("written"), pl.lit(False).alias("member"), pl.lit(True).alias("hyp"))
    mod_w, sc_w, hm_w, _ = rt.apply_to_slots(written_only, sf_w)
    assert mod_w.height == 2 and np.isfinite(sc_w).all()


def test_v12_arm2_zero_shift_features_and_kaggle_column_parity() -> None:
    """v12 Arm2 zero-shift features must fit cleanly and produce bit-exact scores on Kaggle column aliases."""
    slots, truth, owners, sf_w = _make_synthetic_v12_panel()
    phys = PurePhysicsModel(
        engine_cols=("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v11_family"),
        weights=(0.25, 0.25, 0.10, 0.40),
        alpha_bilat=1.0,
        w_su_inv_ortho=0.05,
        formula_local_cols=(),
        align_partial_coverage=True,
    )
    cf12 = Arm1WithinFormulaModel.fit(
        slots,
        truth,
        owners,
        physics_model=phys,
        slotfill_weights=sf_w,
        extra_plugin_cols=("c1_prob",),
        cross_formula_member=True,
        fit_hyp_upgrade=True,
        fit_hyp_fh=True,
        null_safe_f0=True,
        additive_phys=True,
        score_written_hyp_phys=True,
        use_r5_corr_pq_q=True,
        fit_pq_ood=True,
        cf_v12_mode=True,
    )
    mod, sc1b, hyp_m, _ = cf12.apply_to_slots(slots, sf_w, upgrade_hypotheses=True, member_only_within_formula=True)
    v12_feats = (
        "inc_g",
        "s2_g",
        "pm_pos",
        "pm1_pos",
        "su1_pos",
        "e2e1_pos",
        "top1_phys_pos",
        "sunr_m1_level",
        "h1_m_level",
        "u_m1_margin_z",
        "c1_strong",
    )
    arm2 = Arm2CrossChannelInterleave.fit(
        mod,
        sc1b,
        hyp_m,
        truth,
        owners,
        include_fh_hm_gap=False,
        use_post_slotfill_h1_rel=True,
        pi_feature_names=v12_feats,
        c3_absence_damping=0.85,
        top_k_sd=25,
        member_gap_col="__u_member",
    )
    sc_off, qpi_off = arm2.score(mod, sc1b, hyp_m)
    assert np.isfinite(sc_off).all()
    assert np.all((qpi_off["pi"].to_numpy() > 0.0) & (qpi_off["pi"].to_numpy() < 1.0))

    # Kaggle serving aliases (`phys_e2e_tta` instead of `e2e_score`) must produce bit-exact parity
    mod_kag = mod.rename({"e2e_score": "phys_e2e_tta"})
    sc_kag, qpi_kag = arm2.score(mod_kag, sc1b, hyp_m)
    assert np.allclose(sc_off, sc_kag, atol=1e-12)
    assert np.allclose(qpi_off["pi"].to_numpy(), qpi_kag["pi"].to_numpy(), atol=1e-12)

    # JSON roundtrip
    rt2 = Arm2CrossChannelInterleave.from_dict(json.loads(json.dumps(arm2.to_dict())))
    sc_rt, _ = rt2.score(mod, sc1b, hyp_m)
    assert np.allclose(sc_off, sc_rt, atol=1e-12)


def test_v11_unify_bundle_backward_parity() -> None:
    """Committed configs/v11_unify_bundle.json must retain exact v11 defaults (zero behavior change)."""
    b = load_bundle(REPO_ROOT / "configs/v11_unify_bundle.json")
    a1 = b.arm1_within_formula
    assert a1.use_r5_corr_pq_q is False
    assert a1.cf_v12_mode is False
    assert a1.wf_anchor_model is None
    assert a1.w_pq_ood == 0.0
    assert a1.w_s2_f == 0.0
    assert a1.w_s_q == 0.0
    assert len(a1.gate_weights) == 4


def test_v12_bundle_ranks_live_rescued_db_truth_first_and_handles_empty_slots() -> None:
    """Red-Team P0 #3 & P1 #6: v12 cf_v12 + wf_anchor_model must NOT crush FormulaHead-rescued >10ppm DB rows,
    and score_v11_unify_on_slot_fill must emit SpecGen v4 written rows even when full_slots is empty."""
    v12_bundle = load_bundle(REPO_ROOT / "configs/v12_unify_bundle.json")
    assert v12_bundle.arm1_within_formula.cf_v12_mode is True
    assert v12_bundle.arm1_within_formula.wf_anchor_model is not None

    names = ("f0_gap", "f0_rank", "a_gap", "q_gap", "pmi_gap", "is_write")
    theta = np.array([0.4, -0.3, 0.3, 0.2, 0.1, -0.1], dtype=np.float64)
    sf_w = slotfill.Weights.of("test-v12-resc", names, theta, np.zeros_like(theta), np.ones_like(theta), 0.1, {"stage": {}})

    # Query 1: 2 weak Stage-A members (wrong formula) + 1 edit; scored_slate adds a strong FormulaHead-rescued
    # >10ppm DB truth ("RESCUED_TRUTH") that has NO Stage-A s2/f0/release!
    full_slots = pl.DataFrame(
        {
            "qid": [1, 1, 1],
            "ik14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
            "smiles": ["CCO", "CCC", "CCCO"],
            "formula": ["C2H6O", "C3H8", "C3H8O"],
            "member": [True, True, False],
            "written": [False, False, False],
            "generated": [False, False, True],
            "hyp": [False, False, True],
            "release": [-1.0, -2.0, -3.0],
            "s": [0.2, 0.1, None],
            "s2": [0.2, 0.1, 0.0],
            "a": [0.0, 0.0, 0.1],
            "q": [0.1, 0.0, 0.0],
            "prior": [0.0, 0.0, 0.0],
            "pmi": [0.1, 0.0, 0.0],
            "f0": [-0.5, -1.0, -1.0],
            "sampled": [0.0, 0.0, 0.0],
            "w_rank": pl.Series([None, None, None], dtype=pl.Null),
        }
    )
    scored_slate = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1],
            "ik14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"],
            "smiles": ["CCO", "CCC", "CCCO", "c1ccccc1O"],
            "formula": ["C2H6O", "C3H8", "C3H8O", "C6H6O"],
            "member": [True, True, False, True],
            "written": [False, False, False, False],
            "hyp": [False, False, True, False],
            "w_rank": [None, None, None, None],
            "specuni_rag": [-1.5, -2.0, -2.5, 4.5],
            "specuni_norag": [-1.5, -2.0, -2.5, 4.5],
            "specuni_fwd": [-1.5, -2.0, -2.5, 4.5],
            "specuni_p_absent": [0.05, 0.05, 0.05, 0.05],
            "phys_e2e_tta": [-1.5, -2.0, -2.5, 4.5],
            "phys_tc_v3_rag": [-1.5, -2.0, -2.5, 4.5],
            "phys_tc_v3_norag": [-1.5, -2.0, -2.5, 4.5],
            "phys_fwd40_bilat": [-1.5, -2.0, -2.5, 4.5],
            "phys_fwd45_tta_ll": [-1.5, -2.0, -2.5, 4.5],
            "fh_logp": [-3.5, -4.0, -4.0, -0.02],
            "fh_prob": [0.01, 0.005, 0.005, 0.98],
            "c1_prob": [0.0, 0.0, 0.0, 0.95],
        }
    )
    top25, scores, diag = score_v11_unify_on_slot_fill(
        full_slots, scored_slate, v12_bundle, sf_w, workers=1
    )
    assert diag["rescued_rows_included"] == 1
    assert diag["nan_count"] == 0
    assert np.isfinite(scores).all()
    emitted_q1 = top25.filter(pl.col("qid") == 1)["smiles"][0]
    assert emitted_q1[0] == "c1ccccc1O", f"Live rescued >10ppm DB truth must rank #1, got {emitted_q1}"

    # P1 #6: Empty full_slots + non-empty SpecGen v4 written scored_slate must emit written SMILES (never drop!)
    empty_written_slate = pl.DataFrame(
        {
            "qid": [99, 99],
            "ik14": ["WWWWWWWWWWWW01", "WWWWWWWWWWWW02"],
            "smiles": ["c1ccccc1O", "CCO"],
            "formula": ["", ""],
            "member": [False, False],
            "written": [True, True],
            "hyp": [True, True],
            "w_rank": [1.0, 2.0],
            "specuni_rag": [2.5, 0.5],
            "specuni_norag": [2.5, 0.5],
            "specuni_fwd": [2.5, 0.5],
            "specuni_p_absent": [0.95, 0.95],
            "phys_e2e_tta": [2.5, 0.5],
            "phys_tc_v3_rag": [2.5, 0.5],
            "phys_tc_v3_norag": [2.5, 0.5],
            "phys_fwd40_bilat": [2.5, 0.5],
            "phys_fwd45_tta_ll": [2.5, 0.5],
            "fh_logp": [-0.1, -1.0],
            "fh_prob": [0.9, 0.1],
            "c1_prob": [0.0, 0.0],
        }
    )
    top25_e, sc_e, diag_e = score_v11_unify_on_slot_fill(
        full_slots.head(0), empty_written_slate, v12_bundle, sf_w, workers=1
    )
    assert diag_e["written_rows_included"] == 2
    assert np.isfinite(sc_e).all()
    assert top25_e.height == 1
    assert set(top25_e["smiles"][0]) == {"c1ccccc1O", "CCO"}


def test_specgen_serve_null_dtype_and_tilde_metric_key_dedup() -> None:
    """Red-Team P0 #4 & P1 #5: pl.Null columns and '~<hash>' surrogate keys must not crash or duplicate."""
    from casmi.v8_unify.replay import resolve_metric_keys

    true_mk_cco = resolve_metric_keys(["CCO"], {}, workers=1)["CCO"]
    true_mk_new = resolve_metric_keys(["c1ccccc1O"], {}, workers=1)["c1ccccc1O"]

    pre_slate = pl.DataFrame(
        {
            "qid": [10],
            "ik14": ["LFQSCWFLJHTTHZ"],
            "metric_key": ["~deadbeef1234"],  # certified-singleton surrogate key for CCO
            "smiles": ["CCO"],
            "formula": ["C2H6O"],
            "written": [False],
            "hyp": [False],
            "member": [True],
            "w_rank": pl.Series([None], dtype=pl.Null),
        }
    )
    written_df = pl.DataFrame(
        {
            "qid": [10, 10],
            "ik14": ["LFQSCWFLJHTTHZ", "ISWSIDIOOBJBQZ"],
            "metric_key": [true_mk_cco, true_mk_new],
            "smiles": ["CCO", "c1ccccc1O"],
            "formula": ["C2H6O", "C6H6O"],
            "written": [True, True],
            "hyp": [True, True],
            "member": [False, False],
            "w_rank": [1.0, 2.0],
        }
    )
    merged_pre, inj_stats = inject_c3_gated_written(
        pre_slate, written_df, gated_qids=[10], drop_legacy_written_ungated=True
    )
    # CCO must be deduplicated against "~deadbeef1234"; ONLY c1ccccc1O should be injected!
    assert inj_stats["written_injected"] == 1
    assert merged_pre.filter(pl.col("written"))["smiles"].to_list() == ["c1ccccc1O"]

    # merge_c3_pass2_scores with pl.Null w_rank on pass1_scored AND empty pass1_scored must not crash
    p1 = pre_slate.with_columns(
        pl.Series("specuni_rag", [1.0]),
        pl.Series("specuni_norag", [1.0]),
        pl.Series("specuni_fwd", [1.0]),
        pl.Series("specuni_p_absent", [0.8]),
    )
    p2 = merged_pre.with_columns(
        pl.Series("specuni_rag", [1.2, 2.5]),
        pl.Series("specuni_norag", [1.2, 2.5]),
        pl.Series("specuni_fwd", [1.2, 2.5]),
        pl.Series("specuni_p_absent", [0.9, 0.9]),
        pl.Series("phys_e2e_tta", [0.5, 2.0]),
    )
    out = merge_c3_pass2_scores(p1, p2, gated_qids=[10], anchor_pass1_nonwritten=True)
    assert out.height == 2
    out_empty_p1 = merge_c3_pass2_scores(p1.head(0), p2, gated_qids=[10], anchor_pass1_nonwritten=True)
    assert out_empty_p1.height == 1
    assert "phys_e2e_tta" in out_empty_p1.columns
