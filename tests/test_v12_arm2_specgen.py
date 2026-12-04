"""Unit tests for `v12` Arm1/Arm2 decision layer AND opt-in `SpecGen v4` Kaggle serving wiring."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from casmi.absent import slotfill  # noqa: E402
from casmi.v8_unify.decision import (  # noqa: E402
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    _append_rescued_slate_rows,
    load_bundle,
    score_v11_unify_on_slot_fill,
)
from casmi.v10_native.formula_v11 import _select_fh_query_rows  # noqa: E402
from casmi.v10_native.release_gate import check_staged_dataset  # noqa: E402
from casmi.v10_native.serve import (  # noqa: E402
    OrthogonalPhysicsConfig,
    V10NativeConfig,
    allocate_v10_native_slots,
    fuse_v10_or_v11_consensus,
)
from casmi.v10_native.specgen_serve import (  # noqa: E402
    BlindFormulaPlanConfig,
    C3GateConfig,
    inject_c3_gated_written,
    merge_c3_pass2_scores,
    plan_blind_formula_targets,
    recompute_consensus_for_specgen_affected_queries,
    retrieve_specgen_v4_donors_blind,
    select_c3_gate_queries,
    validate_specgen_specembed_compatibility,
)
from casmi.writer.specgen_v4 import SPECGEN_DONOR_STORE_INFER_FILES, SpecEmbedDonorStore  # noqa: E402
from scripts.v10_release.build_kaggle_v10 import (  # noqa: E402
    LIBRARY_STORE_FILES,
    SPECGEN_DONOR_STORE_FILES,
    stage_v10_dataset,
)
from scripts.v10_release.run_v10_stage import _merge_shards_and_allocate  # noqa: E402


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


def _create_dummy_specembed_ckpt(
    path: Path,
    *,
    arch: str | None = "specembed_ann_v2",
    d_model: int = 8,
    fill_val: float = 0.0,
) -> Path:
    payload: dict[str, object] = {
        "cfg": {"d_model": int(d_model), "max_peaks": 96},
        "state_dict": {"proj.weight": torch.full((2, int(d_model)), float(fill_val))},
    }
    if arch is not None:
        payload["arch"] = arch
    torch.save(payload, path)
    return path


def _create_dummy_donor_store(
    path: Path,
    *,
    include_train_files: bool = True,
    d_emb: int = 8,
    extra_meta: dict[str, object] | None = None,
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    meta: dict[str, object] = {"d_emb": int(d_emb), "n_donors": 2, "k_retrieve": 2}
    if extra_meta:
        meta.update(extra_meta)
    (path / "meta.json").write_text(json.dumps(meta))
    np.save(path / "adduct_carrier.npy", np.zeros((4, 3), dtype=np.float32))
    np.save(path / "donor_cc_mz.npy", np.zeros(4, dtype=np.float32))
    np.save(path / "donor_cc_off.npy", np.array([0, 2, 4], dtype=np.int64))
    np.save(path / "donor_cc_w.npy", np.ones(4, dtype=np.float32))
    np.save(path / "donor_emb.npy", np.zeros((2, int(d_emb)), dtype=np.float32))
    from casmi.aligned.writer import N_ELEMENTS

    np.save(path / "donor_formula.npy", np.zeros((2, N_ELEMENTS), dtype=np.int16))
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


@pytest.mark.slow(reason="runs full src/casmi staging, AST audit, and release_gate checks")
def test_build_kaggle_v10_specgen_v4_opt_in_and_disabled_default(tmp_path: Path) -> None:
    """`stage_v10_dataset` keeps `specgen_v4.enabled=False` by default, shares donor manifest with `release_gate` (P1-1),
    and enforces SpecEmbed v2 + hash compatibility (P1-3)."""
    assert SPECGEN_DONOR_STORE_FILES == SPECGEN_DONOR_STORE_INFER_FILES

    su_ckpt = tmp_path / "su_c1rag.pt"
    su_ckpt.write_bytes(b"specuni")
    c1_ckpt = tmp_path / "c1.pt"
    c1_ckpt.write_bytes(b"c1")
    se_ckpt = _create_dummy_specembed_ckpt(tmp_path / "se_v2.pt", arch="specembed_ann_v2", d_model=8, fill_val=1.0)
    sg_ckpt = tmp_path / "sg_v4.pt"
    sg_ckpt.write_bytes(b"specgen_v4")

    lib_dir = tmp_path / "library_open_v2"
    (lib_dir / "spectra_store").mkdir(parents=True)
    pl.DataFrame({"smiles": ["CCO"], "key": ["K1"]}).write_parquet(lib_dir / "structures.parquet")
    for fn in LIBRARY_STORE_FILES:
        if fn.endswith(".parquet"):
            pl.DataFrame({"scan_id": [0]}).write_parquet(lib_dir / "spectra_store" / fn)
        else:
            (lib_dir / "spectra_store" / fn).write_bytes(b"x")

    import hashlib

    donor_dir = tmp_path / "specgen_v4_donor_store_v4clean"
    sha_se = hashlib.file_digest(se_ckpt.open("rb"), "sha256").hexdigest()
    _create_dummy_donor_store(
        donor_dir,
        include_train_files=True,
        extra_meta={"se_arch": "specembed_ann_v2", "se_ckpt_sha256": sha_se},
    )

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

    # 2. Opt-in SpecGen v4 -> stages ckpt + 12 inference-only donor files + binds SpecEmbed hash + passes release_gate!
    out_on = tmp_path / "stage_on"
    res_on = stage_v10_dataset(
        repo_root=REPO_ROOT,
        arm_name="test-v12-specgen",
        specuni_ckpts=[("data10x_v1_c1rag", su_ckpt)],
        c1_ckpt=c1_ckpt,
        library_gnps_dir=lib_dir,
        out_dir=out_on,
        formula_head={"enabled": True},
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
    assert sg_hdr["specembed_arch"] == "specembed_ann_v2"
    assert isinstance(sg_hdr["specembed_ckpt_sha256"], str) and len(sg_hdr["specembed_ckpt_sha256"]) == 64
    assert (out_on / sg_hdr["ckpt_relpath"]).is_file()
    assert (out_on / sg_hdr["specembed_relpath"]).is_file()
    staged_donor = out_on / sg_hdr["donor_store_relpath"]
    for fn in SPECGEN_DONOR_STORE_INFER_FILES:
        assert (staged_donor / fn).is_file()
    # Training indices must NOT be shipped to Kaggle
    assert not (staged_donor / "train_nb.npy").exists()
    # Staged donor meta.json must be bound to the exact SpecEmbed checkpoint SHA-256
    staged_meta = json.loads((staged_donor / "meta.json").read_text())
    assert staged_meta["se_ckpt_sha256"] == sg_hdr["specembed_ckpt_sha256"]
    # Must load cleanly into SpecEmbedDonorStore
    store = SpecEmbedDonorStore(staged_donor)
    assert store.n_donors == 2
    # P1-1: Release gate MUST pass on the exact staged dataset (zero phantom donor filenames!)
    rep = check_staged_dataset(out_on, production_mode=True)
    assert rep.passed, rep.format_report()

    # P1-1 negative check: removing one canonical inference file MUST hard-fail release_gate
    (staged_donor / "donor_emb.npy").unlink()
    rep_missing = check_staged_dataset(out_on, production_mode=True)
    assert not rep_missing.passed
    assert any(f.code == "HEADER_MISSING_STAGED_FILES" for f in rep_missing.hard_fails)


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


# ---- Codex Bug Review Regression Tests (3 P1 + 6 P2) ----


def test_p1_2_formula_head_predicts_readable_no_slate_queries_for_specgen() -> None:
    """P1-2: Readable queries with 0 Stage-A candidates must be predicted by FormulaHead when SpecGen is enabled."""
    pre_slate = pl.DataFrame({"qid": [1, 1], "ik14": ["A", "B"]})
    pack_queries = pl.DataFrame(
        {
            "qid": [1, 2, 3],
            "spectra": [[0, 1], [2, 3], []],  # q2 is readable with 0 Stage-A rows; q3 has 0 scans
        }
    )

    # Legacy default (SpecGen disabled): only in-slate queries
    q_off = _select_fh_query_rows(pre_slate, pack_queries, include_no_slate_queries=False)
    assert q_off["qid"].to_list() == [1]

    # SpecGen enabled: includes readable no-slate query 2 while skipping unreadable 0-scan query 3
    q_on = _select_fh_query_rows(pre_slate, pack_queries, include_no_slate_queries=True)
    assert q_on["qid"].to_list() == [1, 2]

    # End-to-end gate -> planner check: empty-DB query 2 receives FormulaHead target instead of being skipped!
    pass1_scored = pl.DataFrame(
        {"qid": [1, 1], "hyp": [False, False], "specuni_rag": [3.5, 1.0], "specuni_p_absent": [0.05, 0.05]}
    )
    gated, _, _ = select_c3_gate_queries(pass1_scored, C3GateConfig(max_frac=0.5), all_qids=q_on["qid"].to_list())
    assert 2 in gated

    fh_df = pl.DataFrame(
        {
            "qid": [1, 2, 2],
            "formula": ["C6H12O6", "C10H16O", "C11H18O"],
            "fh_rank": [1, 1, 2],
            "fh_prob": [0.90, 0.60, 0.25],
            "fh_logp": [-0.1, -0.5, -1.4],
        }
    )
    targets, plan_stats = plan_blind_formula_targets(
        gated,
        fh_df,
        fallback_formulas={1: "C6H12O6"},  # Note: q2 has NO Stage-A fallback formula!
        cfg=BlindFormulaPlanConfig(split_mode="iso"),
    )
    q2_targets = [t for t in targets if t.qid == 2]
    assert [t.formula for t in q2_targets] == ["C10H16O", "C11H18O"]
    assert plan_stats["n_skipped"] == 0


def test_p1_3_specembed_v1_and_hash_mismatch_fail_fast(tmp_path: Path) -> None:
    """P1-3: Non-v2 SpecEmbed and checkpoint hash mismatches must fail fast in staging, serving, and release_gate."""
    import hashlib

    su_ckpt = tmp_path / "su_c1rag.pt"
    su_ckpt.write_bytes(b"specuni")
    c1_ckpt = tmp_path / "c1.pt"
    c1_ckpt.write_bytes(b"c1")
    sg_ckpt = tmp_path / "sg_v4.pt"
    sg_ckpt.write_bytes(b"specgen_v4")

    # Same 8-d embedding size, but ANN v1 (no 'arch' key -> defaults to specembed_ann_v1) vs ANN v2
    se_v1 = _create_dummy_specembed_ckpt(tmp_path / "se_v1.pt", arch=None, d_model=8, fill_val=1.0)
    se_v2_a = _create_dummy_specembed_ckpt(tmp_path / "se_v2_a.pt", arch="specembed_ann_v2", d_model=8, fill_val=1.0)
    se_v2_b = _create_dummy_specembed_ckpt(tmp_path / "se_v2_b.pt", arch="specembed_ann_v2", d_model=8, fill_val=2.0)
    sha_v2_a = hashlib.file_digest(se_v2_a.open("rb"), "sha256").hexdigest()

    lib_dir = tmp_path / "library_open_v2"
    (lib_dir / "spectra_store").mkdir(parents=True)
    pl.DataFrame({"smiles": ["CCO"], "key": ["K1"]}).write_parquet(lib_dir / "structures.parquet")
    for fn in LIBRARY_STORE_FILES:
        if fn.endswith(".parquet"):
            pl.DataFrame({"scan_id": [0]}).write_parquet(lib_dir / "spectra_store" / fn)
        else:
            (lib_dir / "spectra_store" / fn).write_bytes(b"x")

    donor_dir = tmp_path / "donor_store"
    _create_dummy_donor_store(
        donor_dir,
        include_train_files=False,
        d_emb=8,
        extra_meta={"se_arch": "specembed_ann_v2", "se_ckpt_sha256": sha_v2_a},
    )
    se_idx = tmp_path / "se_idx"
    se_idx.mkdir()
    np.save(se_idx / "embeddings.npy", np.zeros((1, 8), dtype=np.float16))
    pl.DataFrame({"key": ["K1"]}).write_parquet(se_idx / "keys.parquet")
    sha_v1 = hashlib.file_digest(se_v1.open("rb"), "sha256").hexdigest()
    (se_idx / "meta.json").write_text(
        json.dumps({"model": {"arch": "specembed_ann_v1", "d_model": 8}, "dim": 8, "ckpt_digest": {"sha256": sha_v1}})
    )

    # 1. Staging with ANN v1 fails fast BEFORE copying src/
    with pytest.raises(ValueError, match="architecture mismatch"):
        stage_v10_dataset(
            repo_root=REPO_ROOT,
            arm_name="bad-v1",
            specuni_ckpts=[("data10x_v1_c1rag", su_ckpt)],
            c1_ckpt=c1_ckpt,
            specembed_ckpt=se_v1,
            specembed_index_dir=se_idx,
            library_gnps_dir=lib_dir,
            out_dir=tmp_path / "out_bad_v1",
            formula_head={"enabled": True},
            specgen_v4_ckpt=sg_ckpt,
            specgen_v4_donor_store=donor_dir,
        )

    # 2. Staging with different v2 checkpoint hash fails fast!
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stage_v10_dataset(
            repo_root=REPO_ROOT,
            arm_name="bad-hash",
            specuni_ckpts=[("data10x_v1_c1rag", su_ckpt)],
            c1_ckpt=c1_ckpt,
            library_gnps_dir=lib_dir,
            out_dir=tmp_path / "out_bad_hash",
            formula_head={"enabled": True},
            specgen_v4_ckpt=sg_ckpt,
            specgen_v4_donor_store=donor_dir,
            specgen_v4_specembed_ckpt=se_v2_b,
        )

    # 3. Serving-side `retrieve_specgen_v4_donors_blind` validates arch + SHA-256 BEFORE matmul/decoding!
    store = SpecEmbedDonorStore(donor_dir)
    from casmi.aligned.writer import N_ELEMENTS

    q_embs = np.ones((1, 8), dtype=np.float32)
    q_forms = np.zeros((1, N_ELEMENTS), dtype=np.int16)
    with pytest.raises(ValueError, match="architecture mismatch"):
        retrieve_specgen_v4_donors_blind(
            q_embs, q_forms, store, k_retrieve=2, device=torch.device("cpu"), se_ckpt_path=se_v1
        )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        retrieve_specgen_v4_donors_blind(
            q_embs, q_forms, store, k_retrieve=2, device=torch.device("cpu"), se_ckpt_path=se_v2_b
        )
    # Matching v2 checkpoint passes cleanly
    nb, sim, stats = retrieve_specgen_v4_donors_blind(
        q_embs, q_forms, store, k_retrieve=2, device=torch.device("cpu"), se_ckpt_path=se_v2_a
    )
    assert nb.shape == (1, 2) and sim.shape == (1, 2) and stats["donor_leaks"] == 0
    verified = validate_specgen_specembed_compatibility(store.meta, se_ckpt_path=se_v2_a)
    assert verified["arch"] == "specembed_ann_v2" and verified["ckpt_sha256"] == sha_v2_a

    # 4. Release gate catches header/donor hash mismatch on a minimal staged dataset
    ds = tmp_path / "staged_bad_hash"
    (ds / "specgen_v4/donor").mkdir(parents=True)
    _create_dummy_donor_store(
        ds / "specgen_v4/donor",
        include_train_files=False,
        d_emb=8,
        extra_meta={"se_arch": "specembed_ann_v2", "se_ckpt_sha256": sha_v2_a},
    )
    (ds / "specgen_v4/sg.pt").write_bytes(b"sg")
    (ds / "specgen_v4/trunk.pt").write_bytes(b"tr")
    (ds / "specgen_v4/se.pt").write_bytes(se_v2_b.read_bytes())
    hdr = {
        "zero_nist": True,
        "zero_pc_sids": True,
        "quarantine": False,
        "specgen_v4": {
            "enabled": True,
            "ckpt_relpath": "specgen_v4/sg.pt",
            "trunk_relpath": "specgen_v4/trunk.pt",
            "donor_store_relpath": "specgen_v4/donor",
            "specembed_relpath": "specgen_v4/se.pt",
            "specembed_arch": "specembed_ann_v2",
            "specembed_ckpt_sha256": sha_v2_a,
        },
    }
    (ds / "casmi-v10-release.json").write_text(json.dumps(hdr))
    files_manifest = {}
    for f in sorted(ds.rglob("*")):
        if f.is_file():
            rel = f.relative_to(ds).as_posix()
            files_manifest[rel] = {
                "bytes": f.stat().st_size,
                "sha256": hashlib.file_digest(f.open("rb"), "sha256").hexdigest(),
            }
    (ds / "casmi-release.json").write_text(json.dumps({"format": "casmi-release-v1", "files": files_manifest}))
    rep = check_staged_dataset(ds, production_mode=True)
    assert not rep.passed
    codes = {f.code for f in rep.hard_fails}
    assert "SPECGEN_SPECEMBED_HASH_MISMATCH" in codes
    assert "SPECGEN_DONOR_SPECEMBED_HASH_MISMATCH" in codes


def test_p2_1_empty_2xt4_shard_merge_emits_canonical_scored_schema(tmp_path: Path) -> None:
    """P2-1: All-empty 2xT4 shards must emit canonical empty scored schema so standalone SpecGen never crashes."""
    empty_shard_schema = {
        "qid": pl.Int64,
        "ik14": pl.String,
        "smiles": pl.String,
        "metric_key": pl.String,
        "formula": pl.String,
        "member": pl.Boolean,
        "written": pl.Boolean,
        "hyp": pl.Boolean,
        "__m0_rag": pl.Float64,
        "__m0_norag": pl.Float64,
        "__m0_fwd": pl.Float64,
        "__m0_pabs": pl.Float64,
        "__m1_rag": pl.Float64,
        "__m1_norag": pl.Float64,
        "__m1_fwd": pl.Float64,
        "__m1_pabs": pl.Float64,
    }
    sh0 = tmp_path / "shard_0"
    sh1 = tmp_path / "shard_1"
    sh0.mkdir()
    sh1.mkdir()
    pl.DataFrame(schema=empty_shard_schema).write_parquet(sh0 / "shard_scores.parquet")
    pl.DataFrame(schema=empty_shard_schema).write_parquet(sh1 / "shard_scores.parquet")

    cfg = V10NativeConfig(orthogonal_physics=OrthogonalPhysicsConfig(enabled=True))
    out_serve = tmp_path / "serve"
    top25, diag = _merge_shards_and_allocate(
        [sh0, sh1],
        n_models=2,
        cfg=cfg,
        key_map={},
        out_serve_dir=out_serve,
        workers=1,
    )
    assert top25.is_empty() and diag["rows"] == 0
    assert (out_serve / "answers.parquet").is_file()

    scored = pl.read_parquet(out_serve / "scored_slate.parquet")
    for req in (
        "specuni_rag",
        "specuni_norag",
        "specuni_fwd",
        "specuni_p_absent",
        "v10_score",
        "phys_consensus",
        "specuni_trunk_norag_0",
        "specuni_trunk_norag_1",
    ):
        assert req in scored.columns
    assert not any(c.startswith("__m0_") or c.startswith("__m1_") for c in scored.columns)

    # Standalone SpecGen post-merge -> consensus -> allocate must run cleanly with zero crash!
    merged = merge_c3_pass2_scores(scored, scored.head(0), gated_qids=[], drop_legacy_written_ungated=True)
    merged, _ = recompute_consensus_for_specgen_affected_queries(scored, merged, cfg.orthogonal_physics)
    final_scores, top25_after, _, _ = allocate_v10_native_slots(merged, params=cfg.decision, workers=1)
    assert len(final_scores) == 0 and top25_after.is_empty()


def test_p2_2_empty_pass2_does_not_resurrect_gated_legacy_writes() -> None:
    """P2-2: Empty Pass-2 under keep-legacy-ungated (`drop_legacy_written_ungated=False`) must drop gated legacy writes."""
    p1 = pl.DataFrame(
        {
            "qid": [1, 1, 2, 2],
            "ik14": ["M1", "OLDW_GATED", "M2", "OLDW_UNGATED"],
            "smiles": ["CCO", "CCC", "CCCO", "c1ccccc1"],
            "member": [True, False, True, False],
            "written": [False, True, False, True],
            "hyp": [False, True, False, True],
            "specuni_rag": [1.0, 2.0, 1.5, 0.5],
            "specuni_p_absent": [0.7, 0.7, 0.1, 0.1],
        }
    )

    # Case 1: pass2_scored_gated is completely empty
    out_empty = merge_c3_pass2_scores(
        p1, p1.head(0), gated_qids=[1], drop_legacy_written_ungated=False, anchor_pass1_nonwritten=True
    )
    assert out_empty["ik14"].to_list() == ["M1", "M2", "OLDW_UNGATED"]

    # Case 2: pass2_scored_gated has rows only for non-gated qid=99 (so filtered p2 is empty)
    p2_other = p1.head(1).with_columns(pl.lit(99).alias("qid"))
    out_other = merge_c3_pass2_scores(
        p1, p2_other, gated_qids=[1], drop_legacy_written_ungated=False, anchor_pass1_nonwritten=True
    )
    assert out_other["ik14"].to_list() == ["M1", "M2", "OLDW_UNGATED"]

    # Case 3: anchor_pass1_nonwritten=False with empty Pass-2
    out_no_anchor = merge_c3_pass2_scores(
        p1, p1.head(0), gated_qids=[1], drop_legacy_written_ungated=False, anchor_pass1_nonwritten=False
    )
    assert out_no_anchor["ik14"].to_list() == ["M1", "M2", "OLDW_UNGATED"]


def test_p2_3_standalone_v11_hybrid50_preserves_pass1_consensus_and_per_trunk_scores(tmp_path: Path) -> None:
    """P2-3: Standalone `v11_hybrid50` must preserve Pass-1 consensus on untouched queries and keep per-trunk scores."""
    from casmi.v10_native.meta_v11 import PlackettLuceMetaRanker

    # Create a deterministic PL ranker with strong non-zero weight on su_trunk_min_z & su_trunk_std_z
    feats = ["z_su_norag", "su_trunk_min_z", "su_trunk_std_z"]
    pl_ranker = PlackettLuceMetaRanker(feats, hidden_dim=0)
    pl_ranker.feat_mean_ = np.zeros(len(feats), dtype=np.float64)
    pl_ranker.feat_std_ = np.ones(len(feats), dtype=np.float64)
    pl_ranker.w_ = np.array([0.4, 0.8, -1.2], dtype=np.float64)
    pl_path = tmp_path / "pl_v11.json"
    pl_ranker.save(pl_path)

    ortho_cfg = OrthogonalPhysicsConfig(
        enabled=True,
        consensus_mode="v11_hybrid50",
        v11_pl_weight=0.50,
    )

    # 2 queries (>=3 rows per (qid, hyp) group) with non-trivial trunk disagreement between trunk 0 and trunk 1
    base = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 2, 2, 2],
            "ik14": ["Q1M1", "Q1M2", "Q1M3", "Q1H1", "Q2M1", "Q2M2", "Q2M3"],
            "metric_key": ["Q1M1", "Q1M2", "Q1M3", "Q1H1", "Q2M1", "Q2M2", "Q2M3"],
            "smiles": ["CCO", "CCC", "CC(C)O", "CCCO", "c1ccccc1", "CC(=O)O", "CC(=O)C"],
            "formula": ["C2H6O", "C3H8", "C3H8O", "C3H8O", "C6H6", "C2H4O2", "C3H6O"],
            "member": [True, True, True, False, True, True, True],
            "written": [False, False, False, False, False, False, False],
            "hyp": [False, False, False, True, False, False, False],
            "specuni_rag": [2.5, 1.8, 0.2, 0.5, 2.5, 1.8, 0.2],
            "specuni_norag": [2.5, 1.8, 0.2, 0.5, 2.5, 1.8, 0.2],
            "specuni_fwd": [2.2, 1.5, 0.1, 0.4, 2.2, 1.5, 0.1],
            "specuni_p_absent": [0.7, 0.7, 0.7, 0.7, 0.1, 0.1, 0.1],
            "specuni_trunk_norag_0": [1.0, 3.0, 0.0, 1.0, 1.0, 3.0, 0.0],
            "specuni_trunk_norag_1": [4.0, 0.6, 0.4, 0.0, 4.0, 0.6, 0.4],
        }
    )
    pass1, _ = fuse_v10_or_v11_consensus(base, ortho_cfg, v11_pl_config=pl_path)
    # Confirm omitting per-trunk arrays would actually change phys_consensus
    no_trunk_df, _ = fuse_v10_or_v11_consensus(
        base.drop("specuni_trunk_norag_0", "specuni_trunk_norag_1"),
        ortho_cfg,
        v11_pl_config=pl_path,
        per_trunk_norag=None,
    )
    assert not np.allclose(pass1["phys_consensus"].to_numpy(), no_trunk_df["phys_consensus"].to_numpy(), atol=1e-4)

    # Case A: SpecGen adds 0 rows -> Pass-1 consensus preserved 0.0 ULP bit-identically (even if trunks dropped!)
    out_zero, tel_zero = recompute_consensus_for_specgen_affected_queries(
        pass1, pass1, ortho_cfg, v11_pl_config=pl_path
    )
    assert tel_zero is not None and tel_zero["preserved_pass1_all"] is True
    np.testing.assert_array_equal(out_zero["phys_consensus"].to_numpy(), pass1["phys_consensus"].to_numpy())

    # Case B: SpecGen adds 2 written rows on qid=1, leaves qid=2 untouched
    p2_q1 = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 1, 1],
            "ik14": ["Q1M1", "Q1M2", "Q1M3", "Q1H1", "Q1SGW1", "Q1SGW2"],
            "metric_key": ["Q1M1", "Q1M2", "Q1M3", "Q1H1", "Q1SGW1", "Q1SGW2"],
            "smiles": ["CCO", "CCC", "CC(C)O", "CCCO", "c1ccncc1", "c1ccccc1O"],
            "formula": ["C2H6O", "C3H8", "C3H8O", "C3H8O", "C5H5N", "C6H6O"],
            "member": [True, True, True, False, False, False],
            "written": [False, False, False, False, True, True],
            "hyp": [False, False, False, True, True, True],
            "specuni_rag": [2.5, 1.8, 0.2, 0.5, 2.2, 1.7],
            "specuni_norag": [2.5, 1.8, 0.2, 0.5, 2.2, 1.7],
            "specuni_fwd": [2.2, 1.5, 0.1, 0.4, 2.0, 1.5],
            "specuni_p_absent": [0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
            "specuni_trunk_norag_0": [1.0, 3.0, 0.0, 1.0, 0.8, 3.2],
            "specuni_trunk_norag_1": [4.0, 0.6, 0.4, 0.0, 3.6, 0.2],
            "phys_consensus": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    merged = merge_c3_pass2_scores(pass1, p2_q1, gated_qids=[1], anchor_pass1_nonwritten=True)
    out_aff, tel_aff = recompute_consensus_for_specgen_affected_queries(
        pass1, merged, ortho_cfg, v11_pl_config=pl_path
    )
    assert tel_aff is not None
    assert tel_aff["affected_queries"] == 1
    assert tel_aff["untouched_queries"] == 1
    assert tel_aff["used_per_trunk_norag"] is True

    # Untouched qid=2 is 0.0 ULP bit-identical to Pass-1
    q2_before = pass1.filter(pl.col("qid") == 2)["phys_consensus"].to_numpy()
    q2_after = out_aff.filter(pl.col("qid") == 2)["phys_consensus"].to_numpy()
    np.testing.assert_array_equal(q2_before, q2_after)

    # Affected qid=1 uses real per-trunk arrays (matches full explicit per-trunk recompute, differs from no-trunk!)
    q1_sub = merged.filter(pl.col("qid") == 1)
    q1_expected, _ = fuse_v10_or_v11_consensus(
        q1_sub,
        ortho_cfg,
        v11_pl_config=pl_path,
        per_trunk_norag=[q1_sub["specuni_trunk_norag_0"].to_numpy(), q1_sub["specuni_trunk_norag_1"].to_numpy()],
    )
    q1_no_trunk, _ = fuse_v10_or_v11_consensus(
        q1_sub.drop("specuni_trunk_norag_0", "specuni_trunk_norag_1"),
        ortho_cfg,
        v11_pl_config=pl_path,
        per_trunk_norag=None,
    )
    q1_after = out_aff.filter(pl.col("qid") == 1)["phys_consensus"].to_numpy()
    np.testing.assert_allclose(q1_after, q1_expected["phys_consensus"].to_numpy(), atol=1e-12)
    assert not np.allclose(q1_after, q1_no_trunk["phys_consensus"].to_numpy(), atol=1e-4)


def test_p2_4_synthetic_rescue_s_does_not_distort_real_members_s_q() -> None:
    """P2-4: Rescued rows' synthetic `s` must be masked BEFORE top-25 std normalization (`s_q`), with 0.0 offline diff."""
    v12_bundle = load_bundle(REPO_ROOT / "configs/v12_unify_bundle.json")
    arm1 = v12_bundle.arm1_within_formula

    real_members = pl.DataFrame(
        {
            "qid": [1, 1],
            "ik14": ["M1", "M2"],
            "formula": ["C6H12O6", "C6H10O5"],
            "s": [1.0, 0.0],
            "s2": [1.0, 0.0],
            "q": [0.5, 0.1],
            "pmi": [0.5, 0.1],
            "f0": [-0.2, -1.0],
            "fh_logp": [-0.2, -1.0],
            "specuni_rag": [1.0, 0.0],
            "specuni_norag": [1.0, 0.0],
            "specuni_fwd": [1.0, 0.0],
            "e2e_score": [1.0, 0.0],
            "tc_v3_rag": [1.0, 0.0],
            "tc_v3_norag": [1.0, 0.0],
            "fwd5_bilat": [1.0, 0.0],
            "fwd45_tta_ll": [1.0, 0.0],
            "c1_prob": [0.0, 0.0],
        }
    )
    d_base = arm1._design_listed(real_members)
    expected_m2_sq = -np.sqrt(2.0)  # (0.0 - 1.0) / std([1.0, 0.0], ddof=1) = -1.41421356...
    assert d_base["s_q"][0] == pytest.approx(0.0, abs=1e-12)
    assert d_base["s_q"][1] == pytest.approx(expected_m2_sq, abs=1e-12)

    # Append 10 rescued DB rows carrying synthetic s = -10.0 and s2 = None
    resc_rows = pl.DataFrame(
        {
            "qid": [1] * 10,
            "ik14": [f"R{i}" for i in range(10)],
            "formula": ["C7H8O"] * 10,
            "s": [-10.0] * 10,
            "s2": [None] * 10,
            "q": [None] * 10,
            "pmi": [None] * 10,
            "f0": [None] * 10,
            "fh_logp": [-0.5] * 10,
            "specuni_rag": [0.5] * 10,
            "specuni_norag": [0.5] * 10,
            "specuni_fwd": [0.5] * 10,
            "e2e_score": [0.5] * 10,
            "tc_v3_rag": [0.5] * 10,
            "tc_v3_norag": [0.5] * 10,
            "fwd5_bilat": [0.5] * 10,
            "fwd45_tta_ll": [0.5] * 10,
            "c1_prob": [0.0] * 10,
        }
    )
    with_resc = pl.concat([real_members, resc_rows], how="vertical_relaxed")
    d_resc = arm1._design_listed(with_resc)
    # Unchanged real members MUST keep exact -1.41421356... (NOT distorted to -0.344!)
    np.testing.assert_allclose(d_resc["s_q"][:2], d_base["s_q"], atol=1e-12)
    np.testing.assert_array_equal(d_resc["s_q"][2:], np.zeros(10, dtype=np.float64))

    # Offline W1/H1/NP500 parity check: when no synthetic rescues exist (all s2 finite), 0.0 ULP difference
    syn_slots, _, _, _ = _make_synthetic_v12_panel()
    syn_listed = syn_slots.filter(~pl.col("written"))
    s2_ok = (~(syn_listed["s2"].is_null() | syn_listed["s2"].is_nan())).to_numpy()
    np.testing.assert_array_equal(
        Arm1WithinFormulaModel._top25_neg_gap(syn_listed, "s", clip_lo=-8.0, valid_mask=s2_ok),
        Arm1WithinFormulaModel._top25_neg_gap(syn_listed, "s", clip_lo=-8.0),
    )


def test_p2_5_rescues_and_writes_keep_null_f0_and_never_shift_f0_rank() -> None:
    """P2-5: Rescued DB and written rows must keep f0=None (never copy same-formula max f0 or shift f0_rank)."""
    work = pl.DataFrame(
        {
            "qid": [1, 1, 1],
            "ik14": ["M1", "M2", "E1"],
            "metric_key": ["MK_M1", "MK_M2", "MK_E1"],
            "smiles": ["c1ccccc1O", "Cc1ccccc1", "c1ccc(O)cc1"],
            "formula": ["C6H6O", "C6H6O", "C6H6O"],
            "member": [True, True, False],
            "written": [False, False, False],
            "generated": [False, False, True],
            "hyp": [False, False, True],
            "release": [-1.0, -2.0, -3.0],
            "s": [1.0, 0.5, None],
            "s2": [1.0, 0.5, None],
            "q": [0.5, 0.2, 0.1],
            "prior": [0.0, 0.0, 0.0],
            "pmi": [0.5, 0.2, 0.1],
            "sampled": [None, None, None],
            "w_rank": [None, None, None],
            "f0": [-0.2, -1.5, -0.8],
            "a": [None, None, -1.0],
        }
    )
    # Same formula C6H6O as M1 (f0=-0.2), but unscored by F0!
    slate = pl.DataFrame(
        {
            "qid": [1, 1, 1],
            "ik14": ["RESC_DB", "WR1", "WR2"],
            "metric_key": ["MK_RDB", "MK_WR1", "MK_WR2"],
            "smiles": ["C=CC=CC=CO", "CC#CC(=O)C", "C=C(O)C=CC=C"],
            "formula": ["C6H6O", "C6H6O", "C6H6O"],
            "written": [False, True, True],
            "w_rank": [None, 1.0, 2.0],
            "a": [None, -0.4, -0.9],
        }
    )
    aug, n_db, n_wr = _append_rescued_slate_rows(work, slate, "metric_key", return_split=True)
    assert n_db == 1 and n_wr == 2

    added = aug.filter(pl.col("metric_key").is_in(["MK_RDB", "MK_WR1", "MK_WR2"]))
    assert added["f0"].null_count() == 3

    # Check slotfill.features: original candidates' f0_rank and f0_gap must be 100% UNCHANGED!
    feat_base = slotfill.features(work).select("metric_key", "f0_rank", "f0_gap").sort("metric_key")
    feat_aug = (
        slotfill.features(aug)
        .filter(pl.col("metric_key").is_in(["MK_M1", "MK_M2", "MK_E1"]))
        .select("metric_key", "f0_rank", "f0_gap")
        .sort("metric_key")
    )
    np.testing.assert_allclose(feat_aug["f0_rank"].to_numpy(), feat_base["f0_rank"].to_numpy(), atol=1e-12)
    np.testing.assert_allclose(feat_aug["f0_gap"].to_numpy(), feat_base["f0_gap"].to_numpy(), atol=1e-12)
    added_feat = slotfill.features(aug).filter(pl.col("metric_key").is_in(["MK_RDB", "MK_WR1", "MK_WR2"]))
    assert added_feat["f0_missing"].to_list() == [1.0, 1.0, 1.0]


def test_p2_6_tautomer_collision_against_unselected_full_slots_resolved_before_scoring() -> None:
    """P2-6: Generated tautomer with different raw `ik14` colliding with an unselected Stage-A member in `full_slots`
    must be deduplicated by canonical `metric_key` BEFORE Pass-2 scoring AND BEFORE Arm1/Arm2 scoring."""
    from casmi.v8_unify.replay import resolve_metric_keys

    # Real RDKit keto-enol tautomer pair: different raw ik14, IDENTICAL canonical metric_key!
    smi_member = "CC(=O)C"  # acetone: raw ik14 = CSCPPACGZOOCGX
    smi_taut_gen = "CC(O)=C"  # prop-1-en-2-ol: raw ik14 = NARVIWMVBMUEOG, canonical metric_key = CSCPPACGZOOCGX
    smi_novel = "c1ccncc1"  # pyridine: genuinely novel
    km_check = resolve_metric_keys([smi_member, smi_taut_gen, smi_novel], {}, workers=1)
    assert km_check[smi_member] == km_check[smi_taut_gen] == "CSCPPACGZOOCGX"
    assert km_check[smi_novel] != km_check[smi_member]

    # full_slots has 2 DB members: CCO (selected into pre_slate) and CC(=O)C (UNSELECTED in Stage-A pre_slate!)
    full_slots = pl.DataFrame(
        {
            "qid": [1, 1],
            "ik14": ["LFQSCWFLJHTTHZ", "CSCPPACGZOOCGX"],
            "smiles": ["CCO", smi_member],
            "formula": ["C2H6O", "C3H6O"],
            "member": [True, True],
            "written": [False, False],
            "generated": [False, False],
            "hyp": [False, False],
            "release": [-1.0, -5.0],
            "s": [1.0, 0.2],
            "s2": [1.0, 0.2],
            "q": [0.5, 0.1],
            "prior": [0.0, 0.0],
            "pmi": [0.5, 0.1],
            "sampled": [None, None],
            "w_rank": [None, None],
            "f0": [-0.5, -0.9],
            "a": [None, None],
        }
    )
    # pre_slate only kept CCO (CC(=O)C was unselected!)
    pre_slate = full_slots.head(1).with_columns(pl.lit("LFQSCWFLJHTTHZ").alias("metric_key"))

    # SpecGen generates the enol tautomer CC(O)=C (different raw ik14!) plus a genuinely novel molecule
    written_df = pl.DataFrame(
        {
            "qid": [1, 1],
            "ik14": ["NARVIWMVBMUEOG", km_check[smi_novel]],
            "metric_key": ["NARVIWMVBMUEOG", km_check[smi_novel]],  # Even if caller passes raw ik14!
            "smiles": [smi_taut_gen, smi_novel],
            "formula": ["C3H6O", "C5H5N"],
            "written": [True, True],
            "member": [False, False],
            "hyp": [True, True],
            "generated": [True, True],
            "w_rank": [1.0, 2.0],
            "a": [-0.2, -0.5],
        }
    )

    # 1. inject_c3_gated_written with full_slots rejects CC(O)=C BEFORE Pass-2 GPU scoring!
    inj_slate, inj_stats = inject_c3_gated_written(
        pre_slate,
        written_df,
        gated_qids=[1],
        full_slots=full_slots,
        workers=1,
    )
    assert inj_stats["written_injected"] == 1
    assert inj_slate.filter(pl.col("written"))["smiles"].to_list() == [smi_novel]

    # 2. Even if CC(O)=C reaches score_v11_unify_on_slot_fill directly in scored_slate, it MUST match
    # unselected CC(=O)C in full_slots by canonical metric_key BEFORE _append_rescued_slate_rows & scoring!
    bundle = load_bundle(REPO_ROOT / "configs/v12_unify_bundle.json")
    names = ("f0_gap", "f0_rank", "a_gap", "q_gap", "pmi_gap", "is_write")
    theta = np.array([0.4, -0.3, 0.3, 0.2, 0.1, -0.1], dtype=np.float64)
    sf_w = slotfill.Weights.of("test-p2-6", names, theta, np.zeros_like(theta), np.ones_like(theta), 0.1, {"stage": {}})

    scored_slate_with_taut = pl.DataFrame(
        {
            "qid": [1, 1],
            "ik14": ["LFQSCWFLJHTTHZ", "NARVIWMVBMUEOG"],
            "smiles": ["CCO", smi_taut_gen],
            "formula": ["C2H6O", "C3H6O"],
            "member": [True, False],
            "written": [False, True],
            "hyp": [False, True],
            "w_rank": [None, 1.0],
            "specuni_rag": [0.2, 3.0],
            "specuni_norag": [0.2, 3.0],
            "specuni_fwd": [0.2, 2.8],
            "specuni_p_absent": [0.2, 0.2],
            "phys_e2e_tta": [0.2, 3.0],
            "phys_tc_v3_rag": [0.2, 2.9],
            "phys_tc_v3_norag": [0.2, 2.9],
            "phys_fwd40_bilat": [0.2, 3.1],
            "phys_fwd45_tta_ll": [0.2, 3.0],
            "fh_logp": [-1.0, -0.1],
            "fh_prob": [0.2, 0.8],
            "c1_prob": [0.0, 0.0],
        }
    )
    top25, scores, diag = score_v11_unify_on_slot_fill(
        full_slots, scored_slate_with_taut, bundle, sf_w, k=25, workers=1
    )
    # ZERO duplicate written rows appended for the colliding tautomer; scores length == 2 (not 3!)
    assert diag["written_rows_included"] == 0
    assert diag["rescued_rows_included"] == 0
    assert diag["dup_metric_key_qids"] == 0
    assert len(scores) == 2
    assert np.isfinite(scores).all()
    # Unselected Stage-A member CC(=O)C was deduplicated against CC(O)=C BEFORE scoring and received the physics score!
    emitted = top25["smiles"][0].to_list()
    assert len(emitted) == 2
    assert set(emitted) == {smi_member, "CCO"}
    assert smi_taut_gen not in emitted


# ---- Codex-Retainer Group B Regression Tests (P1-B1..P1-B2, P2-B1..P2-B5) ----


def test_p1_b1_specgen_donor_requires_recorded_cache_sha256_fail_closed(tmp_path: Path) -> None:
    """P1-B1: Relocated legacy donor banks lacking recorded SHA-256 must fail CLOSED, and mismatched
    source se_cache digests must be rejected instead of stamping query encoder hash onto wrong embeddings."""
    import hashlib

    from casmi.analogs_embed import validate_specembed_index_compatibility

    se_v2_a = _create_dummy_specembed_ckpt(tmp_path / "se_v2_a.pt", arch="specembed_ann_v2", d_model=8, fill_val=1.0)
    se_v2_b = _create_dummy_specembed_ckpt(tmp_path / "se_v2_b.pt", arch="specembed_ann_v2", d_model=8, fill_val=2.0)
    sha_a = hashlib.file_digest(se_v2_a.open("rb"), "sha256").hexdigest()

    # 1. Relocated legacy bank: no se_ckpt_sha256, unreachable se_cache & se_ckpt -> MUST FAIL CLOSED!
    relocated_meta = {
        "d_emb": 8,
        "se_arch": "specembed_ann_v2",
        "se_ckpt": "/nonexistent/relocated/se_v2.pt",
        "se_cache": "/nonexistent/relocated/se_cache",
    }
    with pytest.raises(ValueError, match="missing a recorded SpecEmbed encoder SHA-256"):
        validate_specgen_specembed_compatibility(relocated_meta, se_ckpt_path=se_v2_a)
    # Even if caller passes expected_sha256, relocated bank missing recorded digest MUST STILL FAIL CLOSED!
    with pytest.raises(ValueError, match="missing a recorded SpecEmbed encoder SHA-256"):
        validate_specgen_specembed_compatibility(relocated_meta, se_ckpt_path=se_v2_a, expected_sha256=sha_a)

    # 2. Legacy bank with reachable se_cache/meta.json: verifies against se_cache's recorded digest!
    se_cache = tmp_path / "se_cache"
    se_cache.mkdir()
    (se_cache / "meta.json").write_text(
        json.dumps({"model": {"arch": "specembed_ann_v2", "d_model": 8}, "dim": 8, "ckpt_digest": {"sha256": sha_a}})
    )
    legacy_with_cache = {"d_emb": 8, "se_arch": "specembed_ann_v2", "se_cache": str(se_cache)}
    ok = validate_specgen_specembed_compatibility(legacy_with_cache, se_ckpt_path=se_v2_a)
    assert ok["ckpt_sha256"] == sha_a
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_specgen_specembed_compatibility(legacy_with_cache, se_ckpt_path=se_v2_b)

    # 3. Donor build guard (`validate_specembed_index_compatibility`): rejects stamping se_v2_b onto se_v2_a's cache!
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_specembed_index_compatibility(se_cache, se_ckpt_path=se_v2_b)

    # 4. Internal mismatch between donor se_ckpt_sha256 and se_cache_ckpt_sha256 -> fail closed!
    sha_b = hashlib.file_digest(se_v2_b.open("rb"), "sha256").hexdigest()
    bad_internal = {
        "d_emb": 8,
        "se_arch": "specembed_ann_v2",
        "se_ckpt_sha256": sha_b,
        "se_cache_ckpt_sha256": sha_a,
    }
    with pytest.raises(ValueError, match="internal digest mismatch"):
        validate_specgen_specembed_compatibility(bad_internal, se_ckpt_path=se_v2_b)
    # Passing expected_sha256 == obs_sha MUST NOT bypass donor's own recorded digest!
    with pytest.raises(ValueError, match="does not match expected_sha256"):
        validate_specgen_specembed_compatibility(
            {"d_emb": 8, "se_arch": "specembed_ann_v2", "se_ckpt_sha256": sha_a},
            se_ckpt_path=se_v2_b,
            expected_sha256=sha_b,
        )


def test_p1_b2_union_rag_index_digest_binding_and_v2_default_index_selection(tmp_path: Path) -> None:
    """P1-B2: Explicit v2 checkpoint without --specembed-v2 selects v2 index from encoder metadata,
    and Union-RAG index/staging rejects missing or mismatched meta.json encoder SHA-256."""
    import hashlib

    from casmi.analogs_embed import validate_specembed_index_compatibility
    from scripts.v10_release.build_kaggle_v10 import resolve_specembed_pair

    se_v1 = _create_dummy_specembed_ckpt(tmp_path / "se_v1.pt", arch=None, d_model=8, fill_val=1.0)
    se_v2 = _create_dummy_specembed_ckpt(tmp_path / "se_v2.pt", arch="specembed_ann_v2", d_model=8, fill_val=2.0)
    sha_v1 = hashlib.file_digest(se_v1.open("rb"), "sha256").hexdigest()

    # 1. Explicit v2 checkpoint WITHOUT --specembed-v2 MUST resolve to v2 default index (never v1!)
    ckpt_out, idx_out = resolve_specembed_pair(
        tmp_path,
        use_specembed=False,
        specembed_v2=False,
        specembed_ckpt=se_v2,
        specembed_index=None,
    )
    assert ckpt_out == se_v2
    assert idx_out == tmp_path / "data/cache/specembed_ann_v2_library_open_v2"

    # Explicit v1 checkpoint resolves to v1 default index
    ckpt_v1, idx_v1 = resolve_specembed_pair(
        tmp_path,
        use_specembed=False,
        specembed_v2=False,
        specembed_ckpt=se_v1,
        specembed_index=None,
    )
    assert ckpt_v1 == se_v1
    assert idx_v1 == tmp_path / "data/cache/specembed_ann_v1_library_open_v2"

    # 2. Union-RAG index validation rejects missing meta.json, missing digest, and v2-on-v1 mismatch
    idx_dir = tmp_path / "se_v1_idx"
    idx_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="meta.json"):
        validate_specembed_index_compatibility(idx_dir, se_ckpt_path=se_v2)

    (idx_dir / "meta.json").write_text(json.dumps({"dim": 8}))
    with pytest.raises(ValueError, match="missing a recorded encoder SHA-256"):
        validate_specembed_index_compatibility(idx_dir, se_ckpt_path=se_v2)

    (idx_dir / "meta.json").write_text(
        json.dumps({"model": {"arch": "specembed_ann_v1", "d_model": 8}, "dim": 8, "ckpt_digest": {"sha256": sha_v1}})
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_specembed_index_compatibility(idx_dir, se_ckpt_path=se_v2)
    assert validate_specembed_index_compatibility(idx_dir, se_ckpt_path=se_v1)["ckpt_sha256"] == sha_v1


def test_p2_b1_standalone_specgen_requires_formula_head_in_staging_and_runner(tmp_path: Path) -> None:
    """P2-B1: Standalone SpecGen v4 must fail fast in both staging and run_v10_stage when FormulaHead is disabled."""
    import argparse
    import hashlib

    from scripts.v10_release.run_v10_stage import _validate_specgen_v4_cli_args

    su_ckpt = tmp_path / "su.pt"
    su_ckpt.write_bytes(b"su")
    c1_ckpt = tmp_path / "c1.pt"
    c1_ckpt.write_bytes(b"c1")
    sg_ckpt = tmp_path / "sg.pt"
    sg_ckpt.write_bytes(b"sg")
    se_ckpt = _create_dummy_specembed_ckpt(tmp_path / "se_v2.pt", arch="specembed_ann_v2", d_model=8, fill_val=1.0)
    sha_se = hashlib.file_digest(se_ckpt.open("rb"), "sha256").hexdigest()
    donor_dir = tmp_path / "donor"
    _create_dummy_donor_store(
        donor_dir, include_train_files=False, extra_meta={"se_arch": "specembed_ann_v2", "se_ckpt_sha256": sha_se}
    )
    lib_dir = tmp_path / "lib"
    (lib_dir / "spectra_store").mkdir(parents=True)
    pl.DataFrame({"smiles": ["CCO"], "key": ["K1"]}).write_parquet(lib_dir / "structures.parquet")
    for fn in LIBRARY_STORE_FILES:
        (lib_dir / "spectra_store" / fn).write_bytes(b"x")

    # 1. Staging fails fast when formula_head is disabled or omitted
    with pytest.raises(ValueError, match="FormulaHead enabled"):
        stage_v10_dataset(
            repo_root=REPO_ROOT,
            arm_name="sg-no-fh",
            specuni_ckpts=[("m0", su_ckpt)],
            c1_ckpt=c1_ckpt,
            library_gnps_dir=lib_dir,
            out_dir=tmp_path / "out",
            formula_head={"enabled": False},
            specgen_v4_ckpt=sg_ckpt,
            specgen_v4_donor_store=donor_dir,
            specgen_v4_specembed_ckpt=se_ckpt,
        )

    # 2. Runner CLI validation fails fast when SpecGen v4 is set without --fh-writer-ckpt / --fh-index-dir
    ns_missing_fh = argparse.Namespace(
        specgen_v4_ckpt=sg_ckpt,
        specgen_v4_donor_store=donor_dir,
        fh_writer_ckpt=None,
        fh_index_dir=None,
    )
    with pytest.raises(ValueError, match="FormulaHead enabled"):
        _validate_specgen_v4_cli_args(ns_missing_fh)

    # Valid FormulaHead paths pass cleanly
    fh_w = tmp_path / "writer_v5.pt"
    fh_w.write_bytes(b"fh")
    fh_idx = tmp_path / "fh_idx"
    fh_idx.mkdir()
    ns_ok = argparse.Namespace(
        specgen_v4_ckpt=sg_ckpt,
        specgen_v4_donor_store=donor_dir,
        fh_writer_ckpt=fh_w,
        fh_index_dir=fh_idx,
    )
    _validate_specgen_v4_cli_args(ns_ok)


def test_p2_b2_standalone_specgen_promotes_matched_unselected_db_row_to_pass2() -> None:
    """P2-B2: On standalone allocation, when full-slot dedup matches a generated tautomer to an unselected
    DB row, promote the matching DB row into Pass 2 as the sole representative instead of dropping both."""
    from casmi.v8_unify.replay import resolve_metric_keys
    from casmi.v10_native.serve import V10NativeDecisionParams, allocate_v10_native_slots

    smi_member = "CC(=O)C"  # acetone (unselected DB tail row)
    smi_taut_gen = "CC(O)=C"  # enol tautomer generated by SpecGen (same canonical metric_key!)
    km = resolve_metric_keys(["CCO", smi_member, smi_taut_gen], {}, workers=1)
    assert km[smi_member] == km[smi_taut_gen] == "CSCPPACGZOOCGX"

    full_slots = pl.DataFrame({
        "qid": [1, 1],
        "ik14": ["LFQSCWFLJHTTHZ", "CSCPPACGZOOCGX"],
        "smiles": ["CCO", smi_member],
        "formula": ["C2H6O", "C3H6O"],
        "member": [True, True],
        "written": [False, False],
        "generated": [False, False],
        "hyp": [False, False],
        "release": [-1.0, -5.0],
        "s": [1.0, 0.2],
        "s2": [1.0, 0.2],
    })
    # Sanitized standalone Pass-1 pre_slate (s2/s stripped!) containing ONLY CCO
    pre_slate = full_slots.head(1).drop("s", "s2").with_columns(pl.lit("LFQSCWFLJHTTHZ").alias("metric_key"))
    written_df = pl.DataFrame({
        "qid": [1],
        "ik14": ["NARVIWMVBMUEOG"],
        "metric_key": ["NARVIWMVBMUEOG"],
        "smiles": [smi_taut_gen],
        "formula": ["C3H6O"],
        "written": [True],
        "member": [False],
        "hyp": [True],
        "generated": [True],
        "w_rank": [1.0],
    })

    # 1. inject_c3_gated_written with promote_matched_full_slots=True promotes CC(=O)C as sole representative
    inj_slate, inj_stats = inject_c3_gated_written(
        pre_slate,
        written_df,
        gated_qids=[1],
        full_slots=full_slots,
        promote_matched_full_slots=True,
        workers=1,
    )
    assert inj_stats["written_injected"] == 0
    assert inj_stats["db_promoted"] == 1
    assert "s2" not in inj_slate.columns and "s" not in inj_slate.columns  # Never leaks stripped legacy columns!
    assert inj_slate.height == 2
    assert set(inj_slate["smiles"].to_list()) == {"CCO", smi_member}
    assert smi_taut_gen not in inj_slate["smiles"].to_list()
    assert not inj_slate["written"].any()

    # 2. merge_c3_pass2_scores preserves Pass-1 CCO bit-identically AND retains the promoted DB row CC(=O)C
    p1 = pre_slate.with_columns(
        pl.Series("specuni_rag", [1.0]),
        pl.Series("specuni_norag", [1.0]),
        pl.Series("specuni_fwd", [1.0]),
        pl.Series("specuni_p_absent", [0.8]),
    )
    p2 = inj_slate.with_columns(
        pl.Series("specuni_rag", [1.1, 3.5]),
        pl.Series("specuni_norag", [1.1, 3.5]),
        pl.Series("specuni_fwd", [1.1, 3.2]),
        pl.Series("specuni_p_absent", [0.9, 0.9]),
    )
    merged = merge_c3_pass2_scores(p1, p2, gated_qids=[1], anchor_pass1_nonwritten=True)
    assert merged.height == 2
    assert set(merged["smiles"].to_list()) == {"CCO", smi_member}
    assert float(merged.filter(pl.col("smiles") == "CCO")["specuni_rag"][0]) == pytest.approx(1.0)
    assert float(merged.filter(pl.col("smiles") == smi_member)["specuni_rag"][0]) > 2.0

    # 3. Standalone allocator emits promoted DB row CC(=O)C at rank 1 with zero duplicates!
    scores, top25, _, diag = allocate_v10_native_slots(
        merged, params=V10NativeDecisionParams(), top_slots=5, workers=1
    )
    assert np.isfinite(scores).all() and diag["dup_metric_key_qids"] == 0
    emitted = top25["smiles"][0].to_list()
    assert emitted[0] == smi_member
    assert set(emitted) == {"CCO", smi_member}

    # 4. Empty Pass-1 non-written slate (e.g. only dropped legacy write in Pass 1) STILL promotes DB row without leaking s2/s!
    legacy_only_p1 = pre_slate.with_columns(
        pl.lit(True).alias("written"),
        pl.lit(False).alias("member"),
        pl.lit(True).alias("hyp"),
        pl.lit(1.0).alias("specuni_rag"),
        pl.lit(1.0).alias("specuni_norag"),
        pl.lit(1.0).alias("specuni_fwd"),
        pl.lit(0.9).alias("specuni_p_absent"),
    )
    inj_empty_kb, st_ek = inject_c3_gated_written(
        legacy_only_p1.drop("specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent"),
        written_df,
        gated_qids=[1],
        full_slots=full_slots,
        promote_matched_full_slots=True,
        workers=1,
    )
    assert st_ek["db_promoted"] == 1
    assert "s2" not in inj_empty_kb.columns and "s" not in inj_empty_kb.columns
    p2_ek = inj_empty_kb.with_columns(
        pl.lit(2.5).alias("specuni_rag"),
        pl.lit(2.5).alias("specuni_norag"),
        pl.lit(2.5).alias("specuni_fwd"),
        pl.lit(0.9).alias("specuni_p_absent"),
    )
    merged_ek = merge_c3_pass2_scores(legacy_only_p1, p2_ek, gated_qids=[1], anchor_pass1_nonwritten=True)
    assert merged_ek.height == 1 and merged_ek["smiles"][0] == smi_member


def test_p2_b3_release_gate_and_kaggle_runner_reject_incomplete_specgen_headers(tmp_path: Path) -> None:
    """P2-B3: release_gate and casmi_arm_v10_release must reject incomplete specgen_v4: {enabled: true} headers."""
    import hashlib

    # 1. release_gate hard-fails on bare {"specgen_v4": {"enabled": true}} missing ckpt, donor, encoder & digest
    ds = tmp_path / "incomplete_ds"
    ds.mkdir()
    hdr = {
        "zero_nist": True,
        "zero_pc_sids": True,
        "quarantine": False,
        "formula_head": {"enabled": False},
        "specgen_v4": {"enabled": True},
    }
    (ds / "casmi-v10-release.json").write_text(json.dumps(hdr))
    (ds / "casmi-release.json").write_text(
        json.dumps(
            {
                "format": "casmi-release-v1",
                "files": {
                    "casmi-v10-release.json": {
                        "bytes": (ds / "casmi-v10-release.json").stat().st_size,
                        "sha256": hashlib.file_digest((ds / "casmi-v10-release.json").open("rb"), "sha256").hexdigest(),
                    }
                },
            }
        )
    )
    rep = check_staged_dataset(ds, production_mode=True)
    assert not rep.passed
    codes = {f.code for f in rep.hard_fails}
    assert "SPECGEN_REQUIRES_FORMULA_HEAD" in codes
    assert "SPECGEN_HEADER_INCOMPLETE" in codes
    assert "SPECGEN_HEADER_MISSING_SPECEMBED" in codes
    assert "SPECGEN_HEADER_MISSING_DIGEST" in codes

    # 2. Verify casmi_arm_v10_release.py has explicit validation rejecting incomplete specgen_v4 headers
    kaggle_src = (REPO_ROOT / "kaggle/v10_release/casmi_arm_v10_release.py").read_text()
    assert "Incomplete specgen_v4 header in casmi-v10-release.json" in kaggle_src
    assert "specgen_v4.enabled=True requires formula_head.enabled=True" in kaggle_src


def test_p2_b4_nonfinite_f0_inf_and_nan_converted_to_null_before_rank_and_gap() -> None:
    """P2-B4: Incoming +inf, -inf, and NaN f0 values must become null BEFORE computing f0_rank and f0_gap."""
    bundle = load_bundle(REPO_ROOT / "configs/v12_unify_bundle.json")
    names = ("f0_gap", "f0_rank", "a_gap", "q_gap", "pmi_gap", "is_write")
    theta = np.array([0.5, -0.5, 0.3, 0.2, 0.1, -0.1], dtype=np.float64)
    sf_w = slotfill.Weights.of("test-p2-b4", names, theta, np.zeros_like(theta), np.ones_like(theta), 0.1, {"stage": {}})

    full_slots = pl.DataFrame({
        "qid": [1, 1, 1],
        "ik14": ["IK_M1", "IK_H1", "IK_H2"],
        "smiles": ["CCO", "CCCO", "CCCCO"],
        "formula": ["C2H6O", "C3H8O", "C4H10O"],
        "member": [True, False, False],
        "written": [False, False, False],
        "generated": [False, True, True],
        "hyp": [False, True, True],
        "release": [-1.0, -2.0, -3.0],
        "s": [1.0, 0.5, 0.4],
        "s2": [1.0, 0.5, 0.4],
        "a": [0.5, 0.4, 0.3],
        "q": [0.5, 0.4, 0.3],
        "prior": [0.0, 0.0, 0.0],
        "pmi": [0.5, 0.4, 0.3],
        "f0": [-0.5, -1.0, -2.0],
        "sampled": [None, None, None],
        "w_rank": [None, None, None],
    })
    # Rescued DB row has f0=+inf, written row has f0=-inf, another written row has f0=NaN
    slate_inf = pl.DataFrame({
        "qid": [1, 1, 1, 1],
        "ik14": ["IK_M1", "IK_RESC", "IK_W1", "IK_W2"],
        "smiles": ["CCO", "c1ccccc1", "c1ccccc1O", "c1ccncc1"],
        "formula": ["C2H6O", "C6H6", "C6H6O", "C5H5N"],
        "member": [True, True, False, False],
        "written": [False, False, True, True],
        "hyp": [False, False, True, True],
        "f0": [-0.5, float("inf"), float("-inf"), float("nan")],
        "w_rank": [None, None, 1.0, 2.0],
        "specuni_rag": [0.5, 0.4, 0.3, 0.2],
        "specuni_norag": [0.5, 0.4, 0.3, 0.2],
        "specuni_fwd": [0.5, 0.4, 0.3, 0.2],
        "specuni_p_absent": [0.2, 0.2, 0.2, 0.2],
        "phys_e2e_tta": [0.5, 0.4, 0.3, 0.2],
        "phys_tc_v3_rag": [0.5, 0.4, 0.3, 0.2],
        "phys_tc_v3_norag": [0.5, 0.4, 0.3, 0.2],
        "phys_fwd40_bilat": [0.5, 0.4, 0.3, 0.2],
        "phys_fwd45_tta_ll": [0.5, 0.4, 0.3, 0.2],
        "fh_logp": [-0.1, -0.2, -0.3, -0.4],
        "fh_prob": [0.6, 0.2, 0.1, 0.1],
        "c1_prob": [0.0, 0.0, 0.0, 0.0],
    })
    slate_null = slate_inf.with_columns(
        pl.when(pl.col("f0").is_finite()).then(pl.col("f0")).otherwise(None).alias("f0")
    )

    top_inf, sc_inf, diag_inf = score_v11_unify_on_slot_fill(full_slots, slate_inf, bundle, sf_w, k=10, workers=1)
    top_null, sc_null, diag_null = score_v11_unify_on_slot_fill(full_slots, slate_null, bundle, sf_w, k=10, workers=1)
    assert np.isfinite(sc_inf).all() and diag_inf["nan_count"] == 0
    assert np.allclose(sc_inf, sc_null, atol=1e-12)
    assert top_inf.equals(top_null)
    assert diag_inf["rescued_rows_included"] == diag_null["rescued_rows_included"] == 1
    assert diag_inf["written_rows_included"] == diag_null["written_rows_included"] == 2


def test_p2_b5_retrieve_donors_handles_short_and_empty_donor_banks(tmp_path: Path) -> None:
    """P2-B5: Short donor banks (N_donors < k) must fill min(k, N_donors) columns and pad the rest with -1/0.0."""
    import hashlib

    from casmi.aligned.writer import N_ELEMENTS

    se_v2 = _create_dummy_specembed_ckpt(tmp_path / "se_v2.pt", arch="specembed_ann_v2", d_model=8, fill_val=1.0)
    sha = hashlib.file_digest(se_v2.open("rb"), "sha256").hexdigest()
    donor_dir = tmp_path / "short_donors"
    _create_dummy_donor_store(
        donor_dir,
        include_train_files=False,
        d_emb=8,
        extra_meta={"se_arch": "specembed_ann_v2", "se_ckpt_sha256": sha},
    )
    # Give distinct non-zero donor embeddings for the 2 donors
    emb = np.zeros((2, 8), dtype=np.float32)
    emb[0, 0] = 1.0
    emb[1, 1] = 1.0
    np.save(donor_dir / "donor_emb.npy", emb)
    store = SpecEmbedDonorStore(donor_dir)
    assert store.n_donors == 2

    q_embs = np.zeros((3, 8), dtype=np.float32)
    q_embs[:, 0] = 0.8
    q_embs[:, 1] = 0.6
    q_forms = np.zeros((3, N_ELEMENTS), dtype=np.int16)

    for fw in (0.35, 0.0):
        nb, sim, stats = retrieve_specgen_v4_donors_blind(
            q_embs,
            q_forms,
            store,
            k_retrieve=6,
            pool_k=64,
            formula_w=fw,
            device=torch.device("cpu"),
            se_ckpt_path=se_v2,
        )
        assert nb.shape == (3, 6) and sim.shape == (3, 6)
        assert stats["donor_leaks"] == 0
        for i in range(3):
            assert list(nb[i, :2]) == [0, 1]
            assert list(nb[i, 2:]) == [-1, -1, -1, -1]
            assert np.allclose(sim[i, 2:], 0.0)
            assert sim[i, 0] > sim[i, 1] > 0.0
