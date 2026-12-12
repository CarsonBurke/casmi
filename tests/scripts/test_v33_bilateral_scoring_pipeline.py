"""Fast CPU-only unit tests (<2s each) for the v33 Forward-v10 scoring, template-sketch store,
bilateral `.npz` packing, OOF evaluation, and end-to-end `train_e_v33.py` pipeline.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config  # noqa: E402
from casmi.forward.serve_scorer import ServeScanRecord, load_native_forward_v5  # noqa: E402
from casmi.molstore import MolStore, build_store  # noqa: E402
from casmi.v33 import (  # noqa: E402
    ATTRIB_DIM,
    DEFAULT_SKETCH_DIM,
    BilateralPackConfig,
    ReflibV10SketchStore,
    compute_mol_atom_sketch_basis_numba,
    compute_token_sketch_basis_torch,
    load_v33_pack_npz,
    pack_frag_comp_sketch,
    route_fold_to_group,
    save_v33_pack_npz,
    score_bags_v33_single_pass,
    verify_oof_ckpt_excluded_folds,
)
from scripts.v33 import build_reflib_v2_v10_sketches as sketch_builder  # noqa: E402
from scripts.v33 import eval_forward_v10_oof as v10_eval  # noqa: E402
from scripts.v33 import score_and_pack_v33_bilateral as v33_packer  # noqa: E402
from scripts.v33 import train_e_v33 as trainer  # noqa: E402

# 6 real small organic molecules including exact C8H8O3 / C9H8O4 isomer pairs for fast CPU tests.
_TEST_SMILES: tuple[str, ...] = (
    "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin (C9H8O4)
    "COc1ccc(C(=O)O)cc1O",    # 4-methoxysalicylic acid (C8H8O4)
    "COc1cc(C=O)ccc1O",       # Vanillin (C8H8O3)
    "COc1ccc(C=O)c(O)c1",     # Isovanillin (C8H8O3) - isomer of Vanillin!
    "O=C(O)c1ccccc1O",        # Salicylic acid (C7H6O3)
    "O=C(O)c1ccc(O)cc1",      # 4-hydroxybenzoic acid (C7H6O3) - isomer of Salicylic acid!
)
_TEST_FORMULAS: tuple[str, ...] = ("C9H8O4", "C8H8O4", "C8H8O3", "C8H8O3", "C7H6O3", "C7H6O3")
_TEST_ADDUCTS: tuple[str, ...] = ("[M+H]+", "[M-H]-", "[M+Na]+")


def _make_tiny_v10_ckpt(
    ckpt_dir: Path,
    *,
    seed: int,
    excluded_folds: list[int],
    ik14_overlap: int = 0,
    skel_overlap: int = 0,
) -> Path:
    """Create a tiny valid Forward-v10 (64-lane `v10_64`) checkpoint + sibling `config.json` on CPU."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = PhysicsV5Config(
        d_model=16,
        d_pair=16,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
        frag_layers=1,
        frag_heads=4,
        noise_dim=16,
        noise_layers=1,
        n_adducts=len(_TEST_ADDUCTS),
        n_energies=2,
        items_mode="v10_64",
        use_local_fg=True,
        frag_cascade=True,
        frag_cascade_dag="hybrid",
        denoise_mode="raw",
        use_latent_ce=False,
        learned_stepped_weights=False,
    )
    model = ForwardPhysicsV5(cfg).eval()
    ckpt_path = ckpt_dir / "ema_best.pt"
    cfg_dict: dict[str, Any] = {
        "adducts": list(_TEST_ADDUCTS),
        "model": cfg.__dict__,
        "oof_exclusion": {
            "excluded_folds": excluded_folds,
            "kept_vs_excluded_ik14_overlap": ik14_overlap,
            "kept_vs_excluded_skel_overlap": skel_overlap,
            "split_mode": "skeleton_disjoint_v1",
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    torch.save({"model": model.state_dict(), "config": cfg_dict}, ckpt_path)
    return ckpt_path


def _make_mini_molstore(tmp_path: Path) -> MolStore:
    store_dir = tmp_path / "mini_molstore"
    build_store(list(_TEST_SMILES), store_dir, workers=1)
    return MolStore(store_dir)


@pytest.fixture(scope="module")
def shared_molstore(tmp_path_factory: pytest.TempPathFactory) -> MolStore:
    return _make_mini_molstore(tmp_path_factory.mktemp("molstore_shared"))


@pytest.fixture(scope="module")
def shared_v10_ckpts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("v10_ckpts")
    return (
        _make_tiny_v10_ckpt(base / "foldA", seed=101, excluded_folds=[0, 1]),
        _make_tiny_v10_ckpt(base / "foldB", seed=202, excluded_folds=[2, 3]),
    )


@pytest.fixture(scope="module")
def shared_e2e_packs(
    tmp_path_factory: pytest.TempPathFactory,
    shared_molstore: MolStore,
    shared_v10_ckpts: tuple[Path, Path],
) -> tuple[Path, Path, list[dict[str, Any]], list[dict[str, Any]]]:
    tmp_path = tmp_path_factory.mktemp("e2e_packs")
    ms = shared_molstore
    ckptA, ckptB = shared_v10_ckpts
    rdir = _make_mini_reflib_v2(tmp_path, ms)
    sk_dir = tmp_path / "reflib_sketches"
    sketch_builder.build_sketch_store(rdir, sk_dir, mode="q_unif", max_peaks=12, mol_store=ms, workers=1)
    sk_store = ReflibV10SketchStore(sk_dir)

    modelA, _, ad_vocab = load_native_forward_v5(ckptA, device=torch.device("cpu"))
    modelB, _, _ = load_native_forward_v5(ckptB, device=torch.device("cpu"))

    n_q = 6
    q_scans: list[list[ServeScanRecord]] = []
    q_raw_scans: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    q_templates: dict[str, list[Any]] = {}
    rows: list[dict[str, Any]] = []
    cand_mol_l: list[int] = []
    cand_q_l: list[int] = []
    pair_to_cidx: dict[tuple[str, str], int] = {}
    q_to_qi: dict[str, int] = {}

    for qi in range(n_q):
        qid = f"q_{qi}"
        q_to_qi[qid] = qi
        u0, u1 = int(ms.formula_off[qi]), int(ms.formula_off[qi + 1])
        fmasses = np.sort(np.asarray(ms.formula_mass[u0:u1], dtype=np.float64))
        parent_m = float(fmasses[-1])
        pmz = parent_m + 1.007276466621
        mz1 = (fmasses[: min(5, len(fmasses))] + 1.007276466621).astype(np.float64)
        in1 = np.linspace(1.0, 0.2, len(mz1), dtype=np.float32)
        mz2 = (fmasses[max(0, len(fmasses) - 5) :] + 1.007276466621).astype(np.float64)
        in2 = np.linspace(0.3, 1.0, len(mz2), dtype=np.float32)
        q_scans.append(
            [
                ServeScanRecord(mz=mz1, intensity=in1, precursor_mz=pmz, adduct="[M+H]+", ce=(15.0,), domain="timstof"),
                ServeScanRecord(mz=mz2, intensity=in2, precursor_mz=pmz, adduct="[M+H]+", ce=(45.0,), domain="orbitrap"),
            ]
        )
        q_raw_scans[qid] = [(mz1, in1), (mz2, in2)]

        tmpls_q = []
        for t_mol in range(len(_TEST_SMILES)):
            if t_mol == qi:
                continue
            ts = sk_store.get_template_spectrum(t_mol * 2, precursor_mz=pmz - 2.0, sim=0.75, query_pmz=pmz, sketch_dim=32)
            if ts is not None:
                tmpls_q.append(ts)
            if len(tmpls_q) >= 2:
                break
        q_templates[qid] = tmpls_q

        for ci in range(len(_TEST_SMILES)):
            mk = f"MK_{ci:02d}"
            cidx = len(cand_mol_l)
            pair_to_cidx[(qid, mk)] = cidx
            cand_mol_l.append(ci)
            cand_q_l.append(qi)
            rows.append(
                {
                    "query_id": qid,
                    "mol_id": qi,
                    "metric_key": mk,
                    "smiles": _TEST_SMILES[ci],
                    "formula": _TEST_FORMULAS[ci],
                    "is_true": 1 if ci == qi else 0,
                    "is_c3": 1 if ci == (qi + 1) % len(_TEST_SMILES) else 0,
                    "np_likeness": 1.5,
                    "in_coconut": 1.0 if ci % 2 == 0 else 0.0,
                    "s_ret": 0.8 - 0.1 * ci,
                    "log_p_ppm": -0.1,
                    "log_p_iso": -0.2,
                }
            )

    df_bags = pl.DataFrame(rows)
    llA, stA = score_bags_v33_single_pass(
        modelA, ad_vocab, ms, np.asarray(cand_mol_l), np.asarray(cand_q_l), q_scans,
        device=torch.device("cpu"), max_peaks=32, use_domain_em=True,
        need_per_peak=True, need_attrib=True, need_sketches=True, need_pred_absent=True,
        min_p_pred=1e-3, top_k_pred=16,
    )
    llB, stB = score_bags_v33_single_pass(
        modelB, ad_vocab, ms, np.asarray(cand_mol_l), np.asarray(cand_q_l), q_scans,
        device=torch.device("cpu"), max_peaks=32, use_domain_em=True,
        need_per_peak=True, need_attrib=True, need_sketches=True, need_pred_absent=True,
        min_p_pred=1e-3, top_k_pred=16,
    )

    pack_cfg = BilateralPackConfig(
        max_obs_peaks=16, max_absent_peaks=12, max_templates=2, max_tmpl_peaks=12, sketch_dim=DEFAULT_SKETCH_DIM
    )
    bags_with_tmpl = v33_packer.pack_scored_bags_bilateral(
        df_bags, q_to_qi=q_to_qi, pair_to_cidx=pair_to_cidx,
        scored_passes=[(llA, stA), (llB, stB)],
        q_raw_scans=q_raw_scans, q_templates=q_templates, pack_cfg=pack_cfg,
    )
    bags_no_tmpl = v33_packer.pack_scored_bags_bilateral(
        df_bags, q_to_qi=q_to_qi, pair_to_cidx=pair_to_cidx,
        scored_passes=[(llA, stA)],
        q_raw_scans=q_raw_scans, q_templates=None, pack_cfg=pack_cfg,
    )
    npz_tmpl = save_v33_pack_npz(tmp_path / "pack_with_tmpl" / "part-000-f0.npz", bags_with_tmpl)
    npz_notmpl = save_v33_pack_npz(tmp_path / "pack_no_tmpl" / "part-000-f0.npz", bags_no_tmpl)
    return npz_tmpl, npz_notmpl, bags_with_tmpl, bags_no_tmpl


def _make_mini_reflib_v2(tmp_path: Path, ms: MolStore) -> Path:
    """Create a minimal valid `reflib_v2/` directory with 6 molecules and 10 spectra."""
    rdir = tmp_path / "mini_reflib_v2"
    rdir.mkdir(parents=True, exist_ok=True)

    smiles_heap = bytearray()
    smiles_off = [0]
    for s in _TEST_SMILES:
        smiles_heap.extend(s.encode("utf-8"))
        smiles_off.append(len(smiles_heap))

    mol_ik14 = np.array([f"TESTIK0000000{i}".encode("ascii") for i in range(len(_TEST_SMILES))], dtype="S14")
    # Build 2 spectra per molecule using actual formula masses + proton mass so peaks match!
    spec_mol_l: list[int] = []
    spec_add_l: list[int] = []
    spec_ce_l: list[float] = []
    spec_lib_l: list[int] = []
    pmz_l: list[float] = []
    is_neg_l: list[bool] = []
    pk_off = [0]
    pk_mz_l: list[float] = []
    pk_in_l: list[float] = []

    for m_id in range(len(_TEST_SMILES)):
        u0, u1 = int(ms.formula_off[m_id]), int(ms.formula_off[m_id + 1])
        fmasses = np.sort(np.asarray(ms.formula_mass[u0:u1], dtype=np.float64))
        parent_m = float(fmasses[-1]) if len(fmasses) else 150.0
        # Pick up to 6 fragment m/z values + proton mass
        frag_mzs = (fmasses[: min(6, len(fmasses))] + 1.007276466621).tolist()
        for ce_val in (20.0, 40.0):
            spec_mol_l.append(m_id)
            spec_add_l.append(0)
            spec_ce_l.append(ce_val)
            spec_lib_l.append(0)
            pmz_l.append(parent_m + 1.007276466621)
            is_neg_l.append(False)
            for k_i, mz_v in enumerate(frag_mzs):
                pk_mz_l.append(float(mz_v))
                pk_in_l.append(float(1.0 / (k_i + 1)))
            pk_off.append(len(pk_mz_l))

    np.save(rdir / "mol_smiles_heap.npy", np.frombuffer(bytes(smiles_heap), dtype=np.uint8))
    np.save(rdir / "mol_smiles_off.npy", np.asarray(smiles_off, dtype=np.int64))
    np.save(rdir / "mol_ik14.npy", mol_ik14)
    np.save(rdir / "spec_mol.npy", np.asarray(spec_mol_l, dtype=np.int32))
    np.save(rdir / "spec_adduct.npy", np.asarray(spec_add_l, dtype=np.int16))
    np.save(rdir / "adduct_names.npy", np.asarray(["[M+H]+", "[M-H]-"]))
    np.save(rdir / "spec_ce.npy", np.asarray(spec_ce_l, dtype=np.float32))
    np.save(rdir / "spec_lib.npy", np.asarray(spec_lib_l, dtype=np.int16))
    np.save(rdir / "lib_names.npy", np.asarray(["enveda-180"]))
    np.save(rdir / "precursor_mz.npy", np.asarray(pmz_l, dtype=np.float64))
    np.save(rdir / "is_neg.npy", np.asarray(is_neg_l, dtype=np.bool_))
    np.save(rdir / "peak_off.npy", np.asarray(pk_off, dtype=np.int64))
    np.save(rdir / "peak_mz.npy", np.asarray(pk_mz_l, dtype=np.float32))
    np.save(rdir / "peak_in.npy", np.asarray(pk_in_l, dtype=np.float32))
    return rdir


# ---------------------------------------------------------------------------
# 1. Exact Torch vs Numba `r1+r2` WL Sketch Parity & Permutation Invariance
# ---------------------------------------------------------------------------


def test_sketch_basis_torch_vs_numba_exact_parity_and_perm_invariance(shared_molstore: MolStore) -> None:
    ms = shared_molstore
    for m_id in range(len(_TEST_SMILES)):
        a0, a1 = int(ms.atom_off[m_id]), int(ms.atom_off[m_id + 1])
        b0, b1 = int(ms.bond_off[m_id]), int(ms.bond_off[m_id + 1])
        af = np.asarray(ms.atom_feat[a0:a1], dtype=np.int8)
        bd = np.asarray(ms.bonds[b0:b1], dtype=np.int16).reshape(-1, 2)
        bf = np.asarray(ms.bond_feat[b0:b1], dtype=np.int8)

        nb_basis = compute_mol_atom_sketch_basis_numba(af, bd, bf)
        th_basis = compute_token_sketch_basis_torch(
            torch.from_numpy(af.copy()), torch.from_numpy(bd.copy()), torch.from_numpy(bf.copy())
        ).numpy()
        np.testing.assert_allclose(th_basis, nb_basis, atol=1e-6, rtol=0.0)

        # Permuting atom order & bond order must yield the exact permuted atom basis!
        n_a = af.shape[0]
        perm = np.arange(n_a - 1, -1, -1, dtype=np.int64)
        inv_perm = np.empty_like(perm)
        inv_perm[perm] = np.arange(n_a)
        af_p = af[perm]
        bd_p = np.stack((inv_perm[bd[:, 0]], inv_perm[bd[:, 1]]), axis=1).astype(np.int16)[::-1].copy()
        bf_p = bf[::-1].copy()
        nb_perm = compute_mol_atom_sketch_basis_numba(af_p, bd_p, bf_p)
        np.testing.assert_allclose(nb_perm, nb_basis[perm], atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. Reflib-v2 Sketch Store Builder (`q_unif` Default + `v10_post` Ensemble)
# ---------------------------------------------------------------------------


def test_reflib_v2_sketch_store_q_unif_and_v10_post_roundtrip(
    tmp_path: Path, shared_molstore: MolStore, shared_v10_ckpts: tuple[Path, Path]
) -> None:
    ms = shared_molstore
    rdir = _make_mini_reflib_v2(tmp_path, ms)

    # Mode 1: q_unif (Track 245 default, zero GPU)
    out_q = tmp_path / "sketches_q_unif"
    meta_q = sketch_builder.build_sketch_store(
        rdir, out_q, mode="q_unif", max_peaks=16, mol_store=ms, workers=1
    )
    assert meta_q["mode"] == "q_unif"
    assert meta_q["n_matched_peaks"] > 0
    store_q = ReflibV10SketchStore(out_q)
    assert store_q.n_spectra == 12
    ts = store_q.get_template_spectrum(0, precursor_mz=181.05, sim=0.82, query_pmz=181.05, sketch_dim=32)
    assert ts is not None
    assert ts.sketch is not None and ts.sketch.shape == (len(ts.mz), 32)
    assert np.isfinite(ts.sketch).all()
    assert float(np.abs(ts.sketch).sum()) > 0.0

    # Mode 2: v10_post (2-fold ensemble_mean on CPU)
    ckptA, ckptB = shared_v10_ckpts
    out_v = tmp_path / "sketches_v10_post"
    meta_v = sketch_builder.build_sketch_store(
        rdir,
        out_v,
        mode="v10_post",
        max_peaks=16,
        foldA_ckpt=ckptA,
        foldB_ckpt=ckptB,
        v10_routing="ensemble_mean",
        mol_store=ms,
        workers=1,
        device=torch.device("cpu"),
    )
    assert meta_v["mode"] == "v10_post"
    assert meta_v["n_matched_peaks"] > 0
    store_v = ReflibV10SketchStore(out_v)
    ts_v = store_v.get_template_spectrum(0, precursor_mz=181.05, sim=0.82, query_pmz=181.05, sketch_dim=32)
    assert ts_v is not None and ts_v.sketch is not None and np.isfinite(ts_v.sketch).all()


# ---------------------------------------------------------------------------
# 3. Fail-Closed 2-Fold OOF Checkpoint Verification & Routing
# ---------------------------------------------------------------------------


def test_oof_checkpoint_verification_fail_closed_and_routing(tmp_path: Path) -> None:
    ckptA = _make_tiny_v10_ckpt(tmp_path / "goodA", seed=1, excluded_folds=[0, 1])
    ckptB = _make_tiny_v10_ckpt(tmp_path / "goodB", seed=2, excluded_folds=[2, 3])
    assert verify_oof_ckpt_excluded_folds(ckptA, {0, 1}) == {0, 1}
    assert verify_oof_ckpt_excluded_folds(ckptB, {2, 3}) == {2, 3}

    # Wrong fold pairing must fail-closed!
    with pytest.raises(ValueError, match="missing required"):
        verify_oof_ckpt_excluded_folds(ckptA, {2, 3})

    # Non-zero ik14 overlap must fail-closed!
    ckpt_leak = _make_tiny_v10_ckpt(tmp_path / "leakA", seed=3, excluded_folds=[0, 1], ik14_overlap=5)
    with pytest.raises(ValueError, match="non-zero"):
        verify_oof_ckpt_excluded_folds(ckpt_leak, {0, 1})

    # Missing metadata must fail-closed!
    no_meta = tmp_path / "nometa" / "ema_best.pt"
    no_meta.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": {}}, no_meta)
    with pytest.raises(ValueError, match="no excluded_folds"):
        verify_oof_ckpt_excluded_folds(no_meta, {0, 1})

    assert route_fold_to_group(0) == "foldA"
    assert route_fold_to_group(1) == "foldA"
    assert route_fold_to_group(2) == "foldB"
    assert route_fold_to_group(3) == "foldB"
    with pytest.raises(ValueError):
        route_fold_to_group(4)


# ---------------------------------------------------------------------------
# 4. C3 `curated_missing` Leak Guard, Rule-5 `ctx_feat`, Multi-Adduct Preservation
# ---------------------------------------------------------------------------


def test_c3_leak_guard_rule5_ctx_and_adduct_preservation() -> None:
    df = pl.DataFrame(
        {
            "query_id": ["q_c3", "q_c3", "q_c3", "q_c2", "q_c2"],
            "metric_key": ["TRUTH_KEY_0001", "TRUTH_KEY_0001_GEN", "DECOY_KEY_0002", "C2_TRUTH_00001", "C2_DECOY_00002"],
            "ik14": ["TRUTH_KEY_0001", "TRUTH_KEY_0001", "DECOY_KEY_0002", "C2_TRUTH_00001", "C2_DECOY_00002"],
            "is_c3": [0, 1, 0, 0, 0],
            "is_true": [1, 1, 0, 1, 0],
            "np_likeness": [2.5, 3.7, -0.4, 1.8, 0.2],
            "in_coconut": [1.0, 1.0, 0.0, 1.0, 0.0],
            "is_alt_precursor_hyp": [0, 1, 0, 1, 0],
            "hyp_adduct": ["[M+H]+", "[M+Na]+", "[M+H]+", "[M-H]-", "[M+H]+"],
        }
    )
    q_info = {
        "q_c3": {"regime": "C3", "truth_key": "TRUTH_KEY_0001", "truth_ik14": "TRUTH_KEY_0001"},
        "q_c2": {"regime": "C2", "truth_key": "C2_TRUTH_00001", "truth_ik14": "C2_TRUTH_00001"},
    }
    clean_df, leak_stats = v33_packer.strip_c3_curated_missing_leaks(df, q_info)
    assert leak_stats["n_c3_leaked_rows_stripped"] == 1
    assert leak_stats["n_c3_leaked_bags"] == 1
    # Row 0 (is_c3=0 truth on C3 bag) stripped; C3 generated truth (is_c3=1), C3 decoy, and C2 DB truth kept!
    assert clean_df.height == 4
    assert "TRUTH_KEY_0001" not in clean_df.filter(pl.col("is_c3") == 0)["metric_key"].to_list()
    assert "TRUTH_KEY_0001_GEN" in clean_df["metric_key"].to_list()
    assert "C2_TRUTH_00001" in clean_df["metric_key"].to_list()

    # Rule-5 check on ctx_feat_24: np_likeness (col 1) AND DB flags (cols 2..6) MUST be 0 on is_c3 == 1!
    ctx = v33_packer.build_ctx_feat_24(clean_df)
    assert ctx.shape == (4, 24)
    c3_mask = ctx[:, 0] > 0.5
    assert bool(c3_mask.any())
    assert float(np.abs(ctx[c3_mask, 1]).max()) == 0.0
    assert float(np.abs(ctx[c3_mask, 2:7]).max()) == 0.0
    assert float(ctx[~c3_mask, 1].max()) > 0.0  # DB rows retain np_likeness

    # Multi-adduct preservation: NEVER overwrite non-alt rows, strictly preserve alt hyp_adduct!
    c_ads = v33_packer.extract_cand_adducts_from_df(clean_df)
    assert c_ads == ["[M+Na]+", None, "[M-H]-", None]

    # Extra union-generator merge deduplicates cleanly and tags new rows is_c3=1.
    extra_df = pl.DataFrame(
        {
            "query_id": ["q_c3", "q_c3"],
            "metric_key": ["DECOY_KEY_0002", "NEW_GEN_000003"],
            "ik14": ["DECOY_KEY_0002", "NEW_GEN_000003"],
            "is_c3": [1, 1],
            "is_true": [0, 0],
            "np_likeness": [0.0, 9.9],
            "in_coconut": [0.0, 0.0],
            "is_alt_precursor_hyp": [0, 0],
            "hyp_adduct": ["[M+H]+", "[M+H]+"],
        }
    )
    merged = v33_packer.merge_extra_gen_candidates(clean_df, extra_df)
    assert merged.height == 5
    assert "NEW_GEN_000003" in merged["metric_key"].to_list()


# ---------------------------------------------------------------------------
# 5. Standalone Forward-v10 OOF Eval & Fold-Parity Metrics
# ---------------------------------------------------------------------------


def test_eval_forward_v10_oof_cells_bootstrap_and_parity() -> None:
    rows = []
    uid_to_fam: dict[str, str] = {}
    for i in range(12):
        u = f"w1:{100 + i}"
        uid_to_fam[u] = f"fam:{i // 2}"
        # Truth + 2 same-formula rivals + 1 different-formula rival
        rows.append({"query_id": u, "metric_key": f"T_{i}", "formula": "C8H8O3", "is_true": 1, "ll_v8": -4.0, "ll_v10_ens": -2.0})
        rows.append({"query_id": u, "metric_key": f"R1_{i}", "formula": "C8H8O3", "is_true": 0, "ll_v8": -3.5, "ll_v10_ens": -3.5})
        rows.append({"query_id": u, "metric_key": f"R2_{i}", "formula": "C8H8O3", "is_true": 0, "ll_v8": -5.0, "ll_v10_ens": -5.0})
        rows.append({"query_id": u, "metric_key": f"R3_{i}", "formula": "C9H8O4", "is_true": 0, "ll_v8": -6.0, "ll_v10_ens": -6.0})
    df = pl.DataFrame(rows)
    uids = [f"w1:{100 + i}" for i in range(12)]
    cells = {c: uids for c in v10_eval.REPORT_CELLS}
    rep = v10_eval.evaluate_score_columns_on_panel(
        df,
        baseline_col="ll_v8",
        candidate_cols=["ll_v10_ens"],
        cells=cells,
        uid_to_fam=uid_to_fam,
        n_boot=200,
    )
    ens = rep["arms"]["ll_v10_ens"]
    assert ens["sf_overall"]["sf_truth_wins_rate"] == 1.0
    assert ens["sf_overall"]["sf_median_margin"] == 1.5
    assert rep["baseline_sf_overall"]["sf_truth_wins_rate"] == 0.0
    assert ens["cells"]["np250"]["mrr25"]["delta"] > 0.4
    assert ens["cells"]["v13_C2"]["mrr25"]["ci_lo"] > 0.0

    # Fold parity check: matched foldA/foldB + IS/OOS <= 1.2 pass vs > 1.2 fail.
    mA = v10_eval.compute_query_rr_and_sf_metrics(df.filter(pl.col("query_id").is_in(uids[:6])), "ll_v10_ens")
    mB = v10_eval.compute_query_rr_and_sf_metrics(df.filter(pl.col("query_id").is_in(uids[6:])), "ll_v10_ens")
    parity_ok = v10_eval.summarize_oof_fold_parity(mA, mB, is_metrics=mA, oos_sub_metrics=mB, max_is_oos_ratio=1.2)
    assert parity_ok["fold_parity_pass"] is True
    assert parity_ok["is_vs_oos"]["pass_le_1p2"] is True

    # Inflated IS margin -> must fail pass_le_1p2!
    df_overfit = df.with_columns(
        pl.when(pl.col("is_true") == 1).then(pl.col("ll_v10_ens") + 3.0).otherwise(pl.col("ll_v10_ens")).alias("ll_is")
    )
    m_is_bad = v10_eval.compute_query_rr_and_sf_metrics(df_overfit.filter(pl.col("query_id").is_in(uids[:6])), "ll_is")
    parity_bad = v10_eval.summarize_oof_fold_parity(mA, mB, is_metrics=m_is_bad, oos_sub_metrics=mB, max_is_oos_ratio=1.2)
    assert parity_bad["is_vs_oos"]["pass_le_1p2"] is False


# ---------------------------------------------------------------------------
# 6. End-to-End: Score -> Bilateral Pack -> `.npz` -> `train_e_v33.py` + ALL 4 Gates!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ctx_mode", ("dual_stream", "context_in_trunk"))
def test_e2e_score_pack_npz_to_train_e_v33_and_all_4_validation_gates(
    tmp_path: Path,
    shared_e2e_packs: tuple[Path, Path, list[dict[str, Any]], list[dict[str, Any]]],
    ctx_mode: str,
) -> None:
    npz_tmpl, npz_notmpl, bags_with_tmpl, bags_no_tmpl = shared_e2e_packs
    n_q = 6
    assert len(bags_with_tmpl) == n_q
    assert len(bags_no_tmpl) == n_q
    for b in bags_with_tmpl:
        assert b["cand_phys_feat"].shape == (len(_TEST_SMILES), 16)
        assert b["ctx_feat"].shape == (len(_TEST_SMILES), 24)
        assert b["attrib"].shape[-1] == ATTRIB_DIM
        assert b["cand_sketch"].shape[-1] == DEFAULT_SKETCH_DIM
        assert bool(b["tmpl_valid"].any())
        is_c3_m = b["ctx_feat"][:, 0] > 0.5
        assert float(np.abs(b["ctx_feat"][is_c3_m, 1]).max()) == 0.0
    for b in bags_no_tmpl:
        assert not bool(b["tmpl_valid"].any())

    assert trainer.list_pack_shards([npz_tmpl.parent]) == [npz_tmpl]
    reloaded = trainer.load_shard_bags(npz_tmpl)
    assert len(reloaded) == n_q
    np.testing.assert_allclose(reloaded[0]["ll_fwd"], bags_with_tmpl[0]["ll_fwd"], atol=1e-5)
    np.testing.assert_allclose(reloaded[0]["cand_phys_feat"], bags_with_tmpl[0]["cand_phys_feat"], atol=1e-5)

    for pack_dir, tag in ((npz_tmpl.parent, "with_tmpl"), (npz_notmpl.parent, "no_tmpl")):
        out_dir = tmp_path / f"run_{ctx_mode}_{tag}"
        summary = trainer.main(
            [
                "--train-packs", str(pack_dir),
                "--val-pack", str(pack_dir),
                "--out-dir", str(out_dir),
                "--context-mode", ctx_mode,
                "--d-model", "32",
                "--n-layers", "1",
                "--n-heads", "2",
                "--d-ff", "64",
                "--max-obs-peaks", "16",
                "--max-absent-peaks", "12",
                "--sketch-dim", str(DEFAULT_SKETCH_DIM),
                "--cand-phys-dim", "16",
                "--ctx-dim", "24",
                "--optim", "normuon",
                "--epochs", "1",
                "--batch-size", "3",
                "--val-batch-size", "6",
                "--warmup-steps", "1",
                "--log-every", "0",
                "--device", "cpu",
                "--no-bf16",
                "--swap-n-perms", "1",
            ]
        )
        assert summary["final_step"] == 2
        val_rep = summary["history"][-1]["val"]
        for gate_key in (
            "eval",
            "same_precursor_swap_gate",
            "permuted_template_control",
            "absent_bin_permutation_control",
        ):
            assert gate_key in val_rep, f"Missing gate {gate_key} for {ctx_mode}/{tag}"
        assert math.isfinite(float(val_rep["eval"]["full_total"]["mrr25"]))
        assert math.isfinite(float(val_rep["eval"]["stream_a_phys"]["mrr25"]))
        assert math.isfinite(float(val_rep["eval"]["cleared_prior_total"]["mrr25"]))
        assert (out_dir / "best.pt").is_file()
        assert (out_dir / "last.pt").is_file()


def test_cli_export_pass1_ll_parquet_and_c3_leak_guard_e2e(
    tmp_path: Path,
    shared_molstore: MolStore,
    shared_v10_ckpts: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise full `score_and_pack_v33_bilateral.main` CLI on a mini pretrain dir with oof2fold + export-pass1-ll."""
    ms = shared_molstore
    ckptA, ckptB = shared_v10_ckpts

    # Build minimal pretrain dir with slates/ and queries/ (1 shard f0 + 1 shard f2)
    pt_dir = tmp_path / "mini_pretrain"
    (pt_dir / "slates").mkdir(parents=True)
    (pt_dir / "queries").mkdir(parents=True)

    for shard_name, fold_val, qid, reg in (
        ("part-0000000-f0.parquet", 0, "pt_q0", "C2"),
        ("part-0000001-f2.parquet", 2, "pt_q2", "C3"),
    ):
        u0, u1 = int(ms.formula_off[0]), int(ms.formula_off[1])
        fmasses = np.sort(np.asarray(ms.formula_mass[u0:u1], dtype=np.float64))
        pmz = float(fmasses[-1]) + 1.007276466621
        mz_s = (fmasses[: min(4, len(fmasses))] + 1.007276466621).tolist()
        in_s = [1.0, 0.7, 0.4, 0.2][: len(mz_s)]

        sl_rows = [
            {
                "query_id": qid,
                "mol_id": 0,
                "metric_key": "MK_TRUTH_00001",
                "ik14": "MK_TRUTH_00001",
                "smiles": _TEST_SMILES[0],
                "formula": _TEST_FORMULAS[0],
                "is_true": 1,
                "is_c3": 0,  # On pt_q2 (C3), this is a curated_missing leak and MUST be stripped!
                "s_ret": 0.9,
                "log_p_ppm": -0.1,
                "log_p_iso": -0.1,
                "np_likeness": 1.2,
                "in_coconut": 1.0,
            },
            {
                "query_id": qid,
                "mol_id": 0,
                "metric_key": "MK_GEN_TRUTH_1",
                "ik14": "MK_TRUTH_00001",
                "smiles": _TEST_SMILES[0],
                "formula": _TEST_FORMULAS[0],
                "is_true": 1,
                "is_c3": 1,
                "s_ret": 0.85,
                "log_p_ppm": -0.1,
                "log_p_iso": -0.1,
                "np_likeness": 2.4,
                "in_coconut": 1.0,
            },
            {
                "query_id": qid,
                "mol_id": 0,
                "metric_key": "MK_RIVAL_00002",
                "ik14": "MK_RIVAL_00002",
                "smiles": _TEST_SMILES[1],
                "formula": _TEST_FORMULAS[1],
                "is_true": 0,
                "is_c3": 0,
                "s_ret": 0.7,
                "log_p_ppm": -0.2,
                "log_p_iso": -0.2,
                "np_likeness": 0.5,
                "in_coconut": 0.0,
            },
        ]
        pl.DataFrame(sl_rows).write_parquet(pt_dir / "slates" / shard_name)
        pl.DataFrame(
            [
                {
                    "query_id": qid,
                    "owner_id": fold_val,
                    "family_id": f"fam_{fold_val}",
                    "fold_id": fold_val,
                    "regime": reg,
                    "sample_weight": 1.0,
                    "truth_key": "MK_TRUTH_00001",
                    "truth_ik14": "MK_TRUTH_00001",
                    "truth_aliases": [],
                    "scan_ids": [fold_val],
                    "scan_raw_mzs": [mz_s],
                    "scan_raw_ints": [in_s],
                    "scan_clean_mzs": [mz_s],
                    "scan_clean_ints": [in_s],
                    "scan_precursor_mz": [pmz],
                    "scan_adduct": ["[M+H]+"],
                    "scan_ce": [[25.0]],
                    "scan_instrument": ["timstof"],
                }
            ]
        ).write_parquet(pt_dir / "queries" / shard_name)

    # Monkeypatch mol_cache + featurise.ensure + Heavy3CutMolStore to use our fast mini MolStore!
    smi_map = {s: i for i, s in enumerate(_TEST_SMILES)}
    monkeypatch.setattr(v33_packer, "mol_cache", lambda: ms)
    monkeypatch.setattr(v33_packer, "Heavy3CutMolStore", lambda store, **kw: store)
    monkeypatch.setattr(
        v33_packer.featurise,
        "ensure",
        lambda series, stores, **kw: {"molstore": np.asarray([smi_map[s] for s in series.to_list()], dtype=np.int64)},
    )

    out_dir = tmp_path / "cli_out"
    p1_pq = tmp_path / "pass1_ll.parquet"
    rc = v33_packer.main(
        [
            "--slates", str(pt_dir),
            "--out-dir", str(out_dir),
            "--foldA-ckpt", str(ckptA),
            "--foldB-ckpt", str(ckptB),
            "--oof-mode", "oof2fold",
            "--export-pass1-ll-parquet", str(p1_pq),
            "--max-obs-peaks", "12",
            "--max-absent-peaks", "8",
            "--device", "cpu",
            "--workers", "1",
        ]
    )
    assert rc == 0
    assert p1_pq.is_file()
    p1_df = pl.read_parquet(p1_pq)
    assert p1_df.columns == ["query_id", "metric_key", "ll_fwd"]
    assert p1_df["ll_fwd"].dtype == pl.Float32
    # pt_q0 keeps 3 rows, pt_q2 (C3) had 1 leaked DB-truth row stripped -> 5 rows total!
    assert p1_df.height == 5
    assert np.isfinite(p1_df["ll_fwd"].to_numpy()).all()
    meta = json.loads((out_dir / "meta.json").read_text())
    assert meta["n_c3_leaked_rows_stripped_total"] == 1
    assert meta["n_bags_total"] == 2
    assert (out_dir / "part-0000000-f0.npz").is_file()
    assert (out_dir / "part-0000001-f2.npz").is_file()
