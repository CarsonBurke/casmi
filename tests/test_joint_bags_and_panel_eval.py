"""Fast CPU-only unit tests (<2s/test) for JointForwardPairformerV33 slate converter & panel evaluator."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import polars as pl
import pytest
import torch

from casmi.e2s.kpack import PackedSpectra
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
from casmi.forward.serve_scorer import ServeScanRecord
from casmi.molstore import MolStore, mol_cache
from casmi.structure import featurise
from scripts.v33 import build_joint_bags_from_slates as converter
from scripts.v33 import eval_joint_v33_panel as panel_eval
from scripts.v33 import train_joint_v33 as joint_trainer

# 10 small organic isomers across 2 CHO formula families (C6H12O2 & C5H10O2) for fast CPU tests.
TOY_SMILES = [
    # Family 0: C6H12O2 (5 isomers)
    "CCCCCC(=O)O",       # 0
    "CCCC(=O)OCC",       # 1
    "CCC(=O)OCCC",       # 2
    "CC(=O)OCCCC",       # 3
    "CC(C)CCC(=O)O",     # 4
    # Family 1: C5H10O2 (5 isomers)
    "CCCCC(=O)O",        # 5
    "CCC(=O)OCC",        # 6
    "CC(=O)OCCC",        # 7
    "COC(=O)CCC",        # 8
    "CC(C)CC(=O)O",      # 9
]
TOY_FORMULAS = ["C6H12O2"] * 5 + ["C5H10O2"] * 5
TOY_IK14 = [f"TOYIK{i:09d}" for i in range(len(TOY_SMILES))]


def _make_toy_peaks(mol_idx: int, seed_off: int = 0) -> tuple[list[float], list[float], float]:
    rng = np.random.default_rng(1000 + mol_idx * 17 + seed_off)
    pmz = 117.0910 if mol_idx < 5 else 103.0754
    mzs = sorted(rng.uniform(43.0, pmz - 1.0, size=10).tolist())
    ints = rng.uniform(0.05, 1.0, size=10).tolist()
    return mzs, ints, pmz


@pytest.fixture(scope="module")
def toy_env(tmp_path_factory):
    """Build tiny MolCache + tiny ForwardPhysicsV5 ckpt once per module (<0.8s)."""
    root = tmp_path_factory.mktemp("v33_bags_eval")
    cache_root = root / "cache_root"
    mc = mol_cache(cache_root)
    featurise.ensure(pl.Series("smiles", TOY_SMILES, dtype=pl.String), {"molstore": mc}, workers=1)

    fwd_cfg = PhysicsV5Config(
        d_model=24,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
        d_pair=16,
        n_adducts=len(converter.CANONICAL_ADDUCT_VOCAB),
        frag_layers=1,
        frag_heads=2,
        frag_cascade=True,
        frag_cascade_dag=True,
        noise_gate="peak",
        noise_dim=16,
        noise_layers=1,
        n_energies=2,
        energy_before_hidden=True,
        items_mode="v10_64",
        use_local_fg=False,
        dropout=0.0,
    )
    torch.manual_seed(2026)
    fwd_model = ForwardPhysicsV5(fwd_cfg)
    fwd_ckpt = root / "tiny_fwd.pt"
    torch.save({"config": asdict(fwd_cfg), "weights": fwd_model.state_dict()}, fwd_ckpt)
    return {
        "root": root,
        "cache_root": cache_root,
        "mol_store": mc.root,
        "fwd_ckpt": fwd_ckpt,
    }


def _write_pretrain_fixture(base_dir: Path) -> dict[str, Path]:
    """Create synthetic 2-part pretrain slate dir + c1_dir + context + extra_gen."""
    slates_dir = base_dir / "slates"
    queries_dir = base_dir / "queries"
    c1_dir = base_dir / "c1_features"
    ctx_dir = base_dir / "context_tokens"
    eg_dir = base_dir / "extra_gen"
    for d in (slates_dir, queries_dir, c1_dir, ctx_dir, eg_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 8 bags across folds 0, 1, 2, 3:
    # q0 & q1 intentionally share skeleton_id="SKEL_SHARED" (must land in SAME fold!).
    # q2 is a C3-regime bag with a deliberate curated_missing DB-truth leak (is_c3==0 matching truth ik14)!
    bag_specs = [
        # (part_name, qid, owner_id, truth_m, fold_id, skel_id, regime)
        ("part-0000-f0.parquet", "pq_0", 100, 0, 0, "SKEL_SHARED", "C2"),
        ("part-0000-f0.parquet", "pq_1", 101, 1, 0, "SKEL_SHARED", "C2"),
        ("part-0000-f0.parquet", "pq_2", 102, 2, 0, "SKEL_C3_LEAK", "C3"),
        ("part-0000-f0.parquet", "pq_3", 103, 5, 0, "SKEL_F0_B", "C2"),
        ("part-0001-f1.parquet", "pq_4", 104, 3, 1, "SKEL_F1_A", "C2"),
        ("part-0001-f1.parquet", "pq_5", 105, 6, 1, "SKEL_F1_B", "C3"),
        ("part-0001-f1.parquet", "pq_6", 106, 7, 2, "SKEL_F2_A", "C2"),
        ("part-0001-f1.parquet", "pq_7", 107, 8, 3, "SKEL_F3_A", "C2"),
    ]

    by_part: dict[str, list[tuple]] = {}
    for sp in bag_specs:
        by_part.setdefault(sp[0], []).append(sp)

    for pname, specs in by_part.items():
        s_rows: list[dict[str, Any]] = []
        q_rows: list[dict[str, Any]] = []
        c1_rows: list[dict[str, Any]] = []
        ctx_rows: list[dict[str, Any]] = []
        eg_rows: list[dict[str, Any]] = []

        for _, qid, oid, tm, fid, skid, reg in specs:
            is_c3_q = 1 if reg == "C3" else 0
            t_ik = TOY_IK14[tm]
            mzs0, ints0, pmz0 = _make_toy_peaks(tm, 0)
            mzs1, ints1, pmz1 = _make_toy_peaks(tm, 1)
            q_rows.append(
                {
                    "query_id": qid,
                    "owner_id": oid,
                    "family_id": f"fam_{skid}",
                    "fold_id": fid,
                    "regime": reg,
                    "truth_key": t_ik,
                    "truth_ik14": t_ik,
                    "truth_aliases": [],
                    "truth_formula": TOY_FORMULAS[tm],
                    "sample_weight": 1.0,
                    "scan_ids": [oid * 10, oid * 10 + 1],
                    "scan_adduct": ["[M+H]+", "[M+H]+"],
                    "scan_precursor_mz": [pmz0, pmz1],
                    "scan_ce": [[20.0], [40.0]],
                    "scan_instrument": ["timstof", "timstof"],
                    "scan_raw_mzs": [mzs0, mzs1],
                    "scan_raw_ints": [ints0, ints1],
                    "scan_clean_mzs": [mzs0[:8], mzs1[:8]],
                    "scan_clean_ints": [ints0[:8], ints1[:8]],
                }
            )

            # Emit candidates across both families (10 mols). Put truth first in raw parquet to verify shuffle!
            cand_order = [tm] + [m for m in range(len(TOY_SMILES)) if m != tm]
            for rank_i, m_i in enumerate(cand_order):
                is_t = 1 if m_i == tm else 0
                # On C3 bags, make truth generated (is_c3=1) AND also inject a leaked DB row (is_c3=0)!
                if is_c3_q and is_t:
                    # 1) Legitimate generated truth row (with deliberately nonzero np_likeness to test Rule-5 lock!)
                    s_rows.append(
                        {
                            "query_id": qid,
                            "mol_id": oid,
                            "metric_key": f"{TOY_IK14[m_i]}_GEN",
                            "ik14": TOY_IK14[m_i],
                            "smiles": TOY_SMILES[m_i],
                            "formula": TOY_FORMULAS[m_i],
                            "is_true": 1,
                            "is_c3": 1,
                            "is_c3_query": 1,
                            "in_analog_delta_m": 1,
                            "in_brics": 0,
                            "in_move_regio": 0,
                            "in_beam2step": 0,
                            "in_guided": 0,
                            "in_isorefine": 0,
                            "log_p_ppm": -0.2,
                            "log_p_iso": -0.1,
                            "s_ret": 2.5,  # High label-blind s_ret so C3 truth naturally makes top_k cut
                            "np_likeness": 2.75,  # MUST be forced to 0.0 by Rule-5!
                            "in_coconut_or_lotus": 1.0,  # MUST be forced to 0.0 by DB mask!
                            "n_curated_dbs": 3.0,
                            "pc_lit": 50.0,
                            "skeleton_id": skid,
                            "fold_id": fid,
                        }
                    )
                    # 2) Deliberate curated_missing DB-truth leak row (is_c3 == 0, same ik14 as truth!)
                    if qid == "pq_2":
                        s_rows.append(
                            {
                                "query_id": qid,
                                "mol_id": oid,
                                "metric_key": TOY_IK14[m_i],
                                "ik14": TOY_IK14[m_i],
                                "smiles": TOY_SMILES[m_i],
                                "formula": TOY_FORMULAS[m_i],
                                "is_true": 0,
                                "is_c3": 0,
                                "is_c3_query": 1,
                                "in_analog_delta_m": 0,
                                "in_brics": 0,
                                "in_move_regio": 0,
                                "in_beam2step": 0,
                                "in_guided": 0,
                                "in_isorefine": 0,
                                "log_p_ppm": -0.1,
                                "log_p_iso": -0.1,
                                "s_ret": 9.9,  # High s_ret so it would survive if leak guard failed!
                                "np_likeness": 1.5,
                                "in_coconut_or_lotus": 1.0,
                                "n_curated_dbs": 2.0,
                                "pc_lit": 10.0,
                                "skeleton_id": skid,
                                "fold_id": fid,
                            }
                        )
                    continue

                is_gen_row = 1 if (rank_i == 8) else 0
                mk = f"{TOY_IK14[m_i]}_GEN" if is_gen_row else TOY_IK14[m_i]
                s_rows.append(
                    {
                        "query_id": qid,
                        "mol_id": oid,
                        "metric_key": mk,
                        "ik14": TOY_IK14[m_i],
                        "smiles": TOY_SMILES[m_i],
                        "formula": TOY_FORMULAS[m_i],
                        "is_true": is_t,
                        "is_c3": is_gen_row,
                        "is_c3_query": is_c3_q,
                        "in_analog_delta_m": is_gen_row,
                        "in_brics": 0,
                        "in_move_regio": 0,
                        "in_beam2step": 0,
                        "in_guided": 0,
                        "in_isorefine": 0,
                        "log_p_ppm": -0.2,
                        "log_p_iso": -0.1,
                        # Give pq_7's truth deliberately terrible s_ret (-99.0) so label-blind top_k MUST NOT
                        # force-include it (bag pq_7 must be dropped!); other bags' truths make the cut naturally.
                        "s_ret": (-99.0 if (is_t and qid == "pq_7") else (2.5 if is_t else float(2.0 - 0.3 * rank_i))),
                        "np_likeness": 1.8 if is_gen_row else 0.9,
                        "in_coconut_or_lotus": 1.0,
                        "n_curated_dbs": 1.0,
                        "pc_lit": 5.0,
                        "skeleton_id": skid,
                        "fold_id": fid,
                    }
                )
                c1_rows.append(
                    {
                        "query_id": qid,
                        "metric_key": mk,
                        "c1_sim_max": 0.45 if is_t else 0.1,
                        "c1_frag_max": 0.40 if is_t else 0.05,
                        "c1_n_matched": 6 if is_t else 1,
                        "c1_log_lr": 1.2 if is_t else -0.5,
                        "c1_lib_n": 3,
                        "c1_isomer_density": 4,
                    }
                )
                ctx_rows.append(
                    {
                        "query_id": qid,
                        "metric_key": mk,
                        "in_coconut": 1.0,
                        "in_lotus": 0.0,
                        "np_likeness": 3.33,  # Deliberately non-zero even for is_c3=1 -> must be zeroed!
                        "log1p_organism_count": 1.1,
                        "log1p_patents": 0.5,
                    }
                )

            # Extra union-generator negative for each bag
            eg_m = (tm + 4) % len(TOY_SMILES)
            eg_rows.append(
                {
                    "query_id": qid,
                    "mol_id": oid,
                    "metric_key": f"EXGEN_{qid}",
                    "ik14": f"EXGN{oid:010d}",
                    "smiles": TOY_SMILES[eg_m],
                    "formula": TOY_FORMULAS[eg_m],
                    "is_true": 0,
                    "is_c3": 1,
                    "is_c3_query": is_c3_q,
                    "in_brics": 1,
                    "s_ret": -1.5,
                    "np_likeness": 4.2,  # MUST be forced to 0.0 by Rule-5!
                    "skeleton_id": skid,
                    "fold_id": fid,
                }
            )

        pl.DataFrame(s_rows).write_parquet(slates_dir / pname)
        pl.DataFrame(q_rows).write_parquet(queries_dir / pname)
        pl.DataFrame(c1_rows).write_parquet(c1_dir / pname)
        pl.DataFrame(ctx_rows).write_parquet(ctx_dir / pname)
        pl.DataFrame(eg_rows).write_parquet(eg_dir / pname)

    return {
        "slates_root": base_dir,
        "c1_dir": c1_dir,
        "ctx_dir": ctx_dir,
        "eg_dir": eg_dir,
    }


def test_build_joint_bags_label_blind_topk_c3_leak_rule5_and_shuffle(toy_env, tmp_path):
    """Verify 100% label-blind top-k (NO truth force-include), drop_missed_truth, C3 leak guard, Rule-5, and shuffle."""
    fx = _write_pretrain_fixture(tmp_path / "pretrain_in")
    out_dir = tmp_path / "bags_out"

    # 0. Strict label-blindness proof on select_topk_candidates: flipping is_true MUST NOT change selection!
    raw_part0 = pl.read_parquet(fx["slates_root"] / "slates" / "part-0000-f0.parquet")
    sel_orig = converter.select_topk_candidates(raw_part0, top_k=6).select(["query_id", "metric_key"]).sort(["query_id", "metric_key"])
    flipped = raw_part0.with_columns((1 - pl.col("is_true")).alias("is_true"))
    sel_flip = converter.select_topk_candidates(flipped, top_k=6).select(["query_id", "metric_key"]).sort(["query_id", "metric_key"])
    assert sel_orig.equals(sel_flip), "select_topk_candidates MUST be 100% invariant to is_true labels!"

    args = converter.build_arg_parser().parse_args(
        [
            "--slates", str(fx["slates_root"]),
            "--out-dir", str(out_dir),
            "--top-k", "6",
            "--c1-dir", str(fx["c1_dir"]),
            "--context-parquet", str(fx["ctx_dir"]),
            "--extra-gen-parquet", str(fx["eg_dir"]),
            "--mol-store", str(toy_env["cache_root"]),
            "--isomers-dir", str(tmp_path / "no_isomers"),
            "--bags-per-shard", "4",
            "--workers", "1",
        ]
    )
    meta = converter.convert_slates_to_joint_bags(args)

    # 1. pq_7 had s_ret=-99.0 on truth -> MUST NOT be force-included; bag pq_7 MUST be dropped!
    assert meta["label_blind_topk"] is True
    assert meta["drop_missed_truth"] is True
    assert meta["n_bags_before_topk_truth_filter"] == 8
    assert meta["n_dropped_truth_outside_topk"] == 1
    assert meta["topk_truth_retention_rate"] == 0.875
    assert meta["n_bags_total"] == 7
    assert meta["n_c3_leaked_rows_stripped"] == 1
    assert meta["n_c3_leaked_bags"] == 1
    assert "sret_rank_audit" in meta and meta["sret_rank_audit"]["n_bags_audited"] == 7
    assert 0.0 <= meta["sret_rank_audit"]["per_bag_sret_auroc"] <= 1.0
    assert (out_dir / "meta.json").is_file()
    assert (out_dir / "train_truth_ik14.txt").is_file()
    assert (out_dir / "spectra").is_dir()

    shards = sorted(out_dir.glob("bags_shard_*.pt"))
    assert len(shards) == 2

    packed = PackedSpectra.load(out_dir / "spectra")
    assert len(packed.kept) == 14  # 7 retained bags * 2 scans each
    assert bool(np.all(packed.kept))

    # 2. Inspect every emitted bag: pq_7 dropped, top_k==6, Rule-5 lock, C3 leak stripped, shuffled!
    target_positions: list[int] = []
    bags, bmetas = panel_eval.load_bags_and_meta(shards)
    assert len(bags) == 7
    assert "pq_7" not in {bm["query_id"] for bm in bmetas}
    for bag, bm in zip(bags, bmetas, strict=True):
        C = len(bag.cand_mc_rows)
        assert C == 6
        assert 0 <= bag.target < C
        assert int(bm["is_true"][bag.target]) == 1
        target_positions.append(bag.target)
        assert bag.cand_phys_extra is not None and bag.cand_phys_extra.shape == (C, 12)
        assert bag.ctx_feat is not None and bag.ctx_feat.shape == (C, 24)
        assert bag.is_gen is not None and bag.is_gen.shape == (C,)
        # Rule-5 hard lock: np_likeness (col 1) AND DB membership cols (2..11) MUST be identically 0.0 on is_c3==1!
        gen_mask = bag.is_gen
        assert np.any(gen_mask), f"Expected at least 1 generated candidate preserved in top_k for {bm['query_id']}"
        assert np.all(bag.ctx_feat[gen_mask, 1] == 0.0)
        assert np.all(bag.ctx_feat[gen_mask, 2:12] == 0.0)
        # C3 curated_missing leak check on pq_2: NO is_c3==0 row may match truth ik14!
        if bm["query_id"] == "pq_2":
            t_ik = bm["truth_ik14"]
            for ci in range(C):
                if int(bm["is_c3"][ci]) == 0:
                    assert bag.cand_ik14 is not None and bag.cand_ik14[ci] != t_ik

    # Shuffling check: raw parquet placed truth at row 0 for ALL bags, so post-shuffle targets MUST NOT all be 0!
    assert any(tp != 0 for tp in target_positions), f"Targets not shuffled: {target_positions}"


def test_skeleton_disjoint_val_split_zero_overlap(toy_env, tmp_path):
    """Verify --val-skeleton-fold splits cleanly with strictly 0 owner / ik14 / skeleton overlap."""
    fx = _write_pretrain_fixture(tmp_path / "pretrain_split_in")
    out_dir = tmp_path / "bags_split_out"

    args = converter.build_arg_parser().parse_args(
        [
            "--slates", str(fx["slates_root"]),
            "--out-dir", str(out_dir),
            "--top-k", "8",
            "--val-skeleton-fold", "0",
            "--mol-store", str(toy_env["cache_root"]),
            "--isomers-dir", str(tmp_path / "no_isomers"),
            "--workers", "1",
        ]
    )
    meta = converter.convert_slates_to_joint_bags(args)

    sv = meta["split_verification"]
    assert sv["owner_overlap"] == 0
    assert sv["ik14_overlap"] == 0
    assert sv["skel_overlap"] == 0
    assert meta["n_bags_val"] == 4
    assert meta["n_bags_train"] == 3  # pq_7 (fold 3) had truth outside label-blind top_k=8 -> dropped!
    assert meta["n_dropped_truth_outside_topk"] == 1
    assert list((out_dir / "train").glob("bags_shard_*.pt"))
    assert list((out_dir / "val").glob("bags_shard_*.pt"))

    # pq_0 and pq_1 shared SKEL_SHARED -> both MUST be in val, and their truth ik14s MUST NOT appear in train_truth_ik14.txt!
    _, val_metas = panel_eval.load_bags_and_meta(sorted((out_dir / "val").glob("bags_shard_*.pt")))
    val_qids = {m["query_id"] for m in val_metas}
    assert {"pq_0", "pq_1"}.issubset(val_qids)

    train_ik14s = set((out_dir / "train_truth_ik14.txt").read_text(encoding="utf-8").splitlines())
    val_ik14s = {m["truth_ik14"] for m in val_metas}
    assert train_ik14s.isdisjoint(val_ik14s)


def test_fail_closed_template_exclusions(toy_env, tmp_path):
    """Verify --templates-store fails closed if panel_meta.json or bag truth_key is missing."""
    # 1) Eval panel with --templates-store and missing panel_meta.json MUST raise RuntimeError!
    eval_dir = tmp_path / "eval_no_meta"
    eval_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "query_id": ["ev_0"],
            "mol_id": [0],
            "metric_key": [TOY_IK14[0]],
            "smiles": [TOY_SMILES[0]],
            "formula": [TOY_FORMULAS[0]],
            "is_true": [1],
            "is_c3": [0],
            "s_ret": [1.0],
        }
    ).write_parquet(eval_dir / "assembled_candidates.parquet")

    fake_ts = tmp_path / "fake_ts"
    fake_rl = tmp_path / "fake_rl"
    fake_ts.mkdir()
    fake_rl.mkdir()

    args = converter.build_arg_parser().parse_args(
        [
            "--slates", str(eval_dir / "assembled_candidates.parquet"),
            "--out-dir", str(tmp_path / "fail_out"),
            "--templates-store", str(fake_ts),
            "--reflib-v2-dir", str(fake_rl),
            "--mol-store", str(toy_env["cache_root"]),
            "--workers", "1",
        ]
    )
    with pytest.raises(RuntimeError, match="panel_meta.json"):
        converter.convert_slates_to_joint_bags(args)

    # 2) _retrieve_templates_for_bag with empty truth_key/truth_ik14 MUST raise RuntimeError!
    scan = ServeScanRecord(
        mz=np.array([57.0, 73.0], dtype=np.float64),
        intensity=np.array([0.8, 1.0], dtype=np.float32),
        precursor_mz=117.09,
        adduct="[M+H]+",
    )
    with pytest.raises(RuntimeError, match="missing or unparseable truth_key/truth_ik14"):
        converter._retrieve_templates_for_bag(
            "bag_missing_truth",
            [scan],
            {"is_c1": False},
            reflib=object(),
            sketch_store=object(),  # type: ignore[arg-type]
            max_templates=4,
            sketch_dim=16,
            is_pretrain=True,
        )

    # 3) Fail-closed reflib.key_id check: if truth_ik14 IS in reflib.mol_ik14 yet key_id returns None -> MUST raise!
    class _MockReflib:
        def __init__(self, mol_ik14_list: list[bytes]) -> None:
            self.mol_ik14 = np.array(mol_ik14_list, dtype="S14")
            self.seen_truth_mk: list[str] = []

        def key_id(self, mk: Any) -> int | None:
            return None

        def eval_exclusions(self, scans, truth_mk, own_rows=(), withhold_structure=False):
            self.seen_truth_mk = list(truth_mk)
            return np.zeros(0, dtype=np.int64)

    rl_present = _MockReflib([b"TOYIK000000001"])
    with pytest.raises(RuntimeError, match="EXISTS in reflib.mol_ik14"):
        converter._retrieve_templates_for_bag(
            "bag_in_reflib_but_key_id_none",
            [scan],
            {"is_c1": False, "truth_ik14": "TOYIK000000001", "truth_key": "TOYIK000000001"},
            reflib=rl_present,
            sketch_store=object(),  # type: ignore[arg-type]
            max_templates=4,
            sketch_dim=16,
            is_pretrain=True,
        )

    # 4) Novel C3 molecule verified ABSENT from reflib.mol_ik14 -> allowed cleanly and passes truth_ik14 + aliases!
    rl_absent = _MockReflib([b"OTHERIK0000001"])
    orig_ret = converter.retrieve_top_templates_pure_sim
    try:
        converter.retrieve_top_templates_pure_sim = lambda *a, **kw: []  # type: ignore[assignment]
        res_abs = converter._retrieve_templates_for_bag(
            "bag_novel_c3",
            [scan],
            {"is_c1": False, "truth_ik14": "NOVELC30000001", "truth_aliases": ["ALIAS000000001"]},
            reflib=rl_absent,
            sketch_store=object(),  # type: ignore[arg-type]
            max_templates=4,
            sketch_dim=16,
            is_pretrain=True,
        )
    finally:
        converter.retrieve_top_templates_pure_sim = orig_ret  # type: ignore[assignment]
    assert res_abs is None
    assert "NOVELC30000001" in rl_absent.seen_truth_mk
    assert "ALIAS000000001" in rl_absent.seen_truth_mk


def test_end_to_end_convert_train_2steps_and_panel_eval(toy_env, tmp_path, monkeypatch):
    """End-to-end: convert synthetic eval_1012_v13cond -> train 2 steps -> eval panel + OOF parquet + gates."""
    # The optional historical diagnostics must never fall through to the
    # developer's real tapes when the synthetic fixture runs in a worktree.
    monkeypatch.setattr(panel_eval, "DEFAULT_REACH_ORDER", tmp_path / "missing.parquet")
    monkeypatch.setattr(panel_eval, "DEFAULT_V32_ROWS", tmp_path / "missing_v32.parquet")
    panel_in = tmp_path / "eval_panel_in"
    panel_in.mkdir(parents=True)

    # Build 8 synthetic eval bags spanning C1, C2 (with SF rivals), and C3 (all 6 routes, incl. exclusive routes!).
    # Note: 4 bags share C6H12O2, 4 share C5H10O2 so audit_joint_same_formula_swap has matched formula pairs!
    bag_defs = [
        # (qid, mol_idx, is_c1, is_c3_q, route_flags)
        ("eq_0", 0, True,  False, {}),                                        # C1
        ("eq_1", 1, False, False, {}),                                        # C2 (np250, np_lowlit, pub, C6H12O2)
        ("eq_2", 5, False, False, {}),                                        # C2 (np_highlit, heavy550, e180, C5H10O2)
        ("eq_3", 6, False, False, {}),                                        # C2 (sf_no_c1, C5H10O2)
        ("eq_4", 2, False, True,  {"in_analog_delta_m": 1, "in_brics": 1}),   # C3 (ADM + BRICS)
        ("eq_5", 3, False, True,  {"in_move_regio": 1}),                      # C3 (exclusive move_regio)
        ("eq_6", 7, False, True,  {"in_beam2step": 1, "in_guided": 1}),       # C3 (beam2step + guided)
        ("eq_7", 8, False, True,  {"in_isorefine": 1}),                       # C3 (exclusive isorefine)
    ]

    slate_rows: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    anchor_rows: list[dict[str, Any]] = []

    for bi, (qid, tm, is_c1, is_c3_q, rflags) in enumerate(bag_defs):
        mzs0, ints0, pmz0 = _make_toy_peaks(tm, 0)
        mzs1, ints1, pmz1 = _make_toy_peaks(tm, 1)
        query_rows.append(
            {
                "query_id": qid,
                "owner_id": 200 + bi,
                "family_id": f"efam_{bi % 4}",
                "fold_id": bi % 4,
                "regime": "C3" if is_c3_q else ("C1" if is_c1 else "C2"),
                "truth_key": TOY_IK14[tm],
                "truth_ik14": TOY_IK14[tm],
                "scan_ids": [2000 + bi * 2, 2001 + bi * 2],
                "scan_adduct": ["[M+H]+", "[M+H]+"],
                "scan_precursor_mz": [pmz0, pmz1],
                "scan_ce": [[20.0], [40.0]],
                "scan_instrument": ["timstof", "timstof"],
                "scan_raw_mzs": [mzs0, mzs1],
                "scan_raw_ints": [ints0, ints1],
                "scan_clean_mzs": [mzs0, mzs1],
                "scan_clean_ints": [ints0, ints1],
            }
        )
        # 5 candidates per bag: 3 same-formula (truth + 2 SF rivals) + 2 cross-formula
        same_f = [m for m in range(len(TOY_SMILES)) if TOY_FORMULAS[m] == TOY_FORMULAS[tm] and m != tm][:2]
        diff_f = [m for m in range(len(TOY_SMILES)) if TOY_FORMULAS[m] != TOY_FORMULAS[tm]][:2]
        cands_m = [tm, *same_f, *diff_f]
        for ci, m_i in enumerate(cands_m):
            is_t = 1 if m_i == tm else 0
            is_gen_c = 1 if (is_c3_q and (is_t or ci == 3)) else 0
            mk = f"{TOY_IK14[m_i]}_C3" if is_gen_c else TOY_IK14[m_i]
            row = {
                "query_id": qid,
                "mol_id": 200 + bi,
                "metric_key": mk,
                "ik14": TOY_IK14[m_i],
                "smiles": TOY_SMILES[m_i],
                "formula": TOY_FORMULAS[m_i],
                "is_true": is_t,
                "is_c3": is_gen_c,
                "is_c3_query": 1 if is_c3_q else 0,
                "is_c1": 1 if is_c1 else 0,
                "log_p_ppm": -0.2,
                "log_p_iso": -0.1,
                "s_ret": float(1.0 - 0.1 * ci),
                "c1_sim_max": 0.9 if (is_c1 and is_t) else (0.0 if qid == "eq_3" else 0.1),
                "np_likeness": 0.8 if not is_gen_c else 2.0,
                "in_coconut": 1.0,
                "in_lotus": 0.0,
                "in_analog_delta_m": int(rflags.get("in_analog_delta_m", 0)) if is_t else 0,
                "in_brics": int(rflags.get("in_brics", 0)) if is_t else 0,
                "in_move_regio": int(rflags.get("in_move_regio", 0)) if is_t else 0,
                "in_beam2step": int(rflags.get("in_beam2step", 0)) if is_t else 0,
                "in_guided": int(rflags.get("in_guided", 0)) if is_t else 0,
                "in_isorefine": int(rflags.get("in_isorefine", 0)) if is_t else 0,
            }
            slate_rows.append(row)
            anchor_rows.append(
                {
                    "uid": qid,
                    "metric_key": mk,
                    "score": float(-ci * 0.5),
                }
            )

    slate_p = panel_in / "assembled_candidates.parquet"
    queries_p = panel_in / "queries.parquet"
    anchor_p = panel_in / "anchor.parquet"
    pl.DataFrame(slate_rows).write_parquet(slate_p)
    pl.DataFrame(query_rows).write_parquet(queries_p)
    pl.DataFrame(anchor_rows).write_parquet(anchor_p)

    panel_meta = {
        "uids_all": [b[0] for b in bag_defs],
        "uid_to_family": {b[0]: f"efam_{i % 4}" for i, b in enumerate(bag_defs)},
        "uid_to_fold": {b[0]: i % 4 for i, b in enumerate(bag_defs)},
        "uid_is_c3_query": {b[0]: b[3] for b in bag_defs},
        "uid_is_c1": {b[0]: b[2] for b in bag_defs},
        "truth_key_by_uid": {b[0]: TOY_IK14[b[1]] for b in bag_defs},
        "truth_ik14_by_uid": {b[0]: TOY_IK14[b[1]] for b in bag_defs},
        "slices_uids": {
            "timstof_np_250": ["eq_1", "eq_2"],
            "np_lowlit": ["eq_1"],
            "np_highlit": ["eq_2"],
            "non_mh_and_heavy550": ["eq_2", "eq_3"],
            "writer_unexposed_pub": ["eq_1", "eq_3"],
            "e180_clean": ["eq_2", "eq_4", "eq_5"],
            "c1_48q": ["eq_0"],
            "overall_915q": [b[0] for b in bag_defs],
        },
        "c3_slices_uids": {
            "combined_c3": ["eq_4", "eq_5", "eq_6", "eq_7"],
        },
    }
    pm_path = panel_in / "panel_meta.json"
    pm_path.write_text(json.dumps(panel_meta, indent=2), encoding="utf-8")

    # 1) Convert synthetic eval panel with --top-k 0 (keep all candidates).
    bags_dir = tmp_path / "eval_bags"
    conv_args = converter.build_arg_parser().parse_args(
        [
            "--slates", str(slate_p),
            "--queries-parquet", str(queries_p),
            "--panel-meta", str(pm_path),
            "--out-dir", str(bags_dir),
            "--top-k", "0",
            "--max-scans-per-bag", "1",
            "--mol-store", str(toy_env["cache_root"]),
            "--bags-per-shard", "4",
            "--workers", "1",
        ]
    )
    conv_meta = converter.convert_slates_to_joint_bags(conv_args)
    assert conv_meta["n_bags_total"] == 8
    assert conv_meta["n_cands_total"] == 40

    # 2) Train JointForwardPairformerV33 for 2 optimizer steps directly on strictly owner-disjoint shards!
    # Train with k_total=4 (< 5 bag cands) to also prove eval_joint_v33_panel does NOT truncate eval bags!
    train_out = tmp_path / "joint_run"
    monkeypatch.setattr(joint_trainer, "mol_cache", lambda: MolStore(mol_cache(toy_env["cache_root"])))
    summary = joint_trainer.main(
        [
            "--forward-ckpt", str(toy_env["fwd_ckpt"]),
            "--spectra-store", str(bags_dir / "spectra"),
            "--train-bags", str(bags_dir / "bags_shard_0001.pt"),
            "--train-truth-ik14-file", str(bags_dir / "train_truth_ik14.txt"),
            "--isomers-dir", "none",
            "--allow-unverified-forward-ckpt",
            "--out-dir", str(train_out),
            "--d-model", "24",
            "--n-layers", "1",
            "--n-heads", "2",
            "--d-ff", "48",
            "--frag-post-dim", "16",
            "--max-obs-peaks", "8",
            "--max-absent-peaks", "2",
            "--k-total", "4",
            "--k-grad", "2",
            "--epochs", "1",
            "--max-steps", "2",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--ema-decay", "0.9",
            "--optim", "adamw",
            "--device", "cpu",
            "--no-bf16",
            "--no-templates",
            "--log-every", "10",
        ]
    )
    assert summary["final_step"] == 2
    ckpt_p = train_out / "last.pt"
    assert ckpt_p.is_file()

    # 3) Evaluate saved checkpoint via eval_joint_v33_panel.py (with anchor + validation gates)!
    eval_out = tmp_path / "panel_eval_out"
    eval_args = panel_eval.build_arg_parser().parse_args(
        [
            "--ckpt", str(ckpt_p),
            "--bags", str(bags_dir),
            "--mol-store", str(toy_env["cache_root"]),
            "--panel-v1", str(tmp_path / "nonexistent_panel_v1.parquet"),
            "--queries-parquet", str(tmp_path / "nonexistent_queries.parquet"),
            "--v13-replay", str(tmp_path / "nonexistent_v13.parquet"),
            "--anchor-parquet", str(anchor_p),
            "--compare-train-top-k", "3",
            "--train-truth-ik14-file", str(bags_dir / "train_truth_ik14.txt"),
            "--out-dir", str(eval_out),
            "--batch-size", "4",
            "--device", "cpu",
            "--no-bf16",
            "--n-boot", "200",
            "--swap-n-perms", "1",
        ]
    )
    report = panel_eval.evaluate_joint_panel(eval_args)

    # Verify OOF parquet schema, exact row count (NO truncation at train k_total=4!), finiteness, and ll_total == ll_phys + delta_ctx.
    oof_p = eval_out / "oof_scores.parquet"
    json_p = eval_out / "panel_eval.json"
    assert oof_p.is_file()
    assert json_p.is_file()
    receipt = json.loads(oof_p.with_suffix(".receipt.json").read_text())
    assert receipt["molecule_store"]["n_rows"] == 40
    assert receipt["molecule_store"]["generation"] == mol_cache(toy_env["cache_root"]).generation()
    assert receipt["scoring_mode"]["device"] == "cpu" and not receipt["scoring_mode"]["bf16"]
    assert receipt["scoring_mode"]["swap_permutations"] == 1
    assert receipt["declared_training_exposure"]["n_shared_queries"] == 8
    assert receipt["anchor"]["path"] == str(anchor_p)
    assert receipt["policy_selector"]["path"] == str(Path(converter.__file__).resolve())
    assert report["training_policy"]["n_policy_rows"] == 24

    oof_df = pl.read_parquet(oof_p)
    assert tuple(oof_df.columns) == panel_eval.OOF_PARQUET_COLUMNS
    assert oof_df.height == 40
    assert report["checkpoint"]["effective_k_total"] == 5
    for col in ("ll_phys", "delta_ctx", "ll_total", "ll_fwd"):
        vals = oof_df[col].to_numpy()
        assert np.all(np.isfinite(vals)), f"Non-finite values in {col}"
    np.testing.assert_allclose(
        oof_df["ll_total"].to_numpy(),
        oof_df["ll_phys"].to_numpy() + oof_df["delta_ctx"].to_numpy(),
        atol=1e-4,
    )

    # Verify JSON report structure: EMA used, BCM_v13cond, BCM_exact, v13_C2(zp), all 7 Rule-1 cells,
    # per-route C3-truth MRR (all 6 routes), and all 3 validation gates!
    assert report["checkpoint"]["used_ema"] is True
    hl = report["headline"]
    assert "BoardClassMix_v13cond" in hl
    assert "BoardClassMix_exact" in hl
    assert hl["BoardClassMix_v13cond"]["ci_lo"] <= hl["BoardClassMix_v13cond"]["delta"] <= hl["BoardClassMix_v13cond"]["ci_hi"]
    assert set(hl["v13_C2_zp"].keys()) == {"all", "sf", "sf_no_c1"}
    assert hl["v13_C2_zp"]["sf_no_c1"]["n"] == 1
    assert set(hl["rule1_cells_ll_total"].keys()) == set(panel_eval.RULE1_CELLS)
    for cname in panel_eval.RULE1_CELLS:
        cell = hl["rule1_cells_ll_total"][cname]
        assert cell["n"] > 0, f"Rule-1 cell {cname} unexpectedly empty"
        assert cell["ci_lo"] <= cell["delta"] <= cell["ci_hi"]
    assert hl["cho_only"]["n"] == 8
    assert hl["overall_915q"]["n"] == 8

    # Per-route C3-truth MRR covers all 6 routes (inclusive + single-route exclusive).
    pr = report["per_route_c3_truth_mrr"]
    assert pr["n_c3_truth_queries"] == 4
    expected_routes = {"ADM", "BRICS", "move_regio", "beam2step", "guided", "isorefine"}
    assert set(pr["inclusive"].keys()) == expected_routes
    assert set(pr["exclusive_single_route"].keys()) == expected_routes
    assert pr["inclusive"]["ADM"]["n"] == 1
    assert pr["exclusive_single_route"]["move_regio"]["n"] == 1
    assert pr["exclusive_single_route"]["isorefine"]["n"] == 1

    # Built-in joint validation gates ALWAYS executed and enforced (including both ll_phys & ll_total swap)!
    assert "all_gates_passed" in report
    vg = report["validation_gates"]
    assert "all_gates_passed" in vg and vg["all_gates_passed"] == report["all_gates_passed"]
    assert "cleared_prior_eval" in vg
    assert "joint_same_formula_swap_ll_phys" in vg
    assert "joint_same_formula_swap_ll_total" in vg
    assert "train_truth_rival_bias" in vg
    assert vg["joint_same_formula_swap"]["n_matched_bags"] == 8
    assert vg["joint_same_formula_swap_ll_phys"]["n_pairs"] > 0
    assert vg["joint_same_formula_swap_ll_total"]["n_pairs"] > 0
    assert vg["train_truth_rival_bias"]["n_compared_bags"] >= 0

    # 4) Verify CLI fail-closed exit codes on failed/vacuous gates vs --allow-failed-gates!
    rc_fail = panel_eval.main(
        [
            "--ckpt", str(ckpt_p),
            "--bags", str(bags_dir),
            "--mol-store", str(toy_env["cache_root"]),
            "--panel-v1", str(tmp_path / "nonexistent_panel_v1.parquet"),
            "--queries-parquet", str(tmp_path / "nonexistent_queries.parquet"),
            "--v13-replay", str(tmp_path / "nonexistent_v13.parquet"),
            "--out-dir", str(tmp_path / "panel_eval_fail"),
            "--batch-size", "4",
            "--gate-max-bags", "4",
            "--device", "cpu",
            "--no-bf16",
            "--n-boot", "20",
            "--swap-max-auroc", "0.0",
            "--swap-n-perms", "1",
        ]
    )
    assert rc_fail != 0
    fail_json = json.loads((tmp_path / "panel_eval_fail" / "panel_eval.json").read_text(encoding="utf-8"))
    assert fail_json["all_gates_passed"] is False
    assert "swap_ll_phys_passed" in fail_json["validation_gates"]["failed_gates"]
    assert "train_truth_rival_bias_non_vacuous" in fail_json["validation_gates"]["failed_gates"]

    rc_allow = panel_eval.main(
        [
            "--ckpt", str(ckpt_p),
            "--bags", str(bags_dir),
            "--mol-store", str(toy_env["cache_root"]),
            "--panel-v1", str(tmp_path / "nonexistent_panel_v1.parquet"),
            "--queries-parquet", str(tmp_path / "nonexistent_queries.parquet"),
            "--v13-replay", str(tmp_path / "nonexistent_v13.parquet"),
            "--out-dir", str(tmp_path / "panel_eval_allow"),
            "--batch-size", "4",
            "--gate-max-bags", "4",
            "--device", "cpu",
            "--no-bf16",
            "--n-boot", "20",
            "--swap-max-auroc", "0.0",
            "--swap-n-perms", "1",
            "--allow-failed-gates",
        ]
    )
    assert rc_allow == 0
