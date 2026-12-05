"""Unit tests for Wave A (`v14-specworld-clean-issuer`).

Covers:
  1. `Top25DisplacementPolicy` (0.0 ULP disabled no-op, DB-member-only C1 gating, Tier-1/Tier-2 C1
     promotion + physics floor, calibrated Pass-2 C3 + `gc_v2` interleaved displacement, C1 Rank-1
     lock, old-writer protection, `gc_v2` slot reservation, empty-DB filling, zero duplicate
     `metric_key`s, and complete auditable displacement telemetry).
  2. `UnifiedBundle` roundtrip serialization with & without `displacement_policy`.
  3. `casmi.isoformer.library_live.live_donors(..., c1_confirmed_keys=...)` proxy-lib decoy gate.
  4. `casmi.v8_unify.pass2_clean.anchor_pass2_pure_physics` 0.0 ULP batch-size invariance.
  5. `casmi.specworld.gc_serve.build_partial_donors_live` formula-aware donor masking.
  6. `serve_v8_on_v7fix.run_v8_on_v7fix` end-to-end decision + `v8_release_receipt.json` audit.
  7. `kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py` quota-guard,
     `CommitStubTimeout(BaseException)`, fail-closed Stage-B, and `run_v8_stage.py` CLI parity.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.specworld.gc_serve import build_partial_donors_live
from casmi.v8_unify.decision import (
    load_bundle,
    save_artifact,
)
from casmi.v8_unify.displacement import (
    SRC_GC_V2,
    SRC_PASS2_C3,
    Top25DisplacementConfig,
    apply_top25_displacement_policy,
    compute_clean_c3_gate_features,
)
from casmi.v8_unify.pass2_clean import anchor_pass2_pure_physics
from casmi.v8_unify.replay import issue_top25_from_scores

REPO_ROOT = Path(__file__).resolve().parents[1]

# Distinct valid organic SMILES with unique 14-char metric keys (InChIKey layer 1)
_SMILES_POOL = [
    "CCO",
    "CCCO",
    "CCCCO",
    "CCCCCO",
    "CC(C)O",
    "CC(C)CO",
    "CCC(C)O",
    "CC(C)(C)O",
    "CC(=O)O",
    "CCC(=O)O",
    "CCCC(=O)O",
    "CC(=O)OC",
    "CC(=O)OCC",
    "CCC(=O)OC",
    "c1ccccc1",
    "Cc1ccccc1",
    "CCc1ccccc1",
    "c1ccccc1O",
    "c1ccccc1N",
    "c1ccccc1C(=O)O",
    "c1ccncc1",
    "c1cccnc1",
    "c1cncnc1",
    "C1CCCCC1",
    "C1CCOCC1",
    "C1CCNCC1",
    "CC(=O)N",
    "CCC(=O)N",
    "CC(C)C(=O)O",
    "CCCC(=O)OC",
]


def _make_synthetic_slots(qid: int = 1, n_mem: int = 6, n_hyp: int = 4) -> tuple[pl.DataFrame, np.ndarray, dict[str, str]]:
    rows = []
    scores = []
    km: dict[str, str] = {}
    for i in range(n_mem):
        sm = _SMILES_POOL[i]
        ik = f"MEMKEY{i:08d}"
        km[sm] = ik
        rows.append((qid, ik, sm, "C6H12O", True, False, False, 1.0 - 0.1 * i, 1.0 - 0.1 * i, -1.0 - 0.5 * i))
        scores.append(5.0 - 0.5 * i)
    for j in range(n_hyp):
        sm = _SMILES_POOL[n_mem + j]
        ik = f"HYPKEY{j:08d}"
        km[sm] = ik
        rows.append((qid, ik, sm, "C6H12O", False, True, True, 0.4 - 0.1 * j, 0.4 - 0.1 * j, None))
        scores.append(2.5 - 0.4 * j)
    df = pl.DataFrame(
        rows,
        schema={
            "qid": pl.Int64,
            "ik14": pl.String,
            "smiles": pl.String,
            "formula": pl.String,
            "member": pl.Boolean,
            "hyp": pl.Boolean,
            "written": pl.Boolean,
            "release": pl.Float64,
            "s2": pl.Float64,
            "fwd5_lce_bilat": pl.Float64,
        },
        orient="row",
    )
    return df, np.asarray(scores, dtype=np.float64), km


def test_displacement_disabled_is_exact_zero_ulp_noop() -> None:
    slots, base_sc, km = _make_synthetic_slots(qid=7, n_mem=6, n_hyp=4)
    pol = Top25DisplacementConfig(enabled=False)
    out_sl, out_sc, _, audit = apply_top25_displacement_policy(
        slots,
        base_sc,
        pol,
        base_diag={"pi_p50": 0.2107},
        key_map=km,
        workers=1,
    )
    assert out_sl.height == slots.height
    assert np.array_equal(out_sc, base_sc)
    assert audit["policy_enabled"] is False
    assert audit["pi_p50"] == pytest.approx(0.2107)
    assert audit["old_writer_retention"]["top1"] == 1.0
    assert audit["old_writer_retention"]["top25"] == 1.0


def test_c1_db_member_only_gating_and_two_tier_promotion() -> None:
    slots, base_sc, km = _make_synthetic_slots(qid=10, n_mem=6, n_hyp=4)
    # Put a high C1 score on a HYPOTHESIS row (must be ignored!) AND a Tier-1 C1 score on DB member #4
    c1_df = pl.DataFrame(
        {
            "bag_id": [10, 10],
            "key": ["HYPKEY00000000", "MEMKEY00000004"],
            "c1_prob": [0.99, 0.91],
            "c1_max_n_matched": [8, 6],
        }
    )
    # 1. Verify C3 gate features strictly ignore non-DB hypothesis C1 rows
    c1_hyp_only = c1_df.filter(pl.col("key") == "HYPKEY00000000")
    qdb = compute_clean_c3_gate_features(slots, base_sc, c1_df=c1_hyp_only)
    assert float(qdb["c1_m1_prob"][0]) == 0.0

    # 2. Verify Tier-1 DB member promotes to Rank-1 while hypothesis C1 row is never promoted
    pol = Top25DisplacementConfig(
        enabled=True,
        c1_enabled=True,
        c1_rank1_thresh=0.85,
        c1_slot2_thresh=0.65,
        c1_slot2_min_phys_z=0.0,
        pass2_enabled=False,
    )
    out_sl, out_sc, km2, audit = apply_top25_displacement_policy(
        slots,
        base_sc,
        pol,
        base_diag={"pi_p50": 0.20},
        c1_df=c1_df,
        phys_scores=np.array([2.0, 1.5, 1.0, 0.5, 0.2, -1.0, np.nan, np.nan, np.nan, np.nan]),
        key_map=km,
        workers=1,
    )
    issued, _ = issue_top25_from_scores(out_sl, out_sc, km2, workers=1)
    top_sm = issued["smiles"][0]
    assert km2[top_sm[0]] == "MEMKEY00000004"
    assert audit["c1_displacements"]["rank1_promoted"] == 1
    assert audit["c1_displacements"]["slot2_promoted"] == 0

    # 3. Verify Tier-2 respects `c1_slot2_min_phys_z` physics floor
    c1_t2 = pl.DataFrame({"bag_id": [10], "key": ["MEMKEY00000005"], "c1_prob": [0.72], "c1_max_n_matched": [4]})
    # Member #5 has phys=-1.0 (below mean -> phys_z < 0 -> MUST BE BLOCKED!)
    _, out_sc_blk, _, aud_blk = apply_top25_displacement_policy(
        slots,
        base_sc,
        pol,
        c1_df=c1_t2,
        phys_scores=np.array([2.0, 1.5, 1.0, 0.5, 0.2, -1.0, np.nan, np.nan, np.nan, np.nan]),
        key_map=km,
        workers=1,
    )
    assert aud_blk["c1_displacements"]["slot2_promoted"] == 0
    assert np.array_equal(out_sc_blk, base_sc)

    # Now give Member #5 positive phys_z -> MUST promote strictly to slot 2 (not Rank-1!)
    out_sl_ok, out_sc_ok, km3, aud_ok = apply_top25_displacement_policy(
        slots,
        base_sc,
        pol,
        c1_df=c1_t2,
        phys_scores=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 3.0, np.nan, np.nan, np.nan, np.nan]),
        key_map=km,
        workers=1,
    )
    issued_t2, _ = issue_top25_from_scores(out_sl_ok, out_sc_ok, km3, workers=1)
    assert aud_ok["c1_displacements"]["slot2_promoted"] == 1
    assert km3[issued_t2["smiles"][0][0]] == "MEMKEY00000000"
    assert km3[issued_t2["smiles"][0][1]] == "MEMKEY00000005"


def test_pass2_c3_and_gcv2_interleaved_displacement_and_c1_lock() -> None:
    # Query 1: no C1 -> Pass-2 C3 & gc_v2 should displace into Top-25 (and Rank-1 when strongly beating DB)
    # Query 2: Tier-1 C1 confirmed -> Pass-2 MUST NOT steal Rank-1 (C1 lock!)
    # Query 3: Empty DB -> Pass-2 fills unconditionally!
    s1, b1, km1 = _make_synthetic_slots(qid=1, n_mem=4, n_hyp=2)
    s2, b2, km2 = _make_synthetic_slots(qid=2, n_mem=4, n_hyp=2)
    slots = pl.concat([s1, s2], how="vertical")
    base_sc = np.concatenate([b1, b2])
    km = {**km1, **km2}
    phys_arr = np.array([0.5, 0.2, 0.0, -0.5, np.nan, np.nan, 0.5, 0.2, 0.0, -0.5, np.nan, np.nan])

    # Novel Pass-2 candidates (`pass2_c3` + `gc_v2`) for qid=1, 2, 3
    p2_rows = [
        # qid=1: strong pass2_c3 + strong gc_v2 + duplicate of existing DB key (must be deduped!)
        (1, "MEMKEY00000000", _SMILES_POOL[0], "C6H12O", SRC_PASS2_C3, 3.5, 0.0),
        (1, "P2KEY000000001", _SMILES_POOL[12], "C6H12O", SRC_PASS2_C3, 3.2, 0.0),
        (1, "GCV2KEY0000001", _SMILES_POOL[13], "C6H12O", SRC_GC_V2, 2.8, 0.0),
        # qid=2: strong gc_v2, but qid=2 has C1 Tier-1 lock!
        (2, "GCV2KEY0000002", _SMILES_POOL[14], "C6H12O", SRC_GC_V2, 4.0, 0.0),
        # qid=3: empty DB!
        (3, "GCV2KEY0000003", _SMILES_POOL[15], "C6H12O", SRC_GC_V2, 1.5, 0.0),
        (3, "P2KEY000000003", _SMILES_POOL[16], "C6H12O", SRC_PASS2_C3, 1.2, 0.0),
    ]
    for _q, ik, sm, *_ in p2_rows:
        km[sm] = ik
    p2_df = pl.DataFrame(
        p2_rows,
        schema={
            "qid": pl.Int64,
            "ik14": pl.String,
            "smiles": pl.String,
            "formula": pl.String,
            "source": pl.String,
            "p2_phys_score": pl.Float64,
            "fh_gap": pl.Float64,
        },
        orient="row",
    )
    c1_df = pl.DataFrame({"bag_id": [2], "key": ["MEMKEY00000002"], "c1_prob": [0.95], "c1_max_n_matched": [7]})
    pol = Top25DisplacementConfig(
        enabled=True,
        c1_enabled=True,
        c1_rank1_thresh=0.85,
        pass2_enabled=True,
        p2_bias=0.0,
        p2_weights=(0.0, 0.0, 0.0, -2.0, 1.5, 0.0, 0.0),
        p2_insert_thresh=0.30,
        p2_rank1_thresh=0.70,
        p2_rank1_min_margin=0.5,
        p2_max_slots_db_present=4,
        gc_v2_reserve_slot=True,
        gc_v2_reserve_min_alloc=2,
    )
    out_sl, out_sc, km_out, audit = apply_top25_displacement_policy(
        slots,
        base_sc,
        pol,
        base_diag={"pi_p50": 0.19},
        c1_df=c1_df,
        pass2_cands=p2_df,
        phys_scores=phys_arr,
        key_map=km,
        workers=1,
        include_per_query_audit=True,
    )
    assert np.isfinite(out_sc).all()
    issued, _ = issue_top25_from_scores(out_sl, out_sc, km_out, workers=1)
    by_q = {int(q): [km_out[s] for s in sm_l] for q, sm_l in issued.select("qid", "smiles").iter_rows()}

    # Zero duplicate metric_keys per query
    for q, keys in by_q.items():
        assert len(keys) == len(set(keys)), f"Duplicate metric_keys in qid={q}"

    # qid=1: novel P2KEY000000001 beats DB strongly -> takes Rank-1, and GCV2KEY0000001 enters Top-25
    assert by_q[1][0] == "P2KEY000000001"
    assert "GCV2KEY0000001" in by_q[1]
    # qid=2: C1 Tier-1 lock holds Rank-1!
    assert by_q[2][0] == "MEMKEY00000002"
    # qid=3: empty DB unconditionally filled by gc_v2 + pass2_c3
    assert by_q[3] == ["GCV2KEY0000003", "P2KEY000000003"]

    # Verify required audit telemetry fields exist and are well-formed
    for req_key in ("pi_p50", "mean_at_25", "rank1_rates", "old_writer_retention", "per_query"):
        assert req_key in audit
    assert {"mem", "hyp_stagea", "pass2_c3", "gc_v2"}.issubset(set(audit["mean_at_25"].keys()))
    assert all("entering_keys" in pq and "displaced_keys" in pq for pq in audit["per_query"])
    assert audit["pass2_displacements"]["gc_v2_keys_entered"] >= 2


def test_unified_bundle_roundtrip_with_displacement_policy(tmp_path: Path) -> None:
    pol = Top25DisplacementConfig(
        enabled=True,
        c1_enabled=True,
        c1_rank1_thresh=0.88,
        c1_slot2_thresh=0.68,
        c1_slot2_min_phys_z=0.1,
        pass2_enabled=True,
        c3_gate_bias=-1.6,
        c3_gate_weights=(0.7, -0.2, -0.25, -1.8, 0.1),
        p2_bias=-1.7,
        p2_weights=(0.6, -0.2, -0.2, -1.8, 0.3, 0.04, 0.12),
    )
    base_b = load_bundle(REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json")
    bundle = replace(base_b, version="v14-specworld-clean-issuer-test", displacement_policy=pol)
    p = tmp_path / "bundle.json"
    save_artifact(p, bundle.to_dict())
    loaded = load_bundle(p)
    assert isinstance(loaded.displacement_policy, Top25DisplacementConfig)
    assert loaded.displacement_policy == pol

    # Legacy bundle without displacement_policy loads cleanly as None
    raw = json.loads(p.read_text())
    del raw["displacement_policy"]
    p_leg = tmp_path / "legacy.json"
    p_leg.write_text(json.dumps(raw))
    loaded_leg = load_bundle(p_leg)
    assert loaded_leg.displacement_policy is None


def test_anchor_pass2_pure_physics_zero_ulp_batch_invariance() -> None:
    db_df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2, 2],
            "ik14": ["A1", "A2", "A3", "B1", "B2", "B3"],
            "fwd5_lce_bilat": [-10.0, -12.0, -14.0, -20.0, -25.0, -30.0],
            "fwd6_lce_bilat": [-8.0, -11.0, -14.0, -18.0, -22.0, -26.0],
            "fwd45_tta_ll": [-5.0, -6.0, -7.0, -15.0, -16.0, -17.0],
        }
    )
    p2_df = pl.DataFrame(
        {
            "qid": [1, 2, 3],
            "ik14": ["P1", "P2", "P3"],
            "fwd5_lce_bilat": [-9.0, -19.0, -15.0],
            "fwd6_lce_bilat": [-7.5, -17.5, -12.0],
            "fwd45_tta_ll": [-4.5, -14.0, -9.0],
        }
    )
    _, p2_all = anchor_pass2_pure_physics(db_df, p2_df)
    _, p2_q1 = anchor_pass2_pure_physics(db_df.filter(pl.col("qid") == 1), p2_df.filter(pl.col("qid") == 1))
    _, p2_q3 = anchor_pass2_pure_physics(db_df.head(0), p2_df.filter(pl.col("qid") == 3))

    # Bit-exact 0.0 ULP match for qid=1 alone vs batched with qid=2,3!
    assert float(p2_all.filter(pl.col("qid") == 1)["p2_phys_score"][0]) == float(p2_q1["p2_phys_score"][0])
    # Empty-DB qid=3 falls back cleanly to finite raw weighted mean
    assert np.isfinite(float(p2_q3["p2_phys_score"][0]))
    assert float(p2_all.filter(pl.col("qid") == 3)["p2_phys_score"][0]) == float(p2_q3["p2_phys_score"][0])


def test_build_partial_donors_live_masks_for_target_formula() -> None:
    donors = build_partial_donors_live(
        seed_smiles=["c1ccccc1O", "CCc1ccccc1"],
        target_formula="C6H6O",
        max_donors=4,
    )
    assert len(donors) >= 1
    for elems, bonds, charges in donors:
        assert elems.ndim == 1 and len(elems) >= 2
        assert bonds.shape == (len(elems), len(elems))
        assert charges.shape == (len(elems),)


def test_c1_gate_exact_eligible_blocks_unconfirmed_decoys() -> None:
    """Verify `c1_confirmed_keys` filter in `live_donors` cleanly blocks unconfirmed same-ion decoys."""
    from casmi.isoformer.library_live import live_donors

    # Inspect the exact gating logic with a lightweight mock SpectrumStore pair
    class _FakeAdducts:
        names = ["[M+H]+"]
        charge = np.array([1], dtype=np.int32)

    class _FakeStore:
        def __init__(self, path: Path, lib_name: str, mol_ids: list[int], pmz: list[float]) -> None:
            self.path = path
            self.adducts = _FakeAdducts()
            self.adduct_id = np.zeros(len(pmz), dtype=np.int32)
            self.precursor_mz = np.asarray(pmz, dtype=np.float64)
            self.high_res = np.ones(len(pmz), dtype=bool)
            self.mol_id = np.asarray(mol_ids, dtype=np.int64)
            self.meta = pl.DataFrame({"lib": [lib_name] * len(pmz)})

        def __len__(self) -> int:
            return len(self.precursor_mz)

    q_store = _FakeStore(Path("/tmp/fake_q"), "enveda-np-examples", [0], [301.1400])
    l_store = _FakeStore(Path("/tmp/fake_lib"), "enveda-180", [10, 11], [301.1401, 301.1402])
    active = pl.DataFrame({"qid": [1], "spectra": [[0]]})
    hits = pl.DataFrame({"qid": [1, 1], "mol_id": [10, 11], "lib_row": [0, 1], "sim": [0.92, 0.88]})
    structs = pl.DataFrame(
        {"mol_id": [10, 11], "formula": ["C18H20O4", "C18H20O4"], "metric_key": ["CONFIRMEDKEY01", "DECOYKEY000002"]}
    )

    # Without C1 gate: both same-ion rows become exact_eligible (proxy-lib decoy flood!)
    don_raw, rep_raw = live_donors(
        active, active, hits, q_store, l_store, structs, quarantine=False, c1_confirmed_keys=None
    )
    assert rep_raw["exact_eligible_slots"] == 2
    assert rep_raw["exact_eligible_c1_gated"] is False

    # With C1 gate confirming ONLY CONFIRMEDKEY01: decoy is cleanly rejected!
    don_gated, rep_gated = live_donors(
        active,
        active,
        hits,
        q_store,
        l_store,
        structs,
        quarantine=False,
        c1_confirmed_keys={(1, "CONFIRMEDKEY01")},
    )
    assert rep_gated["exact_eligible_slots"] == 1
    assert rep_gated["exact_eligible_raw_same_ion"] == 2
    assert rep_gated["exact_eligible_rejected_unconfirmed"] == 1
    assert rep_gated["exact_eligible_c1_gated"] is True
    assert don_gated.filter(pl.col("exact_eligible"))["key"].to_list() == ["CONFIRMEDKEY01"]


def test_serve_v8_on_v7fix_runs_displacement_policy_end_to_end(tmp_path: Path) -> None:
    """Verify `serve_v8_on_v7fix.run_v8_on_v7fix` executes `Top25DisplacementPolicy` + writes full audit."""
    serve_p = REPO_ROOT / "scripts/v8_release/serve_v8_on_v7fix.py"
    spec = importlib.util.spec_from_file_location("_test_serve_v8", serve_p)
    assert spec is not None and spec.loader is not None
    serve_mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_serve_v8"] = serve_mod
    spec.loader.exec_module(serve_mod)

    # Create tiny synthetic v7-fix slot_fill + ranked + slot_fill weights + v14 bundle + precomputed pass2 parquet
    slots_df, _, km = _make_synthetic_slots(qid=42, n_mem=5, n_hyp=2)
    slots_df = slots_df.drop(["formula", "s2"]).with_columns(
        prior=pl.lit(0.0, dtype=pl.Float64),
        f0=pl.lit(0.0, dtype=pl.Float64),
        q=pl.col("release"),
        s=pl.col("release"),
        m=pl.col("release"),
        a=pl.col("release"),
        n=pl.lit(5, dtype=pl.Int64),
        generated=pl.col("written"),
        sampled=pl.lit(False),
        w_rank=pl.when(pl.col("written")).then(pl.lit(1, dtype=pl.Int64)).otherwise(None),
        in_library=pl.lit(False),
        fwd6_lce_bilat=pl.col("fwd5_lce_bilat"),
        fwd45_tta_ll=pl.col("fwd5_lce_bilat"),
        e2e_score=pl.col("release"),
        e2e_v2_score=pl.col("release"),
        tc_rag=pl.col("release"),
        tc_v3_norag=pl.col("release"),
        e2e_p_absent=pl.lit(0.8, dtype=pl.Float64),
    )
    slots_p = tmp_path / "slot_fill.parquet"
    ranked_p = tmp_path / "ranked.parquet"
    slots_df.write_parquet(slots_p)
    slots_df.filter(~pl.col("written")).select(
        "qid", "ik14", pl.lit("C6H12O").alias("formula"), pl.col("release").alias("score")
    ).write_parquet(ranked_p)

    # Load real slot_fill weights (tiny JSON)
    sf_src = REPO_ROOT / "data/kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json"
    if not sf_src.is_file():
        sf_src = REPO_ROOT.parents[1] / "data/kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json"
    assert sf_src.is_file()

    pol = Top25DisplacementConfig(
        enabled=True,
        c1_enabled=False,
        pass2_enabled=True,
        p2_bias=0.5,
        p2_weights=(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        p2_insert_thresh=0.25,
        p2_rank1_thresh=0.60,
        p2_rank1_min_margin=0.3,
        p2_max_slots_db_present=3,
        gc_v2_reserve_slot=True,
        gc_v2_reserve_min_alloc=2,
    )
    base_b = load_bundle(REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json")
    bundle = replace(base_b, version="v14-test-e2e", displacement_policy=pol)
    bundle_p = tmp_path / "v14_bundle.json"
    save_artifact(bundle_p, bundle.to_dict())

    p2_p = tmp_path / "p2.parquet"
    pl.DataFrame(
        {
            "qid": [42],
            "ik14": ["GCV2TEST000001"],
            "smiles": [_SMILES_POOL[20]],
            "formula": ["C6H12O"],
            "source": [SRC_GC_V2],
            "fwd5_lce_bilat": [2.0],
            "fwd6_lce_bilat": [2.0],
            "fwd45_tta_ll": [2.0],
            "fh_gap": [0.0],
        }
    ).write_parquet(p2_p)

    out_dir = tmp_path / "out"
    summary = serve_mod.run_v8_on_v7fix(
        slots_path=slots_p,
        ranked_path=ranked_p,
        bundle_json=bundle_p,
        slot_fill_weights_path=sf_src,
        out_dir=out_dir,
        workers=1,
        pass2_cands_parquet=p2_p,
        strict_required_engines=True,
    )
    assert summary["nan_scores"] == 0
    assert summary["displacement_audit"] is not None
    assert summary["displacement_audit"]["pass2_displacements"]["gc_v2_keys_entered"] == 1
    assert (out_dir / "v8_release_receipt.json").is_file()
    top25 = pl.read_parquet(out_dir / "top25.parquet")
    assert top25.height == 1
    assert _SMILES_POOL[20] in top25["smiles"][0]


def test_v14_kaggle_launcher_guards_and_cli_compat(tmp_path: Path) -> None:
    """Verify v14 Kaggle launcher preserves quota guards, CommitStubTimeout(BaseException), and CLI parity."""
    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    spec = importlib.util.spec_from_file_location("_test_v14_launcher", launcher_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_v14_launcher"] = mod
    spec.loader.exec_module(mod)

    assert mod.DEFAULT_COMMIT_STUB_ONLY is True
    assert issubclass(mod.CommitStubTimeout, BaseException)
    assert not issubclass(mod.CommitStubTimeout, Exception)

    stage_src = (REPO_ROOT / "scripts/v8_release/run_v8_stage.py").read_text(encoding="utf-8")
    fake_header = {
        "bundle_relpath": "model_bundle.json",
        "fwd45_relpath": "fwd45/ema_fixed.pt",
        "fwd5_relpath": "fwd5/ema_best.pt",
        "fwd6_relpath": "fwd6b/ema_best.pt",
        "e2e_v2_relpath": "e2e_v2/best.pt",
        "tc_v3_relpath": "tc_v3/ema_best.pt",
        "c1_relpath": "c1_v4/best.pt",
        "c1_gate_exact_eligible": True,
        "gc_v2_relpath": "gc_v2/best.pt",
        "no_fwd40": True,
        "fwd5_latent_ce": True,
        "e2e_tta_mode": "fast_v1",
        "e2e_v2_tta_mode": "fast_v2_step_e3_nan",
        "e2e_max_candidates": 64,
        "max_scans": 16,
    }
    cmd = mod._build_v8_stage_cmd(
        v8_local=tmp_path / "v8",
        v8_header=fake_header,
        pkg_local=tmp_path / "pkg",
        writer_work=tmp_path / "writer",
        tree_dir=tmp_path / "tree",
        slot_fill_weights=tmp_path / "slot_fill.json",
        sample=tmp_path / "sample.csv",
        v8_work=tmp_path / "work",
        workers=4,
    )
    flags = mod._verify_stage_cli_compat(cmd, stage_src)
    assert "--c1-ckpt" in flags
    assert "--c1-gate-exact-eligible" in flags
    assert "--gc-v2-ckpt" in flags
    assert "--fwd6-ckpt" in flags
    assert "--fh-writer-ckpt" in flags
    assert "--fh-index-dir" in flags


def test_redteam_regressions_tier2_order_gcv2_reserve_and_empty_db_writer_guard() -> None:
    """Regression tests for Tier-2 C1 order, gc_v2 interleave reserve, empty-DB writer guard, and singleton DB."""
    # 1. Two Tier-2 C1 candidates must preserve descending probability order (never invert!)
    slots, base_sc, km = _make_synthetic_slots(qid=50, n_mem=6, n_hyp=2)
    c1_df = pl.DataFrame(
        {
            "bag_id": [50, 50],
            "key": ["MEMKEY00000004", "MEMKEY00000005"],
            "c1_prob": [0.78, 0.71],
            "c1_max_n_matched": [5, 5],
        }
    )
    pol_t2 = Top25DisplacementConfig(
        enabled=True,
        c1_enabled=True,
        c1_rank1_thresh=0.85,
        c1_slot2_thresh=0.65,
        c1_slot2_min_phys_z=-5.0,
        c1_max_promote_per_query=2,
        pass2_enabled=False,
    )
    out_sl, out_sc, km2, _ = apply_top25_displacement_policy(
        slots, base_sc, pol_t2, c1_df=c1_df, key_map=km, workers=1
    )
    issued, _ = issue_top25_from_scores(out_sl, out_sc, km2, workers=1)
    top_keys = [km2[s] for s in issued["smiles"][0]]
    assert top_keys[0] == "MEMKEY00000000"
    assert top_keys[1] == "MEMKEY00000004"  # higher prob 0.78 MUST stay ahead of 0.71!
    assert top_keys[2] == "MEMKEY00000005"

    # 2. Empty-DB query with a Stage-A top-1 writer protects Rank-1 when `p2_protect_stagea_top1_writer=True`
    wri_slots, wri_sc, km_w = _make_synthetic_slots(qid=60, n_mem=0, n_hyp=2)
    km_w[_SMILES_POOL[18]] = "P2NOVEL0000001"
    p2_w = pl.DataFrame(
        {
            "qid": [60],
            "ik14": ["P2NOVEL0000001"],
            "smiles": [_SMILES_POOL[18]],
            "formula": ["C6H12O"],
            "source": [SRC_GC_V2],
            "p2_phys_score": [3.5],
            "fh_gap": [0.0],
        }
    )
    pol_w = Top25DisplacementConfig(
        enabled=True,
        c1_enabled=False,
        pass2_enabled=True,
        p2_protect_stagea_top1_writer=True,
    )
    out_w_sl, out_w_sc, km_w2, aud_w = apply_top25_displacement_policy(
        wri_slots, wri_sc, pol_w, pass2_cands=p2_w, key_map=km_w, workers=1
    )
    iss_w, _ = issue_top25_from_scores(out_w_sl, out_w_sc, km_w2, workers=1)
    keys_w = [km_w2[s] for s in iss_w["smiles"][0]]
    assert keys_w[0] == "HYPKEY00000000"
    assert keys_w[1] == "P2NOVEL0000001"
    assert aud_w["old_writer_retention"]["top1"] == 1.0

    # 3. Singleton-DB `anchor_pass2_pure_physics` DB score is strictly invariant to Pass-2 subset
    db_one = pl.DataFrame({"qid": [9], "ik14": ["D1"], "fwd5_lce_bilat": [-10.0]})
    p2_a = pl.DataFrame({"qid": [9, 9], "ik14": ["P1", "P2"], "fwd5_lce_bilat": [-8.0, -9.0]})
    p2_b = pl.DataFrame({"qid": [9, 9], "ik14": ["P1", "P3"], "fwd5_lce_bilat": [-8.0, -30.0]})
    db_a, _ = anchor_pass2_pure_physics(db_one, p2_a)
    db_b, _ = anchor_pass2_pure_physics(db_one, p2_b)
    db_e, _ = anchor_pass2_pure_physics(db_one, p2_a.head(0))
    assert float(db_a["p2_phys_score"][0]) == float(db_b["p2_phys_score"][0]) == float(db_e["p2_phys_score"][0]) == 0.0


def test_rank1_old_writer_compared_directly_never_blindly_overridden_by_db_margin() -> None:
    """Verify Rank-1 displacement compares incoming Pass-2 directly against the ACTUAL incumbent key (not DB!)."""
    # Query 70: Stage-A old writer sits at Rank-1 (base score 8.0), DB members sit below (scores 5.0..3.5)
    slots, base_sc, km = _make_synthetic_slots(qid=70, n_mem=4, n_hyp=2)
    # Put HYPKEY00000000 (SRC_WRI) at Rank-1 with score 8.0
    base_sc = base_sc.copy()
    base_sc[4] = 8.0  # first hypothesis row (written=True) is Rank-1!
    km[_SMILES_POOL[22]] = "P2NOVEL0000070"
    p2_df = pl.DataFrame(
        {
            "qid": [70],
            "ik14": ["P2NOVEL0000070"],
            "smiles": [_SMILES_POOL[22]],
            "formula": ["C6H12O"],
            "source": [SRC_GC_V2],
            "p2_phys_score": [3.5],  # beats DB max (0.5) by +3.0 sigma!
            "fh_gap": [0.0],
        }
    )
    pol = Top25DisplacementConfig(
        enabled=True,
        c1_enabled=False,
        pass2_enabled=True,
        p2_bias=1.0,
        p2_weights=(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        p2_insert_thresh=0.25,
        p2_rank1_thresh=0.50,
        p2_rank1_min_margin=0.25,
        p2_protect_stagea_top1_writer=True,
        p2_old_writer_override_margin=1.5,
    )

    # Case A: Old writer at Rank-1 has NO physics score (NaN) -> MUST NOT be displaced by DB margin alone!
    phys_unscored_wri = np.array([0.5, 0.2, 0.0, -0.5, np.nan, np.nan])
    out_a, sc_a, km_a, aud_a = apply_top25_displacement_policy(
        slots, base_sc, pol, pass2_cands=p2_df, phys_scores=phys_unscored_wri, key_map=km, workers=1, include_per_query_audit=True
    )
    iss_a, _ = issue_top25_from_scores(out_a, sc_a, km_a, workers=1)
    assert km_a[iss_a["smiles"][0][0]] == "HYPKEY00000000"
    assert km_a[iss_a["smiles"][0][1]] == "P2NOVEL0000070"
    assert aud_a["old_writer_retention"]["top1"] == 1.0
    assert aud_a["pass2_displacements"]["rank1_displaced_by_origin"]["wri_stagea"] == 0

    # Case B: Old writer at Rank-1 IS scored with strong physics (3.0) -> incoming (3.5) beats DB by +3.0
    # but only beats the ACTUAL old writer by +0.5 (< override 1.5) -> MUST NOT displace old writer!
    phys_strong_wri = np.array([0.5, 0.2, 0.0, -0.5, 3.0, np.nan])
    out_b, sc_b, km_b, aud_b = apply_top25_displacement_policy(
        slots, base_sc, pol, pass2_cands=p2_df, phys_scores=phys_strong_wri, key_map=km, workers=1, include_per_query_audit=True
    )
    iss_b, _ = issue_top25_from_scores(out_b, sc_b, km_b, workers=1)
    assert km_b[iss_b["smiles"][0][0]] == "HYPKEY00000000"
    assert aud_b["old_writer_retention"]["top1"] == 1.0

    # Case C: Old writer at Rank-1 IS scored with weak physics (0.0) -> incoming (3.5) directly beats
    # the ACTUAL old writer by +3.5 (>= override 1.5) -> MAY displace & logs exact displaced_key/origin!
    phys_weak_wri = np.array([0.5, 0.2, 0.0, -0.5, 0.0, np.nan])
    out_c, sc_c, km_c, aud_c = apply_top25_displacement_policy(
        slots, base_sc, pol, pass2_cands=p2_df, phys_scores=phys_weak_wri, key_map=km, workers=1, include_per_query_audit=True
    )
    iss_c, _ = issue_top25_from_scores(out_c, sc_c, km_c, workers=1)
    assert km_c[iss_c["smiles"][0][0]] == "P2NOVEL0000070"
    assert aud_c["pass2_displacements"]["rank1_displaced_by_origin"]["wri_stagea"] == 1
    ent0 = aud_c["per_query"][0]["entering_keys"][0]
    assert ent0["entering_key"] == "P2NOVEL0000070"
    assert ent0["displaced_key"] == "HYPKEY00000000"
    assert ent0["displaced_origin"] == "wri_stagea"
    assert ent0["margin_vs_displaced"] is not None and ent0["margin_vs_displaced"] >= 1.5


def test_graph_completion_pair_block_fp16_autocast_no_overflow() -> None:
    """Regression test for Kaggle T4 SM75 FP16 masked_fill overflow when atom is FP32 and bias is FP16."""
    import torch

    from casmi.specworld.discrete_generator import _GraphCompletionPairBlock

    blk = _GraphCompletionPairBlock(d_model=24, d_pair=24, n_heads=2, tri_rank=8, dropout=0.0).eval()
    atom = torch.randn(1, 6, 24, dtype=torch.float32)
    pair = torch.randn(1, 6, 6, 24, dtype=torch.float32)
    am = torch.tensor([[True, True, True, True, False, False]])
    pv = am[:, :, None] & am[:, None, :] & (~torch.eye(6, dtype=torch.bool)[None])
    with torch.autocast("cpu", dtype=torch.float16):
        a2, p2 = blk(atom, pair, am, pv)
    assert torch.isfinite(a2).all() and torch.isfinite(p2).all()



def test_anchor_pass2_eb_shrinkage_prevents_small_sd_explosion() -> None:
    """Empirical-Bayes variance shrinkage prevents n=2 / stereoisomer sd=0.01 Z-score blowups."""
    db_df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2],
            "ik14": ["A1", "A2", "A3", "B1", "B2"],
            "fwd5_lce_bilat": [-46.32, -46.33, -46.34, -7.71, -7.79],
            "fwd6_lce_bilat": [-46.57, -46.60, -46.63, -5.91, -7.47],
            "fwd45_tta_ll": [-39.12, -39.13, -39.14, -14.61, -16.48],
        }
    )
    p2_df = pl.DataFrame(
        {
            "qid": [1, 2],
            "ik14": ["P1", "P2"],
            "fwd5_lce_bilat": [-45.16, -5.0],
            "fwd6_lce_bilat": [-45.58, -4.5],
            "fwd45_tta_ll": [-38.98, -12.0],
        }
    )
    db_anc, p2_anc = anchor_pass2_pure_physics(db_df, p2_df)
    # Without EB shrinkage (sd_floor=0.25), q=1 (+1.16 LL diff) blew up to +4.0..+6.0 sigma!
    # With EB shrinkage (k0=5, sd_prior=1.8), diff must stay bounded (~0.4-0.7 sigma), never clipped!
    q1_db_max = float(db_anc.filter(pl.col("qid") == 1)["p2_phys_score"].max())
    q1_p2_sc = float(p2_anc.filter(pl.col("qid") == 1)["p2_phys_score"][0])
    assert 0.0 < (q1_p2_sc - q1_db_max) < 1.2
    assert float(p2_anc.filter(pl.col("qid") == 2)["p2_phys_score"][0]) < 2.5


def test_bayes_posterior_merge_preserves_stagea_order_and_blocks_weak_decoys() -> None:
    """Calibrated Bayes-posterior merge concentrates mass on sharp Pass-2 hits without letting weak decoys flood Ranks 2-6."""
    slots, base_sc, km = _make_synthetic_slots(1, n_mem=8, n_hyp=2)
    # Confident DB Stage-A log-probs: Rank 1 strong, Rank 2 moderate
    base_sc = np.array([-0.25, -1.40, -2.50, -3.20, -3.80, -4.20, -4.60, -5.00, -4.00, -4.50], dtype=np.float64)
    phys_arr = np.array([1.5, 1.0, 0.5, 0.2, 0.0, -0.3, -0.6, -0.9, 0.1, -0.2], dtype=np.float64)

    # Pass-2 has ONE moderately competitive candidate (1.55) and 3 weak tail decoys (-0.8..-1.2)
    p2_df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1],
            "ik14": ["P2GOOD00000001", "P2WEAK00000002", "P2WEAK00000003", "P2WEAK00000004"],
            "metric_key": ["P2GOOD00000001", "P2WEAK00000002", "P2WEAK00000003", "P2WEAK00000004"],
            "smiles": ["CCCCCO", "CCCCCN", "CCCCCS", "CCCCCF"],
            "source": [SRC_PASS2_C3, SRC_PASS2_C3, SRC_GC_V2, SRC_PASS2_C3],
            "p2_phys_score": [1.55, -0.80, -1.00, -1.20],
            "fh_gap": [0.0, 0.0, 0.0, 0.0],
        }
    )
    for sm, mk in zip(p2_df["smiles"].to_list(), p2_df["metric_key"].to_list(), strict=True):
        km[sm] = mk

    pol = Top25DisplacementConfig(
        c1_enabled=False,
        pass2_enabled=True,
        p2_merge_mode="bayes",
        p2_feature_names=("h1_vs_mmax_phys",),
        p2_bias=-0.4,  # p_disp ~ 0.40 on h1_vs_mmax=+0.05
        p2_weights=(0.8,),
        p2_tau_h=0.38,
        p2_p_in_h=0.65,
        p2_min_h1_vs_mmax=0.0,
        p2_cand_min_vs_mmax=-1.5,
        p2_insert_thresh=0.30,
        p2_rank1_thresh=0.68,
        p2_rank1_min_margin=0.50,
    )
    out_sl, out_sc, km2, aud = apply_top25_displacement_policy(
        slots, base_sc, pol, pass2_cands=p2_df, phys_scores=phys_arr, key_map=km, workers=1
    )
    iss, _ = issue_top25_from_scores(out_sl, out_sc, km2, workers=1)
    top_mks = [km2[s] for s in iss["smiles"][0]]
    # Rank 1 DB MUST NOT be stolen!
    assert top_mks[0] == "MEMKEY00000000"
    # Weak decoys (-0.8..-1.2 vs m_max=1.5 -> gap -2.3..-2.7 < -1.5) are filtered out cleanly!
    assert "P2WEAK00000002" not in top_mks
    assert "P2WEAK00000003" not in top_mks
    # Stage-A internal order among surviving DB keys is 100% preserved!
    db_order = [k for k in top_mks if k.startswith("MEMKEY")]
    assert db_order == sorted(db_order)


def test_build_partial_donors_v3_live_cosine_gate_and_round_robin() -> None:
    """Cosine-gated (>=0.70) proportional split never lets weak cross-formula analogs displace same-formula seeds."""
    from casmi.specworld.gc_serve import build_partial_donors_v3_live

    # Weak cross-formula donors (sim=0.55 < 0.70) must be rejected when seeds exist
    weak = build_partial_donors_v3_live(
        seed_smiles=["c1ccccc1O", "CCc1ccccc1"],
        target_formula="C6H6O",
        cross_formula_donors=[("c1ccc(cc1)OC", 0.55, "distill")],
        cos_gate=0.70,
        max_donors=4,
    )
    assert len(weak) >= 1
    assert all(nd == 8 for _, nd in weak)

    # Strong cross-formula donors (sim=0.82 >= 0.78) get boosted draw budget (base_draws + 4 = 12)
    strong = build_partial_donors_v3_live(
        seed_smiles=["c1ccccc1O"],
        target_formula="C6H6O",
        cross_formula_donors=[("c1ccc(cc1)OC", 0.82, "lib"), ("c1ccc(cc1)CC(=O)O", 0.76, "distill")],
        cos_gate=0.70,
        max_donors=6,
        base_draws=8,
    )
    assert len(strong) >= 2
    assert any(nd >= 10 for _, nd in strong)
