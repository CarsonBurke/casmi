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


def _sha256_file_hex(p: Path) -> str:
    import hashlib

    with p.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _spectra_store_sha256_map(corpus_dir: Path) -> dict[str, str]:
    """Compute the authoritative 6-file `spectra_store/` SHA-256 map for a synthetic C1 corpus fixture."""
    from casmi.v8_unify.release_contract import SPECTRUM_STORE_REQUIRED_FILES

    ss = corpus_dir / "spectra_store"
    return {fn: _sha256_file_hex(ss / fn) for fn in sorted(SPECTRUM_STORE_REQUIRED_FILES)}


def _write_valid_c1_corpus(
    corpus_dir: Path,
    *,
    mol_ids: tuple[int, ...] = (10, 11),
    keys: tuple[str, ...] = ("KEYC1SYNTH0001", "KEYC1SYNTH0002"),
) -> Path:
    """Write a tiny, schema-complete, aligned synthetic C1 corpus (`structures.parquet` + 6-file `spectra_store/`)."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    ss = corpus_dir / "spectra_store"
    ss.mkdir(parents=True, exist_ok=True)
    n = len(mol_ids)
    pl.DataFrame(
        {
            "mol_id": pl.Series(list(mol_ids), dtype=pl.UInt32),
            "key": list(keys),
            "smiles": ["CCO"] * n,
            "formula": ["C2H6O"] * n,
            "train_ik14s": [[k] for k in keys],
        }
    ).write_parquet(corpus_dir / "structures.parquet")
    np.save(ss / "mz.npy", np.array([100.0 + i for i in range(n * 2)], dtype=np.float64))
    np.save(ss / "intensity.npy", np.array([1.0, 0.5] * n, dtype=np.float32))
    np.save(ss / "peak_off.npy", np.arange(0, (n + 1) * 2, 2, dtype=np.int64))
    np.save(ss / "ce.npy", np.full((n, 6), np.nan, dtype=np.float32))
    (ss / "adducts.txt").write_text("[M+H]+\n", encoding="utf-8")
    pl.DataFrame(
        {
            "spec_id": pl.Series(list(range(n)), dtype=pl.UInt32),
            "mol_id": pl.Series(list(mol_ids), dtype=pl.UInt32),
            "lib": ["gnps"] * n,
            "domain": ["qtof"] * n,
            "high_res": [True] * n,
            "adduct": ["[M+H]+"] * n,
            "mode": ["positive"] * n,
            "precursor_mz": [301.1] * n,
            "n_peaks": pl.Series([2] * n, dtype=pl.Int32),
            "adduct_id": pl.Series([0] * n, dtype=pl.Int16),
            "lib_id": pl.Series([0] * n, dtype=pl.Int8),
            "domain_id": pl.Series([0] * n, dtype=pl.Int8),
        }
    ).write_parquet(ss / "meta.parquet")
    return corpus_dir


def test_p1_1_single_manifest_drives_preflight_localize_and_stage_b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-1: Every path verified in preflight (including package-v7 FormulaHead) is localized & passed identically to Stage-B."""
    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    spec = importlib.util.spec_from_file_location("_test_v14_p1_1", launcher_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_v14_p1_1"] = mod
    spec.loader.exec_module(mod)

    v7_root = tmp_path / "package-v7"
    v7_files_map: dict[str, dict[str, object]] = {}
    all_v7_rels = (*mod.V7_NEEDED, mod.V7_FH_WRITER_RELPATH, *mod.V7_FH_INDEX_FILES)
    for rel in all_v7_rels:
        p = v7_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = f"v7-payload-{rel}".encode()
        p.write_bytes(payload)
        v7_files_map[rel] = {"bytes": len(payload), "sha256": _sha256_file_hex(p)}
    (v7_root / mod.V7_PACKAGE).write_text(json.dumps({"format": "casmi-c3-v7", "files": v7_files_map}))

    v8_root = tmp_path / "v8-release"
    (v8_root / "scripts/v8_release").mkdir(parents=True)
    (v8_root / "scripts/v8_release/run_v8_stage.py").write_text(
        (REPO_ROOT / "scripts/v8_release/run_v8_stage.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (v8_root / "scripts/v8_release/serve_v8_on_v7fix.py").write_text("print('serve')\n", encoding="utf-8")
    (v8_root / "slot_fill.json").write_text('{"weights": {}}\n', encoding="utf-8")
    for rel in (
        "fwd45/ema_fixed.pt",
        "fwd5/ema_best.pt",
        "fwd6b/ema_best.pt",
        "e2e_v2/best.pt",
        "tc_v3/ema_best.pt",
        "c1_v4/best.pt",
        "gc_v2/best.pt",
        "specuni_v29/ema_stage2b.pt",
        "specembed_v3/best.pt",
        "lib_open/structures.parquet",
        "specembed_v3_cache/meta.json",
        "specembed_v3_cache/keys.parquet",
        "specembed_v3_cache/embeddings.npy",
        "distill_se3_cache/meta.json",
        "distill_se3_cache/polarity_manifest.json",
        "distill_se3_cache/keys.parquet",
        "distill_se3_cache/embeddings.npy",
        "distill_se3_cache/embeddings_pos.npy",
        "distill_se3_cache/embeddings_neg.npy",
    ):
        p = v8_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"v14-artifact-" + rel.encode())
    _write_valid_c1_corpus(v8_root / "c1_corpus")
    v14_b_obj = json.loads((REPO_ROOT / "configs/v14_specworld_clean_issuer_bundle.json").read_text(encoding="utf-8"))
    v14_b_obj["displacement_policy"]["c1_pinned_corpus"] = "synthetic_c1_corpus"
    v14_b_obj["displacement_policy"]["c1_pinned_corpus_structures_sha256"] = _sha256_file_hex(
        v8_root / "c1_corpus/structures.parquet"
    )
    v14_b_obj["displacement_policy"]["c1_pinned_corpus_spectra_meta_sha256"] = _sha256_file_hex(
        v8_root / "c1_corpus/spectra_store/meta.parquet"
    )
    v14_b_obj["displacement_policy"]["c1_pinned_corpus_spectra_store_sha256"] = _spectra_store_sha256_map(
        v8_root / "c1_corpus"
    )
    (v8_root / "model_bundle.json").write_text(json.dumps(v14_b_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    v8_header = {
        "bundle_relpath": "model_bundle.json",
        "bundle_version": "v14-specworld-clean-issuer-v1",
        "bundle_sha256": _sha256_file_hex(v8_root / "model_bundle.json"),
        "slot_fill_weights_relpath": "slot_fill.json",
        "zero_nist": True,
        "zero_pc_sids": True,
        "no_fwd40": True,
        "fwd5_latent_ce": True,
        "c1_gate_exact_eligible": True,
        "fwd45_relpath": "fwd45/ema_fixed.pt",
        "fwd5_relpath": "fwd5/ema_best.pt",
        "fwd6_relpath": "fwd6b/ema_best.pt",
        "e2e_v2_relpath": "e2e_v2/best.pt",
        "tc_v3_relpath": "tc_v3/ema_best.pt",
        "c1_relpath": "c1_v4/best.pt",
        "c1_corpus_relpath": "c1_corpus",
        "gc_v2_relpath": "gc_v2/best.pt",
        "specuni_v29_relpath": "specuni_v29/ema_stage2b.pt",
        "specembed_v3_relpath": "specembed_v3/best.pt",
        "specembed_v3_cache_relpath": "specembed_v3_cache",
        "distill_se3_cache_relpath": "distill_se3_cache",
        "lib_open_structures_relpath": "lib_open/structures.parquet",
    }
    (v8_root / mod.V8_RELEASE).write_text(json.dumps(v8_header), encoding="utf-8")
    v8_files_map = {
        f.relative_to(v8_root).as_posix(): {"bytes": f.stat().st_size, "sha256": _sha256_file_hex(f)}
        for f in sorted(v8_root.rglob("*"))
        if f.is_file() and f.relative_to(v8_root).as_posix() not in {"casmi-release.json", "dataset-metadata.json"}
    }
    (v8_root / "casmi-release.json").write_text(json.dumps({"files": v8_files_map}), encoding="utf-8")

    tree_dir = tmp_path / "tree"
    monkeypatch.setattr(mod, "TREE", tree_dir)
    manifest = mod.build_stage_b_artifact_manifest(v8_header, v7_manifest=v7_files_map)
    assert mod.V7_FH_WRITER_RELPATH in manifest["v7_files"]
    for fh_f in mod.V7_FH_INDEX_FILES:
        assert fh_f in manifest["v7_files"]

    # Localize using the exact same manifest -> FormulaHead MUST exist under pkg_local!
    pkg_local, v8_local = mod.localize_v8_assets(v7_root, v8_root, v8_header=v8_header, artifact_manifest=manifest)
    for rel in manifest["v7_files"]:
        assert (pkg_local / rel).is_file(), f"Verified v7 file missing after localization: {rel}"

    cmd = mod._build_v8_stage_cmd(
        v8_local=v8_local,
        v8_header=v8_header,
        pkg_local=pkg_local,
        writer_work=tree_dir / "writer/work",
        tree_dir=tree_dir,
        slot_fill_weights=v8_local / "slot_fill.json",
        sample=tmp_path / "sample.csv",
        v8_work=tree_dir / "v8",
        workers=4,
        artifact_manifest=manifest,
    )
    # Every path bound in manifest MUST resolve to an existing localized file/dir AND appear identically in Stage-B cmd
    for binding in manifest["cli_bindings"]:
        flag = str(binding["cli_flag"])
        idx = cmd.index(flag)
        bound_p = Path(cmd[idx + 1])
        assert (bound_p.is_dir() if binding["is_dir"] else bound_p.is_file()), f"{flag} -> {bound_p} missing!"
    assert Path(cmd[cmd.index("--fh-writer-ckpt") + 1]) == pkg_local / mod.V7_FH_WRITER_RELPATH
    assert Path(cmd[cmd.index("--fh-index-dir") + 1]) == pkg_local / mod.V7_FH_INDEX_DIR_RELPATH
    # Validate CLI compatibility against real run_v8_stage.py argparse
    mod._verify_stage_cli_compat(cmd, (v8_local / "scripts/v8_release/run_v8_stage.py").read_text(encoding="utf-8"))

    # Tamper a FormulaHead file in v7_root -> localize MUST fail closed with SHA256 mismatch!
    (v7_root / mod.V7_FH_WRITER_RELPATH).write_bytes(b"tampered-fh-ckpt-bytes!")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        mod.localize_v8_assets(v7_root, v8_root, v8_header=v8_header, artifact_manifest=manifest)


def test_p1_2_release_builder_v14_complete_set_and_fail_closed_v13_receipt_rejection(tmp_path: Path) -> None:
    """P1-2: Release builder enforces complete v14 dependency set; v14 publisher rejects synthetic v13 receipts."""
    builder_p = REPO_ROOT / "scripts/v8_release/build_kaggle_release.py"
    b_spec = importlib.util.spec_from_file_location("_test_v14_builder", builder_p)
    assert b_spec is not None and b_spec.loader is not None
    b_mod = importlib.util.module_from_spec(b_spec)
    sys.modules["_test_v14_builder"] = b_mod
    b_spec.loader.exec_module(b_mod)

    # Create tiny fake repo for staging tests
    fake_repo = tmp_path / "repo"
    (fake_repo / "src/casmi").mkdir(parents=True)
    (fake_repo / "src/casmi/__init__.py").write_text("")
    for i in range(52):
        (fake_repo / f"src/casmi/m{i:02d}.py").write_text(f"V = {i}\n")
    (fake_repo / "scripts/v8_release").mkdir(parents=True)
    (fake_repo / "scripts/v8_release/run_v8_stage.py").write_text("import casmi.m00\n")
    (fake_repo / "scripts/v8_release/serve_v8_on_v7fix.py").write_text("import casmi.m01\n")

    v14_bundle = REPO_ROOT / "configs/v14_specworld_clean_issuer_bundle.json"
    sf = tmp_path / "slot_fill.json"
    sf.write_text('{"weights": {}}\n')

    ckpts: dict[str, Path] = {}
    for nm in (
        "fwd45", "fwd5", "fwd6", "e2e_v2", "tc_v3", "c1", "gc_v2",
        "specuni_v29", "specembed_v3", "isorefine_v2", "specgen_v4",
        "specembed_v2", "specuni_trunk", "modular_np",
    ):
        p = tmp_path / f"{nm}.pt"
        p.write_bytes(f"ckpt-{nm}".encode())
        ckpts[nm] = p

    lib_st = tmp_path / "lib_structures.parquet"
    lib_st.write_bytes(b"PAR1-lib")
    se3_cache = tmp_path / "se3_cache"
    se3_cache.mkdir()
    (se3_cache / "meta.json").write_text(json.dumps({"ckpt_sha256": "a" * 64}))
    (se3_cache / "keys.parquet").write_bytes(b"PAR1-keys")
    (se3_cache / "embeddings.npy").write_bytes(b"NPY-emb")

    dist_cache = tmp_path / "dist_cache"
    dist_cache.mkdir()
    (dist_cache / "meta.json").write_text(json.dumps({"ckpt_sha256": "a" * 64}))
    (dist_cache / "polarity_manifest.json").write_text(json.dumps({"polarity_manifest_sha256": "b" * 64}))
    (dist_cache / "keys.parquet").write_bytes(b"PAR1-dkeys")
    for fn in ("embeddings.npy", "embeddings_pos.npy", "embeddings_neg.npy"):
        (dist_cache / fn).write_bytes(b"NPY-" + fn.encode())

    from casmi.v8_unify.release_contract import (
        DATA_ROOT_REQUIRED_RELPATHS,
        MODULAR_NP_BANK_REQUIRED_FILES,
        SPECGEN_DONOR_STORE_REQUIRED_FILES,
    )

    sg_store = tmp_path / "sg_store"
    sg_store.mkdir()
    for fn in SPECGEN_DONOR_STORE_REQUIRED_FILES:
        if fn == "meta.json":
            (sg_store / fn).write_text(json.dumps({"d_emb": 16, "n_donors": 4, "k_retrieve": 2}))
        else:
            (sg_store / fn).write_bytes(b"sg-" + fn.encode())
    mn_bank = tmp_path / "mn_bank"
    mn_bank.mkdir()
    for fn in MODULAR_NP_BANK_REQUIRED_FILES:
        (mn_bank / fn).write_bytes(b"mn-" + fn.encode())
    c1_corp = _write_valid_c1_corpus(tmp_path / "c1_corpus")

    v14_synth_obj = json.loads(v14_bundle.read_text(encoding="utf-8"))
    v14_synth_obj["displacement_policy"]["c1_pinned_corpus"] = "synthetic_c1_corpus"
    v14_synth_obj["displacement_policy"]["c1_pinned_corpus_structures_sha256"] = _sha256_file_hex(
        c1_corp / "structures.parquet"
    )
    v14_synth_obj["displacement_policy"]["c1_pinned_corpus_spectra_meta_sha256"] = _sha256_file_hex(
        c1_corp / "spectra_store/meta.parquet"
    )
    v14_synth_obj["displacement_policy"]["c1_pinned_corpus_spectra_store_sha256"] = _spectra_store_sha256_map(c1_corp)
    v14_bundle = tmp_path / "v14_synth_bundle.json"
    v14_bundle.write_text(json.dumps(v14_synth_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    data_r = tmp_path / "data_root"
    for req_rel in DATA_ROOT_REQUIRED_RELPATHS:
        rp = data_r / req_rel
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_bytes(b"allowlisted-" + req_rel.encode())

    # Incomplete v14 build (missing distill_se3_cache + specuni_v29) MUST fail closed!
    with pytest.raises(ValueError, match="incomplete v14 release bundle"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            fwd45_ckpt=ckpts["fwd45"],
            fwd5_ckpt=ckpts["fwd5"],
            fwd6_ckpt=ckpts["fwd6"],
            e2e_v2_ckpt=ckpts["e2e_v2"],
            tc_v3_ckpt=ckpts["tc_v3"],
            c1_ckpt=ckpts["c1"],
            gc_v2_ckpt=ckpts["gc_v2"],
            out_dir=tmp_path / "out_incomplete",
        )

    # Complete v14 build stages EVERY required donor store, cache, polarity_manifest.json, and bundle_sha256!
    out_ok = tmp_path / "out_v14_ok"
    summary = b_mod.stage_dataset(
        repo_root=fake_repo,
        bundle_json=v14_bundle,
        bundle_name="v14_specworld_clean_issuer",
        slot_fill_weights=sf,
        fwd45_ckpt=ckpts["fwd45"],
        fwd5_ckpt=ckpts["fwd5"],
        fwd6_ckpt=ckpts["fwd6"],
        e2e_v2_ckpt=ckpts["e2e_v2"],
        tc_v3_ckpt=ckpts["tc_v3"],
        c1_ckpt=ckpts["c1"],
        c1_corpus_dir=c1_corp,
        gc_v2_ckpt=ckpts["gc_v2"],
        specuni_v29_ckpt=ckpts["specuni_v29"],
        specembed_v3_ckpt=ckpts["specembed_v3"],
        specembed_v3_cache=se3_cache,
        distill_se3_cache=dist_cache,
        lib_open_structures=lib_st,
        isorefine_v2_ckpt=ckpts["isorefine_v2"],
        specgen_v4_ckpt=ckpts["specgen_v4"],
        specgen_donor_store=sg_store,
        specembed_v2_ckpt=ckpts["specembed_v2"],
        specuni_trunk_ckpt=ckpts["specuni_trunk"],
        modular_np_ckpt=ckpts["modular_np"],
        modular_np_bank=mn_bank,
        data_root=data_r,
        no_fwd40=True,
        fwd5_latent_ce=True,
        commit_stub=True,
        out_dir=out_ok,
    )
    assert summary["missing_transitive_imports"] == 0
    hdr = json.loads((out_ok / "casmi-v8-release.json").read_text())
    assert hdr["bundle_version"] == "v14-specworld-clean-issuer-v1"
    assert hdr["bundle_sha256"] == _sha256_file_hex(v14_bundle)
    assert hdr["distill_se3_cache_relpath"] == "distill_se3_cache"
    assert hdr["specembed_v3_cache_relpath"] == "specembed_v3_cache"
    assert hdr["specuni_v29_relpath"] == "specuni_v29/ema_stage2b.pt"
    assert (out_ok / "distill_se3_cache/polarity_manifest.json").is_file()

    # Now verify v14 publication gate REJECTS a synthetic legacy v13 receipt fail-closed!
    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_v14_pub", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_v14_pub"] = l_mod
    l_spec.loader.exec_module(l_mod)

    v8_work = tmp_path / "v8_work"
    (v8_work / "out").mkdir(parents=True)
    csv_bytes = b"molecule_id,smiles\nMOL_1,CCO\n"
    (v8_work / "out/submission.csv").write_bytes(csv_bytes)
    csv_sha = _sha256_file_hex(v8_work / "out/submission.csv")
    out_csv = tmp_path / "working/submission.csv"
    ledger = tmp_path / "ledger.jsonl"

    # Synthetic legacy v13 receipt (passes old v13 checks, MUST FAIL v14 publication gate!)
    legacy_v13_receipt = {
        "format": "casmi-v8-stage-v1",
        "wall_s": 12.0,
        "devices": "0,1",
        "slot_fill_queries": 1,
        "receipt": {
            "bundle_version": "v13-v8contract-cleanlib-v1",
            "nan_scores": 0,
            "queries": 1,
        },
        "submission": {
            "rows": 1,
            "const_cco_rows": 0,
            "duplicate_metric_keys": 0,
            "sha256": csv_sha,
            "bytes": len(csv_bytes),
        },
    }
    (v8_work / "v8_stage_receipt.json").write_text(json.dumps(legacy_v13_receipt))
    with pytest.raises(RuntimeError, match="expected v14 bundle_version"):
        l_mod.validate_and_publish_stage_b(
            v8_work=v8_work,
            out=out_csv,
            ledger=ledger,
            rerun=True,
            expected_rows=1,
            expected_bundle_version="v14-specworld-clean-issuer-v1",
            expected_bundle_sha256=hdr["bundle_sha256"],
        )
    assert not out_csv.exists()

    # Valid v14 bundle_version + digest, but missing displacement_audit -> MUST FAIL!
    bad_no_disp = {
        "format": "casmi-v8-stage-v1",
        "bundle_version": "v14-specworld-clean-issuer-v1",
        "bundle_sha256": hdr["bundle_sha256"],
        "active_queries": 1,
        "slot_fill_queries": 1,
        "wall_s": 12.0,
        "devices": "0,1",
        "receipt": {"nan_scores": 0, "queries": 1, "displacement_audit": None, "pass2_v14": {"gate": {"n_total": 1}}},
        "submission": {"rows": 1, "const_cco_rows": 0, "duplicate_metric_keys": 0, "sha256": csv_sha, "bytes": len(csv_bytes)},
    }
    (v8_work / "v8_stage_receipt.json").write_text(json.dumps(bad_no_disp))
    with pytest.raises(RuntimeError, match="displacement_audit"):
        l_mod.validate_and_publish_stage_b(
            v8_work=v8_work, out=out_csv, ledger=ledger, rerun=True, expected_rows=1,
            expected_bundle_version="v14-specworld-clean-issuer-v1", expected_bundle_sha256=hdr["bundle_sha256"],
        )
    assert not out_csv.exists()

    # Complete v14 receipt -> atomically publishes!
    good_v14 = {
        **bad_no_disp,
        "receipt": {
            "bundle_version": "v14-specworld-clean-issuer-v1",
            "bundle_sha256": hdr["bundle_sha256"],
            "nan_scores": 0,
            "queries": 1,
            "displacement_audit": {
                "policy_enabled": True,
                "n_queries": 1,
                "mean_at_25": {"mem": 1.0},
                "rank1_rates": {"mem": 1.0},
                "old_writer_retention": {"top1": 1.0, "top25": 1.0},
            },
            "pass2_v14": {"gate": {"n_total": 1, "n_gated": 1}},
        },
    }
    (v8_work / "v8_stage_receipt.json").write_text(json.dumps(good_v14))
    rec_pub = l_mod.validate_and_publish_stage_b(
        v8_work=v8_work, out=out_csv, ledger=ledger, rerun=True, expected_rows=1,
        expected_bundle_version="v14-specworld-clean-issuer-v1", expected_bundle_sha256=hdr["bundle_sha256"],
    )
    assert out_csv.is_file() and out_csv.read_bytes() == csv_bytes
    assert rec_pub["bundle_sha256"] == hdr["bundle_sha256"]


def test_p1_3_donor_exclusions_gc_seeds_specgen_multikey_manifests_and_require_c1_gate(tmp_path: Path) -> None:
    """P1-3: Multi-key per-query SpecGen exclusions, GC seed exclusion pre-filtering, GC donor cache manifest
    verification (including polarity_manifest.json + embargo alignment), and fail-closed `require_c1_gate=True`."""
    from casmi.chem import metric_key
    from casmi.isoformer.library_live import live_donors
    from casmi.specworld.gc_serve import (
        _distill_polarity_manifest_sha256,
        _ordered_keys_sha256,
        build_partial_donors_v3_live,
        verify_distill_donor_cache_manifest,
        verify_specembed_library_cache_manifest,
    )
    from casmi.v10_native.specgen_serve import retrieve_specgen_v4_donors_blind

    # 1. SpecGen multi-key per-query exclusion: ALL 3 excluded keys masked (never reduced to 1 key!)
    class _FakeDonorStore:
        n_donors = 4
        d_emb = 4
        donor_keys = ["DONORKEY000001", "DONORKEY000002", "DONORKEY000003", "DONORKEY000004"]
        donor_emb = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.99, 0.1, 0.0, 0.0],
                [0.98, 0.2, 0.0, 0.0],
                [0.50, 0.5, 0.5, 0.5],
            ],
            dtype=np.float32,
        )
        donor_formula = np.zeros((4, 16), dtype=np.int16)

    q_emb = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    q_form = np.zeros((1, 16), dtype=np.int16)
    nb, _, stats = retrieve_specgen_v4_donors_blind(
        q_emb,
        q_form,
        _FakeDonorStore(),  # type: ignore[arg-type]
        k_retrieve=2,
        pool_k=4,
        formula_w=0.0,
        per_row_exclude_keys=[{"DONORKEY000001", "DONORKEY000002", "DONORKEY000003"}],
        device=__import__("torch").device("cpu"),
    )
    assert stats["donor_leaks"] == 0
    valid_nb = [int(x) for x in nb[0].tolist() if x >= 0]
    assert valid_nb == [3], f"Expected ONLY donor index 3 after excluding 3 keys, got {valid_nb}"

    # 2. GC seeds stripped BEFORE graph construction when excluded
    phenol = "c1ccccc1O"
    mk_phenol = (metric_key(phenol) or "")[:14]
    assert mk_phenol
    donors_unmasked = build_partial_donors_v3_live([phenol], "C6H6O", max_donors=4)
    assert len(donors_unmasked) >= 1
    donors_masked = build_partial_donors_v3_live([phenol], "C6H6O", max_donors=4, exclude_keys={mk_phenol})
    assert donors_masked == [], "Excluded seed SMILES must produce ZERO partial donor subgraphs!"

    # 3. GC donor cache manifest verification (library_open_v2 + DistillStore polarity_manifest.json + embargo alignment)
    se3_ckpt = tmp_path / "se3.pt"
    se3_ckpt.write_bytes(b"fake-se3-checkpoint")
    se3_sha = _sha256_file_hex(se3_ckpt)
    st_p = tmp_path / "structures.parquet"
    pl.DataFrame({"mol_id": [1, 2], "smiles": ["CCO", "CCC"], "key": ["KEYAAAAAAAAAAA", "KEYBBBBBBBBBBB"]}).write_parquet(st_p)
    st_sha = _sha256_file_hex(st_p)

    lib_cache = tmp_path / "lib_cache"
    lib_cache.mkdir()
    pl.DataFrame({"key": ["KEYAAAAAAAAAAA", "KEYBBBBBBBBBBB"], "mol_id": [1, 2]}).write_parquet(lib_cache / "keys.parquet")
    np.save(lib_cache / "embeddings.npy", np.ones((2, 4), dtype=np.float16))
    (lib_cache / "meta.json").write_text(
        json.dumps(
            {
                "ckpt_digest": {"sha256": se3_sha},
                "keys": {"sha256": _sha256_file_hex(lib_cache / "keys.parquet")},
                "embeddings": {"sha256": _sha256_file_hex(lib_cache / "embeddings.npy")},
                "structures_digest": {"sha256": st_sha},
            }
        )
    )
    verify_specembed_library_cache_manifest(lib_cache, se_ckpt_path=se3_ckpt, library_structures_path=st_p)

    dist_cache = tmp_path / "dist_cache"
    dist_cache.mkdir()
    d_keys = ["KEYAAAAAAAAAAA", "KEYBBBBBBBBBBB"]
    pl.DataFrame({"key": d_keys, "smiles": ["CCO", "CCC"], "n_heavy": [3, 3]}).write_parquet(dist_cache / "keys.parquet")
    np.save(dist_cache / "embeddings.npy", np.ones((2, 4), dtype=np.float16))
    np.save(dist_cache / "embeddings_pos.npy", np.full((2, 4), 2.0, dtype=np.float16))
    np.save(dist_cache / "embeddings_neg.npy", np.full((2, 4), 3.0, dtype=np.float16))
    k_sha = _sha256_file_hex(dist_cache / "keys.parquet")
    e_sha = _sha256_file_hex(dist_cache / "embeddings.npy")
    ep_sha = _sha256_file_hex(dist_cache / "embeddings_pos.npy")
    en_sha = _sha256_file_hex(dist_cache / "embeddings_neg.npy")
    ord_sha = _ordered_keys_sha256(d_keys)
    pm_sha = _distill_polarity_manifest_sha256(
        ordered_keys_sha256=ord_sha,
        n_keys=2,
        dim=4,
        keys_sha256=k_sha,
        embeddings_all6_sha256=e_sha,
        embeddings_pos_sha256=ep_sha,
        embeddings_neg_sha256=en_sha,
    )
    h2_sha = "c" * 64
    (dist_cache / "meta.json").write_text(
        json.dumps(
            {
                "ckpt_digest": {"sha256": se3_sha},
                "h2_mask_sha256": h2_sha,
                "v4_overlap": 0,
                "h2_lib_overlap": 0,
                "keys": {"sha256": k_sha},
                "embeddings": {"sha256": e_sha},
            }
        )
    )
    (dist_cache / "polarity_manifest.json").write_text(
        json.dumps(
            {
                "ordered_keys_sha256": ord_sha,
                "keys": {"sha256": k_sha},
                "embeddings": {"sha256": e_sha},
                "embeddings_pos": {"sha256": ep_sha},
                "embeddings_neg": {"sha256": en_sha},
                "polarity_manifest_sha256": pm_sha,
                "h2_mask_sha256": h2_sha,
                "library_structures_sha256": st_sha,
            }
        )
    )
    ver_d = verify_distill_donor_cache_manifest(dist_cache, se_ckpt_path=se3_ckpt, library_structures_path=st_p)
    assert ver_d["polarity_manifest_sha256"] == pm_sha

    # Tamper embeddings_pos -> MUST fail closed!
    np.save(dist_cache / "embeddings_pos.npy", np.full((2, 4), 9.0, dtype=np.float16))
    with pytest.raises(ValueError, match="embeddings_pos SHA-256 mismatch"):
        verify_distill_donor_cache_manifest(dist_cache, se_ckpt_path=se3_ckpt, library_structures_path=st_p)
    np.save(dist_cache / "embeddings_pos.npy", np.full((2, 4), 2.0, dtype=np.float16))

    # Tamper library structures.parquet -> BOTH caches MUST fail closed!
    pl.DataFrame({"mol_id": [1, 2], "smiles": ["CCC", "CCO"], "key": ["KEYBBBBBBBBBBB", "KEYAAAAAAAAAAA"]}).write_parquet(st_p)
    with pytest.raises(ValueError, match="structures_digest SHA-256 mismatch"):
        verify_specembed_library_cache_manifest(lib_cache, se_ckpt_path=se3_ckpt, library_structures_path=st_p)
    with pytest.raises(ValueError, match="library_structures_sha256 mismatch"):
        verify_distill_donor_cache_manifest(dist_cache, se_ckpt_path=se3_ckpt, library_structures_path=st_p)

    # 4. `require_c1_gate=True` fails closed when `c1_confirmed_keys=None` (NEVER restores legacy exact_eligible!)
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

    q_store = _FakeStore(tmp_path / "fq", "enveda-np-examples", [0], [301.1400])
    l_store = _FakeStore(tmp_path / "fl", "enveda-180", [10, 11], [301.1401, 301.1402])
    active = pl.DataFrame({"qid": [1], "spectra": [[0]]})
    hits = pl.DataFrame({"qid": [1, 1], "mol_id": [10, 11], "lib_row": [0, 1], "sim": [0.92, 0.88]})
    structs = pl.DataFrame({"mol_id": [10, 11], "formula": ["C18H20O4", "C18H20O4"], "metric_key": ["KEY00000000001", "KEY00000000002"]})
    don_fc, rep_fc = live_donors(
        active, active, hits, q_store, l_store, structs, quarantine=False, c1_confirmed_keys=None, require_c1_gate=True
    )
    assert rep_fc["exact_eligible_c1_gated"] is True
    assert rep_fc["exact_eligible_slots"] == 0
    assert int(don_fc["exact_eligible"].sum()) == 0
    # Verify serve_v8_on_v7fix.py passes require_c1_gate=bool(c1_gate_exact_eligible)
    serve_src = (REPO_ROOT / "scripts/v8_release/serve_v8_on_v7fix.py").read_text(encoding="utf-8")
    assert "require_c1_gate=bool(c1_gate_exact_eligible)" in serve_src


def test_p1_4_stagea_latent_ce_reuse_and_shared_formula_aware_specuni_slate(tmp_path: Path) -> None:
    """P1-4: Stage-A Latent-CE posteriors roundtrip & propagate into Pass-2 Fwd5/Fwd6b; SpecUni scores incumbents+novels
    on ONE shared formula-aware slate with real distinct formula_ids (not all 0 and not separate chunks!)."""
    from unittest import mock

    from casmi.v8_unify.pass2_clean import (
        build_specuni_norag_formula_aware_bags,
        load_ce_posteriors,
        merge_ce_posteriors,
        save_ce_posteriors,
        score_pass2_pure_physics_live,
    )

    # 1. Latent-CE posterior save/load/merge roundtrip (exact 0.0 ULP)
    p_a = tmp_path / "ce_a.npz"
    p_b = tmp_path / "ce_b.npz"
    q1_post = np.array([[0.1, 0.2, 0.7], [0.0, 0.5, 0.5]], dtype=np.float64)
    q2_post = np.array([[0.3, 0.3, 0.4]], dtype=np.float64)
    save_ce_posteriors(p_a, {1: q1_post})
    save_ce_posteriors(p_b, {2: q2_post})
    merged = merge_ce_posteriors([p_a, p_b])
    assert np.array_equal(merged[1], q1_post) and np.array_equal(merged[2], q2_post)
    assert np.array_equal(load_ce_posteriors(p_a)[1], q1_post)

    # 2. score_pass2_pure_physics_live forwards Stage-A `ce_posteriors_in` to Fwd5 & Fwd6b (0.0 ULP invariant to novel peers!)
    f5_p = tmp_path / "f5.pt"
    f6_p = tmp_path / "f6.pt"
    f5_p.write_bytes(b"f5")
    f6_p.write_bytes(b"f6")
    p2_df = pl.DataFrame({"qid": [1, 1], "ik14": ["P1", "P2"], "smiles": ["CCO", "CCCO"], "formula": ["C2H6O", "C3H8O"]})
    seen_ce_in: list[object] = []

    def _fake_fwd5(ckpt, cands_df, q_to_sp, store, dev, amp, workers, **kw):
        seen_ce_in.append((ckpt.name, kw.get("ce_posteriors_in")))
        # Exact linear contraction using frozen Stage-A posterior -> 0.0 ULP invariant to adding peers!
        ce_in = kw.get("ce_posteriors_in")
        assert ce_in is not None and 1 in ce_in
        scores = np.array([float(np.sum(ce_in[1])) * (i + 1.0) for i in range(cands_df.height)], dtype=np.float64)
        return scores, scores, np.zeros_like(scores), {"peak_vram_gib": 0.1}

    with mock.patch("casmi.v8_unify.pass2_clean.score_forward_v5_tta_live", side_effect=_fake_fwd5):
        out_two, tel = score_pass2_pure_physics_live(
            p2_cands=p2_df,
            q_to_spectra={1: [0, 1]},
            spectra_store=mock.MagicMock(),
            fwd5_ckpt=f5_p,
            fwd6_ckpt=f6_p,
            fwd45_ckpt=None,
            specuni_ckpt=None,
            device=__import__("torch").device("cpu"),
            fwd5_ce_posteriors={1: q1_post},
            fwd6_ce_posteriors={1: q1_post},
        )
        out_one, _ = score_pass2_pure_physics_live(
            p2_cands=p2_df.head(1),
            q_to_spectra={1: [0, 1]},
            spectra_store=mock.MagicMock(),
            fwd5_ckpt=f5_p,
            fwd6_ckpt=f6_p,
            fwd45_ckpt=None,
            specuni_ckpt=None,
            device=__import__("torch").device("cpu"),
            fwd5_ce_posteriors={1: q1_post},
            fwd6_ce_posteriors={1: q1_post},
        )
    assert len(seen_ce_in) == 4
    assert tel["engines"]["fwd5_lce"]["reused_stagea_ce_posteriors"] == 1
    assert tel["engines"]["fwd6_lce"]["reused_stagea_ce_posteriors"] == 1
    assert float(out_two["fwd5_lce_bilat"][0]) == float(out_one["fwd5_lce_bilat"][0])

    # 3. Shared formula-aware SpecUni bag builder: 40 incumbents + 20 novels across 3 formulas -> ONE single bag & 3 distinct formula_ids!
    smis_3f = [f"{'C' * (i + 2)}O" for i in range(25)] + [f"{'C' * (i + 2)}N" for i in range(20)] + [f"{'C' * (i + 2)}S" for i in range(15)]
    forms_3f = ["C6H14O"] * 25 + ["C6H15N"] * 20 + ["C6H14S"] * 15
    shared_df = pl.DataFrame({"qid": [7] * 60, "smiles": smis_3f, "formula": forms_3f})
    smi_to_row = {s: idx for idx, s in enumerate(smis_3f)}
    bags = build_specuni_norag_formula_aware_bags(shared_df, {7: [0, 1]}, smi_to_row, kept_mask=np.array([True, True]))
    assert len(bags) == 1, f"All 60 candidates of qid=7 must stay in ONE shared bag (got {len(bags)})"
    assert len(bags[0]["rows"]) == 60
    fids = bags[0]["formula_ids"]
    assert len(set(fids)) == 3, f"Distinct formulas MUST get distinct formula_ids, got {set(fids)}"
    # Same formula shares the same formula_id, different formulas get different formula_ids
    assert len(set(fids[:25])) == 1
    assert len(set(fids[25:45])) == 1
    assert len(set(fids[45:])) == 1
    assert len({fids[0], fids[25], fids[45]}) == 3

    # 4. Verify `run_live_pass2_v14` invokes `score_specuni_norag_smiles_live` ONCE on ONE shared incumbent+novel slate!
    from casmi.v8_unify.serve_pass2_v14 import LivePass2Artifacts, run_live_pass2_v14

    su_ckpt = tmp_path / "su29.pt"
    su_ckpt.write_bytes(b"su29")
    gc_ckpt = tmp_path / "gc.pt"
    gc_ckpt.write_bytes(b"gc")
    slots_s, base_s, km_s = _make_synthetic_slots(qid=5, n_mem=3, n_hyp=1)
    qdf_s = pl.DataFrame({"qid": [5], "spectra": [[0]]})
    fh_s = pl.DataFrame({"qid": [5], "formula": ["C6H12O"], "fh_rank": [1], "fh_prob": [0.95], "fh_logp": [-0.05]})
    gc_out_s = pl.DataFrame(
        {
            "qid": [5],
            "ik14": ["NOVELGC0000001"],
            "metric_key": ["NOVELGC0000001"],
            "smiles": [_SMILES_POOL[20]],
            "formula": ["C7H8O"],
            "source": [SRC_GC_V2],
        }
    )
    su_calls: list[pl.DataFrame] = []

    def _spy_su29(ckpt, df_in, q2sp, store, dev, **kw):
        su_calls.append(df_in.clone())
        vals = np.linspace(1.0, 2.0, df_in.height, dtype=np.float64)
        return vals, vals, {"rows": df_in.height, "n_bags": 1}

    pol_s = Top25DisplacementConfig(
        enabled=True, c1_enabled=False, pass2_enabled=True,
        c3_gate_bias=5.0, c3_gate_weights=(0.0, 0.0, 0.0, 0.0), c3_gate_min_prob=0.1, c3_gate_max_frac=1.0,
    )
    with (
        mock.patch("casmi.v8_unify.serve_pass2_v14._score_blind_fh_for_gated", return_value=fh_s),
        mock.patch(
            "casmi.v8_unify.serve_pass2_v14.generate_graph_completion_v2_live",
            return_value=(gc_out_s, {**km_s, _SMILES_POOL[20]: "NOVELGC0000001"}, {"n_emitted": 1}),
        ),
        mock.patch("casmi.v8_unify.serve_pass2_v14.score_specuni_norag_smiles_live", side_effect=_spy_su29),
    ):
        run_live_pass2_v14(
            slots=slots_s,
            base_scores=base_s,
            u_member_scores=base_s,
            c1_df=None,
            policy=pol_s,
            queries_df=qdf_s,
            query_store=mock.MagicMock(),
            artifacts=LivePass2Artifacts(gc_v2_ckpt=gc_ckpt, specuni_v29_ckpt=su_ckpt),
            device=__import__("torch").device("cpu"),
            key_map=km_s,
        )
    assert len(su_calls) == 1, f"SpecUni must run ONCE on ONE shared incumbent+novel slate, got {len(su_calls)} calls!"
    scored_smis = set(su_calls[0]["smiles"].to_list())
    assert _SMILES_POOL[0] in scored_smis and _SMILES_POOL[20] in scored_smis
    assert "formula" in su_calls[0].columns and len(set(su_calls[0]["formula"].to_list())) == 2


def test_p1_5_c1_protects_writers_and_empty_db_nan_pass2_rejected() -> None:
    """P1-5: (a) C1 protects Rank-1 & Rank-25 Stage-A writers before insertion; (b) Empty-DB NaN/Inf Pass-2 candidate is NEVER issued."""
    # Fixture A: C1 Tier-1 vs Rank-1 protected Stage-A writer
    slots_a, base_a, km_a = _make_synthetic_slots(qid=81, n_mem=5, n_hyp=2)
    base_a = base_a.copy()
    base_a[5] = 9.0  # HYPKEY00000000 (written=True) is Rank-1!
    c1_a = pl.DataFrame({"bag_id": [81], "key": ["MEMKEY00000004"], "c1_prob": [0.96], "c1_max_n_matched": [8]})
    pol_a = Top25DisplacementConfig(
        enabled=True,
        c1_enabled=True,
        c1_rank1_thresh=0.85,
        c1_rank1_min_phys_z=-5.0,
        pass2_enabled=False,
        p2_protect_stagea_top1_writer=True,
        p2_old_writer_override_margin=1.5,
    )
    # Unscored Rank-1 writer (NaN physics) -> C1 MUST NOT steal Rank-1!
    phys_unscored = np.array([0.5, 0.3, 0.1, 0.0, 2.0, np.nan, np.nan])
    out_sl_a, out_sc_a, km_a2, aud_a = apply_top25_displacement_policy(
        slots_a, base_a, pol_a, c1_df=c1_a, phys_scores=phys_unscored, key_map=km_a, workers=1
    )
    iss_a, _ = issue_top25_from_scores(out_sl_a, out_sc_a, km_a2, workers=1)
    keys_a = [km_a2[s] for s in iss_a["smiles"][0]]
    assert keys_a[0] == "HYPKEY00000000", f"C1 stole protected Rank-1 writer! top={keys_a[:3]}"
    assert keys_a[1] == "MEMKEY00000004"
    assert aud_a["old_writer_retention"]["top1"] == 1.0

    # Fixture B: C1 from OUTSIDE Top-25 vs Rank-25 protected Stage-A writer
    rows_b = []
    sc_b = []
    km_b: dict[str, str] = {}
    for i in range(24):
        sm = _SMILES_POOL[i]
        ik = f"MEM25K{i:08d}"
        km_b[sm] = ik
        rows_b.append((82, ik, sm, "C6H12O", True, False, False, 20.0 - 0.5 * i, 20.0 - 0.5 * i, 0.0))
        sc_b.append(20.0 - 0.5 * i)
    # Rank-25 is a Stage-A writer!
    sm_w25 = _SMILES_POOL[24]
    km_b[sm_w25] = "WRI25K00000025"
    rows_b.append((82, "WRI25K00000025", sm_w25, "C6H12O", False, True, True, 1.0, 1.0, np.nan))
    sc_b.append(1.0)
    # Rank-26 (outside Top-25!) is a DB member with strong C1 Tier-1
    sm_c1_out = _SMILES_POOL[25]
    km_b[sm_c1_out] = "MEMOUT00000026"
    rows_b.append((82, "MEMOUT00000026", sm_c1_out, "C6H12O", True, False, False, -5.0, -5.0, 2.0))
    sc_b.append(-5.0)
    slots_b = pl.DataFrame(
        rows_b,
        schema={
            "qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "formula": pl.String,
            "member": pl.Boolean, "hyp": pl.Boolean, "written": pl.Boolean,
            "release": pl.Float64, "s2": pl.Float64, "fwd5_lce_bilat": pl.Float64,
        },
        orient="row",
    )
    c1_b = pl.DataFrame({"bag_id": [82], "key": ["MEMOUT00000026"], "c1_prob": [0.97], "c1_max_n_matched": [9]})
    pol_b = Top25DisplacementConfig(
        enabled=True, c1_enabled=True, c1_rank1_thresh=0.85, c1_rank1_min_phys_z=-5.0,
        pass2_enabled=False, p2_protect_stagea_writers_in_top25=True,
    )
    out_sl_b, out_sc_b, km_b2, aud_b = apply_top25_displacement_policy(
        slots_b, np.asarray(sc_b, dtype=np.float64), pol_b, c1_df=c1_b, key_map=km_b, workers=1
    )
    iss_b, _ = issue_top25_from_scores(out_sl_b, out_sc_b, km_b2, workers=1)
    keys_b = [km_b2[s] for s in iss_b["smiles"][0]]
    assert len(keys_b) == 25
    assert keys_b[0] == "MEMOUT00000026"
    assert "WRI25K00000025" in keys_b, "C1 from outside Top-25 MUST NOT evict protected Rank-25 writer!"
    assert keys_b[-1] == "WRI25K00000025"
    assert aud_b["old_writer_retention"]["top25"] == 1.0

    # Fixture C: Empty-DB query with NaN / Inf / None Pass-2 candidates -> ALL rejected BEFORE arbitration!
    empty_slots = slots_b.head(0)
    p2_nan = pl.DataFrame(
        {
            "qid": [99, 99, 99, 99],
            "ik14": ["NANKEY00000001", "INFKEY00000002", "NINFKY00000003", "NULKEY00000004"],
            "metric_key": ["NANKEY00000001", "INFKEY00000002", "NINFKY00000003", "NULKEY00000004"],
            "smiles": [_SMILES_POOL[0], _SMILES_POOL[1], _SMILES_POOL[2], _SMILES_POOL[3]],
            "formula": ["C2H6O", "C3H8O", "C4H10O", "C5H12O"],
            "source": [SRC_GC_V2, SRC_PASS2_C3, SRC_GC_V2, SRC_PASS2_C3],
            "p2_phys_score": [float("nan"), float("inf"), float("-inf"), None],
            "fh_gap": [0.0, 0.0, 0.0, 0.0],
        }
    )
    pol_c = Top25DisplacementConfig(enabled=True, c1_enabled=False, pass2_enabled=True)
    out_sl_c, out_sc_c, _, aud_c = apply_top25_displacement_policy(
        empty_slots, np.zeros(0, dtype=np.float64), pol_c, pass2_cands=p2_nan, workers=1
    )
    assert out_sl_c.height == 0 and len(out_sc_c) == 0, "Empty-DB NaN/Inf Pass-2 candidate must NEVER be issued!"
    assert aud_c["pass2_displacements"]["invalid_score_rejected"] == 4
    assert aud_c["pass2_displacements"]["queries_entered"] == 0


def test_p2_6_bayes_writer_retention_preserves_incumbent_order() -> None:
    """P2-6: Reserving Stage-A writer membership BEFORE Bayes slot merging strictly preserves incumbent relative order
    (a Rank-25 writer can NEVER jump to Rank 6 ahead of higher-ranked incumbents!)."""
    rows = []
    sc = []
    phys = []
    km: dict[str, str] = {}
    for i in range(24):
        sm = _SMILES_POOL[i]
        ik = f"MEMORD{i:08d}"
        km[sm] = ik
        rows.append((77, ik, sm, "C6H12O", True, False, False, 0.0, 0.0, 0.0))
        sc.append(-0.2 - 0.25 * i)
        phys.append(1.0 - 0.1 * i)
    # Rank-25 is a Stage-A writer!
    sm_w25 = _SMILES_POOL[24]
    km[sm_w25] = "WRIORD00000025"
    rows.append((77, "WRIORD00000025", sm_w25, "C6H12O", False, True, True, 0.0, 0.0, np.nan))
    sc.append(-6.5)
    phys.append(np.nan)

    slots = pl.DataFrame(
        rows,
        schema={
            "qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "formula": pl.String,
            "member": pl.Boolean, "hyp": pl.Boolean, "written": pl.Boolean,
            "release": pl.Float64, "s2": pl.Float64, "fwd5_lce_bilat": pl.Float64,
        },
        orient="row",
    )
    p2_rows = []
    for j in range(5):
        sm = _SMILES_POOL[25 + j]
        ik = f"P2STRG{j:08d}"
        km[sm] = ik
        p2_rows.append((77, ik, ik, sm, "C6H12O", SRC_PASS2_C3, 3.0 - 0.1 * j, 0.0))
    p2_df = pl.DataFrame(
        p2_rows,
        schema={
            "qid": pl.Int64, "ik14": pl.String, "metric_key": pl.String, "smiles": pl.String,
            "formula": pl.String, "source": pl.String, "p2_phys_score": pl.Float64, "fh_gap": pl.Float64,
        },
        orient="row",
    )
    for mode in ("bayes", "interleave"):
        pol = Top25DisplacementConfig(
            enabled=True,
            c1_enabled=False,
            pass2_enabled=True,
            p2_merge_mode=mode,
            p2_feature_names=("h1_vs_mmax_phys",),
            p2_bias=0.5,
            p2_weights=(0.8,),
            p2_insert_thresh=0.25,
            p2_top3_thresh=0.40,
            p2_top3_min_margin=0.2,
            p2_rank1_thresh=0.99,  # Keep Rank-1 DB locked so Pass-2 enters Ranks 2..6
            p2_max_slots_db_present=5,
            p2_protect_stagea_writers_in_top25=True,
        )
        out_sl, out_sc, km2, aud = apply_top25_displacement_policy(
            slots, np.asarray(sc, dtype=np.float64), pol,
            pass2_cands=p2_df, phys_scores=np.asarray(phys, dtype=np.float64), key_map=km, workers=1,
        )
        iss, _ = issue_top25_from_scores(out_sl, out_sc, km2, workers=1)
        top_mks = [km2[s] for s in iss["smiles"][0]]
        assert len(top_mks) == 25
        assert "WRIORD00000025" in top_mks, f"mode={mode}: Rank-25 writer was dropped!"
        assert aud["old_writer_retention"]["top25"] == 1.0
        # Verify STRICT preservation of original incumbent relative ordering: WRIORD00000025 MUST stay LAST among incumbents!
        orig_order = [f"MEMORD{i:08d}" for i in range(24)] + ["WRIORD00000025"]
        orig_pos = {k: i for i, k in enumerate(orig_order)}
        surviving_inc_pos = [orig_pos[k] for k in top_mks if k in orig_pos]
        assert surviving_inc_pos == sorted(surviving_inc_pos), (
            f"mode={mode}: incumbent relative order violated! top_mks={top_mks}"
        )
        assert top_mks.index("WRIORD00000025") > top_mks.index("MEMORD00000000")
        assert top_mks.index("WRIORD00000025") == 24, f"mode={mode}: Rank-25 writer jumped to rank {top_mks.index('WRIORD00000025') + 1}!"


def test_p2_7_gc_dedup_signature_distinct_ch6os2_isomers_no_collision() -> None:
    """P2-7: Two distinct valid `CH6OS2` graphs with identical `(az, bm, chg)` and differing `rem_h`/`vals` produce ZERO collision."""
    from casmi.specworld.bond_frontier import BondFrontierState
    from casmi.specworld.discrete_generator import GraphCompletionDecoder
    from casmi.specworld.gc_serve import graph_payload_dedup_signature

    form_tup = BondFrontierState.from_formula("CH6OS2").formula
    az = np.array([6, 16, 16, 8], dtype=np.int16)
    bm = np.array(
        [
            [0, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
        ],
        dtype=np.int8,
    )
    chg = np.array([0, 0, 0, 0], dtype=np.int8)
    # Isomer A: C[SH2]SO (S1 has valence 4 / 2 explicit H; S2 has valence 2 / 0 H)
    payload_a = (az, bm, chg, np.array([4, 4, 2, 2], dtype=np.int16), np.array([3, 2, 0, 1], dtype=np.int16), 6, 0, form_tup, -0.5)
    # Isomer B: CS[SH2]O (S1 has valence 2 / 0 H; S2 has valence 4 / 2 explicit H)
    payload_b = (az, bm, chg, np.array([4, 2, 4, 2], dtype=np.int16), np.array([3, 0, 2, 1], dtype=np.int16), 6, 0, form_tup, -0.5)

    smi_a, ik_a, _, _ = GraphCompletionDecoder.render_graph_payload(payload_a, compute_metric_key=False)
    smi_b, ik_b, _, _ = GraphCompletionDecoder.render_graph_payload(payload_b, compute_metric_key=False)
    assert smi_a and smi_b and smi_a != smi_b, f"Expected two distinct valid CH6OS2 isomers, got {smi_a!r} vs {smi_b!r}"
    assert ik_a and ik_b and ik_a != ik_b

    sig_a = graph_payload_dedup_signature("CH6OS2", payload_a)
    sig_b = graph_payload_dedup_signature("CH6OS2", payload_b)
    assert sig_a != sig_b, "Distinct valid CH6OS2 isomers collided in GC dedup signature!"


def test_p2_8_gc_reuses_spectrum_encoding_atom_aware_draw_cap_and_pass2_sharding(tmp_path: Path) -> None:
    """P2-8: (a) GC encodes spectrum ONCE per (qid, formula) and enforces atom-aware `max_total_draws`;
    (b) Multi-GPU Pass-2 sharding dispatches across `pass2_devices` after global gating."""
    from unittest import mock

    import torch

    from casmi.specworld.discrete_generator import GraphCompletionConfig, GraphCompletionDecoder
    from casmi.specworld.gc_serve import (
        GraphCompletionServeConfig,
        compute_gc_max_total_draws,
        sample_graph_completion_gpu_only,
    )

    cfg = GraphCompletionServeConfig(max_total_draws=64, min_total_draws=4, draw_atom_sq_budget=62_208)
    assert compute_gc_max_total_draws(16, cfg=cfg) == 64
    assert compute_gc_max_total_draws(36, cfg=cfg) == 48
    assert compute_gc_max_total_draws(64, cfg=cfg) == 15
    assert compute_gc_max_total_draws(96, cfg=cfg) == 6

    # Build a tiny GC checkpoint on CPU and verify encode_spectrum runs EXACTLY ONCE across 7+ donor jobs
    mcfg = GraphCompletionConfig(d_model=24, d_pair=24, n_layers=1, n_heads=2, triangle_rank=4, spec_layers=1, spec_heads=2, max_atoms=32, max_peaks=16, fp_bits=16)
    tiny_model = GraphCompletionDecoder(mcfg).eval()
    ckpt_p = tmp_path / "tiny_gc.pt"
    torch.save({"config": mcfg.to_dict(), "model": tiny_model.state_dict()}, ckpt_p)

    class _FakeAdducts:
        names = ["[M+H]+"]

    class _FakeSpecStore:
        adducts = _FakeAdducts()
        adduct_id = np.array([0], dtype=np.int32)
        precursor_mz = np.array([95.049, ], dtype=np.float64)
        ce = np.array([[20.0]], dtype=np.float32)

        def __len__(self) -> int:
            return 1

        def peaks(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
            return np.array([65.039, 95.049], dtype=np.float64), np.array([0.4, 1.0], dtype=np.float32)

    enc_calls = 0
    seen_sample_kwargs: list[dict] = []
    orig_enc = GraphCompletionDecoder.encode_spectrum

    def _spy_enc(self_m, *args, **kwargs):
        nonlocal enc_calls
        enc_calls += 1
        return orig_enc(self_m, *args, **kwargs)

    def _fake_sample(self_m, formulas, *args, **kwargs):
        seen_sample_kwargs.append({"n_jobs": len(formulas), **kwargs})
        return [[None] * d for d in (kwargs.get("draws_per_job") or [1] * len(formulas))]

    q_df = pl.DataFrame({"qid": [1], "spectra": [[0]]})
    with (
        mock.patch.object(GraphCompletionDecoder, "encode_spectrum", _spy_enc),
        mock.patch.object(GraphCompletionDecoder, "sample_complete_graphs", _fake_sample),
    ):
        sample_graph_completion_gpu_only(
            gc_ckpt=ckpt_p,
            gated_qids=[1],
            queries_df=q_df,
            query_store=_FakeSpecStore(),  # type: ignore[arg-type]
            fh_top2_by_qid={1: [("C6H6O", 0.99)]},
            seed_smiles_by_qid={1: ["c1ccccc1O", "CCc1ccccc1", "Cc1ccccc1O"]},
            device=torch.device("cpu"),
            cfg=cfg,
            force_fp16=False,
        )
    assert enc_calls == 1, f"Expected EXACTLY 1 encode_spectrum call reused across fp_head + all donor jobs, got {enc_calls}"
    assert len(seen_sample_kwargs) == 1
    assert seen_sample_kwargs[0]["precomputed_spec"] is not None
    assert seen_sample_kwargs[0]["query_indices"] == [0] * seen_sample_kwargs[0]["n_jobs"]
    assert seen_sample_kwargs[0]["max_total_draws"] == compute_gc_max_total_draws(7, cfg=cfg)

    # Verify multi-GPU Pass-2 sharding dispatches to cuda:0 and cuda:1 after global gating!
    serve_p = REPO_ROOT / "scripts/v8_release/serve_v8_on_v7fix.py"
    s_spec = importlib.util.spec_from_file_location("_test_serve_p2sh", serve_p)
    assert s_spec is not None and s_spec.loader is not None
    serve_mod = importlib.util.module_from_spec(s_spec)
    sys.modules["_test_serve_p2sh"] = serve_mod
    s_spec.loader.exec_module(serve_mod)

    s1, _, _ = _make_synthetic_slots(qid=101, n_mem=3, n_hyp=1)
    s2, _, _ = _make_synthetic_slots(qid=102, n_mem=3, n_hyp=1)
    slots_df = pl.concat([s1, s2], how="vertical").drop(["formula", "s2"]).with_columns(
        prior=pl.lit(0.0, dtype=pl.Float64), f0=pl.lit(0.0, dtype=pl.Float64),
        q=pl.col("release"), s=pl.col("release"), m=pl.col("release"), a=pl.col("release"),
        n=pl.lit(3, dtype=pl.Int64), generated=pl.col("written"), sampled=pl.lit(False),
        w_rank=pl.when(pl.col("written")).then(pl.lit(1, dtype=pl.Int64)).otherwise(None),
        in_library=pl.lit(False), fwd6_lce_bilat=pl.col("fwd5_lce_bilat"), fwd45_tta_ll=pl.col("fwd5_lce_bilat"),
        e2e_score=pl.col("release"), e2e_v2_score=pl.col("release"), tc_rag=pl.col("release"),
        tc_v3_norag=pl.col("release"), e2e_p_absent=pl.lit(0.8, dtype=pl.Float64),
    )
    slots_p = tmp_path / "slot_fill.parquet"
    ranked_p = tmp_path / "ranked.parquet"
    queries_p = tmp_path / "queries.parquet"
    slots_df.write_parquet(slots_p)
    slots_df.filter(~pl.col("written")).select("qid", "ik14", pl.lit("C6H12O").alias("formula"), pl.col("release").alias("score")).write_parquet(ranked_p)
    pl.DataFrame({"qid": [101, 102], "spectra": [[0], [0]]}).write_parquet(queries_p)

    sf_src = REPO_ROOT / "data/kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json"
    if not sf_src.is_file():
        sf_src = REPO_ROOT.parents[1] / "data/kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json"
    pol = Top25DisplacementConfig(
        enabled=True, c1_enabled=False, pass2_enabled=True,
        c3_gate_bias=5.0, c3_gate_weights=(0.0, 0.0, 0.0, 0.0), c3_gate_min_prob=0.1, c3_gate_max_frac=1.0,
    )
    bundle = replace(load_bundle(REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json"), version="v14-sh-test", displacement_policy=pol)
    bundle_p = tmp_path / "b.json"
    save_artifact(bundle_p, bundle.to_dict())

    spawned: list[tuple[str, dict]] = []

    class _FakeWorkerProc:
        def __init__(self, cmd, env):
            spec_p = Path(cmd[cmd.index("--pass2-worker-spec") + 1])
            sp_obj = json.loads(spec_p.read_text(encoding="utf-8"))
            spawned.append((env["CUDA_VISIBLE_DEVICES"], sp_obj))
            sd = Path(sp_obj["out_dir"])
            pl.DataFrame(
                schema={
                    "qid": pl.Int64, "ik14": pl.String, "metric_key": pl.String, "smiles": pl.String,
                    "formula": pl.String, "source": pl.String, "fwd5_lce_bilat": pl.Float64,
                    "fh_gap": pl.Float64, "p2_phys_score": pl.Float64,
                }
            ).write_parquet(sd / "pass2_scored.parquet")
            (sd / "key_map.json").write_text("{}")
            (sd / "pass2_shard_telemetry.json").write_text(json.dumps({"shard_qids": sp_obj["shard_qids"]}))

        def wait(self, timeout=None):
            return 0

    from casmi.v8_unify.serve_pass2_v14 import LivePass2Artifacts

    with mock.patch.object(serve_mod.subprocess, "Popen", side_effect=lambda cmd, env=None: _FakeWorkerProc(cmd, env)):
        summary = serve_mod.run_v8_on_v7fix(
            slots_path=slots_p,
            ranked_path=ranked_p,
            bundle_json=bundle_p,
            slot_fill_weights_path=sf_src,
            out_dir=tmp_path / "sh_out",
            workers=2,
            queries_path=queries_p,
            query_store_dir=tmp_path / "qstore",
            pass2_artifacts=LivePass2Artifacts(gc_v2_ckpt=ckpt_p),
            exclude_keys_global={"EXCLGLOB000001"},
            per_qid_exclude_keys={101: {"EXCLQ101A00001", "EXCLQ101B00002"}},
            pass2_devices=["0", "1"],
        )
    assert [d for d, _ in spawned] == ["0", "1"]
    assert sorted(q for _, sp in spawned for q in sp["shard_qids"]) == [101, 102]
    assert summary["pass2_v14"]["sharded_devices"] == ["0", "1"]
    # Verify donor exclusions propagated intact into shard specs!
    sp_101 = next(sp for _, sp in spawned if 101 in sp["shard_qids"])
    assert sp_101["exclude_keys_global"] == ["EXCLGLOB000001"]
    assert set(sp_101["per_qid_exclude_keys"]["101"]) == {"EXCLQ101A00001", "EXCLQ101B00002"}


def test_p2_9_qids_json_never_gates_omitted_queries_into_pass2() -> None:
    """P2-9: Passing `active_qids` ensures omitted queries in `queries_df` are NEVER treated as empty-DB and gated into Pass-2."""
    from unittest import mock

    import torch

    from casmi.v8_unify.serve_pass2_v14 import LivePass2Artifacts, run_live_pass2_v14

    s1, b1, _ = _make_synthetic_slots(qid=1, n_mem=4, n_hyp=1)
    s2, b2, _ = _make_synthetic_slots(qid=2, n_mem=4, n_hyp=1)
    slots = pl.concat([s1, s2], how="vertical")
    base_sc = np.concatenate([b1, b2])
    # Full queries_df includes omitted queries 3 and 4!
    full_queries_df = pl.DataFrame({"qid": [1, 2, 3, 4], "spectra": [[0], [0], [0], [0]]})
    pol = Top25DisplacementConfig(
        enabled=True,
        c1_enabled=False,
        pass2_enabled=True,
        # Very high gate threshold so DB-present queries 1 & 2 are NOT gated; ONLY empty-DB would be gated!
        c3_gate_bias=-10.0,
        c3_gate_weights=(0.0, 0.0, 0.0, 0.0),
        c3_gate_min_prob=0.90,
        c3_gate_max_frac=0.40,
    )
    p2_df, _, _, tel = run_live_pass2_v14(
        slots=slots,
        base_scores=base_sc,
        u_member_scores=base_sc,
        c1_df=None,
        policy=pol,
        queries_df=full_queries_df,
        query_store=mock.MagicMock(),
        artifacts=LivePass2Artifacts(gc_v2_ckpt=Path("/tmp/nonexistent_gc.pt")),
        device=torch.device("cpu"),
        active_qids=[1, 2],
    )
    assert p2_df.is_empty()
    assert tel["skipped"] is True
    assert tel["gate"]["n_total"] == 2, f"Omitted queries leaked into gate universe: {tel['gate']}"
    assert tel["gate"]["n_empty_db"] == 0, f"Omitted queries treated as empty-DB: {tel['gate']}"
    assert tel["gate"]["n_gated"] == 0


def _make_fake_builder_repo(root: Path) -> Path:
    fake_repo = root / "repo"
    (fake_repo / "src/casmi/v8_unify").mkdir(parents=True)
    (fake_repo / "src/casmi/__init__.py").write_text("", encoding="utf-8")
    (fake_repo / "src/casmi/v8_unify/__init__.py").write_text("", encoding="utf-8")
    (fake_repo / "src/casmi/v8_unify/release_contract.py").write_text(
        (REPO_ROOT / "src/casmi/v8_unify/release_contract.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    for i in range(52):
        (fake_repo / f"src/casmi/m{i:02d}.py").write_text(f"V = {i}\n", encoding="utf-8")
    (fake_repo / "scripts/v8_release").mkdir(parents=True)
    (fake_repo / "scripts/v8_release/run_v8_stage.py").write_text("import casmi.m00\n", encoding="utf-8")
    (fake_repo / "scripts/v8_release/serve_v8_on_v7fix.py").write_text("import casmi.m01\n", encoding="utf-8")
    return fake_repo


def _make_complete_v14_builder_inputs(tmp_path: Path) -> dict[str, Path]:
    from casmi.v8_unify.release_contract import (
        DATA_ROOT_REQUIRED_RELPATHS,
        MODULAR_NP_BANK_REQUIRED_FILES,
        SPECGEN_DONOR_STORE_REQUIRED_FILES,
    )

    sf = tmp_path / "slot_fill.json"
    sf.write_text('{"weights": {}}\n', encoding="utf-8")
    out: dict[str, Path] = {"slot_fill_weights": sf}
    for nm in (
        "fwd45", "fwd5", "fwd6", "e2e_v2", "tc_v3", "c1", "gc_v2",
        "specuni_v29", "specembed_v3", "isorefine_v2", "specgen_v4",
        "specembed_v2", "specuni_trunk", "modular_np",
    ):
        p = tmp_path / f"{nm}.pt"
        p.write_bytes(f"ckpt-{nm}".encode())
        out[f"{nm}_ckpt"] = p

    lib_st = tmp_path / "lib_structures.parquet"
    lib_st.write_bytes(b"PAR1-lib")
    out["lib_open_structures"] = lib_st

    out["c1_corpus_dir"] = _write_valid_c1_corpus(tmp_path / "c1_corpus")

    se3_cache = tmp_path / "se3_cache"
    se3_cache.mkdir()
    (se3_cache / "meta.json").write_text(json.dumps({"ckpt_sha256": "a" * 64}), encoding="utf-8")
    (se3_cache / "keys.parquet").write_bytes(b"PAR1-keys")
    (se3_cache / "embeddings.npy").write_bytes(b"NPY-emb")
    out["specembed_v3_cache"] = se3_cache

    dist_cache = tmp_path / "dist_cache"
    dist_cache.mkdir()
    (dist_cache / "meta.json").write_text(json.dumps({"ckpt_sha256": "a" * 64}), encoding="utf-8")
    (dist_cache / "polarity_manifest.json").write_text(json.dumps({"polarity_manifest_sha256": "b" * 64}), encoding="utf-8")
    (dist_cache / "keys.parquet").write_bytes(b"PAR1-dkeys")
    for fn in ("embeddings.npy", "embeddings_pos.npy", "embeddings_neg.npy"):
        (dist_cache / fn).write_bytes(b"NPY-" + fn.encode())
    out["distill_se3_cache"] = dist_cache

    sg_store = tmp_path / "sg_store"
    sg_store.mkdir()
    for fn in SPECGEN_DONOR_STORE_REQUIRED_FILES:
        if fn == "meta.json":
            (sg_store / fn).write_text(
                json.dumps({"d_emb": 16, "n_donors": 4, "k_retrieve": 2}), encoding="utf-8"
            )
        else:
            (sg_store / fn).write_bytes(b"sg-" + fn.encode())
    out["specgen_donor_store"] = sg_store

    mn_bank = tmp_path / "mn_bank"
    mn_bank.mkdir()
    for fn in MODULAR_NP_BANK_REQUIRED_FILES:
        (mn_bank / fn).write_bytes(b"mn-" + fn.encode())
    out["modular_np_bank"] = mn_bank

    data_r = tmp_path / "data_root"
    for req_rel in DATA_ROOT_REQUIRED_RELPATHS:
        rp = data_r / req_rel
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_bytes(b"allowlisted-" + req_rel.encode())
    out["data_root"] = data_r
    return out


def _make_synthetic_v14_bundle_for_c1_corpus(tmp_path: Path, c1_structures: Path) -> Path:
    obj = json.loads((REPO_ROOT / "configs/v14_specworld_clean_issuer_bundle.json").read_text(encoding="utf-8"))
    obj["displacement_policy"]["c1_pinned_corpus"] = "synthetic_c1_corpus"
    obj["displacement_policy"]["c1_pinned_corpus_structures_sha256"] = _sha256_file_hex(c1_structures)
    obj["displacement_policy"]["c1_pinned_corpus_spectra_meta_sha256"] = _sha256_file_hex(
        c1_structures.parent / "spectra_store/meta.parquet"
    )
    obj["displacement_policy"]["c1_pinned_corpus_spectra_store_sha256"] = _spectra_store_sha256_map(
        c1_structures.parent
    )
    p = tmp_path / "v14_synthetic_bundle.json"
    p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return p


def test_r2_p0_build_kaggle_release_data_root_allowlist_and_forbidden_path_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R2-P0: `--data-root` uses an explicit runtime file allowlist and NEVER copies, hashes, or opens sealed H2/NIST
    files or symlinks pointing into them; forbidden logical or symlink-resolved paths fail closed BEFORE open()."""
    from casmi.v8_unify.release_contract import DATA_ROOT_REQUIRED_RELPATHS

    builder_p = REPO_ROOT / "scripts/v8_release/build_kaggle_release.py"
    b_spec = importlib.util.spec_from_file_location("_test_r2_p0_builder", builder_p)
    assert b_spec is not None and b_spec.loader is not None
    b_mod = importlib.util.module_from_spec(b_spec)
    sys.modules["_test_r2_p0_builder"] = b_mod
    b_spec.loader.exec_module(b_mod)

    fake_repo = _make_fake_builder_repo(tmp_path)
    inputs = _make_complete_v14_builder_inputs(tmp_path)
    data_r = inputs["data_root"]
    v14_bundle = _make_synthetic_v14_bundle_for_c1_corpus(tmp_path, inputs["c1_corpus_dir"] / "structures.parquet")

    # Plant forbidden sealed H2 file, forbidden NIST file, AND a non-allowlisted symlink into H2 inside --data-root!
    h2_secret = data_r / "splits/h2_frozen_20261127/secret.parquet"
    h2_secret.parent.mkdir(parents=True, exist_ok=True)
    h2_secret.write_bytes(b"SEALED-H2-SECRET-DO-NOT-TOUCH")
    nist_secret = data_r / "nist23/private.parquet"
    nist_secret.parent.mkdir(parents=True, exist_ok=True)
    nist_secret.write_bytes(b"NIST-SECRET-DO-NOT-TOUCH")
    unlisted_h2_link = data_r / "splits/evil_h2_link.parquet"
    unlisted_h2_link.symlink_to(h2_secret)

    # Intercept BOTH builtins.open AND Path.open to prove secret.parquet / nist23 are NEVER opened!
    import builtins

    opened_paths: list[str] = []
    orig_builtin_open = builtins.open
    orig_path_open = Path.open

    def _check_not_forbidden_open(file_arg: object) -> None:
        s = str(file_arg)
        opened_paths.append(s)
        if "h2_frozen" in s.lower() or "nist23" in s.lower() or "secret.parquet" in s.lower():
            raise AssertionError(f"FORBIDDEN FILE WAS OPENED: {s}")

    def _guarded_builtin_open(file, *args, **kwargs):
        _check_not_forbidden_open(file)
        return orig_builtin_open(file, *args, **kwargs)

    def _guarded_path_open(self: Path, *args, **kwargs):
        _check_not_forbidden_open(self)
        return orig_path_open(self, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _guarded_builtin_open)
    monkeypatch.setattr(Path, "open", _guarded_path_open)

    # 1. Clean allowlisted build MUST succeed while NEVER touching h2_frozen_20261127/secret.parquet or nist23!
    out_ok = tmp_path / "out_allowlisted"
    b_mod.stage_dataset(
        repo_root=fake_repo,
        bundle_json=v14_bundle,
        bundle_name="v14_specworld_clean_issuer",
        out_dir=out_ok,
        no_fwd40=True,
        fwd5_latent_ce=True,
        commit_stub=True,
        **inputs,
    )
    staged_data_files = sorted(
        p.relative_to(out_ok / "modular_data_root").as_posix()
        for p in (out_ok / "modular_data_root").rglob("*")
        if p.is_file()
    )
    assert staged_data_files == sorted(DATA_ROOT_REQUIRED_RELPATHS)
    manifest = json.loads((out_ok / "casmi-release.json").read_text(encoding="utf-8"))["files"]
    assert not any("h2_frozen" in k.lower() or "nist23" in k.lower() or "secret" in k.lower() for k in manifest)
    assert not any("h2_frozen" in s.lower() or "secret.parquet" in s.lower() for s in opened_paths)

    # 2. Symlink at an allowlisted path pointing into sealed H2 -> MUST fail closed BEFORE opening secret.parquet!
    allowlisted_q = data_r / "splits/queries.parquet"
    allowlisted_q.unlink()
    allowlisted_q.symlink_to(h2_secret)
    with pytest.raises(ValueError, match=r"forbidden (sealed H2|splits/h2)"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "out_symlink_h2",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )

    # 3. Symlink at an allowlisted path pointing to a non-allowlisted file inside data_root -> MUST fail closed (escapes allowlist)!
    non_allowlisted = data_r / "extra_unlisted.parquet"
    non_allowlisted.write_bytes(b"UNLISTED")
    allowlisted_q.unlink()
    allowlisted_q.symlink_to(non_allowlisted)
    with pytest.raises(ValueError, match="escapes explicit runtime allowlist"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "out_symlink_escape",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )

    # 3b. Symlink at an allowlisted path pointing into forbidden NIST -> MUST fail closed BEFORE open()!
    allowlisted_q.unlink()
    allowlisted_q.symlink_to(nist_secret)
    with pytest.raises(ValueError, match="forbidden NIST"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "out_symlink_nist",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )

    # 4. Forbidden symlink inside a bounded directory (`specgen_donor_store`) -> MUST fail closed BEFORE open()!
    allowlisted_q.unlink()
    allowlisted_q.write_bytes(b"clean-queries")
    (inputs["specgen_donor_store"] / "sneaky_link.parquet").symlink_to(h2_secret)
    with pytest.raises(ValueError, match=r"forbidden (sealed H2|splits/h2)"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "out_dir_symlink_h2",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )


def test_r2_p1_2_shared_v14_identity_and_formula_head_dir_rejected_in_build_stub_and_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-P1-2: Build, commit-stub preflight, and rerun entry share ONE typed v14 bundle identity check
    (rejecting legacy v13 identity) and ONE typed FormulaHead directory check (requiring a complete supported pair)."""
    import csv
    from unittest import mock

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r2_p1_2_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r2_p1_2_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    builder_p = REPO_ROOT / "scripts/v8_release/build_kaggle_release.py"
    b_spec = importlib.util.spec_from_file_location("_test_r2_p1_2_builder", builder_p)
    assert b_spec is not None and b_spec.loader is not None
    b_mod = importlib.util.module_from_spec(b_spec)
    sys.modules["_test_r2_p1_2_builder"] = b_mod
    b_spec.loader.exec_module(b_mod)

    def _write_manifest(bundle_root: Path) -> None:
        files: dict[str, dict[str, object]] = {}
        for f in sorted(bundle_root.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(bundle_root).as_posix()
            if rel in {"casmi-release.json", "dataset-metadata.json"}:
                continue
            files[rel] = {"bytes": f.stat().st_size, "sha256": _sha256_file_hex(f)}
        (bundle_root / "casmi-release.json").write_text(
            json.dumps({"format": "casmi-release-v1", "files": files}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _make_stub_env(
        base: Path,
        *,
        bundle_src: Path,
        header_version: str,
        custom_fh_files: dict[str, bytes] | None = None,
    ) -> dict[str, object]:
        comp = base / "comp"
        comp.mkdir(parents=True)
        raw_test = comp / "test.parquet"
        raw_test.write_bytes(b"PAR1-v14-visible-test")
        raw_sample = comp / "sample_submission.csv"
        with raw_sample.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["molecule_id", "smiles"])
            w.writerow(["MOL_1", "CCO"])
        t_sha = _sha256_file_hex(raw_test)
        s_sha = _sha256_file_hex(raw_sample)
        monkeypatch.setattr(l_mod, "VISIBLE_TEST_SHA256", t_sha)
        monkeypatch.setattr(l_mod, "VISIBLE_TEST_BYTES", raw_test.stat().st_size)
        monkeypatch.setattr(l_mod, "VISIBLE_SAMPLE_SHA256", s_sha)
        monkeypatch.setattr(l_mod, "VISIBLE_SAMPLE_BYTES", raw_sample.stat().st_size)
        monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
        monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)

        raw_assets = base / "casmi-assets"
        (raw_assets / "wheels").mkdir(parents=True)
        (raw_assets / "casmi-assets.json").write_text(json.dumps({"format": "v1"}))
        (raw_assets / "wheels/d-0.1-py3-none-any.whl").write_bytes(b"whl")
        _write_manifest(raw_assets)

        raw_overlay = base / "casmi-overlay"
        (raw_overlay / "src/casmi").mkdir(parents=True)
        (raw_overlay / "casmi-overlay.json").write_text(json.dumps({"mode": "ranker"}))

        raw_writer = base / "casmi-writer"
        (raw_writer / "src/casmi").mkdir(parents=True)
        (raw_writer / "casmi-writer.json").write_text(json.dumps({"arguments": {}}))
        (raw_writer / "w1.py").write_text("print('ok')\n")
        (raw_writer / "slot_fill.json").write_text('{"weights": {}}\n')
        _write_manifest(raw_writer)

        raw_rt = base / "casmi-torch-site"
        raw_rt.mkdir()
        (raw_rt / "site.tar").write_bytes(b"site")
        rt_marker = raw_rt / l_mod.RUNTIME
        rt_marker.write_text(json.dumps({"packages": {"torch": "2.6.0"}, "site": "site.tar"}))
        _write_manifest(raw_rt)

        raw_v7 = base / "casmi-package-v7"
        v7_files: dict[str, dict[str, object]] = {}
        for rel in (*l_mod.V7_NEEDED, l_mod.V7_FH_WRITER_RELPATH, *l_mod.V7_FH_INDEX_FILES):
            p = raw_v7 / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"v7-" + rel.encode())
            v7_files[rel] = {"bytes": p.stat().st_size, "sha256": _sha256_file_hex(p)}
        v7_marker = raw_v7 / l_mod.V7_PACKAGE
        v7_marker.write_text(json.dumps({"format": "casmi-c3-v7", "files": v7_files}))

        raw_v8 = base / "casmi-v14-release"
        (raw_v8 / "src/casmi/v8_unify").mkdir(parents=True)
        (raw_v8 / "src/casmi/__init__.py").write_text("")
        (raw_v8 / "src/casmi/v8_unify/release_contract.py").write_text(
            (REPO_ROOT / "src/casmi/v8_unify/release_contract.py").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (raw_v8 / "scripts/v8_release").mkdir(parents=True)
        (raw_v8 / "scripts/v8_release/run_v8_stage.py").write_text(
            (REPO_ROOT / "scripts/v8_release/run_v8_stage.py").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (raw_v8 / "scripts/v8_release/serve_v8_on_v7fix.py").write_text("print('serve')\n")
        (raw_v8 / "slot_fill.json").write_text('{"weights": {}}\n')
        for rel in (
            "fwd45/ema_fixed.pt", "fwd5/ema_best.pt", "fwd6b/ema_best.pt", "e2e_v2/best.pt",
            "tc_v3/ema_best.pt", "c1_v4/best.pt", "gc_v2/best.pt", "specuni_v29/ema_stage2b.pt",
            "specembed_v3/best.pt", "lib_open/structures.parquet", "specembed_v3_cache/meta.json",
            "specembed_v3_cache/keys.parquet", "specembed_v3_cache/embeddings.npy",
            "distill_se3_cache/meta.json", "distill_se3_cache/polarity_manifest.json",
            "distill_se3_cache/keys.parquet", "distill_se3_cache/embeddings.npy",
            "distill_se3_cache/embeddings_pos.npy", "distill_se3_cache/embeddings_neg.npy",
        ):
            p = raw_v8 / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"v14-" + rel.encode())
        _write_valid_c1_corpus(raw_v8 / "c1_corpus")
        b_obj = json.loads(bundle_src.read_text(encoding="utf-8"))
        if isinstance(b_obj.get("displacement_policy"), dict) and b_obj["displacement_policy"].get("enabled"):
            b_obj["displacement_policy"]["c1_pinned_corpus"] = "synthetic_c1_corpus"
            b_obj["displacement_policy"]["c1_pinned_corpus_structures_sha256"] = _sha256_file_hex(
                raw_v8 / "c1_corpus/structures.parquet"
            )
            b_obj["displacement_policy"]["c1_pinned_corpus_spectra_meta_sha256"] = _sha256_file_hex(
                raw_v8 / "c1_corpus/spectra_store/meta.parquet"
            )
            b_obj["displacement_policy"]["c1_pinned_corpus_spectra_store_sha256"] = _spectra_store_sha256_map(
                raw_v8 / "c1_corpus"
            )
        (raw_v8 / "model_bundle.json").write_text(json.dumps(b_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        hdr: dict[str, object] = {
            "format": "casmi-v8-release-delta-v1",
            "bundle_name": "v14_specworld_clean_issuer",
            "bundle_version": header_version,
            "bundle_sha256": _sha256_file_hex(raw_v8 / "model_bundle.json"),
            "bundle_relpath": "model_bundle.json",
            "slot_fill_weights_relpath": "slot_fill.json",
            "zero_nist": True,
            "zero_pc_sids": True,
            "no_fwd40": True,
            "fwd5_latent_ce": True,
            "c1_gate_exact_eligible": True,
            "fwd45_relpath": "fwd45/ema_fixed.pt",
            "fwd5_relpath": "fwd5/ema_best.pt",
            "fwd6_relpath": "fwd6b/ema_best.pt",
            "e2e_v2_relpath": "e2e_v2/best.pt",
            "tc_v3_relpath": "tc_v3/ema_best.pt",
            "c1_relpath": "c1_v4/best.pt",
            "c1_corpus_relpath": "c1_corpus",
            "gc_v2_relpath": "gc_v2/best.pt",
            "specuni_v29_relpath": "specuni_v29/ema_stage2b.pt",
            "specembed_v3_relpath": "specembed_v3/best.pt",
            "specembed_v3_cache_relpath": "specembed_v3_cache",
            "distill_se3_cache_relpath": "distill_se3_cache",
            "lib_open_structures_relpath": "lib_open/structures.parquet",
            "commit_stub": {"enabled": True, "test_sha256": t_sha, "sample_sha256": s_sha},
        }
        if custom_fh_files is not None:
            fh_dir = raw_v8 / "formula_head/index"
            fh_dir.mkdir(parents=True, exist_ok=True)
            for fn, payload in custom_fh_files.items():
                (fh_dir / fn).write_bytes(payload)
            hdr["fh_index_relpath"] = "formula_head/index"
        (raw_v8 / l_mod.V8_RELEASE).write_text(json.dumps(hdr, indent=2, sort_keys=True) + "\n")
        _write_manifest(raw_v8)
        return {
            "raw_test": raw_test,
            "raw_sample": raw_sample,
            "raw_assets": raw_assets,
            "raw_overlay": raw_overlay,
            "raw_writer": raw_writer,
            "raw_v8": raw_v8,
            "v8_header": hdr,
            "v7_marker": v7_marker,
            "runtime_marker": rt_marker,
            "out_dir": base / "working",
        }

    cpu_cuda = {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": []}
    v14_bundle = REPO_ROOT / "configs/v14_specworld_clean_issuer_bundle.json"
    v13_bundle = REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json"

    # 1. Valid v14 bundle passes commit-stub preflight cleanly
    env_ok = _make_stub_env(tmp_path / "ok", bundle_src=v14_bundle, header_version="v14-specworld-clean-issuer-v1")
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda):
        rec_ok = l_mod.run_commit_stub_preflight(**env_ok, stub_required=True)
    assert rec_ok is not None and rec_ok["stub_active"] is True

    # 2. Legacy v13 release identity MUST be rejected by commit-stub preflight AND rerun entry AND v14 build!
    env_v13 = _make_stub_env(tmp_path / "v13", bundle_src=v13_bundle, header_version="v13-v8contract-cleanlib-v1")
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match="expected v14 bundle version"
    ):
        l_mod.run_commit_stub_preflight(**env_v13, stub_required=True)
    with pytest.raises(ValueError, match="expected v14 bundle version"):
        l_mod.validate_v14_release_bundle(
            env_v13["raw_v8"], env_v13["v8_header"], v7_root=env_v13["v7_marker"].parent, context="rerun entry"
        )
    fake_repo = _make_fake_builder_repo(tmp_path / "bld")
    inputs = _make_complete_v14_builder_inputs(tmp_path / "bld")
    with pytest.raises(ValueError, match="expected v14 bundle version"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v13_bundle,
            bundle_name="v14_specworld_clean_issuer",
            dataset_slug="marvintmb/casmi-v14-specworld-clean-issuer",
            require_v14=True,
            out_dir=tmp_path / "bld/out_v13_reject",
            **inputs,
        )

    # 3. Custom FormulaHead index directory missing supported pair -> rejected by commit-stub, rerun entry, AND build!
    env_bad_fh = _make_stub_env(
        tmp_path / "bad_fh",
        bundle_src=v14_bundle,
        header_version="v14-specworld-clean-issuer-v1",
        custom_fh_files={"meta.json": b"{}", "group_mass.npy": b"half-pair-only"},
    )
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        FileNotFoundError, match="Formula index not found"
    ):
        l_mod.run_commit_stub_preflight(**env_bad_fh, stub_required=True)
    with pytest.raises(FileNotFoundError, match="Formula index not found"):
        l_mod.validate_v14_release_bundle(
            env_bad_fh["raw_v8"], env_bad_fh["v8_header"], v7_root=env_bad_fh["v7_marker"].parent, context="rerun entry"
        )
    bad_fh_dir = tmp_path / "bad_fh_dir"
    bad_fh_dir.mkdir()
    (bad_fh_dir / "meta.json").write_text("{}")
    v14_bld_bundle = _make_synthetic_v14_bundle_for_c1_corpus(tmp_path / "bld", inputs["c1_corpus_dir"] / "structures.parquet")
    with pytest.raises(FileNotFoundError, match="Formula index not found"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bld_bundle,
            bundle_name="v14_specworld_clean_issuer",
            fh_index_dir=bad_fh_dir,
            out_dir=tmp_path / "bld/out_bad_fh",
            **inputs,
        )

    # 4. Custom FormulaHead index with valid WriterPack pair (`f_mass.npy` + `f_formula.npy`) passes!
    env_wp_fh = _make_stub_env(
        tmp_path / "wp_fh",
        bundle_src=v14_bundle,
        header_version="v14-specworld-clean-issuer-v1",
        custom_fh_files={"f_mass.npy": b"mass-arr", "f_formula.npy": b"form-arr"},
    )
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda):
        rec_wp = l_mod.run_commit_stub_preflight(**env_wp_fh, stub_required=True)
    assert rec_wp is not None and rec_wp["stub_active"] is True


def test_r2_p1_3_c1_and_live_rag_donor_exclusions_and_pinned_c1_corpus_fail_closed(tmp_path: Path) -> None:
    """R2-P1-3: Global + per-query donor exclusions block donors BEFORE C1 pairing, BEFORE C1 scoring,
    and BEFORE live-library RAG donor selection; omitting a pinned C1 corpus (`library_open_v2`) fails closed."""
    import torch

    from casmi.isoformer.c1_bag_graph import (
        C1BagGraphConfig,
        C1BagGraphMatcher,
        score_candidate_pairs_bag_graph,
    )
    from casmi.isoformer.library_live import live_donors
    from casmi.v8_unify.serve_c1_matcher import build_live_c1_pairs, build_live_c1_store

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
            self.meta = pl.DataFrame(
                {
                    "mol_id": mol_ids,
                    "high_res": [True] * len(pmz),
                    "n_peaks": [8] * len(pmz),
                    "adduct_id": [0] * len(pmz),
                    "adduct": ["[M+H]+"] * len(pmz),
                    "mode": [1] * len(pmz),
                    "precursor_mz": pmz,
                    "lib": [lib_name] * len(pmz),
                }
            )

        def __len__(self) -> int:
            return len(self.precursor_mz)

    q_store = _FakeStore(tmp_path / "qstore", "enveda-np-examples", [0, 1], [301.1400, 301.1400])
    r_store = _FakeStore(tmp_path / "rstore", "gnps", [10, 11, 12], [301.1401, 301.1402, 301.1403])
    ref_structs = pl.DataFrame(
        {
            "mol_id": [10, 11, 12],
            "formula": ["C18H20O4", "C18H20O4", "C18H20O4"],
            "key": ["GLOBEXCL000001", "PERQEXCL000002", "CLEANKEY000003"],
            "metric_key": ["GLOBEXCL000001", "PERQEXCL000002", "CLEANKEY000003"],
        }
    )
    q_df = pl.DataFrame({"qid": [1, 2], "spectra": [[0], [1]]})
    cands = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2, 2],
            "ik14": ["GLOBEXCL000001", "PERQEXCL000002", "CLEANKEY000003"] * 2,
            "metric_key": ["GLOBEXCL000001", "PERQEXCL000002", "CLEANKEY000003"] * 2,
            "row": [0, 1, 2, 0, 1, 2],
        }
    )

    # 1. C1 pairing blocks globally excluded key everywhere AND per-qid excluded key strictly for qid=1!
    pairs, pstats = build_live_c1_pairs(
        cands,
        q_df,
        q_store,  # type: ignore[arg-type]
        r_store,  # type: ignore[arg-type]
        ref_structs,
        quarantine=False,
        exclude_keys={"GLOBEXCL000001"},
        per_qid_exclude_keys={1: {"PERQEXCL000002"}},
    )
    got_pairs = sorted((int(b), str(k)) for b, k in pairs.select("bag_id", "key").iter_rows())
    assert got_pairs == [(1, "CLEANKEY000003"), (2, "CLEANKEY000003"), (2, "PERQEXCL000002")]
    assert pstats["n_excluded_cands"] >= 3

    # 2. `score_candidate_pairs_bag_graph` and `build_live_c1_store` also enforce exclusions even on precomputed pairs!
    raw_pairs = pl.DataFrame(
        {
            "bag_id": [1, 1],
            "row": [0, 1],
            "key": ["GLOBEXCL000001", "PERQEXCL000002"],
            "query_row": [0, 0],
            "lib_row": [0, 1],
        }
    )
    tiny_c1 = C1BagGraphMatcher(C1BagGraphConfig(d_model=16, n_heads=2, n_grid_layers=1, n_comp_layers=1, p_max=8, s_q_max=2, s_r_max=2))
    scored_empty = score_candidate_pairs_bag_graph(
        raw_pairs,
        q_store,  # type: ignore[arg-type]
        r_store,  # type: ignore[arg-type]
        tiny_c1,
        torch.device("cpu"),
        use_fp16=False,
        exclude_keys={"GLOBEXCL000001"},
        per_qid_exclude_keys={1: {"PERQEXCL000002"}},
    )
    assert scored_empty.is_empty()
    c1_store, st_tel = build_live_c1_store(
        tmp_path / "unused_ckpt.pt",
        cands,
        q_df,
        q_store,  # type: ignore[arg-type]
        r_store,  # type: ignore[arg-type]
        ref_structs,
        torch.device("cpu"),
        precomputed_pairs=raw_pairs,
        exclude_keys={"GLOBEXCL000001"},
        per_qid_exclude_keys={1: {"PERQEXCL000002"}},
    )
    assert len(c1_store.keys) == 0 and st_tel["n_pairs"] == 0 and st_tel["n_excluded_precomputed_pairs"] == 2

    # 3. Live-library RAG `live_donors` applies global + per-qid exclusions BEFORE donor ranking & head(donor_width)!
    hits = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2, 2],
            "mol_id": [10, 11, 12, 10, 11, 12],
            "lib_row": [0, 1, 2, 0, 1, 2],
            "sim": [0.99, 0.95, 0.80, 0.99, 0.95, 0.80],
        }
    )
    don_df, don_rep = live_donors(
        q_df,
        q_df,
        hits,
        q_store,  # type: ignore[arg-type]
        r_store,  # type: ignore[arg-type]
        ref_structs,
        donor_width=4,
        quarantine=False,
        exclude_keys={"GLOBEXCL000001"},
        per_qid_exclude_keys={1: {"PERQEXCL000002"}},
    )
    got_donors = sorted((int(b), str(k)) for b, k in don_df.select("bag_id", "key").iter_rows())
    assert got_donors == [(1, "CLEANKEY000003"), (2, "CLEANKEY000003"), (2, "PERQEXCL000002")]
    assert don_rep["excluded_donor_rows"] == 3

    # 4. Omitting pinned C1 corpus (`library_open_v2`) FAILS CLOSED in BOTH `run_v8_stage.py` AND `serve_v8_on_v7fix.py`!
    stage_p = REPO_ROOT / "scripts/v8_release/run_v8_stage.py"
    st_spec = importlib.util.spec_from_file_location("_test_r2_p1_3_stage", stage_p)
    assert st_spec is not None and st_spec.loader is not None
    stage_mod = importlib.util.module_from_spec(st_spec)
    sys.modules["_test_r2_p1_3_stage"] = stage_mod
    st_spec.loader.exec_module(stage_mod)

    serve_p = REPO_ROOT / "scripts/v8_release/serve_v8_on_v7fix.py"
    sv_spec = importlib.util.spec_from_file_location("_test_r2_p1_3_serve", serve_p)
    assert sv_spec is not None and sv_spec.loader is not None
    serve_mod = importlib.util.module_from_spec(sv_spec)
    sys.modules["_test_r2_p1_3_serve"] = serve_mod
    sv_spec.loader.exec_module(serve_mod)

    v14_bundle_raw = json.loads((REPO_ROOT / "configs/v14_specworld_clean_issuer_bundle.json").read_text(encoding="utf-8"))
    stage_a_corp = tmp_path / "stage_a_corpus"
    (stage_a_corp / "spectra_store").mkdir(parents=True)
    (stage_a_corp / "structures.parquet").write_bytes(b"PAR1-stage-a")
    fake_c1_ckpt = tmp_path / "c1.pt"
    fake_c1_ckpt.write_bytes(b"c1")

    with pytest.raises(ValueError, match="pinned corpus 'library_open_v2'"):
        stage_mod.resolve_c1_corpus_dir(
            c1_ckpt=fake_c1_ckpt,
            c1_corpus_dir=None,
            stage_a_corpus_dir=stage_a_corp,
            c1_gate_exact_eligible=True,
            bundle_raw=v14_bundle_raw,
        )
    with pytest.raises(ValueError, match="pinned corpus 'library_open_v2'"):
        serve_mod._resolve_effective_c1_corpus_dir(
            c1_ckpt=fake_c1_ckpt,
            c1_corpus_dir=None,
            reference_root=stage_a_corp,
            pinned_corpus_name="library_open_v2",
        )
    # Missing files in an explicitly supplied pinned C1 corpus also fail closed!
    empty_c1_corp = tmp_path / "empty_c1_corp"
    empty_c1_corp.mkdir()
    with pytest.raises(FileNotFoundError, match="missing spectra_store or structures.parquet"):
        stage_mod.resolve_c1_corpus_dir(
            c1_ckpt=fake_c1_ckpt,
            c1_corpus_dir=empty_c1_corp,
            stage_a_corpus_dir=stage_a_corp,
            c1_gate_exact_eligible=True,
            bundle_raw=v14_bundle_raw,
        )
    # Verify serve_v8_on_v7fix.py forwards exclusions into BOTH C1 and build_live_library (including 2xT4 shards!)
    serve_src = serve_p.read_text(encoding="utf-8")
    assert "exclude_keys=exclude_keys_global" in serve_src
    assert "per_qid_exclude_keys=per_qid_exclude_keys" in serve_src


def test_r2_p1_4_processed_empty_query_obeys_bounded_fallback_while_dropped_query_fails_closed(tmp_path: Path) -> None:
    """R2-P1-4: A processed-empty query (0 valid nominees -> bounded CCO fallback) obeys the bounded fallback
    allowance and publishes cleanly, whereas an actual dropped/unprocessed query STILL fails closed!"""
    # 1. `issue_top25_from_scores(..., active_qids=...)` emits processed-empty queries explicitly with `smiles=[]`
    s1, b1, km1 = _make_synthetic_slots(qid=1, n_mem=3, n_hyp=1)
    s2, b2, km2 = _make_synthetic_slots(qid=2, n_mem=3, n_hyp=1)
    slots = pl.concat([s1, s2], how="vertical")
    scores = np.concatenate([b1, b2])
    issued, _ = issue_top25_from_scores(slots, scores, {**km1, **km2}, workers=1, active_qids=[1, 2, 3])
    assert issued["qid"].to_list() == [1, 2, 3]
    assert len(issued["smiles"][0]) > 0
    assert len(issued["smiles"][1]) > 0
    assert issued["smiles"][2].to_list() == []

    # 2. Load v14 launcher and test exact single-processed-empty-query receipt vs dropped-query receipt
    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r2_p1_4_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r2_p1_4_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    v8_work = tmp_path / "v8_work"
    (v8_work / "out").mkdir(parents=True)
    csv_lines = ["molecule_id,smiles"] + [f"MOL_{i},CCCO" for i in range(1, 10)] + ["MOL_10,CCO"]
    csv_bytes = ("\n".join(csv_lines) + "\n").encode("utf-8")
    (v8_work / "out/submission.csv").write_bytes(csv_bytes)
    csv_sha = _sha256_file_hex(v8_work / "out/submission.csv")
    bundle_sha = "a" * 64
    ledger = tmp_path / "ledger.jsonl"

    active_ids = list(range(1, 11))
    # Case A: Single processed-empty query (qid=10 ran through Stage-B with 0 valid nominees -> CCO fallback) -> PASSES!
    rec_processed_empty = {
        "format": "casmi-v8-stage-v1",
        "bundle_version": "v14-specworld-clean-issuer-v1",
        "bundle_sha256": bundle_sha,
        "wall_s": 12.0,
        "devices": "0,1",
        "active_queries": 10,
        "active_qids": active_ids,
        "slot_fill_queries": 9,
        "slot_fill_qids": list(range(1, 10)),
        "upstream_processed_qids": active_ids,
        "upstream_empty_qids": [10],
        "dropped_queries": 0,
        "dropped_qids": [],
        "processed_queries": 10,
        "processed_qids": active_ids,
        "nonempty_issued_queries": 9,
        "processed_empty_queries": 1,
        "processed_empty_qids": [10],
        "receipt": {
            "bundle_version": "v14-specworld-clean-issuer-v1",
            "bundle_sha256": bundle_sha,
            "nan_scores": 0,
            "active_queries": 10,
            "active_qids": active_ids,
            "upstream_processed_qids": active_ids,
            "upstream_empty_qids": [10],
            "dropped_queries": 0,
            "dropped_qids": [],
            "processed_queries": 10,
            "processed_qids": active_ids,
            "nonempty_issued_queries": 9,
            "processed_empty_queries": 1,
            "processed_empty_qids": [10],
            "queries": 10,
            "displacement_audit": {
                "policy_enabled": True,
                "n_queries": 10,
                "processed_empty_queries": 1,
                "upstream_processed_qids": active_ids,
                "upstream_empty_qids": [10],
                "mean_at_25": {"mem": 9.0},
                "rank1_rates": {"mem": 0.9},
                "old_writer_retention": {"top1": 1.0, "top25": 1.0},
            },
            "pass2_v14": {"gate": {"n_total": 10, "n_gated": 4}},
        },
        "submission": {
            "rows": 10,
            "const_cco_rows": 1,
            "duplicate_metric_keys": 0,
            "sha256": csv_sha,
            "bytes": len(csv_bytes),
        },
    }
    (v8_work / "v8_stage_receipt.json").write_text(json.dumps(rec_processed_empty), encoding="utf-8")
    out_ok = tmp_path / "pub_ok/submission.csv"
    pub = l_mod.validate_and_publish_stage_b(
        v8_work=v8_work,
        out=out_ok,
        ledger=ledger,
        rerun=True,
        expected_rows=10,
        expected_bundle_version="v14-specworld-clean-issuer-v1",
        expected_bundle_sha256=bundle_sha,
    )
    assert out_ok.is_file() and out_ok.read_bytes() == csv_bytes
    assert pub["processed_empty_qids"] == [10]

    # Case B: Actual DROPPED/UNPROCESSED query (qid=10 absent from upstream_processed_qids/processed_qids!) -> MUST FAIL CLOSED!
    rec_dropped = json.loads(json.dumps(rec_processed_empty))
    rec_dropped["upstream_processed_qids"] = list(range(1, 10))
    rec_dropped["upstream_empty_qids"] = []
    rec_dropped["processed_qids"] = list(range(1, 10))
    rec_dropped["processed_queries"] = 9
    rec_dropped["processed_empty_qids"] = []
    rec_dropped["processed_empty_queries"] = 0
    rec_dropped["receipt"]["upstream_processed_qids"] = list(range(1, 10))
    rec_dropped["receipt"]["upstream_empty_qids"] = []
    rec_dropped["receipt"]["processed_qids"] = list(range(1, 10))
    rec_dropped["receipt"]["processed_queries"] = 9
    rec_dropped["receipt"]["processed_empty_qids"] = []
    rec_dropped["receipt"]["processed_empty_queries"] = 0
    rec_dropped["receipt"]["queries"] = 9
    (v8_work / "v8_stage_receipt.json").write_text(json.dumps(rec_dropped), encoding="utf-8")
    out_dropped = tmp_path / "pub_dropped/submission.csv"
    with pytest.raises(RuntimeError, match="dropped.*active queries"):
        l_mod.validate_and_publish_stage_b(
            v8_work=v8_work,
            out=out_dropped,
            ledger=ledger,
            rerun=True,
            expected_rows=10,
            expected_bundle_version="v14-specworld-clean-issuer-v1",
            expected_bundle_sha256=bundle_sha,
        )
    assert not out_dropped.exists()

    # Case C: Too many processed-empty queries (6/10 > bounded cap max(5, ceil(0.05*10))=5) -> MUST FAIL CLOSED!
    rec_too_many = json.loads(json.dumps(rec_processed_empty))
    rec_too_many["upstream_empty_qids"] = [5, 6, 7, 8, 9, 10]
    rec_too_many["processed_empty_qids"] = [5, 6, 7, 8, 9, 10]
    rec_too_many["processed_empty_queries"] = 6
    rec_too_many["nonempty_issued_queries"] = 4
    rec_too_many["receipt"]["upstream_empty_qids"] = [5, 6, 7, 8, 9, 10]
    rec_too_many["receipt"]["processed_empty_qids"] = [5, 6, 7, 8, 9, 10]
    rec_too_many["receipt"]["processed_empty_queries"] = 6
    rec_too_many["receipt"]["nonempty_issued_queries"] = 4
    rec_too_many["submission"]["const_cco_rows"] = 6
    (v8_work / "v8_stage_receipt.json").write_text(json.dumps(rec_too_many), encoding="utf-8")
    out_too_many = tmp_path / "pub_too_many/submission.csv"
    with pytest.raises(RuntimeError, match="too many fallback/unissued queries"):
        l_mod.validate_and_publish_stage_b(
            v8_work=v8_work,
            out=out_too_many,
            ledger=ledger,
            rerun=True,
            expected_rows=10,
            expected_bundle_version="v14-specworld-clean-issuer-v1",
            expected_bundle_sha256=bundle_sha,
        )
    assert not out_too_many.exists()


def test_r2_p1_5_missing_incumbent_physics_never_authorizes_rank1_takeover() -> None:
    """R2-P1-5: Missing incumbent physics NEVER fabricates a +2.0 margin or authorizes Pass-2 Rank-1 takeover
    on a 25-member incumbent slate (both bayes & interleave modes, both all-missing and Rank-1-only-missing)."""
    rows = []
    sc = []
    km: dict[str, str] = {}
    for i in range(25):
        sm = _SMILES_POOL[i]
        ik = f"MEM25M{i:08d}"
        km[sm] = ik
        rows.append((90, ik, sm, "C6H12O", True, False, False, 5.0 - 0.1 * i, 5.0 - 0.1 * i, np.nan))
        sc.append(-0.3 - 0.2 * i)
    slots_25 = pl.DataFrame(
        rows,
        schema={
            "qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "formula": pl.String,
            "member": pl.Boolean, "hyp": pl.Boolean, "written": pl.Boolean,
            "release": pl.Float64, "s2": pl.Float64, "fwd5_lce_bilat": pl.Float64,
        },
        orient="row",
    )
    base_25 = np.asarray(sc, dtype=np.float64)
    p2_sm = _SMILES_POOL[26]
    km[p2_sm] = "P2TAKE00000001"
    p2_df = pl.DataFrame(
        {
            "qid": [90],
            "ik14": ["P2TAKE00000001"],
            "metric_key": ["P2TAKE00000001"],
            "smiles": [p2_sm],
            "formula": ["C6H12O"],
            "source": [SRC_GC_V2],
            "p2_phys_score": [3.5],
            "fh_gap": [0.0],
        }
    )

    for mode in ("bayes", "interleave"):
        pol = Top25DisplacementConfig(
            enabled=True,
            c1_enabled=False,
            pass2_enabled=True,
            p2_merge_mode=mode,
            p2_feature_names=("h1_vs_mmax_phys",),
            p2_bias=2.0,  # Very aggressive bias so ONLY the missing-physics guard can hold Rank 1!
            p2_weights=(1.5,),
            p2_insert_thresh=0.10,
            p2_rank1_thresh=0.10,
            p2_rank1_min_margin=0.25,
            p2_max_slots_db_present=5,
        )

        # Case A: phys_scores=None (entire 25-member incumbent slate missing physics) -> MUST NOT take over Rank 1!
        out_none, sc_none, km_none, aud_none = apply_top25_displacement_policy(
            slots_25, base_25, pol, pass2_cands=p2_df, phys_scores=None, key_map=km, workers=1
        )
        iss_none, _ = issue_top25_from_scores(out_none, sc_none, km_none, workers=1)
        assert km_none[iss_none["smiles"][0][0]] == "MEM25M00000000", f"mode={mode}: Pass-2 stole Rank 1 with phys_scores=None!"
        assert aud_none["pass2_displacements"]["rank1_entered"] == 0

        # Case B: all-NaN phys_scores on 25-member incumbent slate -> MUST NOT take over Rank 1!
        out_nan, sc_nan, km_nan, aud_nan = apply_top25_displacement_policy(
            slots_25, base_25, pol, pass2_cands=p2_df, phys_scores=np.full(25, np.nan), key_map=km, workers=1
        )
        iss_nan, _ = issue_top25_from_scores(out_nan, sc_nan, km_nan, workers=1)
        assert km_nan[iss_nan["smiles"][0][0]] == "MEM25M00000000", f"mode={mode}: Pass-2 stole Rank 1 with all-NaN phys!"
        assert aud_nan["pass2_displacements"]["rank1_entered"] == 0

        # Case C: ONLY Rank-1 incumbent has NaN physics while Ranks 2..25 have finite physics -> MUST NOT take over Rank 1!
        phys_r1_nan = np.zeros(25, dtype=np.float64)
        phys_r1_nan[0] = np.nan
        out_r1nan, sc_r1nan, km_r1nan, aud_r1nan = apply_top25_displacement_policy(
            slots_25, base_25, pol, pass2_cands=p2_df, phys_scores=phys_r1_nan, key_map=km, workers=1
        )
        iss_r1nan, _ = issue_top25_from_scores(out_r1nan, sc_r1nan, km_r1nan, workers=1)
        assert km_r1nan[iss_r1nan["smiles"][0][0]] == "MEM25M00000000", f"mode={mode}: Pass-2 stole Rank 1 with NaN Rank-1 phys!"
        assert aud_r1nan["pass2_displacements"]["rank1_entered"] == 0

        # Case D: Contrast — when BOTH Rank-1 incumbent AND challenger have finite comparable physics (0.5 vs 3.5) -> MAY take Rank 1!
        phys_valid = np.full(25, 0.5, dtype=np.float64)
        out_ok, sc_ok, km_ok, aud_ok = apply_top25_displacement_policy(
            slots_25, base_25, pol, pass2_cands=p2_df, phys_scores=phys_valid, key_map=km, workers=1
        )
        iss_ok, _ = issue_top25_from_scores(out_ok, sc_ok, km_ok, workers=1)
        assert km_ok[iss_ok["smiles"][0][0]] == "P2TAKE00000001", f"mode={mode}: Valid +3.0 margin should authorize Rank 1!"
        assert aud_ok["pass2_displacements"]["rank1_entered"] == 1




def test_r3_p0_src_tree_and_entry_script_symlinks_to_h2_rejected_before_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3-P0: Source-tree (`src/casmi`) and entry-script staging enforce `assert_safe_staging_path`
    on EVERY file BEFORE opening/copying, reject symlinks pointing to `splits/h2_frozen_20261127/secret.parquet`
    or `nist*`, and stage only allowed source extensions."""
    import builtins

    builder_p = REPO_ROOT / "scripts/v8_release/build_kaggle_release.py"
    b_spec = importlib.util.spec_from_file_location("_test_r3_p0_builder", builder_p)
    assert b_spec is not None and b_spec.loader is not None
    b_mod = importlib.util.module_from_spec(b_spec)
    sys.modules["_test_r3_p0_builder"] = b_mod
    b_spec.loader.exec_module(b_mod)

    fake_repo = _make_fake_builder_repo(tmp_path)
    inputs = _make_complete_v14_builder_inputs(tmp_path)
    v14_bundle = _make_synthetic_v14_bundle_for_c1_corpus(tmp_path, inputs["c1_corpus_dir"] / "structures.parquet")

    # Synthetic sealed H2 & NIST targets outside repo_root
    h2_secret = tmp_path / "external_data/splits/h2_frozen_20261127/secret.parquet"
    h2_secret.parent.mkdir(parents=True, exist_ok=True)
    h2_secret.write_bytes(b"SEALED-H2-SECRET-DO-NOT-OPEN")
    nist_secret = tmp_path / "external_data/nist23/private.parquet"
    nist_secret.parent.mkdir(parents=True, exist_ok=True)
    nist_secret.write_bytes(b"NIST-SECRET-DO-NOT-OPEN")

    # Intercept BOTH builtins.open and Path.open to prove forbidden files are NEVER opened!
    opened_paths: list[str] = []
    orig_builtin_open = builtins.open
    orig_path_open = Path.open

    def _guard(file_arg: object) -> None:
        s = str(file_arg)
        opened_paths.append(s)
        if "h2_frozen" in s.lower() or "nist23" in s.lower() or "secret.parquet" in s.lower():
            raise AssertionError(f"FORBIDDEN FILE WAS OPENED: {s}")

    monkeypatch.setattr(builtins, "open", lambda file, *a, **kw: (_guard(file), orig_builtin_open(file, *a, **kw))[1])
    monkeypatch.setattr(Path, "open", lambda self, *a, **kw: (_guard(self), orig_path_open(self, *a, **kw))[1])

    # 0. Non-source stray file in src/casmi/ is NOT staged while clean .py files ARE staged
    stray = fake_repo / "src/casmi/stray_blob.parquet"
    stray.write_bytes(b"STRAY-NOT-SOURCE")
    out_clean = tmp_path / "out_clean"
    b_mod.stage_dataset(
        repo_root=fake_repo,
        bundle_json=v14_bundle,
        bundle_name="v14_specworld_clean_issuer",
        out_dir=out_clean,
        no_fwd40=True,
        fwd5_latent_ce=True,
        commit_stub=True,
        **inputs,
    )
    assert not (out_clean / "src/casmi/stray_blob.parquet").exists()
    stray.unlink()

    # 1. Synthetic source-file `.py` symlink pointing to `splits/h2_frozen_20261127/secret.parquet` -> rejected BEFORE open!
    src_link = fake_repo / "src/casmi/evil_h2_leak.py"
    src_link.symlink_to(h2_secret)
    with pytest.raises(ValueError, match=r"forbidden (sealed H2|splits/h2)"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "out_src_h2_py",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )
    src_link.unlink()

    # 2. Non-`.py` symlink inside `src/casmi/` pointing to sealed H2 -> ALSO rejected BEFORE open!
    src_link_pq = fake_repo / "src/casmi/sneaky.parquet"
    src_link_pq.symlink_to(h2_secret)
    with pytest.raises(ValueError, match=r"forbidden (sealed H2|splits/h2)"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "out_src_h2_pq",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )
    src_link_pq.unlink()

    # 3. Symlink inside `src/casmi/` pointing to `nist23` -> rejected BEFORE open!
    src_link_nist = fake_repo / "src/casmi/evil_nist.py"
    src_link_nist.symlink_to(nist_secret)
    with pytest.raises(ValueError, match="forbidden NIST"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "out_src_nist",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )
    src_link_nist.unlink()

    # 4. Entry-script symlink (`scripts/v8_release/serve_v8_on_v7fix.py`) pointing to sealed H2 -> rejected BEFORE open!
    entry_p = fake_repo / "scripts/v8_release/serve_v8_on_v7fix.py"
    entry_p.unlink()
    entry_p.symlink_to(h2_secret)
    with pytest.raises(ValueError, match=r"forbidden (sealed H2|splits/h2)"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "out_entry_h2",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )
    assert not any("h2_frozen" in s.lower() or "nist23" in s.lower() or "secret.parquet" in s.lower() for s in opened_paths)


def test_r3_p1_2_c1_corpus_content_digest_pin_rejects_stage_a_layout_spoof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3-P1-2: Pinning `c1_pinned_corpus_structures_sha256` rejects a Stage-A-like fake corpus with
    identical filenames (`spectra_store` + `structures.parquet`) but wrong `structures.parquet` SHA-256
    across release_contract, build_kaggle_release, commit-stub preflight, run_v8_stage, and serve_v8_on_v7fix."""
    import csv
    from unittest import mock

    from casmi.v8_unify.release_contract import (
        LIBRARY_OPEN_V2_STRUCTURES_SHA256,
        validate_c1_corpus_dir,
    )

    real_v14_bundle = REPO_ROOT / "configs/v14_specworld_clean_issuer_bundle.json"
    real_v14_raw = json.loads(real_v14_bundle.read_text(encoding="utf-8"))
    assert real_v14_raw["displacement_policy"]["c1_pinned_corpus"] == "library_open_v2"
    assert (
        real_v14_raw["displacement_policy"]["c1_pinned_corpus_structures_sha256"]
        == LIBRARY_OPEN_V2_STRUCTURES_SHA256
    )
    loaded_v14 = load_bundle(real_v14_bundle)
    assert loaded_v14.displacement_policy is not None
    assert loaded_v14.displacement_policy.c1_pinned_corpus_structures_sha256 == LIBRARY_OPEN_V2_STRUCTURES_SHA256

    # Stage-A-like spoof corpus with complete valid SpectrumStore layout (`spectra_store/` + `structures.parquet`), wrong content!
    stage_a_spoof = _write_valid_c1_corpus(
        tmp_path / "stage_a_spoof_corpus",
        mol_ids=(100, 101),
        keys=("SPOOFKEY000001", "SPOOFKEY000002"),
    )

    # 1. release_contract.validate_c1_corpus_dir fails closed
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_c1_corpus_dir(
            stage_a_spoof,
            pinned_corpus_name="library_open_v2",
            context="test_contract",
        )

    # 2. build_kaggle_release.stage_dataset fails closed against real v14 bundle
    builder_p = REPO_ROOT / "scripts/v8_release/build_kaggle_release.py"
    b_spec = importlib.util.spec_from_file_location("_test_r3_p1_2_builder", builder_p)
    assert b_spec is not None and b_spec.loader is not None
    b_mod = importlib.util.module_from_spec(b_spec)
    sys.modules["_test_r3_p1_2_builder"] = b_mod
    b_spec.loader.exec_module(b_mod)

    fake_repo = _make_fake_builder_repo(tmp_path / "bld")
    inputs = _make_complete_v14_builder_inputs(tmp_path / "bld")
    inputs["c1_corpus_dir"] = stage_a_spoof
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=real_v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "bld/out_spoof",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )

    # 3. run_v8_stage.resolve_c1_corpus_dir & serve_v8_on_v7fix._resolve_effective_c1_corpus_dir fail closed
    stage_p = REPO_ROOT / "scripts/v8_release/run_v8_stage.py"
    st_spec = importlib.util.spec_from_file_location("_test_r3_p1_2_stage", stage_p)
    assert st_spec is not None and st_spec.loader is not None
    stage_mod = importlib.util.module_from_spec(st_spec)
    sys.modules["_test_r3_p1_2_stage"] = stage_mod
    st_spec.loader.exec_module(stage_mod)

    serve_p = REPO_ROOT / "scripts/v8_release/serve_v8_on_v7fix.py"
    sv_spec = importlib.util.spec_from_file_location("_test_r3_p1_2_serve", serve_p)
    assert sv_spec is not None and sv_spec.loader is not None
    serve_mod = importlib.util.module_from_spec(sv_spec)
    sys.modules["_test_r3_p1_2_serve"] = serve_mod
    sv_spec.loader.exec_module(serve_mod)

    fake_c1_ckpt = tmp_path / "c1.pt"
    fake_c1_ckpt.write_bytes(b"c1")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stage_mod.resolve_c1_corpus_dir(
            c1_ckpt=fake_c1_ckpt,
            c1_corpus_dir=stage_a_spoof,
            stage_a_corpus_dir=stage_a_spoof,
            c1_gate_exact_eligible=True,
            bundle_raw=real_v14_raw,
        )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        serve_mod._resolve_effective_c1_corpus_dir(
            c1_ckpt=fake_c1_ckpt,
            c1_corpus_dir=stage_a_spoof,
            reference_root=stage_a_spoof,
            pinned_corpus_name="library_open_v2",
            expected_structures_sha256=LIBRARY_OPEN_V2_STRUCTURES_SHA256,
        )

    # 4. commit-stub preflight & rerun entry fail closed on spoofed C1 corpus
    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r3_p1_2_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r3_p1_2_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    comp = tmp_path / "stub/comp"
    comp.mkdir(parents=True)
    raw_test = comp / "test.parquet"
    raw_test.write_bytes(b"PAR1-v14-vis")
    raw_sample = comp / "sample_submission.csv"
    with raw_sample.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["M1", "CCO"])
    t_sha = _sha256_file_hex(raw_test)
    s_sha = _sha256_file_hex(raw_sample)
    monkeypatch.setattr(l_mod, "VISIBLE_TEST_SHA256", t_sha)
    monkeypatch.setattr(l_mod, "VISIBLE_TEST_BYTES", raw_test.stat().st_size)
    monkeypatch.setattr(l_mod, "VISIBLE_SAMPLE_SHA256", s_sha)
    monkeypatch.setattr(l_mod, "VISIBLE_SAMPLE_BYTES", raw_sample.stat().st_size)
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)

    def _mk_man(root: Path) -> None:
        files = {
            f.relative_to(root).as_posix(): {"bytes": f.stat().st_size, "sha256": _sha256_file_hex(f)}
            for f in sorted(root.rglob("*"))
            if f.is_file() and f.relative_to(root).as_posix() not in {"casmi-release.json", "dataset-metadata.json"}
        }
        (root / "casmi-release.json").write_text(json.dumps({"files": files}), encoding="utf-8")

    raw_assets = tmp_path / "stub/assets"
    (raw_assets / "wheels").mkdir(parents=True)
    (raw_assets / "casmi-assets.json").write_text("{}")
    (raw_assets / "wheels/d-0.1-py3-none-any.whl").write_bytes(b"whl")
    raw_overlay = tmp_path / "stub/overlay"
    (raw_overlay / "src/casmi").mkdir(parents=True)
    (raw_overlay / "casmi-overlay.json").write_text(json.dumps({"mode": "ranker"}))
    raw_writer = tmp_path / "stub/writer"
    (raw_writer / "src/casmi").mkdir(parents=True)
    (raw_writer / "casmi-writer.json").write_text(json.dumps({"arguments": {}}))
    (raw_writer / "w1.py").write_text("print('ok')\n")
    (raw_writer / "slot_fill.json").write_text('{"weights": {}}\n')
    _mk_man(raw_writer)
    raw_rt = tmp_path / "stub/rt"
    raw_rt.mkdir()
    (raw_rt / "site.tar").write_bytes(b"site")
    rt_marker = raw_rt / l_mod.RUNTIME
    rt_marker.write_text(json.dumps({"packages": {"torch": "2.6.0"}, "site": "site.tar"}))
    _mk_man(raw_rt)
    raw_v7 = tmp_path / "stub/v7"
    v7_files = {}
    for rel in (*l_mod.V7_NEEDED, l_mod.V7_FH_WRITER_RELPATH, *l_mod.V7_FH_INDEX_FILES):
        p = raw_v7 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"v7-" + rel.encode())
        v7_files[rel] = {"bytes": p.stat().st_size, "sha256": _sha256_file_hex(p)}
    v7_marker = raw_v7 / l_mod.V7_PACKAGE
    v7_marker.write_text(json.dumps({"files": v7_files}))

    raw_v8 = tmp_path / "stub/v8"
    (raw_v8 / "src/casmi/v8_unify").mkdir(parents=True)
    (raw_v8 / "src/casmi/v8_unify/release_contract.py").write_text(
        (REPO_ROOT / "src/casmi/v8_unify/release_contract.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (raw_v8 / "scripts/v8_release").mkdir(parents=True)
    (raw_v8 / "scripts/v8_release/run_v8_stage.py").write_text(
        (REPO_ROOT / "scripts/v8_release/run_v8_stage.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (raw_v8 / "scripts/v8_release/serve_v8_on_v7fix.py").write_text("print('ok')\n")
    (raw_v8 / "model_bundle.json").write_text(real_v14_bundle.read_text(encoding="utf-8"), encoding="utf-8")
    (raw_v8 / "slot_fill.json").write_text('{"weights": {}}\n')
    for rel in (
        "fwd45/ema_fixed.pt", "fwd5/ema_best.pt", "fwd6b/ema_best.pt", "e2e_v2/best.pt",
        "tc_v3/ema_best.pt", "c1_v4/best.pt", "gc_v2/best.pt", "specuni_v29/ema_stage2b.pt",
        "specembed_v3/best.pt", "lib_open/structures.parquet", "specembed_v3_cache/meta.json",
        "specembed_v3_cache/keys.parquet", "specembed_v3_cache/embeddings.npy",
        "distill_se3_cache/meta.json", "distill_se3_cache/polarity_manifest.json",
        "distill_se3_cache/keys.parquet", "distill_se3_cache/embeddings.npy",
        "distill_se3_cache/embeddings_pos.npy", "distill_se3_cache/embeddings_neg.npy",
    ):
        p = raw_v8 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"spoof-" + rel.encode())
    _write_valid_c1_corpus(
        raw_v8 / "c1_corpus",
        mol_ids=(200, 201),
        keys=("SPOOFSTUB00001", "SPOOFSTUB00002"),
    )
    hdr = {
        "format": "casmi-v8-release-delta-v1",
        "bundle_name": "v14_specworld_clean_issuer",
        "bundle_version": "v14-specworld-clean-issuer-v1",
        "bundle_sha256": _sha256_file_hex(raw_v8 / "model_bundle.json"),
        "bundle_relpath": "model_bundle.json",
        "slot_fill_weights_relpath": "slot_fill.json",
        "zero_nist": True,
        "zero_pc_sids": True,
        "no_fwd40": True,
        "fwd5_latent_ce": True,
        "c1_gate_exact_eligible": True,
        "fwd45_relpath": "fwd45/ema_fixed.pt",
        "fwd5_relpath": "fwd5/ema_best.pt",
        "fwd6_relpath": "fwd6b/ema_best.pt",
        "e2e_v2_relpath": "e2e_v2/best.pt",
        "tc_v3_relpath": "tc_v3/ema_best.pt",
        "c1_relpath": "c1_v4/best.pt",
        "c1_corpus_relpath": "c1_corpus",
        "gc_v2_relpath": "gc_v2/best.pt",
        "specuni_v29_relpath": "specuni_v29/ema_stage2b.pt",
        "specembed_v3_relpath": "specembed_v3/best.pt",
        "specembed_v3_cache_relpath": "specembed_v3_cache",
        "distill_se3_cache_relpath": "distill_se3_cache",
        "lib_open_structures_relpath": "lib_open/structures.parquet",
        "commit_stub": {"enabled": True, "test_sha256": t_sha, "sample_sha256": s_sha},
    }
    (raw_v8 / l_mod.V8_RELEASE).write_text(json.dumps(hdr))
    _mk_man(raw_v8)
    cpu_cuda = {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": []}
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match="SHA-256 mismatch"
    ):
        l_mod.run_commit_stub_preflight(
            raw_test=raw_test,
            raw_sample=raw_sample,
            raw_assets=raw_assets,
            raw_overlay=raw_overlay,
            raw_writer=raw_writer,
            raw_v8=raw_v8,
            v8_header=hdr,
            v7_marker=v7_marker,
            runtime_marker=rt_marker,
            out_dir=tmp_path / "stub/work",
            stub_required=True,
        )


def test_r3_p1_3_incomplete_specgen_and_modular_np_banks_fail_closed_in_build_and_stub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3-P1-3: A nonempty SpecGen donor store or Modular NP bank missing ANY required runtime array
    fails closed in BOTH `build_kaggle_release.py` AND commit-stub / rerun entry preflight."""
    import csv
    from unittest import mock

    from casmi.v8_unify.release_contract import (
        DATA_ROOT_REQUIRED_RELPATHS,
        MODULAR_NP_BANK_REQUIRED_FILES,
        SPECGEN_DONOR_STORE_REQUIRED_FILES,
    )

    builder_p = REPO_ROOT / "scripts/v8_release/build_kaggle_release.py"
    b_spec = importlib.util.spec_from_file_location("_test_r3_p1_3_builder", builder_p)
    assert b_spec is not None and b_spec.loader is not None
    b_mod = importlib.util.module_from_spec(b_spec)
    sys.modules["_test_r3_p1_3_builder"] = b_mod
    b_spec.loader.exec_module(b_mod)

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r3_p1_3_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r3_p1_3_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    fake_repo = _make_fake_builder_repo(tmp_path / "bld")
    inputs = _make_complete_v14_builder_inputs(tmp_path / "bld")
    v14_bundle = _make_synthetic_v14_bundle_for_c1_corpus(
        tmp_path / "bld", inputs["c1_corpus_dir"] / "structures.parquet"
    )

    # 1a. Build: nonempty SpecGen donor store missing `donor_emb.npy` -> FAILS CLOSED!
    bad_sg = tmp_path / "bld/bad_sg_store"
    bad_sg.mkdir()
    for fn in SPECGEN_DONOR_STORE_REQUIRED_FILES:
        if fn == "donor_emb.npy":
            continue
        if fn == "meta.json":
            (bad_sg / fn).write_text(json.dumps({"d_emb": 16, "n_donors": 4, "k_retrieve": 2}))
        else:
            (bad_sg / fn).write_bytes(b"sg-" + fn.encode())
    with pytest.raises(FileNotFoundError, match=r"SpecGen donor store.*donor_emb\.npy"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "bld/out_bad_sg",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **{**inputs, "specgen_donor_store": bad_sg},
        )

    # 1b. Build: nonempty Modular NP bank missing `embeddings_fp16.npy` -> FAILS CLOSED!
    bad_mn = tmp_path / "bld/bad_mn_bank"
    bad_mn.mkdir()
    for fn in MODULAR_NP_BANK_REQUIRED_FILES:
        if fn == "embeddings_fp16.npy":
            continue
        (bad_mn / fn).write_bytes(b"mn-" + fn.encode())
    with pytest.raises(FileNotFoundError, match=r"Modular NP donor bank.*embeddings_fp16\.npy"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "bld/out_bad_mn",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **{**inputs, "modular_np_bank": bad_mn},
        )

    # 2. Stage a COMPLETE valid v14 bundle, then delete 1 required runtime array from each bank
    #    and prove commit-stub preflight AND rerun entry BOTH fail closed!
    staged_ok = tmp_path / "bld/out_complete"
    b_mod.stage_dataset(
        repo_root=fake_repo,
        bundle_json=v14_bundle,
        bundle_name="v14_specworld_clean_issuer",
        out_dir=staged_ok,
        no_fwd40=True,
        fwd5_latent_ce=True,
        commit_stub=True,
        **inputs,
    )
    # Build minimal companion Kaggle stub bundles
    stub_base = tmp_path / "stub"
    comp = stub_base / "comp"
    comp.mkdir(parents=True)
    raw_test = comp / "test.parquet"
    raw_test.write_bytes(b"PAR1-r3-p1-3-test")
    raw_sample = comp / "sample_submission.csv"
    with raw_sample.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["M1", "CCO"])
    t_sha = _sha256_file_hex(raw_test)
    s_sha = _sha256_file_hex(raw_sample)
    monkeypatch.setattr(l_mod, "VISIBLE_TEST_SHA256", t_sha)
    monkeypatch.setattr(l_mod, "VISIBLE_TEST_BYTES", raw_test.stat().st_size)
    monkeypatch.setattr(l_mod, "VISIBLE_SAMPLE_SHA256", s_sha)
    monkeypatch.setattr(l_mod, "VISIBLE_SAMPLE_BYTES", raw_sample.stat().st_size)
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)

    def _mk_man(root: Path) -> None:
        files = {
            f.relative_to(root).as_posix(): {"bytes": f.stat().st_size, "sha256": _sha256_file_hex(f)}
            for f in sorted(root.rglob("*"))
            if f.is_file() and f.relative_to(root).as_posix() not in {"casmi-release.json", "dataset-metadata.json"}
        }
        (root / "casmi-release.json").write_text(json.dumps({"files": files}), encoding="utf-8")

    raw_assets = stub_base / "assets"
    (raw_assets / "wheels").mkdir(parents=True)
    (raw_assets / "casmi-assets.json").write_text("{}")
    (raw_assets / "wheels/d-0.1-py3-none-any.whl").write_bytes(b"whl")
    raw_overlay = stub_base / "overlay"
    (raw_overlay / "src/casmi").mkdir(parents=True)
    (raw_overlay / "casmi-overlay.json").write_text(json.dumps({"mode": "ranker"}))
    raw_writer = stub_base / "writer"
    (raw_writer / "src/casmi").mkdir(parents=True)
    (raw_writer / "casmi-writer.json").write_text(json.dumps({"arguments": {}}))
    (raw_writer / "w1.py").write_text("print('ok')\n")
    (raw_writer / "slot_fill.json").write_text('{"weights": {}}\n')
    _mk_man(raw_writer)
    raw_rt = stub_base / "rt"
    raw_rt.mkdir()
    (raw_rt / "site.tar").write_bytes(b"site")
    rt_marker = raw_rt / l_mod.RUNTIME
    rt_marker.write_text(json.dumps({"packages": {"torch": "2.6.0"}, "site": "site.tar"}))
    _mk_man(raw_rt)
    raw_v7 = stub_base / "v7"
    v7_files = {}
    for rel in (*l_mod.V7_NEEDED, l_mod.V7_FH_WRITER_RELPATH, *l_mod.V7_FH_INDEX_FILES):
        p = raw_v7 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"v7-" + rel.encode())
        v7_files[rel] = {"bytes": p.stat().st_size, "sha256": _sha256_file_hex(p)}
    v7_marker = raw_v7 / l_mod.V7_PACKAGE
    v7_marker.write_text(json.dumps({"files": v7_files}))

    # Patch staged run_v8_stage.py to real script + commit_stub pins so preflight exercises the bank checks
    (staged_ok / "scripts/v8_release/run_v8_stage.py").write_text(
        (REPO_ROOT / "scripts/v8_release/run_v8_stage.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    hdr = json.loads((staged_ok / l_mod.V8_RELEASE).read_text(encoding="utf-8"))
    hdr["commit_stub"] = {"enabled": True, "test_sha256": t_sha, "sample_sha256": s_sha}
    (staged_ok / l_mod.V8_RELEASE).write_text(json.dumps(hdr), encoding="utf-8")
    _mk_man(staged_ok)
    assert all((staged_ok / "modular_data_root" / r).is_file() for r in DATA_ROOT_REQUIRED_RELPATHS)
    cpu_cuda = {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": []}

    # Complete staged bundle passes commit-stub preflight cleanly
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda):
        rec_ok = l_mod.run_commit_stub_preflight(
            raw_test=raw_test,
            raw_sample=raw_sample,
            raw_assets=raw_assets,
            raw_overlay=raw_overlay,
            raw_writer=raw_writer,
            raw_v8=staged_ok,
            v8_header=hdr,
            v7_marker=v7_marker,
            runtime_marker=rt_marker,
            out_dir=stub_base / "work_ok",
            stub_required=True,
        )
    assert rec_ok is not None and rec_ok["stub_active"] is True

    # 2a. Remove 1 required runtime array from staged SpecGen donor store (still nonempty!) -> BOTH stub & rerun fail closed!
    saved_sg_emb = (staged_ok / "specgen_donor_store/donor_emb.npy").read_bytes()
    (staged_ok / "specgen_donor_store/donor_emb.npy").unlink()
    _mk_man(staged_ok)
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        FileNotFoundError, match=r"SpecGen donor store.*donor_emb\.npy"
    ):
        l_mod.run_commit_stub_preflight(
            raw_test=raw_test,
            raw_sample=raw_sample,
            raw_assets=raw_assets,
            raw_overlay=raw_overlay,
            raw_writer=raw_writer,
            raw_v8=staged_ok,
            v8_header=hdr,
            v7_marker=v7_marker,
            runtime_marker=rt_marker,
            out_dir=stub_base / "work_bad_sg",
            stub_required=True,
        )
    with pytest.raises(FileNotFoundError, match=r"SpecGen donor store.*donor_emb\.npy"):
        l_mod.validate_v14_release_bundle(staged_ok, hdr, v7_root=raw_v7, context="rerun entry")
    (staged_ok / "specgen_donor_store/donor_emb.npy").write_bytes(saved_sg_emb)

    # 2b. Remove 1 required runtime array from staged Modular NP bank (still nonempty!) -> BOTH stub & rerun fail closed!
    (staged_ok / "modular_np_bank/embeddings_fp16.npy").unlink()
    _mk_man(staged_ok)
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        FileNotFoundError, match=r"Modular NP donor bank.*embeddings_fp16\.npy"
    ):
        l_mod.run_commit_stub_preflight(
            raw_test=raw_test,
            raw_sample=raw_sample,
            raw_assets=raw_assets,
            raw_overlay=raw_overlay,
            raw_writer=raw_writer,
            raw_v8=staged_ok,
            v8_header=hdr,
            v7_marker=v7_marker,
            runtime_marker=rt_marker,
            out_dir=stub_base / "work_bad_mn",
            stub_required=True,
        )
    with pytest.raises(FileNotFoundError, match=r"Modular NP donor bank.*embeddings_fp16\.npy"):
        l_mod.validate_v14_release_bundle(staged_ok, hdr, v7_root=raw_v7, context="rerun entry")


def test_r3_p1_4_upstream_dropped_query_fails_closed_even_after_issue_top25_padding(tmp_path: Path) -> None:
    """R3-P1-4: An upstream-dropped query NEVER masquerades as processed-empty even after
    `issue_top25_from_scores` runs, while a genuinely upstream-processed-empty query obeys the bounded fallback."""
    # 1. `issue_top25_from_scores` with `upstream_processed_qids` refuses to pad dropped query 3
    s1, b1, km1 = _make_synthetic_slots(qid=1, n_mem=3, n_hyp=1)
    s2, b2, km2 = _make_synthetic_slots(qid=2, n_mem=3, n_hyp=1)
    slots = pl.concat([s1, s2], how="vertical")
    scores = np.concatenate([b1, b2])
    issued_strict, _ = issue_top25_from_scores(
        slots, scores, {**km1, **km2}, workers=1, active_qids=[1, 2, 3], upstream_processed_qids=[1, 2]
    )
    assert issued_strict["qid"].to_list() == [1, 2]

    # Even if `issue_top25_from_scores` IS called with `active_qids=[1, 2, 3]` (which pads qid=3 to `[]`),
    # `validate_and_publish_stage_b` MUST STILL FAIL CLOSED when `upstream_processed_qids=[1, 2]`!
    issued_padded, _ = issue_top25_from_scores(
        slots, scores, {**km1, **km2}, workers=1, active_qids=[1, 2, 3]
    )
    assert issued_padded["qid"].to_list() == [1, 2, 3]
    assert issued_padded["smiles"][2].to_list() == []

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r3_p1_4_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r3_p1_4_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    v8_work = tmp_path / "v8_work"
    (v8_work / "out").mkdir(parents=True)
    csv_bytes = b"molecule_id,smiles\nMOL_1,CCCO\nMOL_2,CCCCO\nMOL_3,CCO\n"
    (v8_work / "out/submission.csv").write_bytes(csv_bytes)
    csv_sha = _sha256_file_hex(v8_work / "out/submission.csv")
    bundle_sha = "c" * 64
    ledger = tmp_path / "ledger.jsonl"

    # Case A: Padded `processed_qids=[1, 2, 3]` & `processed_empty_qids=[3]`, BUT qid=3 was dropped upstream
    # (`upstream_processed_qids=[1, 2]`) -> MUST FAIL CLOSED as upstream-dropped query!
    rec_masquerade = {
        "format": "casmi-v8-stage-v1",
        "bundle_version": "v14-specworld-clean-issuer-v1",
        "bundle_sha256": bundle_sha,
        "wall_s": 5.0,
        "devices": "0,1",
        "active_queries": 3,
        "active_qids": [1, 2, 3],
        "slot_fill_queries": 2,
        "slot_fill_qids": [1, 2],
        "upstream_processed_qids": [1, 2],
        "upstream_empty_qids": [],
        "processed_queries": 3,
        "processed_qids": [1, 2, 3],
        "nonempty_issued_queries": 2,
        "processed_empty_queries": 1,
        "processed_empty_qids": [3],
        "receipt": {
            "bundle_version": "v14-specworld-clean-issuer-v1",
            "bundle_sha256": bundle_sha,
            "nan_scores": 0,
            "active_queries": 3,
            "active_qids": [1, 2, 3],
            "upstream_processed_qids": [1, 2],
            "upstream_empty_qids": [],
            "processed_queries": 3,
            "processed_qids": [1, 2, 3],
            "nonempty_issued_queries": 2,
            "processed_empty_queries": 1,
            "processed_empty_qids": [3],
            "queries": 3,
            "displacement_audit": {
                "policy_enabled": True,
                "n_queries": 2,
                "upstream_processed_qids": [1, 2],
                "upstream_empty_qids": [],
                "mean_at_25": {"mem": 2.0},
                "rank1_rates": {"mem": 1.0},
                "old_writer_retention": {"top1": 1.0, "top25": 1.0},
            },
            "pass2_v14": {"gate": {"n_total": 3, "n_gated": 1}},
        },
        "submission": {
            "rows": 3,
            "const_cco_rows": 1,
            "duplicate_metric_keys": 0,
            "sha256": csv_sha,
            "bytes": len(csv_bytes),
        },
    }
    (v8_work / "v8_stage_receipt.json").write_text(json.dumps(rec_masquerade), encoding="utf-8")
    out_drop = tmp_path / "pub_drop/submission.csv"
    with pytest.raises(RuntimeError, match="upstream-dropped active queries"):
        l_mod.validate_and_publish_stage_b(
            v8_work=v8_work,
            out=out_drop,
            ledger=ledger,
            rerun=True,
            expected_rows=3,
            expected_bundle_version="v14-specworld-clean-issuer-v1",
            expected_bundle_sha256=bundle_sha,
        )
    assert not out_drop.exists()

    # Case B: End-to-end `serve_v8_on_v7fix.run_v8_on_v7fix` with active_qids=[42, 99] where qid=99 was
    # dropped upstream (absent from slots, no Pass-2 ran on it) -> receipt records dropped_qids=[99], NEVER processed-empty!
    serve_p = REPO_ROOT / "scripts/v8_release/serve_v8_on_v7fix.py"
    sv_spec = importlib.util.spec_from_file_location("_test_r3_p1_4_serve", serve_p)
    assert sv_spec is not None and sv_spec.loader is not None
    serve_mod = importlib.util.module_from_spec(sv_spec)
    sys.modules["_test_r3_p1_4_serve"] = serve_mod
    sv_spec.loader.exec_module(serve_mod)

    sl_42, _, _ = _make_synthetic_slots(qid=42, n_mem=4, n_hyp=1)
    sl_42 = sl_42.drop(["formula", "s2"]).with_columns(
        prior=pl.lit(0.0, dtype=pl.Float64), f0=pl.lit(0.0, dtype=pl.Float64),
        q=pl.col("release"), s=pl.col("release"), m=pl.col("release"), a=pl.col("release"),
        n=pl.lit(4, dtype=pl.Int64), generated=pl.col("written"), sampled=pl.lit(False),
        w_rank=pl.when(pl.col("written")).then(pl.lit(1, dtype=pl.Int64)).otherwise(None),
        in_library=pl.lit(False), fwd6_lce_bilat=pl.col("fwd5_lce_bilat"), fwd45_tta_ll=pl.col("fwd5_lce_bilat"),
        e2e_score=pl.col("release"), e2e_v2_score=pl.col("release"), tc_rag=pl.col("release"),
        tc_v3_norag=pl.col("release"), e2e_p_absent=pl.lit(0.5, dtype=pl.Float64),
    )
    slots_p = tmp_path / "e2e_slots.parquet"
    ranked_p = tmp_path / "e2e_ranked.parquet"
    queries_p = tmp_path / "e2e_queries.parquet"
    sl_42.write_parquet(slots_p)
    sl_42.filter(~pl.col("written")).select(
        "qid", "ik14", pl.lit("C6H12O").alias("formula"), pl.col("release").alias("score")
    ).write_parquet(ranked_p)
    pl.DataFrame({"qid": [42, 99], "spectra": [[0], [1]]}).write_parquet(queries_p)
    sf_src = REPO_ROOT / "data/kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json"
    if not sf_src.is_file():
        sf_src = REPO_ROOT.parents[1] / "data/kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json"
    pol = Top25DisplacementConfig(enabled=True, c1_enabled=False, pass2_enabled=False)
    bundle = replace(load_bundle(REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json"), version="v14-drop-test", displacement_policy=pol)
    b_p = tmp_path / "e2e_b.json"
    save_artifact(b_p, bundle.to_dict())
    summary_drop = serve_mod.run_v8_on_v7fix(
        slots_path=slots_p,
        ranked_path=ranked_p,
        bundle_json=b_p,
        slot_fill_weights_path=sf_src,
        out_dir=tmp_path / "e2e_out",
        workers=1,
        queries_path=queries_p,
    )
    assert summary_drop["active_qids"] == [42, 99]
    assert summary_drop["upstream_processed_qids"] == [42]
    assert summary_drop["dropped_qids"] == [99]
    assert summary_drop["processed_empty_qids"] == []

    # Case C: Genuinely upstream-processed-empty query (qid=3 ran upstream and emitted 0 nominees) -> PASSES!
    rec_gen_empty = json.loads(json.dumps(rec_masquerade))
    rec_gen_empty["upstream_processed_qids"] = [1, 2, 3]
    rec_gen_empty["upstream_empty_qids"] = [3]
    rec_gen_empty["receipt"]["upstream_processed_qids"] = [1, 2, 3]
    rec_gen_empty["receipt"]["upstream_empty_qids"] = [3]
    rec_gen_empty["receipt"]["displacement_audit"]["n_queries"] = 3
    rec_gen_empty["receipt"]["displacement_audit"]["upstream_processed_qids"] = [1, 2, 3]
    rec_gen_empty["receipt"]["displacement_audit"]["upstream_empty_qids"] = [3]
    (v8_work / "v8_stage_receipt.json").write_text(json.dumps(rec_gen_empty), encoding="utf-8")
    out_ok = tmp_path / "pub_ok/submission.csv"
    pub = l_mod.validate_and_publish_stage_b(
        v8_work=v8_work,
        out=out_ok,
        ledger=ledger,
        rerun=True,
        expected_rows=3,
        expected_bundle_version="v14-specworld-clean-issuer-v1",
        expected_bundle_sha256=bundle_sha,
    )
    assert out_ok.is_file() and out_ok.read_bytes() == csv_bytes
    assert pub["upstream_empty_qids"] == [3]


def test_r3_p1_5_forward_scoring_distinct_metric_keys_sharing_qid_ik14_no_collision(tmp_path: Path) -> None:
    """R3-P1-5: Two distinct same-formula `metric_key` candidates sharing `(qid, ik14)` are BOTH
    scored by Forward and receive their own distinct Forward scores with ZERO collision or transfer."""
    from unittest import mock

    import torch

    from casmi.v8_unify.pass2_clean import score_pass2_pure_physics_live

    f5_p = tmp_path / "f5.pt"
    f6_p = tmp_path / "f6.pt"
    f45_p = tmp_path / "f45.pt"
    su_p = tmp_path / "su.pt"
    for p in (f5_p, f6_p, f45_p, su_p):
        p.write_bytes(b"ckpt")

    smi_a = "CC(=O)CC(=O)C"  # keto tautomer (C5H8O2)
    smi_b = "CC(O)=CC(=O)C"  # enol tautomer (C5H8O2)
    p2_df = pl.DataFrame(
        {
            "qid": [7, 7],
            "ik14": ["SHAREDIK140001", "SHAREDIK140001"],
            "metric_key": ["MK_CAND_A00001", "MK_CAND_B00002"],
            "smiles": [smi_a, smi_b],
            "formula": ["C5H8O2", "C5H8O2"],
        }
    )

    score_by_smiles_f5 = {smi_a: -1.5, smi_b: -9.5}
    score_by_smiles_f6 = {smi_a: -2.25, smi_b: -8.75}
    score_by_smiles_f45 = {smi_a: -3.0, smi_b: -12.0}
    score_by_smiles_su = {smi_a: 2.5, smi_b: -1.5}
    seen_heights: list[int] = []

    def _mock_fwd_v5(ckpt, cands_df, q_to_sp, store, dev, amp, workers, **kw):
        seen_heights.append(cands_df.height)
        lookup = score_by_smiles_f5 if ckpt.name == "f5.pt" else score_by_smiles_f6
        arr = np.array([lookup[s] for s in cands_df["smiles"].to_list()], dtype=np.float64)
        return arr, arr - 0.5, np.zeros_like(arr), {"peak_vram_gib": 0.1}

    def _mock_fwd45(ckpt, cands_df, q_to_sp, store, dev, amp, workers, **kw):
        seen_heights.append(cands_df.height)
        arr = np.array([score_by_smiles_f45[s] for s in cands_df["smiles"].to_list()], dtype=np.float64)
        return arr, arr - 0.5, None, {"peak_vram_gib": 0.1}

    def _mock_su(ckpt, cands_df, q_to_sp, store, dev, **kw):
        seen_heights.append(cands_df.height)
        arr = np.array([score_by_smiles_su[s] for s in cands_df["smiles"].to_list()], dtype=np.float64)
        return arr, arr, {"peak_vram_gib": 0.1}

    with (
        mock.patch("casmi.v8_unify.pass2_clean.score_forward_v5_tta_live", side_effect=_mock_fwd_v5),
        mock.patch("casmi.v8_unify.pass2_clean.score_forward_tta_live", side_effect=_mock_fwd45),
        mock.patch("casmi.v8_unify.pass2_clean.score_specuni_norag_smiles_live", side_effect=_mock_su),
    ):
        out, tel = score_pass2_pure_physics_live(
            p2_cands=p2_df,
            q_to_spectra={7: [0]},
            spectra_store=mock.MagicMock(),
            fwd5_ckpt=f5_p,
            fwd6_ckpt=f6_p,
            fwd45_ckpt=f45_p,
            specuni_ckpt=su_p,
            device=torch.device("cpu"),
        )

    assert tel["rows"] == 2
    assert seen_heights == [2, 2, 2, 2], f"Distinct metric_keys sharing (qid, ik14) were collapsed! {seen_heights}"
    row_a = out.filter(pl.col("metric_key") == "MK_CAND_A00001")
    row_b = out.filter(pl.col("metric_key") == "MK_CAND_B00002")
    assert row_a.height == 1 and row_b.height == 1
    assert float(row_a["fwd5_lce_bilat"][0]) == pytest.approx(-1.5)
    assert float(row_b["fwd5_lce_bilat"][0]) == pytest.approx(-9.5)
    assert float(row_a["fwd6_lce_bilat"][0]) == pytest.approx(-2.25)
    assert float(row_b["fwd6_lce_bilat"][0]) == pytest.approx(-8.75)
    assert float(row_a["fwd45_tta_ll"][0]) == pytest.approx(-3.0)
    assert float(row_b["fwd45_tta_ll"][0]) == pytest.approx(-12.0)
    assert float(row_a["su29_norag"][0]) == pytest.approx(2.5)
    assert float(row_b["su29_norag"][0]) == pytest.approx(-1.5)


def test_r3_p1_6_rank1_protection_compares_strictly_over_shared_finite_engine_subset() -> None:
    """R3-P1-6: Reproduces the exact `codex-retainer` fixture: a challenger losing on the ONLY shared
    finite engine (`su29_norag`) while beating aggregate `p2_phys_score` by > 1.5 via disjoint Forward
    engines MUST NOT displace the protected Rank-1 Stage-A writer; 0 shared finite engines also fails closed."""
    # Build query 95 with 4 DB members (all 4 engines finite) + 1 protected Stage-A writer at Rank-1
    # whose ONLY finite physics engine is `su29_norag` (fwd5/fwd6/fwd45 = NaN!).
    km: dict[str, str] = {}
    slot_rows = []
    for i in range(4):
        sm = _SMILES_POOL[i]
        ik = f"MEM95K{i:08d}"
        km[sm] = ik
        # DB members centered near 0.0 on all 4 engines
        slot_rows.append((95, ik, sm, "C6H12O", True, False, False, 1.0 - 0.1 * i, 1.0 - 0.1 * i, 0.0, 0.0, 0.0, 0.0))
    wri_sm = _SMILES_POOL[10]
    km[wri_sm] = "WRI95PROTECT01"
    # Protected Rank-1 writer: ONLY su29_norag=0.0 is finite; fwd5/fwd6/fwd45 are NaN!
    slot_rows.append((95, "WRI95PROTECT01", wri_sm, "C6H12O", False, True, True, 5.0, 5.0, 0.0, np.nan, np.nan, np.nan))

    slots = pl.DataFrame(
        slot_rows,
        schema={
            "qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "formula": pl.String,
            "member": pl.Boolean, "hyp": pl.Boolean, "written": pl.Boolean,
            "release": pl.Float64, "s2": pl.Float64,
            "su29_norag": pl.Float64, "fwd5_lce_bilat": pl.Float64,
            "fwd6_lce_bilat": pl.Float64, "fwd45_tta_ll": pl.Float64,
        },
        orient="row",
    )
    base_sc = np.array([-1.0, -1.5, -2.0, -2.5, 4.0], dtype=np.float64)  # WRI95PROTECT01 is Rank-1!

    # Challenger LOSES on the only shared engine `su29_norag` (-0.5 vs 0.0 -> z=-0.2 < 0.0),
    # while scoring huge (+10.8 -> z=+6.0) on fwd5/fwd6/fwd45 so aggregate `p2_phys_score` diff > 1.5!
    chall_sm = _SMILES_POOL[20]
    km[chall_sm] = "P2CHALL0000095"
    p2_lose_shared = pl.DataFrame(
        {
            "qid": [95],
            "ik14": ["P2CHALL0000095"],
            "metric_key": ["P2CHALL0000095"],
            "smiles": [chall_sm],
            "formula": ["C6H12O"],
            "source": [SRC_GC_V2],
            "su29_norag": [-0.5],        # z = -0.2 < writer z = 0.0 (LOSES on only shared engine!)
            "fwd5_lce_bilat": [10.8],    # z = +6.0
            "fwd6_lce_bilat": [10.8],    # z = +6.0
            "fwd45_tta_ll": [9.0],       # z = +6.0
            "fh_gap": [0.0],
        }
    )
    slots_anc, p2_anc = anchor_pass2_pure_physics(slots, p2_lose_shared)
    wri_agg = float(slots_anc["p2_phys_score"][4])
    chall_agg = float(p2_anc["p2_phys_score"][0])
    # Confirm the exact `codex-retainer` precondition: aggregate diff > 1.5 even though challenger loses on su29_norag!
    assert (chall_agg - wri_agg) > 1.5, f"Expected aggregate diff > 1.5, got {chall_agg - wri_agg}"
    assert float(p2_anc["p2_phys_z_su29_norag"][0]) < float(slots_anc["p2_phys_z_su29_norag"][4])

    for mode in ("bayes", "interleave"):
        pol = Top25DisplacementConfig(
            enabled=True,
            c1_enabled=False,
            pass2_enabled=True,
            p2_merge_mode=mode,
            p2_feature_names=("h1_vs_mmax_phys",),
            p2_bias=2.0,
            p2_weights=(1.5,),
            p2_insert_thresh=0.10,
            p2_rank1_thresh=0.10,
            p2_rank1_min_margin=0.25,
            p2_protect_stagea_top1_writer=True,
            p2_old_writer_override_margin=1.5,
            p2_max_slots_db_present=5,
        )
        # 1. Challenger loses on the only shared engine -> protected writer MUST NOT be displaced!
        out_sl, out_sc, km_out, aud = apply_top25_displacement_policy(
            slots,
            base_sc,
            pol,
            pass2_cands=p2_anc,
            phys_scores=slots_anc["p2_phys_score"].to_numpy(),
            slot_phys_z=slots_anc,
            key_map=km,
            workers=1,
        )
        iss, _ = issue_top25_from_scores(out_sl, out_sc, km_out, workers=1)
        assert km_out[iss["smiles"][0][0]] == "WRI95PROTECT01", f"mode={mode}: Protected writer displaced despite losing on shared engine!"
        assert aud["old_writer_retention"]["top1"] == 1.0
        assert aud["pass2_displacements"]["rank1_entered"] == 0

        # 2. 0 shared finite engines (challenger has NaN su29_norag, writer only has su29_norag) -> FAIL CLOSED!
        p2_disjoint = p2_lose_shared.with_columns(pl.lit(np.nan, dtype=pl.Float64).alias("su29_norag"))
        slots_anc_d, p2_anc_d = anchor_pass2_pure_physics(slots, p2_disjoint)
        assert float(p2_anc_d["p2_phys_score"][0]) - float(slots_anc_d["p2_phys_score"][4]) > 1.5
        out_d, sc_d, km_d, aud_d = apply_top25_displacement_policy(
            slots,
            base_sc,
            pol,
            pass2_cands=p2_anc_d,
            phys_scores=slots_anc_d["p2_phys_score"].to_numpy(),
            slot_phys_z=slots_anc_d,
            key_map=km,
            workers=1,
        )
        iss_d, _ = issue_top25_from_scores(out_d, sc_d, km_d, workers=1)
        assert km_d[iss_d["smiles"][0][0]] == "WRI95PROTECT01", f"mode={mode}: Displaced with 0 shared finite engines!"
        assert aud_d["pass2_displacements"]["rank1_entered"] == 0

        # 3. Contrast: challenger beats writer by >= 1.5 on the shared engine `su29_norag` (+5.0 -> z=+2.0 >= 1.5) -> MAY displace!
        p2_true_win = p2_lose_shared.with_columns(pl.lit(5.0, dtype=pl.Float64).alias("su29_norag"))
        slots_anc_w, p2_anc_w = anchor_pass2_pure_physics(slots, p2_true_win)
        out_w, sc_w, km_w, aud_w = apply_top25_displacement_policy(
            slots,
            base_sc,
            pol,
            pass2_cands=p2_anc_w,
            phys_scores=slots_anc_w["p2_phys_score"].to_numpy(),
            slot_phys_z=slots_anc_w,
            key_map=km,
            workers=1,
        )
        iss_w, _ = issue_top25_from_scores(out_w, sc_w, km_w, workers=1)
        assert km_w[iss_w["smiles"][0][0]] == "P2CHALL0000095", f"mode={mode}: True shared-engine winner should authorize override!"
        assert aud_w["pass2_displacements"]["rank1_entered"] == 1


def _build_r4_stub_env(
    base: Path,
    l_mod,
    monkeypatch: pytest.MonkeyPatch,
    *,
    staged_v8: Path | None = None,
) -> dict[str, object]:
    """Build a minimal complete commit-stub preflight environment for Round-4 regression tests."""
    import csv

    comp = base / "comp"
    comp.mkdir(parents=True, exist_ok=True)
    raw_test = comp / "test.parquet"
    raw_test.write_bytes(b"PAR1-r4-visible-test")
    raw_sample = comp / "sample_submission.csv"
    with raw_sample.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["M1", "CCO"])
    t_sha = _sha256_file_hex(raw_test)
    s_sha = _sha256_file_hex(raw_sample)
    monkeypatch.setattr(l_mod, "VISIBLE_TEST_SHA256", t_sha)
    monkeypatch.setattr(l_mod, "VISIBLE_TEST_BYTES", raw_test.stat().st_size)
    monkeypatch.setattr(l_mod, "VISIBLE_SAMPLE_SHA256", s_sha)
    monkeypatch.setattr(l_mod, "VISIBLE_SAMPLE_BYTES", raw_sample.stat().st_size)
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)

    def _mk_man(root: Path) -> None:
        files = {
            f.relative_to(root).as_posix(): {"bytes": f.stat().st_size, "sha256": _sha256_file_hex(f)}
            for f in sorted(root.rglob("*"))
            if f.is_file() and f.relative_to(root).as_posix() not in {"casmi-release.json", "dataset-metadata.json"}
        }
        (root / "casmi-release.json").write_text(json.dumps({"files": files}), encoding="utf-8")

    raw_assets = base / "assets"
    (raw_assets / "wheels").mkdir(parents=True, exist_ok=True)
    (raw_assets / "casmi-assets.json").write_text("{}", encoding="utf-8")
    (raw_assets / "wheels/d-0.1-py3-none-any.whl").write_bytes(b"whl")
    raw_overlay = base / "overlay"
    (raw_overlay / "src/casmi").mkdir(parents=True, exist_ok=True)
    (raw_overlay / "casmi-overlay.json").write_text(json.dumps({"mode": "ranker"}), encoding="utf-8")
    raw_writer = base / "writer"
    (raw_writer / "src/casmi").mkdir(parents=True, exist_ok=True)
    (raw_writer / "casmi-writer.json").write_text(json.dumps({"arguments": {}}), encoding="utf-8")
    (raw_writer / "w1.py").write_text("print('ok')\n", encoding="utf-8")
    (raw_writer / "slot_fill.json").write_text('{"weights": {}}\n', encoding="utf-8")
    _mk_man(raw_writer)
    raw_rt = base / "rt"
    raw_rt.mkdir(parents=True, exist_ok=True)
    (raw_rt / "site.tar").write_bytes(b"site")
    rt_marker = raw_rt / l_mod.RUNTIME
    rt_marker.write_text(json.dumps({"packages": {"torch": "2.6.0"}, "site": "site.tar"}), encoding="utf-8")
    _mk_man(raw_rt)
    raw_v7 = base / "v7"
    v7_files = {}
    for rel in (*l_mod.V7_NEEDED, l_mod.V7_FH_WRITER_RELPATH, *l_mod.V7_FH_INDEX_FILES):
        p = raw_v7 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"v7-" + rel.encode())
        v7_files[rel] = {"bytes": p.stat().st_size, "sha256": _sha256_file_hex(p)}
    v7_marker = raw_v7 / l_mod.V7_PACKAGE
    v7_marker.write_text(json.dumps({"files": v7_files}), encoding="utf-8")

    assert staged_v8 is not None
    (staged_v8 / "src/casmi/v8_unify").mkdir(parents=True, exist_ok=True)
    (staged_v8 / "src/casmi/v8_unify/release_contract.py").write_text(
        (REPO_ROOT / "src/casmi/v8_unify/release_contract.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (staged_v8 / "scripts/v8_release/run_v8_stage.py").write_text(
        (REPO_ROOT / "scripts/v8_release/run_v8_stage.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    hdr = json.loads((staged_v8 / l_mod.V8_RELEASE).read_text(encoding="utf-8"))
    hdr["commit_stub"] = {"enabled": True, "test_sha256": t_sha, "sample_sha256": s_sha}
    (staged_v8 / l_mod.V8_RELEASE).write_text(json.dumps(hdr, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _mk_man(staged_v8)
    return {
        "raw_test": raw_test,
        "raw_sample": raw_sample,
        "raw_assets": raw_assets,
        "raw_overlay": raw_overlay,
        "raw_writer": raw_writer,
        "raw_v8": staged_v8,
        "v8_header": hdr,
        "v7_marker": v7_marker,
        "runtime_marker": rt_marker,
        "mk_man": _mk_man,
    }


def test_r4_p0_1_header_relpath_confinement_and_manifest_checked_before_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4-P0-1: Launcher validates EVERY header-derived relpath against `release_root` confinement
    AND `casmi-release.json` membership BEFORE opening or reading any file."""
    import builtins
    from unittest import mock

    builder_p = REPO_ROOT / "scripts/v8_release/build_kaggle_release.py"
    b_spec = importlib.util.spec_from_file_location("_test_r4_p0_1_builder", builder_p)
    assert b_spec is not None and b_spec.loader is not None
    b_mod = importlib.util.module_from_spec(b_spec)
    sys.modules["_test_r4_p0_1_builder"] = b_mod
    b_spec.loader.exec_module(b_mod)

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r4_p0_1_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r4_p0_1_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    fake_repo = _make_fake_builder_repo(tmp_path / "bld")
    inputs = _make_complete_v14_builder_inputs(tmp_path / "bld")
    v14_bundle = _make_synthetic_v14_bundle_for_c1_corpus(
        tmp_path / "bld", inputs["c1_corpus_dir"] / "structures.parquet"
    )
    staged_v8 = tmp_path / "stub/v8"
    b_mod.stage_dataset(
        repo_root=fake_repo,
        bundle_json=v14_bundle,
        bundle_name="v14_specworld_clean_issuer",
        out_dir=staged_v8,
        no_fwd40=True,
        fwd5_latent_ce=True,
        commit_stub=True,
        **inputs,
    )
    env = _build_r4_stub_env(tmp_path / "stub", l_mod, monkeypatch, staged_v8=staged_v8)
    hdr_base = dict(env["v8_header"])  # type: ignore[arg-type]
    cpu_cuda = {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": []}

    # Create decoy files OUTSIDE `v8_root` AND an unmanifested file INSIDE `v8_root`
    outside_bundle = tmp_path / "stub/outside/bundle.json"
    outside_bundle.parent.mkdir(parents=True, exist_ok=True)
    outside_bundle.write_text((staged_v8 / "model_bundle.json").read_text(encoding="utf-8"), encoding="utf-8")

    unmanifested_bundle = staged_v8 / "unmanifested_bundle.json"
    unmanifested_bundle.write_text((staged_v8 / "model_bundle.json").read_text(encoding="utf-8"), encoding="utf-8")

    # Intercept builtins.open & Path.open to prove outside / unmanifested / symlink-escaped files are NEVER opened!
    orig_builtin_open = builtins.open
    orig_path_open = Path.open
    forbidden_tokens = ("outside/bundle.json", "unmanifested_bundle.json", "escape_bundle.json")

    def _guard_open(arg: object) -> None:
        s = str(arg)
        if any(tok in s for tok in forbidden_tokens):
            raise AssertionError(f"UNCONFINED OR UNMANIFESTED FILE WAS OPENED: {s}")

    monkeypatch.setattr(builtins, "open", lambda f, *a, **kw: (_guard_open(f), orig_builtin_open(f, *a, **kw))[1])
    monkeypatch.setattr(Path, "open", lambda self, *a, **kw: (_guard_open(self), orig_path_open(self, *a, **kw))[1])

    # Case 1: `bundle_relpath: "../outside/bundle.json"` -> rejected BEFORE opening in BOTH preflight & rerun!
    hdr_trav = {**hdr_base, "bundle_relpath": "../outside/bundle.json"}
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match="unsafe release relative path"
    ):
        l_mod.run_commit_stub_preflight(
            raw_test=env["raw_test"],  # type: ignore[arg-type]
            raw_sample=env["raw_sample"],  # type: ignore[arg-type]
            raw_assets=env["raw_assets"],  # type: ignore[arg-type]
            raw_overlay=env["raw_overlay"],  # type: ignore[arg-type]
            raw_writer=env["raw_writer"],  # type: ignore[arg-type]
            raw_v8=staged_v8,
            v8_header=hdr_trav,
            v7_marker=env["v7_marker"],  # type: ignore[arg-type]
            runtime_marker=env["runtime_marker"],  # type: ignore[arg-type]
            out_dir=tmp_path / "stub/work_trav",
            stub_required=True,
        )
    with pytest.raises(ValueError, match="unsafe release relative path"):
        l_mod.validate_v14_release_bundle(staged_v8, hdr_trav, v7_root=env["v7_marker"].parent, context="rerun entry")  # type: ignore[union-attr]

    # Case 2: Unmanifested path inside `v8_root` (`unmanifested_bundle.json`) -> rejected BEFORE opening!
    hdr_unman = {**hdr_base, "bundle_relpath": "unmanifested_bundle.json"}
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match="not listed in casmi-release.json"
    ):
        l_mod.run_commit_stub_preflight(
            raw_test=env["raw_test"],  # type: ignore[arg-type]
            raw_sample=env["raw_sample"],  # type: ignore[arg-type]
            raw_assets=env["raw_assets"],  # type: ignore[arg-type]
            raw_overlay=env["raw_overlay"],  # type: ignore[arg-type]
            raw_writer=env["raw_writer"],  # type: ignore[arg-type]
            raw_v8=staged_v8,
            v8_header=hdr_unman,
            v7_marker=env["v7_marker"],  # type: ignore[arg-type]
            runtime_marker=env["runtime_marker"],  # type: ignore[arg-type]
            out_dir=tmp_path / "stub/work_unman",
            stub_required=True,
        )
    with pytest.raises(ValueError, match="not listed in casmi-release.json"):
        l_mod.validate_v14_release_bundle(staged_v8, hdr_unman, v7_root=env["v7_marker"].parent, context="rerun entry")  # type: ignore[union-attr]
    unmanifested_bundle.unlink()

    # Case 3: Symlink inside `v8_root` escaping to `../outside/bundle.json` (even if listed in manifest!) -> rejected BEFORE open!
    esc_link = staged_v8 / "escape_bundle.json"
    esc_link.symlink_to(outside_bundle)
    man_obj = json.loads((staged_v8 / "casmi-release.json").read_text(encoding="utf-8"))
    man_obj["files"]["escape_bundle.json"] = {"bytes": 10, "sha256": "a" * 64}
    (staged_v8 / "casmi-release.json").write_text(json.dumps(man_obj), encoding="utf-8")
    hdr_sym = {**hdr_base, "bundle_relpath": "escape_bundle.json"}
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match="escapes allowed root"
    ):
        l_mod.run_commit_stub_preflight(
            raw_test=env["raw_test"],  # type: ignore[arg-type]
            raw_sample=env["raw_sample"],  # type: ignore[arg-type]
            raw_assets=env["raw_assets"],  # type: ignore[arg-type]
            raw_overlay=env["raw_overlay"],  # type: ignore[arg-type]
            raw_writer=env["raw_writer"],  # type: ignore[arg-type]
            raw_v8=staged_v8,
            v8_header=hdr_sym,
            v7_marker=env["v7_marker"],  # type: ignore[arg-type]
            runtime_marker=env["runtime_marker"],  # type: ignore[arg-type]
            out_dir=tmp_path / "stub/work_sym",
            stub_required=True,
        )
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod.validate_v14_release_bundle(staged_v8, hdr_sym, v7_root=env["v7_marker"].parent, context="rerun entry")  # type: ignore[union-attr]
    esc_link.unlink()

    # Case 4: Other header-derived relpath (`slot_fill_weights_relpath`) traversal -> rejected BEFORE opening!
    hdr_sf_trav = {**hdr_base, "slot_fill_weights_relpath": "../outside/bundle.json"}
    with pytest.raises(ValueError, match="unsafe release relative path"):
        l_mod.validate_v14_release_bundle(staged_v8, hdr_sf_trav, v7_root=env["v7_marker"].parent, context="rerun entry")  # type: ignore[union-attr]


def test_r4_p0_2_store_allowlists_and_forbidden_sid_artifacts_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4-P0-2: `release_contract` forbids `pc_sids`/`pcsid` paths; `build_kaggle_release.py` enforces
    explicit per-store allowlists (never staging `extra_junk.bin`) and fails closed BEFORE open on `*pc_sids*`/`*pcsid*`."""
    import builtins

    from casmi.v8_unify.release_contract import assert_safe_staging_path

    builder_p = REPO_ROOT / "scripts/v8_release/build_kaggle_release.py"
    b_spec = importlib.util.spec_from_file_location("_test_r4_p0_2_builder", builder_p)
    assert b_spec is not None and b_spec.loader is not None
    b_mod = importlib.util.module_from_spec(b_spec)
    sys.modules["_test_r4_p0_2_builder"] = b_mod
    b_spec.loader.exec_module(b_mod)

    # 1. Direct contract check on pc_sids / pcsid filenames & directories
    for bad_rel in ("pc_sids.parquet", "donor_pc_sids.npy", "pcsid_table.parquet", "pc_sids/sub.npy"):
        with pytest.raises(ValueError, match="forbidden pc_sids"):
            assert_safe_staging_path(tmp_path / bad_rel, context="test_sid")

    fake_repo = _make_fake_builder_repo(tmp_path / "bld")
    inputs = _make_complete_v14_builder_inputs(tmp_path / "bld")
    v14_bundle = _make_synthetic_v14_bundle_for_c1_corpus(
        tmp_path / "bld", inputs["c1_corpus_dir"] / "structures.parquet"
    )

    # 2. Plant unallowlisted `extra_junk.bin` inside EVERY store/bank directory BEFORE installing open() guard!
    junk_paths = [
        inputs["specgen_donor_store"] / "extra_junk.bin",
        inputs["modular_np_bank"] / "extra_junk.bin",
        inputs["c1_corpus_dir"] / "extra_junk.bin",
        inputs["c1_corpus_dir"] / "spectra.parquet",
        inputs["distill_se3_cache"] / "extra_junk.bin",
        inputs["specembed_v3_cache"] / "extra_junk.bin",
    ]
    for jp in junk_paths:
        jp.write_bytes(b"UNALLOWLISTED-JUNK-DO-NOT-STAGE")

    # Intercept open() to prove extra_junk.bin and pc_sids artifacts are NEVER opened during staging!
    orig_builtin_open = builtins.open
    orig_path_open = Path.open
    opened: list[str] = []

    def _guard_open(arg: object) -> None:
        s = str(arg)
        opened.append(s)
        low = s.lower()
        if "extra_junk.bin" in low or "pc_sid" in low or "pcsid" in low:
            raise AssertionError(f"UNALLOWLISTED OR FORBIDDEN FILE WAS OPENED: {s}")

    monkeypatch.setattr(builtins, "open", lambda f, *a, **kw: (_guard_open(f), orig_builtin_open(f, *a, **kw))[1])
    monkeypatch.setattr(Path, "open", lambda self, *a, **kw: (_guard_open(self), orig_path_open(self, *a, **kw))[1])

    out_clean = tmp_path / "out_clean"
    b_mod.stage_dataset(
        repo_root=fake_repo,
        bundle_json=v14_bundle,
        bundle_name="v14_specworld_clean_issuer",
        out_dir=out_clean,
        no_fwd40=True,
        fwd5_latent_ce=True,
        commit_stub=True,
        **inputs,
    )
    staged_rels = {
        p.relative_to(out_clean).as_posix() for p in out_clean.rglob("*") if p.is_file()
    }
    assert not any("extra_junk.bin" in r for r in staged_rels)
    assert "c1_corpus/spectra.parquet" not in staged_rels
    man_files = set(json.loads((out_clean / "casmi-release.json").read_text(encoding="utf-8"))["files"].keys())
    assert not any("extra_junk.bin" in r for r in man_files)

    # 3. Synthetic `pc_sids.parquet` inside donor store -> build FAILS CLOSED BEFORE opening!
    bad_pc = inputs["specgen_donor_store"] / "pc_sids.parquet"
    with orig_path_open(bad_pc, "wb") as fh:
        fh.write(b"PAR1-FORBIDDEN-SID")
    with pytest.raises(ValueError, match="forbidden pc_sids"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "out_bad_pcsids",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )
    bad_pc.unlink()

    # 4. Synthetic `pcsid_extra.npy` inside modular_np_bank -> build FAILS CLOSED BEFORE opening!
    bad_pcsid = inputs["modular_np_bank"] / "pcsid_extra.npy"
    with orig_path_open(bad_pcsid, "wb") as fh:
        fh.write(b"FORBIDDEN-PCSID")
    with pytest.raises(ValueError, match="forbidden pc_sids"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "out_bad_pcsid2",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )


def test_r4_p1_1_c1_corpus_validator_checks_full_spectrum_store_and_mol_id_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4-P1-1: A C1 corpus with a VALID pinned `structures.parquet` SHA-256 digest but missing
    `spectra_store/mz.npy` (or misaligned `mol_id` in `meta.parquet`) fails closed across
    `validate_c1_corpus_dir`, build, commit-stub preflight, rerun entry, `run_v8_stage`, and `serve_v8_on_v7fix`."""
    from unittest import mock

    from casmi.v8_unify.release_contract import validate_c1_corpus_dir

    builder_p = REPO_ROOT / "scripts/v8_release/build_kaggle_release.py"
    b_spec = importlib.util.spec_from_file_location("_test_r4_p1_1_builder", builder_p)
    assert b_spec is not None and b_spec.loader is not None
    b_mod = importlib.util.module_from_spec(b_spec)
    sys.modules["_test_r4_p1_1_builder"] = b_mod
    b_spec.loader.exec_module(b_mod)

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r4_p1_1_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r4_p1_1_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    stage_p = REPO_ROOT / "scripts/v8_release/run_v8_stage.py"
    st_spec = importlib.util.spec_from_file_location("_test_r4_p1_1_stage", stage_p)
    assert st_spec is not None and st_spec.loader is not None
    stage_mod = importlib.util.module_from_spec(st_spec)
    sys.modules["_test_r4_p1_1_stage"] = stage_mod
    st_spec.loader.exec_module(stage_mod)

    serve_p = REPO_ROOT / "scripts/v8_release/serve_v8_on_v7fix.py"
    sv_spec = importlib.util.spec_from_file_location("_test_r4_p1_1_serve", serve_p)
    assert sv_spec is not None and sv_spec.loader is not None
    serve_mod = importlib.util.module_from_spec(sv_spec)
    sys.modules["_test_r4_p1_1_serve"] = serve_mod
    sv_spec.loader.exec_module(serve_mod)

    fake_repo = _make_fake_builder_repo(tmp_path / "bld")
    inputs = _make_complete_v14_builder_inputs(tmp_path / "bld")
    c1_dir = inputs["c1_corpus_dir"]
    valid_sha = _sha256_file_hex(c1_dir / "structures.parquet")
    v14_bundle = _make_synthetic_v14_bundle_for_c1_corpus(tmp_path / "bld", c1_dir / "structures.parquet")
    v14_raw = json.loads(v14_bundle.read_text(encoding="utf-8"))

    # Stage a complete valid bundle first (for commit-stub & rerun-entry mutation tests)
    staged_v8 = tmp_path / "stub/v8"
    b_mod.stage_dataset(
        repo_root=fake_repo,
        bundle_json=v14_bundle,
        bundle_name="v14_specworld_clean_issuer",
        out_dir=staged_v8,
        no_fwd40=True,
        fwd5_latent_ce=True,
        commit_stub=True,
        **inputs,
    )
    env = _build_r4_stub_env(tmp_path / "stub", l_mod, monkeypatch, staged_v8=staged_v8)
    cpu_cuda = {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": []}

    # 1. Valid structures.parquet digest, but delete `spectra_store/mz.npy` -> FAILS CLOSED everywhere!
    saved_mz = (c1_dir / "spectra_store/mz.npy").read_bytes()
    (c1_dir / "spectra_store/mz.npy").unlink()
    with pytest.raises(FileNotFoundError, match=r"missing required SpectrumStore file.*mz\.npy"):
        validate_c1_corpus_dir(c1_dir, expected_structures_sha256=valid_sha, pinned_corpus_name="library_open_v2")
    with pytest.raises(FileNotFoundError, match=r"missing required SpectrumStore file.*mz\.npy"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "out_missing_mz",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )
    with pytest.raises(FileNotFoundError, match=r"missing required SpectrumStore file.*mz\.npy"):
        stage_mod.resolve_c1_corpus_dir(
            c1_ckpt=inputs["c1_ckpt"],
            c1_corpus_dir=c1_dir,
            stage_a_corpus_dir=c1_dir,
            c1_gate_exact_eligible=True,
            bundle_raw=v14_raw,
        )
    with pytest.raises(FileNotFoundError, match=r"missing required SpectrumStore file.*mz\.npy"):
        serve_mod._resolve_effective_c1_corpus_dir(
            c1_ckpt=inputs["c1_ckpt"],
            c1_corpus_dir=c1_dir,
            reference_root=c1_dir,
            pinned_corpus_name="synthetic_c1_corpus",
            expected_structures_sha256=valid_sha,
        )

    # Also delete `mz.npy` inside staged bundle & regenerate manifest -> BOTH commit-stub & rerun fail closed!
    saved_staged_mz = (staged_v8 / "c1_corpus/spectra_store/mz.npy").read_bytes()
    (staged_v8 / "c1_corpus/spectra_store/mz.npy").unlink()
    env["mk_man"](staged_v8)  # type: ignore[operator]
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        FileNotFoundError, match=r"missing required SpectrumStore file.*mz\.npy"
    ):
        l_mod.run_commit_stub_preflight(
            raw_test=env["raw_test"],  # type: ignore[arg-type]
            raw_sample=env["raw_sample"],  # type: ignore[arg-type]
            raw_assets=env["raw_assets"],  # type: ignore[arg-type]
            raw_overlay=env["raw_overlay"],  # type: ignore[arg-type]
            raw_writer=env["raw_writer"],  # type: ignore[arg-type]
            raw_v8=staged_v8,
            v8_header=env["v8_header"],  # type: ignore[arg-type]
            v7_marker=env["v7_marker"],  # type: ignore[arg-type]
            runtime_marker=env["runtime_marker"],  # type: ignore[arg-type]
            out_dir=tmp_path / "stub/work_no_mz",
            stub_required=True,
        )
    with pytest.raises(FileNotFoundError, match=r"missing required SpectrumStore file.*mz\.npy"):
        l_mod.validate_v14_release_bundle(
            staged_v8, env["v8_header"], v7_root=env["v7_marker"].parent, context="rerun entry"  # type: ignore[arg-type,union-attr]
        )
    (staged_v8 / "c1_corpus/spectra_store/mz.npy").write_bytes(saved_staged_mz)
    (c1_dir / "spectra_store/mz.npy").write_bytes(saved_mz)

    # 2. All 6 files present + valid `structures.parquet` digest, BUT `meta.parquet` has unaligned `mol_id=99999`!
    meta_p = c1_dir / "spectra_store/meta.parquet"
    orig_meta = pl.read_parquet(meta_p)
    orig_meta.with_columns(pl.lit(99999, dtype=pl.UInt32).alias("mol_id")).write_parquet(meta_p)
    with pytest.raises(ValueError, match="absent from structures.parquet"):
        validate_c1_corpus_dir(c1_dir, expected_structures_sha256=valid_sha, pinned_corpus_name="synthetic_c1_corpus")
    with pytest.raises(ValueError, match="absent from structures.parquet"):
        serve_mod._resolve_effective_c1_corpus_dir(
            c1_ckpt=inputs["c1_ckpt"],
            c1_corpus_dir=c1_dir,
            reference_root=c1_dir,
            pinned_corpus_name="synthetic_c1_corpus",
            expected_structures_sha256=valid_sha,
        )
    orig_meta.write_parquet(meta_p)

    # 3. Mismatched `intensity.npy` length -> fails closed!
    np.save(c1_dir / "spectra_store/intensity.npy", np.array([1.0], dtype=np.float32))
    with pytest.raises(ValueError, match="mz.npy shape.*intensity.npy shape"):
        validate_c1_corpus_dir(c1_dir, expected_structures_sha256=valid_sha, pinned_corpus_name="synthetic_c1_corpus")


def test_r4_p1_3_newline_txt_embargo_canonicalized_to_json_and_preflight_validates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4-P1-3: Staging a newline-delimited `.txt` embargo file writes canonical sorted JSON;
    commit-stub preflight validates staged `.json` embargo files (failing closed on malformed JSON);
    and Stage-B `load_exclude_keys_global` parses the staged `.json` with zero `JSONDecodeError`."""
    from unittest import mock

    builder_p = REPO_ROOT / "scripts/v8_release/build_kaggle_release.py"
    b_spec = importlib.util.spec_from_file_location("_test_r4_p1_3_builder", builder_p)
    assert b_spec is not None and b_spec.loader is not None
    b_mod = importlib.util.module_from_spec(b_spec)
    sys.modules["_test_r4_p1_3_builder"] = b_mod
    b_spec.loader.exec_module(b_mod)

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r4_p1_3_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r4_p1_3_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    serve_p = REPO_ROOT / "scripts/v8_release/serve_v8_on_v7fix.py"
    sv_spec = importlib.util.spec_from_file_location("_test_r4_p1_3_serve", serve_p)
    assert sv_spec is not None and sv_spec.loader is not None
    serve_mod = importlib.util.module_from_spec(sv_spec)
    sys.modules["_test_r4_p1_3_serve"] = serve_mod
    sv_spec.loader.exec_module(serve_mod)

    fake_repo = _make_fake_builder_repo(tmp_path / "bld")
    inputs = _make_complete_v14_builder_inputs(tmp_path / "bld")
    v14_bundle = _make_synthetic_v14_bundle_for_c1_corpus(
        tmp_path / "bld", inputs["c1_corpus_dir"] / "structures.parquet"
    )

    # Newline-delimited `.txt` embargo with comments, blank lines, full 27-char InChIKeys, & duplicates!
    txt_embargo = tmp_path / "embargo_keys.txt"
    txt_embargo.write_text(
        "# Frozen embargo keys\n"
        "\n"
        "ZZZZZZZZZZZZZZ-UHFFFAOYSA-N\n"
        "AAAAAAAAAAAAAA-UHFFFAOYSA-N\n"
        "AAAAAAAAAAAAAA\n"
        "  BBBBBBBBBBBBBB  \n",
        encoding="utf-8",
    )
    pq_embargo = tmp_path / "per_qid_embargo.json"
    pq_embargo.write_text(
        json.dumps({"10": ["CCCCCCCCCCCCCC-UHFFFAOYSA-N", "DDDDDDDDDDDDDD"], "2": "EEEEEEEEEEEEEE"}),
        encoding="utf-8",
    )

    staged_v8 = tmp_path / "stub/v8"
    b_mod.stage_dataset(
        repo_root=fake_repo,
        bundle_json=v14_bundle,
        bundle_name="v14_specworld_clean_issuer",
        out_dir=staged_v8,
        exclude_keys_global=txt_embargo,
        per_qid_exclude_keys=pq_embargo,
        no_fwd40=True,
        fwd5_latent_ce=True,
        commit_stub=True,
        **inputs,
    )

    staged_global = staged_v8 / "exclusions/exclude_keys_global.json"
    staged_pq = staged_v8 / "exclusions/per_qid_exclude_keys.json"
    assert staged_global.is_file() and staged_pq.is_file()
    # Must be canonical sorted JSON!
    assert json.loads(staged_global.read_text(encoding="utf-8")) == [
        "AAAAAAAAAAAAAA",
        "BBBBBBBBBBBBBB",
        "ZZZZZZZZZZZZZZ",
    ]
    assert json.loads(staged_pq.read_text(encoding="utf-8")) == {
        "2": ["EEEEEEEEEEEEEE"],
        "10": ["CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"],
    }
    # Stage-B loader parses staged JSON with ZERO JSONDecodeError!
    assert serve_mod.load_exclude_keys_global(staged_global) == {
        "AAAAAAAAAAAAAA",
        "BBBBBBBBBBBBBB",
        "ZZZZZZZZZZZZZZ",
    }
    assert serve_mod.load_per_qid_exclude_keys(staged_pq) == {
        2: {"EEEEEEEEEEEEEE"},
        10: {"CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"},
    }

    # Commit-stub preflight passes cleanly on canonical staged JSON
    env = _build_r4_stub_env(tmp_path / "stub", l_mod, monkeypatch, staged_v8=staged_v8)
    cpu_cuda = {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": []}
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda):
        rec_ok = l_mod.run_commit_stub_preflight(
            raw_test=env["raw_test"],  # type: ignore[arg-type]
            raw_sample=env["raw_sample"],  # type: ignore[arg-type]
            raw_assets=env["raw_assets"],  # type: ignore[arg-type]
            raw_overlay=env["raw_overlay"],  # type: ignore[arg-type]
            raw_writer=env["raw_writer"],  # type: ignore[arg-type]
            raw_v8=staged_v8,
            v8_header=env["v8_header"],  # type: ignore[arg-type]
            v7_marker=env["v7_marker"],  # type: ignore[arg-type]
            runtime_marker=env["runtime_marker"],  # type: ignore[arg-type]
            out_dir=tmp_path / "stub/work_ok",
            stub_required=True,
        )
    assert rec_ok is not None and rec_ok["stub_active"] is True

    # Corrupt staged `.json` with raw newline-delimited text -> BOTH commit-stub & rerun fail closed!
    staged_global.write_text("AAAAAAAAAAAAAA\nBBBBBBBBBBBBBB\n", encoding="utf-8")
    env["mk_man"](staged_v8)  # type: ignore[operator]
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        json.JSONDecodeError
    ):
        l_mod.run_commit_stub_preflight(
            raw_test=env["raw_test"],  # type: ignore[arg-type]
            raw_sample=env["raw_sample"],  # type: ignore[arg-type]
            raw_assets=env["raw_assets"],  # type: ignore[arg-type]
            raw_overlay=env["raw_overlay"],  # type: ignore[arg-type]
            raw_writer=env["raw_writer"],  # type: ignore[arg-type]
            raw_v8=staged_v8,
            v8_header=env["v8_header"],  # type: ignore[arg-type]
            v7_marker=env["v7_marker"],  # type: ignore[arg-type]
            runtime_marker=env["runtime_marker"],  # type: ignore[arg-type]
            out_dir=tmp_path / "stub/work_bad_json",
            stub_required=True,
        )
    with pytest.raises(json.JSONDecodeError):
        l_mod.validate_v14_release_bundle(
            staged_v8, env["v8_header"], v7_root=env["v7_marker"].parent, context="rerun entry"  # type: ignore[arg-type,union-attr]
        )


def test_r5_p0_v7_formulahead_allowlist_and_startup_marker_confinement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5-P0: FormulaHead manifest traversal / escaping symlinks in `package-v7` AND startup leaf/parent
    symlink markers escaping their attachment root are ALL rejected fail-closed BEFORE `open()`."""
    import builtins
    import hashlib

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r5_p0_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r5_p0_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    outside = tmp_path / "outside_secret"
    outside.mkdir(parents=True, exist_ok=True)
    secret_file = outside / "secret_payload.json"
    secret_file.write_text('{"probe": "pwned", "secret": true}\n', encoding="utf-8")
    secret_sha = _sha256_file_hex(secret_file)
    secret_bytes = secret_file.stat().st_size

    opened_paths: list[str] = []
    orig_builtin_open = builtins.open
    orig_path_open = Path.open

    def _spy_builtin_open(file, *args, **kwargs):
        opened_paths.append(str(file))
        return orig_builtin_open(file, *args, **kwargs)

    def _spy_path_open(self: Path, *args, **kwargs):
        opened_paths.append(str(self))
        return orig_path_open(self, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _spy_builtin_open)
    monkeypatch.setattr(Path, "open", _spy_path_open)

    # --- Part A: package-v7 FormulaHead manifest traversal & escaping symlink ---
    v7_root = tmp_path / "pkg_v7"
    v7_manifest: dict[str, dict[str, object]] = {}
    for rel in (*l_mod.V7_NEEDED, l_mod.V7_FH_WRITER_RELPATH, *l_mod.V7_FH_INDEX_FILES):
        fp = v7_root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        payload = f"v7-{rel}".encode()
        with orig_path_open(fp, "wb") as fh:
            fh.write(payload)
        v7_manifest[rel] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    with orig_path_open(v7_root / l_mod.V7_PACKAGE, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"format": "casmi-c3-v7", "files": v7_manifest}))

    v8_hdr = {"gc_v2_relpath": "gc_v2/best.pt"}

    # A1. Traversal key under `formula/index/` in `v7_manifest` is rejected by exact allowlist BEFORE open()!
    bad_trav_rel = "formula/index/../../../outside_secret/secret_payload.json"
    bad_v7_man = {**v7_manifest, bad_trav_rel: {"bytes": secret_bytes, "sha256": secret_sha}}
    opened_paths.clear()
    with pytest.raises(ValueError, match="non-allowlisted FormulaHead path"):
        l_mod.build_stage_b_artifact_manifest(v8_hdr, v7_manifest=bad_v7_man)
    assert not any("secret_payload" in p for p in opened_paths)

    # A2. Non-allowlisted extra file under `formula/index/` is also rejected!
    bad_extra_man = {**v7_manifest, "formula/index/extra_unlisted.npy": {"bytes": 4, "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="non-allowlisted FormulaHead path"):
        l_mod.build_stage_b_artifact_manifest(v8_hdr, v7_manifest=bad_extra_man)

    # A3. Direct `_verify_v7_manifest_files` rejects traversal relpath BEFORE stat()/open()!
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes root|outside explicit"):
        l_mod._verify_v7_manifest_files(
            v7_root,
            bad_v7_man,
            (bad_trav_rel,),
            full_hash=True,
            context="test_v7_trav",
        )
    assert not any("secret_payload" in p for p in opened_paths)

    # A4. Escaping symlink at allowlisted FormulaHead file (`formula/index/group_mass.npy -> outside_secret`)
    # is rejected BEFORE open() in BOTH `_verify_v7_manifest_files` AND `localize_v8_assets`!
    gm_p = v7_root / "formula/index/group_mass.npy"
    gm_p.unlink()
    gm_p.symlink_to(secret_file)
    v7_manifest["formula/index/group_mass.npy"] = {"bytes": secret_bytes, "sha256": secret_sha}
    with orig_path_open(v7_root / l_mod.V7_PACKAGE, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"format": "casmi-c3-v7", "files": v7_manifest}))

    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root|escapes explicit"):
        l_mod._verify_v7_manifest_files(
            v7_root,
            v7_manifest,
            ("formula/index/group_mass.npy",),
            full_hash=True,
            context="test_v7_symlink",
        )
    assert not any("secret_payload" in p or "group_mass.npy" in p for p in opened_paths)

    monkeypatch.setattr(l_mod, "TREE", tmp_path / "tree_loc")
    v8_stub_root = tmp_path / "v8_dummy"
    v8_stub_root.mkdir(parents=True, exist_ok=True)
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root|escapes explicit"):
        l_mod.localize_v8_assets(
            v7_root,
            v8_stub_root,
            v8_header=v8_hdr,
            artifact_manifest={"v7_files": ("formula/index/group_mass.npy",), "v8_entries": [], "cli_bindings": []},
        )
    assert not any("secret_payload" in p or "group_mass.npy" in p for p in opened_paths)

    # A5. Direct `localize_v8_assets` also rejects traversal in `v7_files` BEFORE copy/open!
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes root|outside explicit"):
        l_mod.localize_v8_assets(
            v7_root,
            v8_stub_root,
            v8_header=v8_hdr,
            artifact_manifest={"v7_files": (bad_trav_rel,), "v8_entries": [], "cli_bindings": []},
        )
    assert not any("secret_payload" in p for p in opened_paths)

    # --- Part B: Startup discovered markers (`_scan_input_markers` / `find()` / `main()`) ---
    # B1. Leaf symlink `casmi-probe.json -> outside_secret/secret_payload.json` rejected BEFORE open()!
    in_root = tmp_path / "input_leaf"
    for sub, fname, content in (
        ("comp", "test.parquet", "PAR1"),
        ("comp", "sample_submission.csv", "molecule_id,smiles\nM1,CCO\n"),
        ("assets", "casmi-assets.json", "{}"),
        ("overlay", "casmi-overlay.json", "{}"),
        ("writer", "casmi-writer.json", "{}"),
    ):
        d = in_root / sub
        d.mkdir(parents=True, exist_ok=True)
        with orig_path_open(d / fname, "w", encoding="utf-8") as fh:
            fh.write(content)
    probe_dir = in_root / "probe_attach"
    probe_dir.mkdir(parents=True, exist_ok=True)
    (probe_dir / "casmi-probe.json").symlink_to(secret_file)

    monkeypatch.setattr(l_mod, "INPUT", in_root)
    monkeypatch.setattr(l_mod, "WORK", tmp_path / "work_leaf")
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    l_mod._FIND_CACHE.clear()
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod.find("casmi-probe.json", required=False, allow_recursive_fallback=False)
    assert not any("casmi-probe.json" in p or "secret_payload" in p for p in opened_paths)

    l_mod._FIND_CACHE.clear()
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod.main()
    assert not any("casmi-probe.json" in p or "secret_payload" in p for p in opened_paths)

    # B2. Leaf symlink `casmi-v8-release.json -> outside_secret/secret_payload.json` rejected BEFORE open()!
    (probe_dir / "casmi-probe.json").unlink()
    v8_attach = in_root / "v8_attach"
    v8_attach.mkdir(parents=True, exist_ok=True)
    (v8_attach / l_mod.V8_RELEASE).symlink_to(secret_file)
    l_mod._FIND_CACHE.clear()
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod.main()
    assert not any(l_mod.V8_RELEASE in p or "secret_payload" in p for p in opened_paths)

    # B3. Parent directory symlink inside an attachment escaping root is rejected BEFORE open()!
    (v8_attach / l_mod.V8_RELEASE).unlink()
    (probe_dir / "escaped_subdir").symlink_to(outside, target_is_directory=True)
    l_mod._FIND_CACHE.clear()
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes attachment root"):
        l_mod.find("casmi-probe.json", required=False, allow_recursive_fallback=False)
    assert not any("secret_payload" in p for p in opened_paths)


def test_r5_p1_1_c1_corpus_requires_n_peaks_mode_adduct_and_pins_meta_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5-P1-1: `validate_c1_corpus_dir` requires `n_peaks`/`mode`/`adduct` AND enforces the pinned
    `spectra_store/meta.parquet` SHA-256 across build, commit-stub, rerun, `run_v8_stage`, and `serve_v8_on_v7fix`
    so missing columns OR swapped valid `mol_id` rows fail closed."""
    from unittest import mock

    from casmi.v8_unify.release_contract import (
        LIBRARY_OPEN_V2_SPECTRA_META_SHA256,
        LIBRARY_OPEN_V2_STRUCTURES_SHA256,
        validate_c1_corpus_dir,
    )

    real_v14_bundle = REPO_ROOT / "configs/v14_specworld_clean_issuer_bundle.json"
    real_v14_raw = json.loads(real_v14_bundle.read_text(encoding="utf-8"))
    assert real_v14_raw["displacement_policy"]["c1_pinned_corpus"] == "library_open_v2"
    assert (
        real_v14_raw["displacement_policy"]["c1_pinned_corpus_structures_sha256"]
        == LIBRARY_OPEN_V2_STRUCTURES_SHA256
    )
    assert (
        real_v14_raw["displacement_policy"]["c1_pinned_corpus_spectra_meta_sha256"]
        == LIBRARY_OPEN_V2_SPECTRA_META_SHA256
    )
    loaded_v14 = load_bundle(real_v14_bundle)
    assert loaded_v14.displacement_policy is not None
    assert loaded_v14.displacement_policy.c1_pinned_corpus_spectra_meta_sha256 == LIBRARY_OPEN_V2_SPECTRA_META_SHA256

    # 1. Missing `n_peaks`, `mode`, or `adduct` in `spectra_store/meta.parquet` MUST fail closed even unpinned!
    c1_cols_dir = _write_valid_c1_corpus(tmp_path / "c1_missing_cols")
    meta_cols_p = c1_cols_dir / "spectra_store/meta.parquet"
    orig_meta_cols = pl.read_parquet(meta_cols_p)
    for drop_col in ("n_peaks", "mode", "adduct"):
        orig_meta_cols.drop(drop_col).write_parquet(meta_cols_p)
        with pytest.raises(ValueError, match=f"missing required columns.*{drop_col}"):
            validate_c1_corpus_dir(c1_cols_dir, context=f"test_drop_{drop_col}")
    orig_meta_cols.write_parquet(meta_cols_p)
    # Valid full schema passes when unpinned
    validate_c1_corpus_dir(c1_cols_dir, context="test_full_schema")

    # 2. Swapping two valid `mol_id` rows inside `meta.parquet` (valid schema, valid `mol_id` set,
    #    unchanged `structures.parquet` SHA-256!) MUST fail closed across build, stub, rerun, stage, and serve!
    builder_p = REPO_ROOT / "scripts/v8_release/build_kaggle_release.py"
    b_spec = importlib.util.spec_from_file_location("_test_r5_p1_1_builder", builder_p)
    assert b_spec is not None and b_spec.loader is not None
    b_mod = importlib.util.module_from_spec(b_spec)
    sys.modules["_test_r5_p1_1_builder"] = b_mod
    b_spec.loader.exec_module(b_mod)

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r5_p1_1_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r5_p1_1_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    stage_p = REPO_ROOT / "scripts/v8_release/run_v8_stage.py"
    st_spec = importlib.util.spec_from_file_location("_test_r5_p1_1_stage", stage_p)
    assert st_spec is not None and st_spec.loader is not None
    stage_mod = importlib.util.module_from_spec(st_spec)
    sys.modules["_test_r5_p1_1_stage"] = stage_mod
    st_spec.loader.exec_module(stage_mod)

    serve_p = REPO_ROOT / "scripts/v8_release/serve_v8_on_v7fix.py"
    sv_spec = importlib.util.spec_from_file_location("_test_r5_p1_1_serve", serve_p)
    assert sv_spec is not None and sv_spec.loader is not None
    serve_mod = importlib.util.module_from_spec(sv_spec)
    sys.modules["_test_r5_p1_1_serve"] = serve_mod
    sv_spec.loader.exec_module(serve_mod)

    fake_repo = _make_fake_builder_repo(tmp_path / "bld")
    inputs = _make_complete_v14_builder_inputs(tmp_path / "bld")
    c1_dir = inputs["c1_corpus_dir"]
    struct_sha = _sha256_file_hex(c1_dir / "structures.parquet")
    meta_sha = _sha256_file_hex(c1_dir / "spectra_store/meta.parquet")
    v14_bundle = _make_synthetic_v14_bundle_for_c1_corpus(tmp_path / "bld", c1_dir / "structures.parquet")
    v14_raw = json.loads(v14_bundle.read_text(encoding="utf-8"))

    staged_v8 = tmp_path / "stub/v8"
    b_mod.stage_dataset(
        repo_root=fake_repo,
        bundle_json=v14_bundle,
        bundle_name="v14_specworld_clean_issuer",
        out_dir=staged_v8,
        no_fwd40=True,
        fwd5_latent_ce=True,
        commit_stub=True,
        **inputs,
    )
    env = _build_r4_stub_env(tmp_path / "stub", l_mod, monkeypatch, staged_v8=staged_v8)
    cpu_cuda = {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": []}

    # Swap valid mol_ids (10 <-> 11) in `meta.parquet` while keeping `structures.parquet` identical!
    meta_p = c1_dir / "spectra_store/meta.parquet"
    orig_meta = pl.read_parquet(meta_p)
    swapped_meta = orig_meta.with_columns(
        pl.Series("mol_id", list(reversed(orig_meta["mol_id"].to_list())), dtype=orig_meta.schema["mol_id"])
    )
    swapped_meta.write_parquet(meta_p)
    assert _sha256_file_hex(c1_dir / "structures.parquet") == struct_sha

    with pytest.raises(ValueError, match=r"spectra_store/meta\.parquet SHA-256 mismatch"):
        validate_c1_corpus_dir(
            c1_dir,
            expected_structures_sha256=struct_sha,
            expected_spectra_meta_sha256=meta_sha,
            pinned_corpus_name="synthetic_c1_corpus",
        )
    with pytest.raises(ValueError, match=r"spectra_store/meta\.parquet SHA-256 mismatch"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "out_swapped_meta",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )
    with pytest.raises(ValueError, match=r"spectra_store/meta\.parquet SHA-256 mismatch"):
        stage_mod.resolve_c1_corpus_dir(
            c1_ckpt=inputs["c1_ckpt"],
            c1_corpus_dir=c1_dir,
            stage_a_corpus_dir=c1_dir,
            c1_gate_exact_eligible=True,
            bundle_raw=v14_raw,
        )
    with pytest.raises(ValueError, match=r"spectra_store/meta\.parquet SHA-256 mismatch"):
        serve_mod._resolve_effective_c1_corpus_dir(
            c1_ckpt=inputs["c1_ckpt"],
            c1_corpus_dir=c1_dir,
            reference_root=c1_dir,
            pinned_corpus_name="synthetic_c1_corpus",
            expected_structures_sha256=struct_sha,
            expected_spectra_meta_sha256=meta_sha,
        )

    # Also swap `mol_id` inside staged bundle and regenerate casmi-release.json -> stub & rerun BOTH fail closed!
    swapped_meta.write_parquet(staged_v8 / "c1_corpus/spectra_store/meta.parquet")
    env["mk_man"](staged_v8)  # type: ignore[operator]
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match=r"spectra_store/meta\.parquet SHA-256 mismatch"
    ):
        l_mod.run_commit_stub_preflight(
            raw_test=env["raw_test"],  # type: ignore[arg-type]
            raw_sample=env["raw_sample"],  # type: ignore[arg-type]
            raw_assets=env["raw_assets"],  # type: ignore[arg-type]
            raw_overlay=env["raw_overlay"],  # type: ignore[arg-type]
            raw_writer=env["raw_writer"],  # type: ignore[arg-type]
            raw_v8=staged_v8,
            v8_header=env["v8_header"],  # type: ignore[arg-type]
            v7_marker=env["v7_marker"],  # type: ignore[arg-type]
            runtime_marker=env["runtime_marker"],  # type: ignore[arg-type]
            out_dir=tmp_path / "stub/work_swapped_meta",
            stub_required=True,
        )
    with pytest.raises(ValueError, match=r"spectra_store/meta\.parquet SHA-256 mismatch"):
        l_mod.validate_v14_release_bundle(
            staged_v8, env["v8_header"], v7_root=env["v7_marker"].parent, context="rerun entry"  # type: ignore[arg-type,union-attr]
        )


def test_r5_p1_2_duplicate_normalized_qid_collision_and_independent_exclusion_expansion(
    tmp_path: Path,
) -> None:
    """R5-P1-2: (a) `parse_per_qid_exclude_keys_file` rejects colliding normalized qids (`"1"` vs `"01"`
    and duplicate JSON keys); (b) `expand_exclusions_via_structures` expands global and per-query exclusions
    strictly independently so unrelated per-query exclusions NEVER alter the global mask."""
    from casmi.isoformer.library_live import expand_exclusions_via_structures
    from casmi.v8_unify.release_contract import (
        parse_per_qid_exclude_keys_file,
        validate_staged_exclude_keys_json,
    )

    # Part A: Duplicate normalized qid collisions fail closed!
    coll_p = tmp_path / "colliding_qids.json"
    coll_p.write_text(
        json.dumps({"1": ["KEYAAAAAAAAAAA"], "01": ["KEYBBBBBBBBBBB"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate normalized qid 1"):
        parse_per_qid_exclude_keys_file(coll_p, context="test_coll")
    with pytest.raises(ValueError, match="duplicate normalized qid 1"):
        validate_staged_exclude_keys_json(coll_p, kind="per_qid", context="test_coll")

    space_coll_p = tmp_path / "space_colliding_qids.json"
    space_coll_p.write_text(
        json.dumps({"1": ["KEYAAAAAAAAAAA"], " 1 ": ["KEYCCCCCCCCCCC"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate normalized qid 1"):
        parse_per_qid_exclude_keys_file(space_coll_p, context="test_space_coll")

    dup_raw_p = tmp_path / "dup_raw_qids.json"
    dup_raw_p.write_text('{"1": ["KEYAAAAAAAAAAA"], "1": ["KEYBBBBBBBBBBB"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        parse_per_qid_exclude_keys_file(dup_raw_p, context="test_dup_raw")

    # Part B: Overlapping-alias fixture proving global mask is bit-identical regardless of per-query exclusions!
    # Owner 1 maps ALIAS_X -> CANON_A; Owner 2 maps CANON_A -> CANON_B.
    # Previously, adding per_qid={99: {CANON_A}} caused matched to include Owner 2 and mutating exp_g_keys
    # in place let global={ALIAS_X} hop through CANON_A and contaminate global with Owner 2 / CANON_B!
    structures = pl.DataFrame(
        {
            "mol_id": pl.Series([1, 2, 3], dtype=pl.Int64),
            "metric_key": ["CANONKEYAAAA01", "CANONKEYBBBB02", "CANONKEYCCCC03"],
            "ik14": ["CANONKEYAAAA01", "CANONKEYBBBB02", "CANONKEYCCCC03"],
            "train_ik14s": [
                ["ALIASKEYXXXX01"],
                ["CANONKEYAAAA01"],
                ["CANONKEYBBBB02"],
            ],
        }
    )
    base_g_keys, _, base_g_mols, _ = expand_exclusions_via_structures(
        structures,
        exclude_keys={"ALIASKEYXXXX01"},
        per_qid_exclude_keys=None,
    )
    assert base_g_keys == {"ALIASKEYXXXX01", "CANONKEYAAAA01"}
    assert base_g_mols == {1}

    # Repeat across different per-query sets (including overlapping canonical key CANONKEYAAAA01 and CANONKEYBBBB02)
    with_pq_g_keys, with_pq_keys, with_pq_g_mols, with_pq_mols = expand_exclusions_via_structures(
        structures,
        exclude_keys={"ALIASKEYXXXX01"},
        per_qid_exclude_keys={
            99: {"CANONKEYAAAA01"},
            100: {"CANONKEYBBBB02"},
        },
    )
    # Global mask MUST be strictly identical (never contaminated with mol 2 / CANONKEYBBBB02 or mol 3!)
    assert with_pq_g_keys == base_g_keys
    assert with_pq_g_mols == base_g_mols
    assert 2 not in with_pq_g_mols and "CANONKEYBBBB02" not in with_pq_g_keys
    assert 3 not in with_pq_g_mols and "CANONKEYCCCC03" not in with_pq_g_keys

    # Per-query masks MUST also be strictly independent of global and of each other!
    _, solo_99_keys, _, solo_99_mols = expand_exclusions_via_structures(
        structures,
        exclude_keys=None,
        per_qid_exclude_keys={99: {"CANONKEYAAAA01"}},
    )
    _, solo_100_keys, _, solo_100_mols = expand_exclusions_via_structures(
        structures,
        exclude_keys=None,
        per_qid_exclude_keys={100: {"CANONKEYBBBB02"}},
    )
    assert with_pq_keys[99] == solo_99_keys[99]
    assert with_pq_mols[99] == solo_99_mols[99]
    assert with_pq_keys[100] == solo_100_keys[100]
    assert with_pq_mols[100] == solo_100_mols[100]


def test_r5_p1_3_last_ranked_decoy_invariance_anchor_and_rank1_displacement() -> None:
    """R5-P1-3: Changing ONLY a last-ranked decoy's score by -100 / -1000 leaves the unchanged challenger's
    shared-engine z-scores, margin, and Rank-1 displacement decision strictly 0.0 ULP invariant across:
      1. `m_cnt_q == 0` with protected Stage-A writer incumbent + 3 Pass-2 candidates (last-ranked P2 decoy);
      2. DB-present query (`n_db >= 3`) with last-ranked Stage-A DB decoy;
      3. Empty-Stage-A (`n_db == 0`) with 3 Pass-2 candidates (last-ranked P2 decoy)."""
    from casmi.v8_unify.pass2_clean import shared_engine_physics_margin

    # --- Case 1: m_cnt_q == 0 (single protected Stage-A writer incumbent) + 3 Pass-2 candidates ---
    km1: dict[str, str] = {}
    wri_sm = _SMILES_POOL[0]
    km1[wri_sm] = "WRI99PROTECT01"
    slots_m0 = pl.DataFrame(
        [(99, "WRI99PROTECT01", wri_sm, "C6H12O", False, True, True, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0)],
        schema={
            "qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "formula": pl.String,
            "member": pl.Boolean, "hyp": pl.Boolean, "written": pl.Boolean,
            "release": pl.Float64, "s2": pl.Float64,
            "su29_norag": pl.Float64, "fwd5_lce_bilat": pl.Float64,
            "fwd6_lce_bilat": pl.Float64, "fwd45_tta_ll": pl.Float64,
        },
        orient="row",
    )
    base_m0 = np.array([5.0], dtype=np.float64)

    p2_sm = [_SMILES_POOL[10], _SMILES_POOL[11], _SMILES_POOL[12]]
    p2_iks = ["P2CHALL0000099", "P2MIDDL0000099", "P2DECOY0000099"]
    for sm, ik in zip(p2_sm, p2_iks, strict=True):
        km1[sm] = ik

    pol_m0 = Top25DisplacementConfig(
        enabled=True,
        c1_enabled=False,
        pass2_enabled=True,
        p2_merge_mode="bayes",
        p2_protect_stagea_top1_writer=True,
        p2_old_writer_override_margin=1.5,
        p2_rank1_min_margin=0.65,
        p2_max_slots_empty_db=10,
    )

    m0_margins: list[float] = []
    m0_r1_keys: list[str] = []
    for decoy_sc in (-1.0, -101.0, -1001.0):
        p2_df = pl.DataFrame(
            {
                "qid": [99, 99, 99],
                "ik14": p2_iks,
                "metric_key": p2_iks,
                "smiles": p2_sm,
                "formula": ["C6H12O"] * 3,
                "source": [SRC_GC_V2] * 3,
                "su29_norag": [5.0, 1.0, decoy_sc],
                "fwd5_lce_bilat": [4.0, 0.5, decoy_sc],
                "fwd6_lce_bilat": [4.0, 0.5, decoy_sc],
                "fwd45_tta_ll": [3.5, 0.5, decoy_sc],
                "fh_gap": [0.0, 0.0, 0.0],
            }
        )
        sl_a, p2_a = anchor_pass2_pure_physics(slots_m0, p2_df)
        z_cols = [c for c in p2_a.columns if c.startswith("p2_phys_z_")]
        ch_z = {c.removeprefix("p2_phys_z_"): float(p2_a[c][0]) for c in z_cols}
        inc_z = {c.removeprefix("p2_phys_z_"): float(sl_a[c][0]) for c in z_cols}
        margin, _ = shared_engine_physics_margin(ch_z, inc_z)
        assert margin is not None
        m0_margins.append(margin)

        out_sl, out_sc, km_o, aud = apply_top25_displacement_policy(
            slots_m0,
            base_m0,
            pol_m0,
            pass2_cands=p2_a,
            phys_scores=sl_a["p2_phys_score"].to_numpy(),
            slot_phys_z=sl_a,
            key_map=km1,
            workers=1,
        )
        iss, _ = issue_top25_from_scores(out_sl, out_sc, km_o, workers=1)
        m0_r1_keys.append(km_o[iss["smiles"][0][0]])
        assert aud["pass2_displacements"]["rank1_entered"] == 1

    # Strictly 0.0 ULP invariant margin AND identical Rank-1 winner across decoy = -1, -101, -1001!
    assert m0_margins[0] == m0_margins[1] == m0_margins[2]
    assert m0_r1_keys == ["P2CHALL0000099", "P2CHALL0000099", "P2CHALL0000099"]

    # --- Case 2: DB-present query (n_db >= 3) changing ONLY last-ranked Stage-A DB decoy by -100 / -1000 ---
    km2: dict[str, str] = {}
    pol_db = Top25DisplacementConfig(
        enabled=True,
        c1_enabled=False,
        pass2_enabled=True,
        p2_merge_mode="bayes",
        p2_feature_names=("h1_vs_mmax_phys",),
        p2_bias=2.0,
        p2_weights=(1.5,),
        p2_insert_thresh=0.10,
        p2_rank1_thresh=0.10,
        p2_rank1_min_margin=0.65,
        p2_protect_stagea_top1_writer=False,
        p2_max_slots_db_present=5,
    )
    db_margins: list[float] = []
    db_r1_keys: list[str] = []
    chall_sm2 = _SMILES_POOL[20]
    km2[chall_sm2] = "P2CHALL0000101"
    for last_decoy in (-2.0, -102.0, -1002.0):
        rows2 = []
        db_scores = [0.0, -0.5, -1.0, -1.5, last_decoy]
        for i, sc_v in enumerate(db_scores):
            sm = _SMILES_POOL[i]
            ik = f"MEM101K{i:07d}"
            km2[sm] = ik
            rows2.append((101, ik, sm, "C6H12O", True, False, False, 5.0 - i, 5.0 - i, sc_v, sc_v, sc_v, sc_v))
        slots_db = pl.DataFrame(
            rows2,
            schema=slots_m0.schema,
            orient="row",
        )
        base_db = np.array([5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float64)
        p2_db = pl.DataFrame(
            {
                "qid": [101],
                "ik14": ["P2CHALL0000101"],
                "metric_key": ["P2CHALL0000101"],
                "smiles": [chall_sm2],
                "formula": ["C6H12O"],
                "source": [SRC_GC_V2],
                "su29_norag": [4.0],
                "fwd5_lce_bilat": [3.0],
                "fwd6_lce_bilat": [3.0],
                "fwd45_tta_ll": [2.5],
                "fh_gap": [0.0],
            }
        )
        sl_a, p2_a = anchor_pass2_pure_physics(slots_db, p2_db)
        z_cols = [c for c in p2_a.columns if c.startswith("p2_phys_z_")]
        ch_z = {c.removeprefix("p2_phys_z_"): float(p2_a[c][0]) for c in z_cols}
        inc_z = {c.removeprefix("p2_phys_z_"): float(sl_a[c][0]) for c in z_cols}
        margin, _ = shared_engine_physics_margin(ch_z, inc_z)
        assert margin is not None
        db_margins.append(margin)

        out_sl, out_sc, km_o, aud = apply_top25_displacement_policy(
            slots_db,
            base_db,
            pol_db,
            pass2_cands=p2_a,
            phys_scores=sl_a["p2_phys_score"].to_numpy(),
            slot_phys_z=sl_a,
            key_map=km2,
            workers=1,
        )
        iss, _ = issue_top25_from_scores(out_sl, out_sc, km_o, workers=1)
        db_r1_keys.append(km_o[iss["smiles"][0][0]])
        assert aud["pass2_displacements"]["rank1_entered"] == 1

    assert db_margins[0] == db_margins[1] == db_margins[2]
    assert db_r1_keys == ["P2CHALL0000101", "P2CHALL0000101", "P2CHALL0000101"]

    # --- Case 3: Empty Stage-A (`n_db == 0`) with 3 Pass-2 candidates ---
    empty_p2_scores: list[float] = []
    for decoy_sc in (-10.0, -110.0, -1010.0):
        p2_only = pl.DataFrame(
            {
                "qid": [102, 102, 102],
                "ik14": ["E1", "E2", "E3"],
                "su29_norag": [20.0, 0.0, decoy_sc],
                "fwd5_lce_bilat": [15.0, 0.0, decoy_sc],
            }
        )
        _, p2_anc_e = anchor_pass2_pure_physics(slots_m0.head(0), p2_only)
        empty_p2_scores.append(float(p2_anc_e["p2_phys_score"][0]))
    assert empty_p2_scores[0] == empty_p2_scores[1] == empty_p2_scores[2]


def test_r6_p0_1_manifest_verifiers_reject_forbidden_paths_before_stat_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6-P0-1: Both `verify()` and `_stat_verify_manifest()` reject prohibited manifest members
    (logical path, raw symlink target, resolved path, streamed members, and unlisted disk files)
    fail-closed BEFORE `stat()`, `is_file()`, or `open()` ever touches the prohibited path."""
    import builtins
    import os

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    spec = importlib.util.spec_from_file_location("_test_r6_p0_1_launcher", launcher_p)
    assert spec is not None and spec.loader is not None
    l_mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_r6_p0_1_launcher"] = l_mod
    spec.loader.exec_module(l_mod)

    orig_path_open = Path.open
    orig_builtin_open = builtins.open
    orig_path_stat = Path.stat
    orig_os_stat = os.stat
    opened_paths: list[str] = []
    statted_paths: list[str] = []

    def _spy_path_open(self: Path, *args, **kwargs):
        opened_paths.append(str(self))
        return orig_path_open(self, *args, **kwargs)

    def _spy_builtin_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)):
            opened_paths.append(os.fspath(file))
        return orig_builtin_open(file, *args, **kwargs)

    def _spy_path_stat(self: Path, *args, **kwargs):
        statted_paths.append(str(self))
        return orig_path_stat(self, *args, **kwargs)

    def _spy_os_stat(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)):
            statted_paths.append(os.fspath(path))
        return orig_os_stat(path, *args, **kwargs)

    def _set_tree_mode(root: Path, *, readonly: bool) -> None:
        all_paths = [root, *sorted(root.rglob("*"))]
        if readonly:
            for p in reversed(all_paths):
                if not p.is_symlink():
                    p.chmod(0o555 if p.is_dir() else 0o444)
        else:
            for p in all_paths:
                if not p.is_symlink():
                    p.chmod(0o755 if p.is_dir() else 0o644)

    # Build read-only fixtures for each prohibited category
    prohibited_cases = [
        ("h2_member", "splits/h2_frozen_20261127/leak.bin", "leak.bin", "forbidden"),
        ("pcsid_member", "pc_sids.parquet", "pc_sids.parquet", "forbidden"),
        ("nist_member", "nist23/private.bin", "private.bin", "forbidden"),
    ]
    fixtures: list[tuple[Path, str, str, str]] = []
    try:
        for tag, rel_name, token, pattern in prohibited_cases:
            ro_root = tmp_path / f"ro_{tag}"
            ro_root.mkdir(parents=True)
            benign_p = ro_root / "ok.txt"
            benign_p.write_bytes(b"ok")
            bad_p = ro_root / rel_name
            bad_p.parent.mkdir(parents=True, exist_ok=True)
            bad_p.write_bytes(b"SECRET-PROHIBITED-PAYLOAD")
            files_map = {
                "ok.txt": {"bytes": 2, "sha256": _sha256_file_hex(benign_p)},
                rel_name: {"bytes": bad_p.stat().st_size, "sha256": _sha256_file_hex(bad_p)},
            }
            (ro_root / "casmi-release.json").write_text(json.dumps({"files": files_map}), encoding="utf-8")
            _set_tree_mode(ro_root, readonly=True)
            fixtures.append((ro_root, rel_name, token, pattern))

        # Symlink fixture: benign logical manifest member `good.bin` symlinking to prohibited `splits/h2_frozen_20261127/leak.bin`
        sym_root = tmp_path / "ro_sym_prohibited"
        sym_root.mkdir(parents=True)
        outside_h2 = tmp_path / "outside/splits/h2_frozen_20261127/leak.bin"
        outside_h2.parent.mkdir(parents=True, exist_ok=True)
        outside_h2.write_bytes(b"OUTSIDE-H2-SECRET")
        (sym_root / "good.bin").symlink_to(outside_h2)
        sym_files = {"good.bin": {"bytes": 17, "sha256": _sha256_file_hex(outside_h2)}}
        (sym_root / "casmi-release.json").write_text(json.dumps({"files": sym_files}), encoding="utf-8")
        _set_tree_mode(sym_root, readonly=True)

        # Unlisted prohibited file on disk fixture (not in casmi-release.json)
        unlisted_root = tmp_path / "ro_unlisted_prohibited"
        unlisted_root.mkdir(parents=True)
        ok_p = unlisted_root / "ok.txt"
        ok_p.write_bytes(b"ok")
        unlisted_bad = unlisted_root / "splits/h2_frozen_20261127/unlisted_leak.bin"
        unlisted_bad.parent.mkdir(parents=True, exist_ok=True)
        unlisted_bad.write_bytes(b"UNLISTED-H2-SECRET")
        (unlisted_root / "casmi-release.json").write_text(
            json.dumps({"files": {"ok.txt": {"bytes": 2, "sha256": _sha256_file_hex(ok_p)}}}),
            encoding="utf-8",
        )
        _set_tree_mode(unlisted_root, readonly=True)

        monkeypatch.setattr(Path, "open", _spy_path_open)
        monkeypatch.setattr(builtins, "open", _spy_builtin_open)
        monkeypatch.setattr(Path, "stat", _spy_path_stat)
        monkeypatch.setattr(os, "stat", _spy_os_stat)

        # 1. Prohibited manifest members rejected BEFORE stat() or open() in BOTH verify() & _stat_verify_manifest()
        for ro_root, rel_name, token, pattern in fixtures:
            opened_paths.clear()
            statted_paths.clear()
            with pytest.raises(ValueError, match=pattern):
                l_mod.verify(ro_root, "ro release")
            assert not any(token in p for p in opened_paths), f"verify() opened {token}: {opened_paths}"
            assert not any(token in p for p in statted_paths), f"verify() statted {token}: {statted_paths}"

            # Even if marked `streamed`, verify() MUST still reject prohibited manifest member!
            opened_paths.clear()
            statted_paths.clear()
            with pytest.raises(ValueError, match=pattern):
                l_mod.verify(ro_root, "ro release", streamed=frozenset({rel_name}))
            assert not any(token in p for p in opened_paths)
            assert not any(token in p for p in statted_paths)

            opened_paths.clear()
            statted_paths.clear()
            with pytest.raises(ValueError, match=pattern):
                l_mod._stat_verify_manifest(ro_root, "ro release")
            assert not any(token in p for p in opened_paths), f"_stat_verify_manifest opened {token}: {opened_paths}"
            assert not any(token in p for p in statted_paths), f"_stat_verify_manifest statted {token}: {statted_paths}"

        # 2. Benign logical manifest member symlinking to prohibited path rejected BEFORE stat()/open() on target!
        for fn in (lambda r: l_mod.verify(r, "sym release"), lambda r: l_mod._stat_verify_manifest(r, "sym release")):
            opened_paths.clear()
            statted_paths.clear()
            with pytest.raises(ValueError, match="forbidden"):
                fn(sym_root)
            assert not any("leak.bin" in p or "good.bin" in p for p in opened_paths)
            assert not any("leak.bin" in p for p in statted_paths)

        # 3. Unlisted prohibited file on disk inside release bundle rejected during walk BEFORE stat()/open()!
        for fn in (
            lambda r: l_mod.verify(r, "unlisted release"),
            lambda r: l_mod._stat_verify_manifest(r, "unlisted release"),
        ):
            opened_paths.clear()
            statted_paths.clear()
            with pytest.raises(ValueError, match="forbidden"):
                fn(unlisted_root)
            assert not any("unlisted_leak.bin" in p for p in opened_paths)
            assert not any("unlisted_leak.bin" in p for p in statted_paths)
    finally:
        for ro_root, *_ in fixtures:
            if ro_root.exists():
                _set_tree_mode(ro_root, readonly=False)
        for extra_r in (tmp_path / "ro_sym_prohibited", tmp_path / "ro_unlisted_prohibited"):
            if extra_r.exists():
                _set_tree_mode(extra_r, readonly=False)


def test_r6_p0_2_rerun_payload_transfer_rejects_escaping_symlink_and_forbidden_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6-P0-2: Rerun payload transfer (`stage_rerun_payloads`, `_collect_confined_wheels`,
    `localize_v8_assets`) validates EVERY source entry (logical, raw symlink target, resolved target)
    against its attachment root AND forbidden-path policy BEFORE copying or symlinking anything."""
    import builtins
    import os
    import shutil

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    spec = importlib.util.spec_from_file_location("_test_r6_p0_2_launcher", launcher_p)
    assert spec is not None and spec.loader is not None
    l_mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_r6_p0_2_launcher"] = l_mod
    spec.loader.exec_module(l_mod)

    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir(parents=True)
    outside_secret = outside_dir / "secret.bin"
    outside_secret.write_bytes(b"OUTSIDE-ESCAPE-SECRET")

    def _make_clean_bundles(base: Path) -> tuple[Path, Path, Path, Path]:
        assets = base / "assets"
        overlay = base / "overlay"
        writer = base / "writer"
        tree = base / "tree"
        (assets / "data/db").mkdir(parents=True)
        (assets / "data/db/structures.parquet").write_bytes(b"db-ok")
        (assets / "data/models").mkdir(parents=True)
        (assets / "data/models/base.pt").write_bytes(b"base-model")
        (assets / "wheels").mkdir(parents=True)
        (assets / "wheels/ok-0.1-py3-none-any.whl").write_bytes(b"wheel-ok")

        (overlay / "src/casmi").mkdir(parents=True)
        (overlay / "src/casmi/__init__.py").write_text("# overlay\n", encoding="utf-8")
        (overlay / "data/models").mkdir(parents=True)
        (overlay / "data/models/own.pt").write_bytes(b"own-model")

        (writer / "src/casmi").mkdir(parents=True)
        (writer / "src/casmi/__init__.py").write_text("# writer\n", encoding="utf-8")
        return assets, overlay, writer, tree

    # 1. Clean fixture succeeds, copies src trees, and symlinks data (respecting overlay own_models)
    c_assets, c_overlay, c_writer, c_tree = _make_clean_bundles(tmp_path / "clean")
    src_wr = l_mod.stage_rerun_payloads(c_assets, c_overlay, c_writer, c_tree)
    assert src_wr == c_tree / "src-writer"
    assert (c_tree / "src/casmi/__init__.py").is_file()
    assert (c_tree / "src-writer/casmi/__init__.py").is_file()
    assert (c_tree / "data/db/structures.parquet").is_symlink()
    assert (c_tree / "data/models/own.pt").is_symlink()
    assert not (c_tree / "data/models/base.pt").exists()
    assert len(l_mod._collect_confined_wheels(c_assets)) == 1

    # Spy on copy2, symlink_to, os.symlink, and open to prove ZERO copies/symlinks/opens on bad fixtures!
    copied: list[str] = []
    linked: list[str] = []
    opened: list[str] = []
    orig_copy2 = shutil.copy2
    orig_symlink_to = Path.symlink_to
    orig_os_symlink = os.symlink
    orig_path_open = Path.open
    orig_builtin_open = builtins.open

    def _spy_copy2(src, dst, *args, **kwargs):
        copied.append(str(src))
        return orig_copy2(src, dst, *args, **kwargs)

    def _spy_symlink_to(self: Path, target, *args, **kwargs):
        linked.append(f"{self}->{target}")
        return orig_symlink_to(self, target, *args, **kwargs)

    def _spy_os_symlink(src, dst, *args, **kwargs):
        linked.append(f"{dst}->{src}")
        return orig_os_symlink(src, dst, *args, **kwargs)

    def _spy_path_open(self: Path, *args, **kwargs):
        opened.append(str(self))
        return orig_path_open(self, *args, **kwargs)

    def _spy_builtin_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)):
            opened.append(os.fspath(file))
        return orig_builtin_open(file, *args, **kwargs)

    # Prepare all attack scenarios BEFORE activating spies
    attacks: list[tuple[str, tuple[Path, Path, Path, Path], str]] = []

    # A. Escaping symlink inside overlay/src
    a_assets, a_overlay, a_writer, a_tree = _make_clean_bundles(tmp_path / "atk_ov_src_sym")
    (a_overlay / "src/casmi/escape.py").symlink_to(outside_secret)
    attacks.append(("overlay/src escaping symlink", (a_assets, a_overlay, a_writer, a_tree), "escapes attachment root"))

    # B. Forbidden-name file inside overlay/src
    b_assets, b_overlay, b_writer, b_tree = _make_clean_bundles(tmp_path / "atk_ov_src_forb")
    bad_b = b_overlay / "src/splits/h2_frozen_20261127/leak.py"
    bad_b.parent.mkdir(parents=True, exist_ok=True)
    bad_b.write_text("SECRET\n", encoding="utf-8")
    attacks.append(("overlay/src forbidden file", (b_assets, b_overlay, b_writer, b_tree), "forbidden"))

    # C. Escaping symlink inside assets/data (even inside models/ which own_models skips!)
    c2_assets, c2_overlay, c2_writer, c2_tree = _make_clean_bundles(tmp_path / "atk_assets_data_sym")
    (c2_assets / "data/models/escape.pt").symlink_to(outside_secret)
    attacks.append(("assets/data escaping symlink", (c2_assets, c2_overlay, c2_writer, c2_tree), "escapes attachment root"))

    # D. Forbidden-name file inside assets/data (`pc_sids.parquet`)
    d_assets, d_overlay, d_writer, d_tree = _make_clean_bundles(tmp_path / "atk_assets_data_forb")
    (d_assets / "data/pc_sids.parquet").write_bytes(b"FORBIDDEN-PCSID")
    attacks.append(("assets/data forbidden file", (d_assets, d_overlay, d_writer, d_tree), "forbidden"))

    # E. Escaping symlink inside overlay/data
    e_assets, e_overlay, e_writer, e_tree = _make_clean_bundles(tmp_path / "atk_overlay_data_sym")
    (e_overlay / "data/escape_link.bin").symlink_to(outside_secret)
    attacks.append(("overlay/data escaping symlink", (e_assets, e_overlay, e_writer, e_tree), "escapes attachment root"))

    # F. Forbidden-name file inside overlay/data (`nist23/leak.parquet`)
    f_assets, f_overlay, f_writer, f_tree = _make_clean_bundles(tmp_path / "atk_overlay_data_forb")
    (f_overlay / "data/nist23").mkdir(parents=True)
    (f_overlay / "data/nist23/leak.parquet").write_bytes(b"FORBIDDEN-NIST")
    attacks.append(("overlay/data forbidden file", (f_assets, f_overlay, f_writer, f_tree), "forbidden"))

    # G. Escaping symlink inside writer/src
    g_assets, g_overlay, g_writer, g_tree = _make_clean_bundles(tmp_path / "atk_writer_src_sym")
    (g_writer / "src/casmi/escape.py").symlink_to(outside_secret)
    attacks.append(("writer/src escaping symlink", (g_assets, g_overlay, g_writer, g_tree), "escapes attachment root"))

    # H. Escaping symlink inside assets/wheels
    w_assets, _, _, _ = _make_clean_bundles(tmp_path / "atk_wheels_sym")
    (w_assets / "wheels/evil-0.1-py3-none-any.whl").symlink_to(outside_secret)

    # I. Escaping symlink inside v8_root for `_safe_copy_tree` (used by `localize_v8_assets`)
    v8_bad = tmp_path / "atk_v8_sym"
    v8_bad.mkdir()
    (v8_bad / "ok.txt").write_bytes(b"ok")
    (v8_bad / "escape.bin").symlink_to(outside_secret)

    monkeypatch.setattr(shutil, "copy2", _spy_copy2)
    monkeypatch.setattr(Path, "symlink_to", _spy_symlink_to)
    monkeypatch.setattr(os, "symlink", _spy_os_symlink)
    monkeypatch.setattr(Path, "open", _spy_path_open)
    monkeypatch.setattr(builtins, "open", _spy_builtin_open)

    for label, (assets_p, overlay_p, writer_p, tree_p), pattern in attacks:
        copied.clear()
        linked.clear()
        opened.clear()
        with pytest.raises(ValueError, match=pattern):
            l_mod.stage_rerun_payloads(assets_p, overlay_p, writer_p, tree_p)
        assert copied == [], f"{label}: copied files despite rejection: {copied}"
        assert linked == [], f"{label}: created symlinks despite rejection: {linked}"
        assert not tree_p.exists(), f"{label}: created TREE output despite rejection"
        assert not any("secret.bin" in p or "leak" in p or "pc_sids" in p for p in opened)

    copied.clear()
    linked.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod._collect_confined_wheels(w_assets)
    assert copied == [] and linked == []

    copied.clear()
    linked.clear()
    with pytest.raises(ValueError, match="escapes attachment root"):
        l_mod._safe_copy_tree(v8_bad, tmp_path / "v8_dst", allow_root=v8_bad, context="localize_v8_assets:v8_root")
    assert copied == [] and linked == [] and not (tmp_path / "v8_dst").exists()


def test_r6_p1_full_six_file_spectra_store_sha256_pin_and_commit_stub_manifest_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6-P1: Authoritative full 6-file `SpectrumStore` SHA-256 manifest pin enforced in
    `validate_c1_corpus_dir(verify_payload_hashes=True)` across build, rerun, `run_v8_stage`, and
    `serve_v8_on_v7fix` (catching equal-length peak block swaps inside `mz.npy`!), while commit-stub
    preflight (`verify_payload_hashes=False` for >100 MiB `mz.npy`/`intensity.npy`) still hashes the 4
    small files on disk AND enforces exact pinned SHA-256 + exact on-disk byte size in `casmi-release.json`."""
    from unittest import mock

    from casmi.v8_unify.release_contract import (
        LIBRARY_OPEN_V2_SPECTRA_META_SHA256,
        LIBRARY_OPEN_V2_SPECTRA_STORE_SHA256,
        LIBRARY_OPEN_V2_STRUCTURES_SHA256,
        SPECTRUM_STORE_REQUIRED_FILES,
        validate_c1_corpus_dir,
    )

    # 1. Canonical config + release_contract + Top25DisplacementConfig pin ALL 6 files identically!
    assert set(LIBRARY_OPEN_V2_SPECTRA_STORE_SHA256.keys()) == set(SPECTRUM_STORE_REQUIRED_FILES)
    assert LIBRARY_OPEN_V2_SPECTRA_STORE_SHA256["meta.parquet"] == LIBRARY_OPEN_V2_SPECTRA_META_SHA256

    real_v14_bundle = REPO_ROOT / "configs/v14_specworld_clean_issuer_bundle.json"
    real_v14_raw = json.loads(real_v14_bundle.read_text(encoding="utf-8"))
    assert real_v14_raw["displacement_policy"]["c1_pinned_corpus"] == "library_open_v2"
    assert (
        real_v14_raw["displacement_policy"]["c1_pinned_corpus_structures_sha256"]
        == LIBRARY_OPEN_V2_STRUCTURES_SHA256
    )
    assert (
        real_v14_raw["displacement_policy"]["c1_pinned_corpus_spectra_store_sha256"]
        == LIBRARY_OPEN_V2_SPECTRA_STORE_SHA256
    )
    loaded_v14 = load_bundle(real_v14_bundle)
    assert loaded_v14.displacement_policy is not None
    assert loaded_v14.displacement_policy.c1_pinned_corpus_spectra_store_sha256 == LIBRARY_OPEN_V2_SPECTRA_STORE_SHA256

    builder_p = REPO_ROOT / "scripts/v8_release/build_kaggle_release.py"
    b_spec = importlib.util.spec_from_file_location("_test_r6_p1_builder", builder_p)
    assert b_spec is not None and b_spec.loader is not None
    b_mod = importlib.util.module_from_spec(b_spec)
    sys.modules["_test_r6_p1_builder"] = b_mod
    b_spec.loader.exec_module(b_mod)

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r6_p1_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r6_p1_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    stage_p = REPO_ROOT / "scripts/v8_release/run_v8_stage.py"
    st_spec = importlib.util.spec_from_file_location("_test_r6_p1_stage", stage_p)
    assert st_spec is not None and st_spec.loader is not None
    stage_mod = importlib.util.module_from_spec(st_spec)
    sys.modules["_test_r6_p1_stage"] = stage_mod
    st_spec.loader.exec_module(stage_mod)

    serve_p = REPO_ROOT / "scripts/v8_release/serve_v8_on_v7fix.py"
    sv_spec = importlib.util.spec_from_file_location("_test_r6_p1_serve", serve_p)
    assert sv_spec is not None and sv_spec.loader is not None
    serve_mod = importlib.util.module_from_spec(sv_spec)
    sys.modules["_test_r6_p1_serve"] = serve_mod
    sv_spec.loader.exec_module(serve_mod)

    fake_repo = _make_fake_builder_repo(tmp_path / "bld")
    inputs = _make_complete_v14_builder_inputs(tmp_path / "bld")
    c1_dir = inputs["c1_corpus_dir"]
    struct_sha = _sha256_file_hex(c1_dir / "structures.parquet")
    meta_sha = _sha256_file_hex(c1_dir / "spectra_store/meta.parquet")
    store_sha = _spectra_store_sha256_map(c1_dir)
    v14_bundle = _make_synthetic_v14_bundle_for_c1_corpus(tmp_path / "bld", c1_dir / "structures.parquet")
    v14_raw = json.loads(v14_bundle.read_text(encoding="utf-8"))

    staged_v8 = tmp_path / "stub/v8"
    b_mod.stage_dataset(
        repo_root=fake_repo,
        bundle_json=v14_bundle,
        bundle_name="v14_specworld_clean_issuer",
        out_dir=staged_v8,
        no_fwd40=True,
        fwd5_latent_ce=True,
        commit_stub=True,
        **inputs,
    )
    env = _build_r4_stub_env(tmp_path / "stub", l_mod, monkeypatch, staged_v8=staged_v8)
    cpu_cuda = {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": []}

    # 2. Swap two equal-length peak blocks inside `mz.npy` while keeping IDENTICAL byte length, shape,
    #    `peak_off.npy`, `structures.parquet`, AND `meta.parquet`!
    mz_p = c1_dir / "spectra_store/mz.npy"
    orig_mz_bytes = mz_p.read_bytes()
    orig_mz_arr = np.load(mz_p)
    assert orig_mz_arr.shape == (4,)
    swapped_mz_arr = np.concatenate([orig_mz_arr[2:4], orig_mz_arr[0:2]])
    np.save(mz_p, swapped_mz_arr)
    assert mz_p.stat().st_size == len(orig_mz_bytes)
    assert _sha256_file_hex(c1_dir / "structures.parquet") == struct_sha
    assert _sha256_file_hex(c1_dir / "spectra_store/meta.parquet") == meta_sha
    assert _sha256_file_hex(mz_p) != store_sha["mz.npy"]

    # FAILS CLOSED across validate_c1_corpus_dir, build, run_v8_stage, serve_v8_on_v7fix, rerun, and commit-stub!
    with pytest.raises(ValueError, match=r"spectra_store/mz\.npy SHA-256 mismatch"):
        validate_c1_corpus_dir(
            c1_dir,
            expected_structures_sha256=struct_sha,
            expected_spectra_meta_sha256=meta_sha,
            expected_spectra_store_sha256=store_sha,
            pinned_corpus_name="synthetic_c1_corpus",
        )
    with pytest.raises(ValueError, match=r"spectra_store/mz\.npy SHA-256 mismatch"):
        b_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=v14_bundle,
            bundle_name="v14_specworld_clean_issuer",
            out_dir=tmp_path / "out_swapped_mz",
            no_fwd40=True,
            fwd5_latent_ce=True,
            commit_stub=True,
            **inputs,
        )
    with pytest.raises(ValueError, match=r"spectra_store/mz\.npy SHA-256 mismatch"):
        stage_mod.resolve_c1_corpus_dir(
            c1_ckpt=inputs["c1_ckpt"],
            c1_corpus_dir=c1_dir,
            stage_a_corpus_dir=c1_dir,
            c1_gate_exact_eligible=True,
            bundle_raw=v14_raw,
        )
    with pytest.raises(ValueError, match=r"spectra_store/mz\.npy SHA-256 mismatch"):
        serve_mod._resolve_effective_c1_corpus_dir(
            c1_ckpt=inputs["c1_ckpt"],
            c1_corpus_dir=c1_dir,
            reference_root=c1_dir,
            pinned_corpus_name="synthetic_c1_corpus",
            expected_structures_sha256=struct_sha,
            expected_spectra_meta_sha256=meta_sha,
            expected_spectra_store_sha256=store_sha,
        )

    # Restore source mz.npy; now mutate staged mz.npy inside staged_v8 & regenerate casmi-release.json!
    mz_p.write_bytes(orig_mz_bytes)
    staged_mz_p = staged_v8 / "c1_corpus/spectra_store/mz.npy"
    orig_staged_mz = staged_mz_p.read_bytes()
    np.save(staged_mz_p, swapped_mz_arr)
    env["mk_man"](staged_v8)  # type: ignore[operator]
    with pytest.raises(ValueError, match=r"c1_corpus/spectra_store/mz\.npy.*!= pinned|spectra_store/mz\.npy SHA-256 mismatch"):
        l_mod.validate_v14_release_bundle(
            staged_v8, env["v8_header"], v7_root=env["v7_marker"].parent, context="rerun entry"  # type: ignore[arg-type,union-attr]
        )
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match=r"c1_corpus/spectra_store/mz\.npy.*!= pinned|spectra_store/mz\.npy SHA-256 mismatch"
    ):
        l_mod.run_commit_stub_preflight(
            raw_test=env["raw_test"],  # type: ignore[arg-type]
            raw_sample=env["raw_sample"],  # type: ignore[arg-type]
            raw_assets=env["raw_assets"],  # type: ignore[arg-type]
            raw_overlay=env["raw_overlay"],  # type: ignore[arg-type]
            raw_writer=env["raw_writer"],  # type: ignore[arg-type]
            raw_v8=staged_v8,
            v8_header=env["v8_header"],  # type: ignore[arg-type]
            v7_marker=env["v7_marker"],  # type: ignore[arg-type]
            runtime_marker=env["runtime_marker"],  # type: ignore[arg-type]
            out_dir=tmp_path / "stub/work_swapped_mz",
            stub_required=True,
        )
    staged_mz_p.write_bytes(orig_staged_mz)
    env["mk_man"](staged_v8)  # type: ignore[operator]

    # 3. Test commit-stub deferred large-payload path (`verify_payload_hashes=False` with threshold < mz.npy size):
    #    - STILL hashes adducts.txt, meta.parquet, peak_off.npy, ce.npy on disk!
    #    - Requires casmi-release.json with EXACT pinned SHA-256 + exact on-disk byte size for mz.npy & intensity.npy!
    man_files = json.loads((staged_v8 / "casmi-release.json").read_text(encoding="utf-8"))["files"]
    # Missing manifest fails closed when deferring >threshold files
    with pytest.raises(ValueError, match="requires casmi-release.json manifest"):
        validate_c1_corpus_dir(
            staged_v8 / "c1_corpus",
            expected_structures_sha256=struct_sha,
            expected_spectra_store_sha256=store_sha,
            pinned_corpus_name="synthetic_c1_corpus",
            verify_payload_hashes=False,
            large_payload_threshold_bytes=16,
        )

    # With exact manifest + exact sizes, passes AND skips full on-disk hash of mz.npy & intensity.npy (>16B)
    # while STILL hashing adducts.txt, ce.npy, meta.parquet, peak_off.npy on disk!
    hashed_files: list[str] = []
    import casmi.v8_unify.release_contract as rc_mod

    orig_hash_fn = rc_mod._sha256_file_hex

    def _spy_hash(p: Path) -> str:
        hashed_files.append(p.name)
        return orig_hash_fn(p)

    with mock.patch.object(rc_mod, "_sha256_file_hex", side_effect=_spy_hash):
        validate_c1_corpus_dir(
            staged_v8 / "c1_corpus",
            expected_structures_sha256=struct_sha,
            expected_spectra_store_sha256=store_sha,
            pinned_corpus_name="synthetic_c1_corpus",
            verify_payload_hashes=False,
            release_manifest_files=man_files,
            corpus_relpath_prefix="c1_corpus",
            large_payload_threshold_bytes=16,
        )
    assert {"structures.parquet", "adducts.txt", "ce.npy", "meta.parquet", "peak_off.npy"}.issubset(set(hashed_files))
    assert "mz.npy" not in hashed_files and "intensity.npy" not in hashed_files

    # Manifest digest mismatch for intensity.npy fails closed under verify_payload_hashes=False!
    bad_man_sha = json.loads(json.dumps(man_files))
    bad_man_sha["c1_corpus/spectra_store/intensity.npy"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match=r"spectra_store/intensity\.npy SHA-256 mismatch in casmi-release\.json"):
        validate_c1_corpus_dir(
            staged_v8 / "c1_corpus",
            expected_structures_sha256=struct_sha,
            expected_spectra_store_sha256=store_sha,
            pinned_corpus_name="synthetic_c1_corpus",
            verify_payload_hashes=False,
            release_manifest_files=bad_man_sha,
            corpus_relpath_prefix="c1_corpus",
            large_payload_threshold_bytes=16,
        )

    # Manifest byte-size mismatch for mz.npy fails closed under verify_payload_hashes=False!
    bad_man_bytes = json.loads(json.dumps(man_files))
    bad_man_bytes["c1_corpus/spectra_store/mz.npy"]["bytes"] = int(
        bad_man_bytes["c1_corpus/spectra_store/mz.npy"]["bytes"]
    ) + 8
    with pytest.raises(ValueError, match=r"c1_corpus/spectra_store/mz\.npy.*!= on-disk size"):
        validate_c1_corpus_dir(
            staged_v8 / "c1_corpus",
            expected_structures_sha256=struct_sha,
            expected_spectra_store_sha256=store_sha,
            pinned_corpus_name="synthetic_c1_corpus",
            verify_payload_hashes=False,
            release_manifest_files=bad_man_bytes,
            corpus_relpath_prefix="c1_corpus",
            large_payload_threshold_bytes=16,
        )

    # Mutating small `ce.npy` on disk (even keeping manifest identical!) STILL fails closed under verify_payload_hashes=False!
    staged_ce_p = staged_v8 / "c1_corpus/spectra_store/ce.npy"
    orig_ce = staged_ce_p.read_bytes()
    np.save(staged_ce_p, np.full((2, 6), 25.0, dtype=np.float32))
    with pytest.raises(ValueError, match=r"spectra_store/ce\.npy SHA-256 mismatch"):
        validate_c1_corpus_dir(
            staged_v8 / "c1_corpus",
            expected_structures_sha256=struct_sha,
            expected_spectra_store_sha256=store_sha,
            pinned_corpus_name="synthetic_c1_corpus",
            verify_payload_hashes=False,
            release_manifest_files=man_files,
            corpus_relpath_prefix="c1_corpus",
            large_payload_threshold_bytes=16,
        )
    staged_ce_p.write_bytes(orig_ce)


def test_r7_p0_1_mount_isomers_rejects_unconfined_header_database_before_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R7-P0-1: `mount_isomers` requires exact expected relative `database` path (`data/db/structures.parquet`),
    rejects absolute / traversal / unexpected / forbidden `database` paths AND escaping database symlinks
    BEFORE `open()`, and hashes the already-validated attachment source file directly."""
    import builtins
    import hashlib
    import os
    from unittest import mock

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    spec = importlib.util.spec_from_file_location("_test_r7_p0_1_launcher", launcher_p)
    assert spec is not None and spec.loader is not None
    l_mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_r7_p0_1_launcher"] = l_mod
    spec.loader.exec_module(l_mod)

    inp_root = tmp_path / "input"
    tree = tmp_path / "tree"
    assets = inp_root / "assets"
    overlay = inp_root / "overlay"
    iso_root = inp_root / "isomers"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir(parents=True)
    outside_db = outside_dir / "db.parquet"
    outside_db.write_bytes(b"OUTSIDE-SECRET-DB")

    db_bytes = b"VALID-ATTACHMENT-DB-BYTES"
    db_sha = hashlib.sha256(db_bytes).hexdigest()
    (assets / "data/db").mkdir(parents=True)
    (assets / "data/db/structures.parquet").write_bytes(db_bytes)
    overlay.mkdir(parents=True)
    iso_root.mkdir(parents=True)

    iso_files = {
        "fp.npy": b"FPBYTES",
        "db_to_row.npy": b"ROWBYTES",
        "meta.json": json.dumps({"database": {"sha256": db_sha}}).encode("utf-8"),
    }
    receipts: dict[str, dict[str, object]] = {}
    for fname, raw in iso_files.items():
        (iso_root / fname).write_bytes(raw)
        receipts[fname] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    (iso_root / "casmi-release.json").write_text(json.dumps({"files": receipts}), encoding="utf-8")

    monkeypatch.setattr(l_mod, "INPUT", inp_root)
    monkeypatch.setattr(l_mod, "TREE", tree)
    l_mod._FIND_CACHE.clear()

    opened_paths: list[str] = []
    orig_path_open = Path.open
    orig_builtin_open = builtins.open

    def _spy_path_open(self: Path, *args, **kwargs):
        opened_paths.append(str(self))
        return orig_path_open(self, *args, **kwargs)

    def _spy_builtin_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)):
            opened_paths.append(os.fspath(file))
        return orig_builtin_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _spy_path_open)
    monkeypatch.setattr(builtins, "open", _spy_builtin_open)

    # 1. Malicious header `database` values rejected fail-closed BEFORE `open()` ever touches target!
    for bad_db, token, err_pat in (
        ("/etc/passwd", "/etc/passwd", "unsafe database path"),
        ("../outside/db.parquet", "db.parquet", "unsafe database path"),
        ("data/db/other.parquet", "other.parquet", "unexpected database path"),
        ("splits/h2_frozen_20261127/structures.parquet", "h2_frozen", "forbidden"),
    ):
        (iso_root / l_mod.ISOMERS).write_text(
            json.dumps({"files": list(iso_files), "database": bad_db}),
            encoding="utf-8",
        )
        l_mod._FIND_CACHE.clear()
        opened_paths.clear()
        with pytest.raises(ValueError, match=err_pat):
            l_mod.mount_isomers(tree, assets=assets, overlay=overlay)
        assert not any(token in p for p in opened_paths), f"mount_isomers opened {token}: {opened_paths}"
        assert not (tree / "data/e2s/isomers").exists()
        assert not (tree / "data/e2s/.isomers-partial").exists()

    # 2. Valid header `"database": "data/db/structures.parquet"`, BUT escaping symlink for attachment DB
    #    is rejected BEFORE `open()`!
    (iso_root / l_mod.ISOMERS).write_text(
        json.dumps({"files": list(iso_files), "database": "data/db/structures.parquet"}),
        encoding="utf-8",
    )
    bad_assets = tmp_path / "bad_assets"
    (bad_assets / "data/db").mkdir(parents=True)
    (bad_assets / "data/db/structures.parquet").symlink_to(outside_db)
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod.mount_isomers(tree, assets=bad_assets, overlay=overlay)
    assert not any("db.parquet" in p or "structures.parquet" in p for p in opened_paths)

    # 3. Standalone `mount_isomers(tree)` (without assets/overlay) rejects escaping symlink at `tree/data/db/structures.parquet`
    bad_tree = tmp_path / "bad_tree"
    (bad_tree / "data/db").mkdir(parents=True)
    (bad_tree / "data/db/structures.parquet").symlink_to(outside_db)
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod.mount_isomers(bad_tree)
    assert not any("db.parquet" in p or "structures.parquet" in p for p in opened_paths)

    # 4. Positive path: valid header + validated attachment `assets/data/db/structures.parquet` (even without
    #    a copy inside `tree`!) hashes the validated attachment file directly and mounts cleanly!
    monkeypatch.setattr(Path, "open", orig_path_open)
    monkeypatch.setattr(builtins, "open", orig_builtin_open)
    fake_usage = mock.Mock(free=64 << 30)
    with mock.patch.object(l_mod.shutil, "disk_usage", return_value=fake_usage):
        thr = l_mod.mount_isomers(tree, assets=assets, overlay=overlay)
        assert thr is not None
        thr.join(timeout=10.0)
        assert not thr.is_alive()
    assert (tree / "data/e2s/isomers/fp.npy").read_bytes() == b"FPBYTES"
    assert (tree / "data/e2s/isomers/db_to_row.npy").read_bytes() == b"ROWBYTES"
    assert not (tree / "data/e2s/.isomers-partial").exists()


def test_r7_p0_2_inverse_catalogue_and_launcher_reject_release_manifest_leaf_symlink_before_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R7-P0-2: Leaf symlinks for `assets/casmi-release.json` or `overlay/casmi-release.json` pointing
    outside their attachment root are rejected BEFORE `open()` in `inverse_catalogue_env`, commit-stub
    preflight, AND rerun entry — and `writer/slot_fill.json` leaf symlinks are also rejected BEFORE `open()`."""
    import builtins
    import hashlib
    import os
    from unittest import mock

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    spec = importlib.util.spec_from_file_location("_test_r7_p0_2_launcher", launcher_p)
    assert spec is not None and spec.loader is not None
    l_mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_r7_p0_2_launcher"] = l_mod
    spec.loader.exec_module(l_mod)

    builder_p = REPO_ROOT / "scripts/v8_release/build_kaggle_release.py"
    b_spec = importlib.util.spec_from_file_location("_test_r7_p0_2_builder", builder_p)
    assert b_spec is not None and b_spec.loader is not None
    b_mod = importlib.util.module_from_spec(b_spec)
    sys.modules["_test_r7_p0_2_builder"] = b_mod
    b_spec.loader.exec_module(b_mod)

    fake_repo = _make_fake_builder_repo(tmp_path / "bld")
    inputs = _make_complete_v14_builder_inputs(tmp_path / "bld")
    v14_bundle = _make_synthetic_v14_bundle_for_c1_corpus(
        tmp_path / "bld", inputs["c1_corpus_dir"] / "structures.parquet"
    )
    staged_v8 = tmp_path / "stub/v8"
    b_mod.stage_dataset(
        repo_root=fake_repo,
        bundle_json=v14_bundle,
        bundle_name="v14_specworld_clean_issuer",
        out_dir=staged_v8,
        no_fwd40=True,
        fwd5_latent_ce=True,
        commit_stub=True,
        **inputs,
    )
    env = _build_r4_stub_env(tmp_path / "stub", l_mod, monkeypatch, staged_v8=staged_v8)
    raw_assets: Path = env["raw_assets"]  # type: ignore[assignment]
    raw_overlay: Path = env["raw_overlay"]  # type: ignore[assignment]
    raw_writer: Path = env["raw_writer"]  # type: ignore[assignment]
    raw_test: Path = env["raw_test"]  # type: ignore[assignment]
    raw_sample: Path = env["raw_sample"]  # type: ignore[assignment]
    v8_header: dict = env["v8_header"]  # type: ignore[assignment]
    v7_marker: Path = env["v7_marker"]  # type: ignore[assignment]
    runtime_marker: Path = env["runtime_marker"]  # type: ignore[assignment]
    inp_root = tmp_path / "stub"
    monkeypatch.setattr(l_mod, "INPUT", inp_root)
    monkeypatch.setattr(l_mod, "WORK", tmp_path / "work")
    monkeypatch.setattr(l_mod, "TREE", tmp_path / "tree")

    # Attach a valid inverse-catalogue dataset + wire `inverse_catalogue_sha256` into overlay header
    db_bytes = b"SYNTHETIC-W1-DB"
    db_sha = hashlib.sha256(db_bytes).hexdigest()
    (raw_assets / "data/db").mkdir(parents=True, exist_ok=True)
    (raw_assets / "data/db/structures.parquet").write_bytes(db_bytes)
    cat_dir = inp_root / "invcat"
    cat_dir.mkdir(parents=True, exist_ok=True)
    cat_manifest_bytes = json.dumps({"catalogue_sha256": db_sha}).encode("utf-8")
    (cat_dir / l_mod.CATALOGUE_MANIFEST).write_bytes(cat_manifest_bytes)
    cat_pin = hashlib.sha256(cat_manifest_bytes).hexdigest()
    w1_hdr_with_pin = {"mode": "test", "inverse_catalogue_sha256": cat_pin}
    (raw_overlay / "casmi-overlay.json").write_text(json.dumps(w1_hdr_with_pin), encoding="utf-8")

    valid_rel_json = json.dumps(
        {"files": {"data/db/structures.parquet": {"bytes": len(db_bytes), "sha256": db_sha}}}
    )
    (raw_assets / "casmi-release.json").write_text(valid_rel_json, encoding="utf-8")
    l_mod._FIND_CACHE.clear()

    # Baseline clean inverse_catalogue_env succeeds
    cat_env = l_mod.inverse_catalogue_env(w1_hdr_with_pin, raw_overlay, raw_assets)
    assert cat_env["CASMI_INVERSE_CATALOGUE"] == str(cat_dir)
    assert cat_env["CASMI_INVERSE_CATALOGUE_SHA256"] == cat_pin

    # Outside secret file targeted by malicious leaf symlinks
    outside_secret = tmp_path / "outside_escape/leaked_manifest.json"
    outside_secret.parent.mkdir(parents=True, exist_ok=True)
    outside_secret.write_text(valid_rel_json, encoding="utf-8")

    opened_paths: list[str] = []
    orig_path_open = Path.open
    orig_builtin_open = builtins.open

    def _spy_path_open(self: Path, *args, **kwargs):
        opened_paths.append(str(self))
        return orig_path_open(self, *args, **kwargs)

    def _spy_builtin_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)):
            opened_paths.append(os.fspath(file))
        return orig_builtin_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _spy_path_open)
    monkeypatch.setattr(builtins, "open", _spy_builtin_open)
    cpu_cuda = {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": []}

    # Case A: Leaf symlink on `assets/casmi-release.json` pointing outside `assets`
    (raw_assets / "casmi-release.json").unlink()
    (raw_assets / "casmi-release.json").symlink_to(outside_secret)
    l_mod._FIND_CACHE.clear()

    # 1. Direct `inverse_catalogue_env` rejects BEFORE `open()`
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod.inverse_catalogue_env(w1_hdr_with_pin, raw_overlay, raw_assets)
    assert not any("leaked_manifest.json" in p or "assets/casmi-release.json" in p for p in opened_paths)

    # 2. Commit-stub preflight rejects BEFORE `open()`
    opened_paths.clear()
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match="escapes allowed root"
    ):
        l_mod.run_commit_stub_preflight(
            raw_test=raw_test,
            raw_sample=raw_sample,
            raw_assets=raw_assets,
            raw_overlay=raw_overlay,
            raw_writer=raw_writer,
            raw_v8=staged_v8,
            v8_header=v8_header,
            v7_marker=v7_marker,
            runtime_marker=runtime_marker,
            out_dir=tmp_path / "stub/work_sym_assets",
            stub_required=True,
        )
    assert not any("leaked_manifest.json" in p or "assets/casmi-release.json" in p for p in opened_paths)

    # 3. Rerun entry (`main()` with `KAGGLE_IS_COMPETITION_RERUN=1`) rejects BEFORE `open()`
    monkeypatch.setenv(l_mod.RERUN, "1")
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod.main()
    assert not any("leaked_manifest.json" in p or "assets/casmi-release.json" in p for p in opened_paths)
    monkeypatch.delenv(l_mod.RERUN, raising=False)

    # Restore clean `assets/casmi-release.json`; now test Case B: leaf symlink on `overlay/casmi-release.json`!
    (raw_assets / "casmi-release.json").unlink()
    (raw_assets / "casmi-release.json").write_text(valid_rel_json, encoding="utf-8")
    (raw_overlay / "data/db").mkdir(parents=True, exist_ok=True)
    (raw_overlay / "data/db/structures.parquet").write_bytes(db_bytes)
    (raw_overlay / "casmi-release.json").symlink_to(outside_secret)
    l_mod._FIND_CACHE.clear()

    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod.inverse_catalogue_env(w1_hdr_with_pin, raw_overlay, raw_assets)
    assert not any("leaked_manifest.json" in p or "overlay/casmi-release.json" in p for p in opened_paths)

    opened_paths.clear()
    with mock.patch.object(l_mod, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match="escapes allowed root"
    ):
        l_mod.run_commit_stub_preflight(
            raw_test=raw_test,
            raw_sample=raw_sample,
            raw_assets=raw_assets,
            raw_overlay=raw_overlay,
            raw_writer=raw_writer,
            raw_v8=staged_v8,
            v8_header=v8_header,
            v7_marker=v7_marker,
            runtime_marker=runtime_marker,
            out_dir=tmp_path / "stub/work_sym_overlay",
            stub_required=True,
        )
    assert not any("leaked_manifest.json" in p or "overlay/casmi-release.json" in p for p in opened_paths)

    monkeypatch.setenv(l_mod.RERUN, "1")
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod.main()
    assert not any("leaked_manifest.json" in p or "overlay/casmi-release.json" in p for p in opened_paths)
    monkeypatch.delenv(l_mod.RERUN, raising=False)

    # Case C (bonus audit guard): leaf symlink on fallback `writer/slot_fill.json` rejected BEFORE `open()`!
    sym_v8 = tmp_path / "sf_v8"
    sym_v8.mkdir()
    sym_writer = tmp_path / "sf_writer"
    sym_writer.mkdir()
    (sym_writer / "slot_fill.json").symlink_to(outside_secret)
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod._resolve_slot_fill_weights_path({}, sym_v8, writer_root=sym_writer)
    assert not any("leaked_manifest.json" in p or "slot_fill.json" in p for p in opened_paths)


def test_r7_p1_empty_db_last_ranked_proposal_perturbation_zero_ulp_invariant() -> None:
    """R7-P1: On empty-DB (`n_db == 0`) queries with 3+ Pass-2 proposals, perturbing the last-ranked
    proposal's SpecUni score by `-100` / `-1000` (even when it starts above the top two on SpecUni
    while staying last overall via forward scores!) has EXACTLY `0.0 ULP` effect on the top two
    proposals' per-engine `p2_phys_z_*`, `p2_phys_score`, and Rank-1 winner — and deep negative
    forward log-likelihoods never saturate at `-6.0`."""
    empty_slots = pl.DataFrame(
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
            "su29_norag": pl.Float64,
            "fwd5_lce_bilat": pl.Float64,
            "fwd6_lce_bilat": pl.Float64,
            "fwd45_tta_ll": pl.Float64,
        }
    )
    empty_base = np.zeros(0, dtype=np.float64)
    pol_empty = Top25DisplacementConfig(
        enabled=True,
        c1_enabled=False,
        pass2_enabled=True,
        p2_merge_mode="bayes",
        p2_protect_stagea_top1_writer=False,
        p2_max_slots_empty_db=10,
    )

    p2_iks = ["P2TOPA00000107", "P2TOPB00000107", "P2LAST00000107"]
    p2_sm = [_SMILES_POOL[10], _SMILES_POOL[11], _SMILES_POOL[12]]
    km = dict(zip(p2_sm, p2_iks, strict=True))

    # Adversarial empty-DB query:
    #   - Proposal A: su29=10.0, fwd=-2.0 (strong forward, lower SpecUni)
    #   - Proposal B: su29=14.0, fwd=-5.0 (strong SpecUni, moderate forward)
    #   - Proposal C (strictly last-ranked overall due to fwd=-40.0): su29 starts at +30.0, then -70.0 (-100), -970.0 (-1000)!
    # Under the old proposal-cohort median/Q75 calibration, perturbing C's su29 by -100 shrank su29's
    # cohort SD from 11.86 to 2.97 and FLIPPED Rank 1 from A to B!
    top_a_scores: list[float] = []
    top_b_scores: list[float] = []
    top_a_zs: list[tuple[float, ...]] = []
    top_b_zs: list[tuple[float, ...]] = []
    r1_winners: list[str] = []
    r2_runners: list[str] = []
    issued_top2_scores: list[tuple[float, float]] = []

    for delta in (0.0, -100.0, -1000.0):
        c_su29 = 30.0 + delta
        p2_raw = pl.DataFrame(
            {
                "qid": [107, 107, 107],
                "ik14": p2_iks,
                "metric_key": p2_iks,
                "smiles": p2_sm,
                "formula": ["C6H12O"] * 3,
                "source": [SRC_GC_V2, SRC_PASS2_C3, SRC_PASS2_C3],
                "su29_norag": [10.0, 14.0, c_su29],
                "fwd5_lce_bilat": [-2.0, -5.0, -40.0],
                "fwd6_lce_bilat": [-2.0, -5.0, -40.0],
                "fwd45_tta_ll": [-2.0, -5.0, -40.0],
                "fh_gap": [0.0, 0.0, 0.0],
            }
        )
        _, p2_anc = anchor_pass2_pure_physics(empty_slots, p2_raw)
        sc_list = [float(v) for v in p2_anc["p2_phys_score"].to_list()]
        # Confirm C strictly stays last-ranked across all perturbations!
        assert sc_list[2] < min(sc_list[0], sc_list[1]), f"Expected C last-ranked, got {sc_list}"
        top_a_scores.append(sc_list[0])
        top_b_scores.append(sc_list[1])
        z_cols = sorted(c for c in p2_anc.columns if c.startswith("p2_phys_z_"))
        top_a_zs.append(tuple(float(p2_anc[c][0]) for c in z_cols))
        top_b_zs.append(tuple(float(p2_anc[c][1]) for c in z_cols))

        out_sl, out_sc, km_out, _aud = apply_top25_displacement_policy(
            empty_slots,
            empty_base,
            pol_empty,
            pass2_cands=p2_anc,
            phys_scores=np.zeros(0, dtype=np.float64),
            slot_phys_z=empty_slots,
            key_map=dict(km),
            workers=1,
        )
        iss, _ = issue_top25_from_scores(out_sl, out_sc, km_out, workers=1)
        keys = [km_out[s] for s in iss["smiles"][0]]
        assert keys[2] == "P2LAST00000107"
        r1_winners.append(keys[0])
        r2_runners.append(keys[1])
        issued_top2_scores.append((float(out_sc[0]), float(out_sc[1])))

    # Bit-for-bit (0.0 ULP) invariance across delta = 0, -100, -1000!
    assert top_a_scores[0] == top_a_scores[1] == top_a_scores[2]
    assert top_b_scores[0] == top_b_scores[1] == top_b_scores[2]
    assert top_a_zs[0] == top_a_zs[1] == top_a_zs[2]
    assert top_b_zs[0] == top_b_zs[1] == top_b_zs[2]
    assert r1_winners[0] == r1_winners[1] == r1_winners[2]
    assert r2_runners[0] == r2_runners[1] == r2_runners[2]
    assert issued_top2_scores[0] == issued_top2_scores[1] == issued_top2_scores[2]

    # Also verify deep negative forward log-likelihoods on empty-DB never saturate identically at -6.0!
    p2_deep_a = pl.DataFrame(
        {
            "qid": [108, 108, 108, 108],
            "ik14": ["D1", "D2", "D3", "D4"],
            "su29_norag": [0.0, 0.0, 0.0, 0.0],
            "fwd5_lce_bilat": [-20.0, -30.0, -40.0, -50.0],
            "fwd6_lce_bilat": [-20.0, -30.0, -40.0, -50.0],
            "fwd45_tta_ll": [-20.0, -30.0, -40.0, -50.0],
        }
    )
    p2_deep_b = p2_deep_a.with_columns(
        pl.when(pl.col("ik14") == "D4").then(pl.lit(-1000.0)).otherwise(pl.col("su29_norag")).alias("su29_norag")
    )
    _, anc_da = anchor_pass2_pure_physics(empty_slots, p2_deep_a)
    _, anc_db = anchor_pass2_pure_physics(empty_slots, p2_deep_b)
    da_sc = [float(v) for v in anc_da["p2_phys_score"].to_list()]
    db_sc = [float(v) for v in anc_db["p2_phys_score"].to_list()]
    assert da_sc[0] > da_sc[1] > da_sc[2] > da_sc[3], f"Deep negative LL saturated: {da_sc}"
    assert da_sc[0] == db_sc[0] and da_sc[1] == db_sc[1] and da_sc[2] == db_sc[2]


def test_r8_p0_1_writer_compiler_archive_confines_payload_before_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8-P0-1: BOTH the launcher compiler handoff AND `kaggle/writer/compile_cache.py:restore()`
    confine `casmi-writer-compiler.json` AND `writer-compiler.bin` (logical path, raw symlink target,
    resolved target + forbidden-path guard) to the compiler attachment root BEFORE `open()`."""
    import builtins
    import hashlib
    import os

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r8_p0_1_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r8_p0_1_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    cc_p = REPO_ROOT / "kaggle/writer/compile_cache.py"
    cc_spec = importlib.util.spec_from_file_location("_test_r8_p0_1_compile_cache", cc_p)
    assert cc_spec is not None and cc_spec.loader is not None
    cc_mod = importlib.util.module_from_spec(cc_spec)
    sys.modules["_test_r8_p0_1_compile_cache"] = cc_mod
    cc_spec.loader.exec_module(cc_mod)

    inp_root = tmp_path / "input"
    comp_dir = inp_root / "compiler"
    comp_dir.mkdir(parents=True)
    writer_dir = inp_root / "writer"
    writer_dir.mkdir(parents=True)
    (writer_dir / "casmi-release.json").write_text(
        json.dumps({"files": {"run/best.pt": {"bytes": 4, "sha256": "a" * 64}}}),
        encoding="utf-8",
    )

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir(parents=True)
    outside_bin = outside_dir / "leaked_compiler.bin"
    outside_bin.write_bytes(b"OUTSIDE-COMPILER-SECRET")
    outside_sha = hashlib.sha256(outside_bin.read_bytes()).hexdigest()

    h2_dir = tmp_path / "h2_frozen_20261127"
    h2_dir.mkdir(parents=True)
    h2_bin = h2_dir / "sealed.bin"
    h2_bin.write_bytes(b"SEALED-H2")

    manifest_p = comp_dir / "casmi-writer-compiler.json"
    manifest_p.write_text(
        json.dumps({"writer": "w", "runtime": {"gpu": ["T4", 7, 5]}, "sha256": outside_sha}),
        encoding="utf-8",
    )
    payload_p = comp_dir / "writer-compiler.bin"
    payload_p.symlink_to(outside_bin)

    opened_paths: list[str] = []
    orig_path_open = Path.open
    orig_builtin_open = builtins.open

    def _spy_path_open(self: Path, *args, **kwargs):
        opened_paths.append(str(self))
        return orig_path_open(self, *args, **kwargs)

    def _spy_builtin_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)):
            opened_paths.append(os.fspath(file))
        return orig_builtin_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _spy_path_open)
    monkeypatch.setattr(builtins, "open", _spy_builtin_open)

    # 1. Launcher handoff validator rejects escaping `writer-compiler.bin` symlink BEFORE `open()`.
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod._validate_writer_compiler_archive(manifest_p, input_root=inp_root, context="test:handoff")
    assert not any(
        "writer-compiler.bin" in p or "leaked_compiler.bin" in p or "casmi-writer-compiler.json" in p
        for p in opened_paths
    ), f"Unexpected open before confinement check: {opened_paths}"

    # 2. `compile_cache.py:restore()` rejects escaping `writer-compiler.bin` symlink BEFORE `open()`.
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        cc_mod.restore(writer_dir, comp_dir, ["T4", 7, 5])
    assert not any(
        "writer-compiler.bin" in p or "leaked_compiler.bin" in p or "casmi-writer-compiler.json" in p
        for p in opened_paths
    ), f"compile_cache.restore opened file before confinement check: {opened_paths}"

    # 3. Forbidden H2 symlink target also rejected BEFORE `open()` in BOTH launcher AND `compile_cache.py`.
    payload_p.unlink()
    payload_p.symlink_to(h2_bin)
    opened_paths.clear()
    with pytest.raises(ValueError, match="forbidden sealed H2"):
        l_mod._validate_writer_compiler_archive(manifest_p, input_root=inp_root, context="test:handoff_h2")
    assert not any("writer-compiler.bin" in p or "h2_frozen" in p for p in opened_paths)

    opened_paths.clear()
    with pytest.raises(ValueError, match="forbidden sealed H2"):
        cc_mod.restore(writer_dir, comp_dir, ["T4", 7, 5])
    assert not any("writer-compiler.bin" in p or "h2_frozen" in p for p in opened_paths)

    # 4. End-to-end `main()` fails closed BEFORE opening `writer-compiler.bin` when attached under `INPUT`.
    payload_p.unlink()
    payload_p.symlink_to(outside_bin)
    (inp_root / "comp").mkdir()
    (inp_root / "comp/test.parquet").write_bytes(b"x")
    (inp_root / "comp/sample_submission.csv").write_text("molecule_id,smiles\n1,CCO\n", encoding="utf-8")
    (inp_root / "assets").mkdir()
    (inp_root / "assets/casmi-assets.json").write_text("{}", encoding="utf-8")
    (inp_root / "overlay").mkdir()
    (inp_root / "overlay/casmi-overlay.json").write_text("{}", encoding="utf-8")
    (writer_dir / "casmi-writer.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(l_mod, "INPUT", inp_root)
    monkeypatch.setattr(l_mod, "WORK", tmp_path / "work")
    monkeypatch.setattr(l_mod, "TREE", tmp_path / "tree")
    monkeypatch.setenv(l_mod.RERUN, "1")
    l_mod._FIND_CACHE.clear()
    opened_paths.clear()
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod.main()
    assert not any("writer-compiler.bin" in p or "leaked_compiler.bin" in p for p in opened_paths)
    monkeypatch.delenv(l_mod.RERUN, raising=False)

    # 5. Missing, directory, or empty `writer-compiler.bin` and malformed descriptor fail closed in preflight.
    payload_p.unlink()
    with pytest.raises(FileNotFoundError, match="missing or not a regular file"):
        l_mod._validate_writer_compiler_archive(manifest_p, input_root=inp_root)
    payload_p.mkdir()
    with pytest.raises(FileNotFoundError, match="missing or not a regular file"):
        l_mod._validate_writer_compiler_archive(manifest_p, input_root=inp_root)
    payload_p.rmdir()
    payload_p.write_bytes(b"")
    with pytest.raises(ValueError, match="payload is empty"):
        l_mod._validate_writer_compiler_archive(manifest_p, input_root=inp_root)

    # 6. Clean confined compiler archive passes launcher validation and `compile_cache.restore()` proceeds cleanly.
    payload_p.write_bytes(b"VALID-COMPILED-PAYLOAD")
    assert l_mod._validate_writer_compiler_archive(manifest_p, input_root=inp_root) == comp_dir
    monkeypatch.setattr(Path, "open", orig_path_open)
    monkeypatch.setattr(builtins, "open", orig_builtin_open)
    # Writer binding mismatches dummy `"w"`, so `restore()` prints mismatch and returns cleanly without confinement error.
    cc_mod.restore(writer_dir, comp_dir, ["T4", 7, 5])


def test_r8_p0_2_unpack_rejects_malicious_tar_zip_members_before_extracting_any_file(
    tmp_path: Path,
) -> None:
    """R8-P0-2: `unpack()` inspects EVERY tar/zip archive member BEFORE extracting a single file:
    rejects escaping/all symlinks, hardlinks, `../` traversal, absolute paths, device/FIFO special files,
    and forbidden path parts; and `_verify_extracted_tree_confined()` rejects symlinks before `sys.path`."""
    import hashlib
    import io
    import tarfile
    import zipfile

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r8_p0_2_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r8_p0_2_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    def _add_file(tf: tarfile.TarFile, name: str, data: bytes, *, mode: int = 0o644) -> None:
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        info.mode = mode
        tf.addfile(info, io.BytesIO(data))

    outside_target = tmp_path / "outside_secret.py"
    outside_target.write_text("SECRET = 1\n", encoding="utf-8")

    # Case 1: Tar containing a benign member FIRST followed by a malicious symlink pointing outside extraction root
    sym_tar = tmp_path / "malicious_symlink.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        _add_file(tf, "pkg/good.py", b"OK = 1\n")
        sym = tarfile.TarInfo(name="pkg/evil_link.py")
        sym.type = tarfile.SYMTYPE
        sym.linkname = str(outside_target)
        tf.addfile(sym)
    sym_sha = hashlib.sha256(sym_tar.read_bytes()).hexdigest()
    out_sym = tmp_path / "extract_sym"
    with pytest.raises(ValueError, match="symlink member rejected"):
        l_mod.unpack(sym_tar, sym_sha, out_sym, allow_root=tmp_path)
    assert not out_sym.exists(), "unpack() must NOT create output dir or extract good.py on malicious symlink tar"

    # Case 2: Tar containing a benign member FIRST followed by a `../escape.py` parent-traversal member
    trav_tar = tmp_path / "malicious_traversal.tar"
    with tarfile.open(trav_tar, "w") as tf:
        _add_file(tf, "pkg/good.py", b"OK = 1\n")
        _add_file(tf, "../escape.py", b"PWNED = 1\n")
    trav_sha = hashlib.sha256(trav_tar.read_bytes()).hexdigest()
    out_trav = tmp_path / "extract_trav/site"
    with pytest.raises(ValueError, match="parent traversal"):
        l_mod.unpack(trav_tar, trav_sha, out_trav, allow_root=tmp_path)
    assert not out_trav.exists(), "unpack() must NOT extract any file on ../escape.py"
    assert not (tmp_path / "extract_trav/escape.py").exists()

    # Case 3: Absolute path, hardlink, FIFO special file, and forbidden H2 member path — ALL rejected before extraction!
    for case_name, builder_fn, err_pat in (
        (
            "abs",
            lambda tf: _add_file(tf, "/tmp/abs_escape.py", b"X=1\n"),
            "unsafe archive member path",
        ),
        (
            "hardlink",
            lambda tf: tf.addfile(
                type("_T", (), {})()  # placeholder replaced below
            ),
            "hardlink member rejected",
        ),
        (
            "fifo",
            lambda tf: None,
            "special device/FIFO member rejected",
        ),
        (
            "h2_forbidden",
            lambda tf: _add_file(tf, "pkg/h2_frozen_20261127/leak.py", b"X=1\n"),
            "forbidden sealed H2",
        ),
    ):
        arc = tmp_path / f"bad_{case_name}.tar"
        with tarfile.open(arc, "w") as tf:
            _add_file(tf, "pkg/good.py", b"OK = 1\n")
            if case_name == "hardlink":
                hl = tarfile.TarInfo(name="pkg/hl.py")
                hl.type = tarfile.LNKTYPE
                hl.linkname = "pkg/good.py"
                tf.addfile(hl)
            elif case_name == "fifo":
                ff = tarfile.TarInfo(name="pkg/evil_fifo")
                ff.type = tarfile.FIFOTYPE
                tf.addfile(ff)
            else:
                builder_fn(tf)
        arc_sha = hashlib.sha256(arc.read_bytes()).hexdigest()
        out_case = tmp_path / f"extract_{case_name}"
        with pytest.raises(ValueError, match=err_pat):
            l_mod.unpack(arc, arc_sha, out_case, allow_root=tmp_path)
        assert not out_case.exists(), f"unpack() extracted files for malicious case {case_name}"

    # Case 4: Malicious ZIP archives (symlink + `../escape.py`) rejected BEFORE extracting a single file
    zip_sym = tmp_path / "bad_sym.zip"
    with zipfile.ZipFile(zip_sym, "w") as zf:
        zf.writestr("pkg/good.py", "OK = 1\n")
        zi = zipfile.ZipInfo("pkg/evil_link.py")
        zi.external_attr = (0o120777 << 16)
        zf.writestr(zi, str(outside_target))
    out_zsym = tmp_path / "extract_zsym"
    with pytest.raises(ValueError, match="symlink member rejected"):
        l_mod.unpack(zip_sym, hashlib.sha256(zip_sym.read_bytes()).hexdigest(), out_zsym, allow_root=tmp_path)
    assert not out_zsym.exists()

    zip_trav = tmp_path / "bad_trav.zip"
    with zipfile.ZipFile(zip_trav, "w") as zf:
        zf.writestr("pkg/good.py", "OK = 1\n")
        zf.writestr("../escape.py", "PWNED = 1\n")
    out_ztrav = tmp_path / "extract_ztrav/site"
    with pytest.raises(ValueError, match="parent traversal"):
        l_mod.unpack(zip_trav, hashlib.sha256(zip_trav.read_bytes()).hexdigest(), out_ztrav, allow_root=tmp_path)
    assert not out_ztrav.exists()

    # Case 5: Clean tar archive (including `.` and `./` prefix, executable mode preserved) unpacks cleanly
    clean_tar = tmp_path / "clean_site.tar.gz"
    with tarfile.open(clean_tar, "w:gz") as tf:
        dot = tarfile.TarInfo(name=".")
        dot.type = tarfile.DIRTYPE
        tf.addfile(dot)
        _add_file(tf, "./pkg/__init__.py", b"VER = 1\n", mode=0o644)
        _add_file(tf, "./bin/ptxas", b"#!/bin/sh\n", mode=0o755)
    out_clean = tmp_path / "extract_clean"
    l_mod.unpack(clean_tar, hashlib.sha256(clean_tar.read_bytes()).hexdigest(), out_clean, allow_root=tmp_path)
    assert (out_clean / "pkg/__init__.py").read_text(encoding="utf-8") == "VER = 1\n"
    assert (out_clean / "bin/ptxas").stat().st_mode & 0o111 != 0

    # Case 6: Post-extraction re-verification rejects an escaping symlink planted before `sys.path` insertion
    (out_clean / "pkg/planted_escape.py").symlink_to(outside_target)
    with pytest.raises(ValueError, match="escaping symlink rejected"):
        l_mod._verify_extracted_tree_confined(out_clean, context="test:post_verify")


def test_r8_p1_start_mirror_signature_fail_closed_and_catalogue_payload_confinement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8-P1:
    (a) `start_mirror` calls `catalogue.py:mirror` with compatible arguments (no incompatible `threads=8` TypeError)
        and FAILS CLOSED (raises on `thread.join()`) on mirror worker failure instead of silently continuing;
    (b) an escaping payload symlink inside the inverse catalogue dir is rejected BEFORE `stat`/`mmap`/`copy`
        in BOTH the launcher handoff AND BOTH `src/casmi/inverse/catalogue.py` &
        `kaggle/frozen_w1_updates/src/casmi/inverse/catalogue.py`."""
    import builtins
    import hashlib
    import os
    import shutil

    import rdkit

    from casmi.cache import KeyIndex, write_part
    from casmi.inverse import catalogue as live_cat

    launcher_p = REPO_ROOT / "kaggle/v14_specworld_clean_issuer/casmi_arm_v14_specworld_clean_issuer.py"
    l_spec = importlib.util.spec_from_file_location("_test_r8_p1_launcher", launcher_p)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["_test_r8_p1_launcher"] = l_mod
    l_spec.loader.exec_module(l_mod)

    frozen_cat_p = REPO_ROOT / "kaggle/frozen_w1_updates/src/casmi/inverse/catalogue.py"
    fc_spec = importlib.util.spec_from_file_location("_test_r8_p1_frozen_catalogue", frozen_cat_p)
    assert fc_spec is not None and fc_spec.loader is not None
    frozen_cat = importlib.util.module_from_spec(fc_spec)
    sys.modules["_test_r8_p1_frozen_catalogue"] = frozen_cat
    fc_spec.loader.exec_module(frozen_cat)

    def _build_catalogue(cat_root: Path) -> str:
        cat_root.mkdir(parents=True)
        shard = cat_root / "shard-0"
        shard.mkdir()
        np.save(shard / "fp_off.npy", np.array([0, 2, 4], dtype=np.int64))
        np.save(shard / "fp_idx.npy", np.array([1, 2, 3, 4], dtype=np.uint16))
        np.save(shard / "fp_val.npy", np.array([1, 1, 2, 2], dtype=np.uint8))
        np.save(shard / "graph_off.npy", np.array([0, 1, 2], dtype=np.int64))
        np.save(shard / "graph_idx.npy", np.array([7, 8], dtype=np.uint8))
        parts_dir = cat_root.parent / f"{cat_root.name}_parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        part = parts_dir / "000000000000.parquet"
        write_part(pl.DataFrame({"smiles": ["CCO", "c1ccccc1O"], "row": [0, 1]}), part)
        KeyIndex(cat_root).refresh([part], 2, "db-r8-fixture", workers=1)
        files_meta: dict[str, dict[str, object]] = {}
        for f in sorted(cat_root.rglob("*")):
            if f.is_file():
                raw = f.read_bytes()
                files_meta[f.relative_to(cat_root).as_posix()] = {
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
        manifest = {
            "format": live_cat.FORMAT,
            "rdkit": rdkit.__version__,
            "catalogue_sha256": "db-r8-fixture",
            "rows": 2,
            "shards": [{"path": "shard-0", "rows": 2}],
            "files": files_meta,
        }
        man_p = cat_root / live_cat.MANIFEST
        man_bytes = json.dumps(manifest).encode("utf-8")
        man_p.write_bytes(man_bytes)
        return hashlib.sha256(man_bytes).hexdigest()

    # Build synthetic test.parquet + structures.parquet + staged tree using REAL frozen_w1_updates catalogue.py!
    cat_clean = tmp_path / "cat_clean"
    pin_clean = _build_catalogue(cat_clean)

    tree = tmp_path / "tree"
    (tree / "data/db").mkdir(parents=True)
    pl.DataFrame({"mono": [100.0, 200.0]}).write_parquet(tree / "data/db/structures.parquet")
    test_pq = tmp_path / "test.parquet"
    pl.DataFrame(
        {
            "molecule_id": ["m1"],
            "adduct": ["[M+H]+"],
            "precursor_mz": [101.007276],
        }
    ).write_parquet(test_pq)

    # Populate `tree/src/casmi` with real `casmi.chem`, `casmi.cache`, and `frozen_w1_updates/catalogue.py`!
    for rel_src, actual_src in (
        ("casmi/__init__.py", REPO_ROOT / "src/casmi/__init__.py"),
        ("casmi/chem.py", REPO_ROOT / "src/casmi/chem.py"),
        ("casmi/cache.py", REPO_ROOT / "src/casmi/cache.py"),
        ("casmi/compile_cache.py", REPO_ROOT / "src/casmi/compile_cache.py"),
        ("casmi/numba_cache.py", REPO_ROOT / "src/casmi/numba_cache.py"),
        ("casmi/inverse/__init__.py", REPO_ROOT / "src/casmi/inverse/__init__.py"),
        ("casmi/inverse/catalogue.py", frozen_cat_p),
    ):
        dst_src = tree / "src" / rel_src
        dst_src.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(actual_src, dst_src)

    # (a.1) Empty env (mirroring disabled) returns (None, {})
    assert l_mod.start_mirror({}, test_pq, tree) == (None, {})

    # (a.2) Real `start_mirror` against frozen_w1_updates `catalogue.py` succeeds (no `threads=8` TypeError!)
    env_ok = {"CASMI_INVERSE_CATALOGUE": str(cat_clean), "CASMI_INVERSE_CATALOGUE_SHA256": pin_clean}
    thr, ready = l_mod.start_mirror(env_ok, test_pq, tree)
    assert thr is not None
    thr.join(timeout=30.0)
    assert not thr.is_alive()
    dest_dir = tree / "data/inverse-catalogue"
    assert ready["CASMI_INVERSE_CATALOGUE"] == str(dest_dir)
    assert (dest_dir / live_cat.MANIFEST).is_file()
    assert (dest_dir / live_cat.SPANS).is_file()

    # (a.3) Worker failure FAILS CLOSED (`thread.join()` raises RuntimeError instead of silently continuing!)
    fail_tree = tmp_path / "fail_tree"
    (fail_tree / "data/db").mkdir(parents=True)
    shutil.copy2(tree / "data/db/structures.parquet", fail_tree / "data/db/structures.parquet")
    (fail_tree / "src/casmi/inverse").mkdir(parents=True)
    (fail_tree / "src/casmi/__init__.py").write_text("", encoding="utf-8")
    (fail_tree / "src/casmi/chem.py").write_text(
        "class _A:\n    def neutral_mass(self, mz): return mz - 1.007276\ndef parse_adduct(a): return _A()\n",
        encoding="utf-8",
    )
    (fail_tree / "src/casmi/inverse/__init__.py").write_text("", encoding="utf-8")
    (fail_tree / "src/casmi/inverse/catalogue.py").write_text(
        "def mirror(*args, **kwargs):\n    raise RuntimeError('simulated mirror failure')\n",
        encoding="utf-8",
    )
    thr_fail, ready_fail = l_mod.start_mirror(env_ok, test_pq, fail_tree)
    assert thr_fail is not None
    with pytest.raises(RuntimeError, match="inverse catalogue mirror FAILED"):
        thr_fail.join(timeout=30.0)
    assert ready_fail == {}

    # (b) Escaping payload symlink inside inverse catalogue dir is rejected BEFORE `stat`/`mmap`/`open`/`copy`!
    outside_dir = tmp_path / "outside_cat"
    outside_dir.mkdir(parents=True)
    outside_npy = outside_dir / "leaked_payload.npy"
    np.save(outside_npy, np.array([1, 2, 3, 4], dtype=np.uint16))

    cat_evil = tmp_path / "cat_evil"
    pin_evil = _build_catalogue(cat_evil)
    evil_link = cat_evil / "shard-0/fp_idx.npy"
    evil_link.unlink()
    evil_link.symlink_to(outside_npy)

    touched: list[str] = []
    orig_path_stat = Path.stat
    orig_os_open = os.open
    orig_np_load = np.load
    orig_path_open = Path.open
    orig_builtin_open = builtins.open

    def _spy_stat(self: Path, *args, **kwargs):
        touched.append(f"stat:{self}")
        return orig_path_stat(self, *args, **kwargs)

    def _spy_os_open(path, *args, **kwargs):
        touched.append(f"os.open:{path}")
        return orig_os_open(path, *args, **kwargs)

    def _spy_np_load(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)):
            touched.append(f"np.load:{os.fspath(file)}")
        return orig_np_load(file, *args, **kwargs)

    def _spy_path_open(self: Path, *args, **kwargs):
        touched.append(f"open:{self}")
        return orig_path_open(self, *args, **kwargs)

    def _spy_builtin_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)):
            touched.append(f"open:{os.fspath(file)}")
        return orig_builtin_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _spy_stat)
    monkeypatch.setattr(os, "open", _spy_os_open)
    monkeypatch.setattr(np, "load", _spy_np_load)
    monkeypatch.setattr(Path, "open", _spy_path_open)
    monkeypatch.setattr(builtins, "open", _spy_builtin_open)

    def _assert_untouched(where: str) -> None:
        bad = [t for t in touched if "fp_idx.npy" in t or "leaked_payload.npy" in t]
        assert not bad, f"{where} touched escaping payload before confinement rejection: {bad}"

    # (b.1) Launcher `start_mirror` rejects escaping payload symlink BEFORE `stat`/`mmap`/`copy` or spawning worker
    touched.clear()
    env_evil = {"CASMI_INVERSE_CATALOGUE": str(cat_evil), "CASMI_INVERSE_CATALOGUE_SHA256": pin_evil}
    with pytest.raises(ValueError, match="escapes allowed root"):
        l_mod.start_mirror(env_evil, test_pq, tree)
    _assert_untouched("start_mirror")

    # (b.2) BOTH `src/casmi/inverse/catalogue.py` AND `kaggle/frozen_w1_updates/src/casmi/inverse/catalogue.py`
    #       reject escaping payload symlink in `open_catalogue()`, `mirror()`, AND `_copy_ranges()` BEFORE stat/mmap/open!
    for mod_label, cat_mod in (("src", live_cat), ("frozen_w1_updates", frozen_cat)):
        cat_mod.open_catalogue.cache_clear()
        touched.clear()
        with pytest.raises(ValueError, match="escapes allowed root"):
            cat_mod.open_catalogue(cat_evil, pin_evil)
        _assert_untouched(f"{mod_label}.open_catalogue")

        cat_mod.open_catalogue.cache_clear()
        touched.clear()
        with pytest.raises(ValueError, match="escapes allowed root"):
            cat_mod.mirror(cat_evil, tmp_path / f"dst_{mod_label}", pin_evil, np.array([[0, 1]], dtype=np.int64))
        _assert_untouched(f"{mod_label}.mirror")

        touched.clear()
        with pytest.raises(ValueError, match="escapes allowed root"):
            cat_mod._copy_ranges(
                evil_link,
                tmp_path / f"cp_{mod_label}.npy",
                [(0, 8)],
                1024,
                0,
                source_root=cat_evil,
                destination_root=tmp_path,
            )
        _assert_untouched(f"{mod_label}._copy_ranges")

    # (b.3) Rogue escaping symlink inside `keys/` version dir rejected BEFORE `KeyIndex.open()` stats/mmaps it!
    cat_evil_keys = tmp_path / "cat_evil_keys"
    pin_evil_keys = _build_catalogue(cat_evil_keys)
    (cat_evil_keys / "keys/999999999999").symlink_to(outside_dir)
    for mod_label, cat_mod in (("src", live_cat), ("frozen_w1_updates", frozen_cat)):
        cat_mod.open_catalogue.cache_clear()
        touched.clear()
        with pytest.raises(ValueError, match="escapes allowed root"):
            cat_mod.open_catalogue(cat_evil_keys, pin_evil_keys)
        bad_k = [t for t in touched if "999999999999" in t or "outside_cat" in t]
        assert not bad_k, f"{mod_label}.open_catalogue touched rogue keys symlink: {bad_k}"



